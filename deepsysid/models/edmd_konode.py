"""EDMD nominal model plus a KoNODE residual for the 3-DOF USV.

The nominal step is classical EDMD. The dictionary is a fixed polynomial
basis, and A, B come from least squares:

    Psi(x_{k+1}) = A Psi(x_k) + B u_k,    x_edmd = C Psi.

The residual network is not the two-speed fully connected map. It is a KoNODE.
A GRU reads the measured velocity/thrust window and produces the Koopman
observable ``w0``. ``dw/dt = A w`` uses conjugate 2x2 blocks, and a hypernetwork
turns ``w`` into the weights of a vector field for the velocity residual.
One RK4 step from a zero residual, with the current velocity and the thrust
held constant, is the correction added to EDMD.

Open-loop training fits the least-squares EDMD first, then the residual. Two timescales match
the split of the old fully connected residual:

* fast: the last linear layer of the hypernetwork head that generates the
  vector-field output weights
* slow: the GRU, the eigenvalues, and every earlier hypernetwork layer

``adapt_residual`` is not used by open-loop training. A later controller calls
it when a measured next velocity is available. ``predict_step`` and
``simulate`` do not update weights.

Row k of the MPC-ship dataset is the velocity before the thrust on that row.
That thrust produces row k+1, so the one-step map is
``state[k+1] = f(state[k], thrust[k])``. The GRU window ends at the current
velocity and stores the thrust that produced it. The thrust passed to
``predict_step`` is the thrust applied during this interval.
"""

import logging
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils import data

from deepsysid.models import utils
from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.models.konode_usv import (
    InitialKoopmanEstimator,
    KoopmanWeightGenerator,
    _fit_window,
    apply_generated_field,
    koopman_dw,
)
from deepsysid.models.classical_edmd import ClassicalEDMD
from deepsysid.tracker.base import BaseEventTracker

logger = logging.getLogger(__name__)


class EDMDKoNODEConfig(DynamicIdentificationModelConfig):
    window_size: int = 20
    horizon_size: int = 40
    dictionary_degree: int = 2
    encoder_hidden_depth: int = 2
    encoder_hidden_width: int = 32
    encoder_output_dim: int = 6
    activation_type: str = "relu"
    first_obs_const: bool = True
    override_C: bool = True
    edmd_epochs: int = 200
    edmd_batch_size: int = 32
    edmd_lr: float = 1e-3
    l2_reg: float = 1e-4
    l1_reg: float = 0.0
    lifted_loss_penalty: float = 0.5
    w_size: int = 10
    hidden_dim: int = 32
    num_layers: int = 3
    encoder_dim: int = 50
    ikoe_hidden: int = 32
    context_length: int = 20
    sequence_length: int = 40
    residual_epochs: int = 50
    residual_stride: int = 10
    recent_fraction: float = 0.3
    fast_lr: float = 1e-4
    slow_lr: float = 1e-4
    gamma: float = 0.98
    batch_size: int = 64
    grad_clip: float = 1.0


class ResidualVectorField(nn.Module):
    """dr/dt = f(r, x, u; theta(w)), dw/dt = A w. r, x and u are normalized."""

    def __init__(self, weight_generator: KoopmanWeightGenerator, eigenvalues: nn.Parameter):
        super().__init__()
        self.weight_generator = weight_generator
        self.eigenvalues = eigenvalues

    def forward(
        self,
        residual: torch.Tensor,
        velocity: torch.Tensor,
        control: torch.Tensor,
        w: torch.Tensor,
    ):
        weights, biases = self.weight_generator(w)
        features = torch.cat((residual, velocity, control), dim=-1)
        dresidual = apply_generated_field(features, weights, biases)
        return dresidual, koopman_dw(w, self.eigenvalues)


def residual_rk4(field, residual, w, velocity, control, dt: float):
    k1_r, k1_w = field(residual, velocity, control, w)
    k2_r, k2_w = field(residual + 0.5 * dt * k1_r, velocity, control, w + 0.5 * dt * k1_w)
    k3_r, k3_w = field(residual + 0.5 * dt * k2_r, velocity, control, w + 0.5 * dt * k2_w)
    k4_r, k4_w = field(residual + dt * k3_r, velocity, control, w + dt * k3_w)
    next_residual = residual + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    next_w = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return next_residual, next_w


class EDMDKoNODEModel(DynamicIdentificationModel):
    CONFIG = EDMDKoNODEConfig

    def __init__(self, config: Optional[EDMDKoNODEConfig]) -> None:
        super().__init__(config)
        if config is None:
            return
        self.config = config
        if config.w_size % 2 != 0:
            raise ValueError("w_size must be even: KoNODE stores conjugate eigenvalue pairs")
        if config.context_length < 1:
            raise ValueError("context_length must be positive")

        self.device = torch.device(config.device_name)
        self.nx = len(config.state_names)
        self.nu = len(config.control_names)
        self.dt = float(config.time_delta)
        self.edmd = ClassicalEDMD(self.nx, self.nu, degree=int(config.dictionary_degree))
        self.state_mean: Optional[np.ndarray] = None
        self.state_std: Optional[np.ndarray] = None
        self.control_mean: Optional[np.ndarray] = None
        self.control_std: Optional[np.ndarray] = None
        self.loss_fn = nn.MSELoss()
        self._hist_state: Deque[np.ndarray] = deque(maxlen=config.context_length)
        self._hist_control: Deque[np.ndarray] = deque(maxlen=config.context_length)
        self._build_residual()

    def _build_residual(self) -> None:
        config = self.config
        self.ikoe = InitialKoopmanEstimator(
            self.nx + self.nu,
            config.ikoe_hidden,
            config.w_size,
        ).to(self.device)
        self.weight_generator = KoopmanWeightGenerator(
            w_size=config.w_size,
            input_dim=2 * self.nx + self.nu,
            hidden_dim=config.hidden_dim,
            output_dim=self.nx,
            num_layers=config.num_layers,
            encoder_dim=config.encoder_dim,
        ).to(self.device)
        self.eigenvalues = nn.Parameter(torch.zeros(config.w_size, device=self.device))
        self.field = ResidualVectorField(self.weight_generator, self.eigenvalues).to(self.device)
        self._hist_state = deque(maxlen=config.context_length)
        self._hist_control = deque(maxlen=config.context_length)
        self._rebuild_optimizers()

    def _fast_parameters(self) -> List[nn.Parameter]:
        # Last linear of the last head: it emits the output-layer weights of dr/dt.
        return list(self.weight_generator.heads[-1][-1].parameters())

    def _slow_parameters(self) -> List[nn.Parameter]:
        fast_ids = {id(parameter) for parameter in self._fast_parameters()}
        ordered = (
            list(self.ikoe.parameters())
            + list(self.weight_generator.parameters())
            + [self.eigenvalues]
        )
        slow = []
        seen = set()
        for parameter in ordered:
            if id(parameter) in fast_ids or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            slow.append(parameter)
        return slow

    def _set_trainable(self, fast: bool) -> None:
        fast_ids = {id(parameter) for parameter in self._fast_parameters()}
        for parameter in self._fast_parameters() + self._slow_parameters():
            parameter.requires_grad = (id(parameter) in fast_ids) if fast else (id(parameter) not in fast_ids)

    def _enable_all_grads(self) -> None:
        for parameter in self._fast_parameters() + self._slow_parameters():
            parameter.requires_grad = True

    def _rebuild_optimizers(self) -> None:
        self._enable_all_grads()
        self.fast_optimizer = optim.Adam(self._fast_parameters(), lr=self.config.fast_lr)
        self.slow_optimizer = optim.Adam(self._slow_parameters(), lr=self.config.slow_lr)

    def _sync_norm_tensors(self) -> None:
        self._state_mean_t = torch.as_tensor(self.state_mean, dtype=torch.float32, device=self.device).view(1, -1)
        self._state_std_t = torch.as_tensor(self.state_std, dtype=torch.float32, device=self.device).view(1, -1)
        self._control_mean_t = torch.as_tensor(self.control_mean, dtype=torch.float32, device=self.device).view(1, -1)
        self._control_std_t = torch.as_tensor(self.control_std, dtype=torch.float32, device=self.device).view(1, -1)

    def _linear_training_sequences(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Sequences for which (x[k], u[k]) -> x[k+1].

        Row k is the velocity before the thrust on that row is applied.
        """
        states: List[np.ndarray] = []
        controls: List[np.ndarray] = []
        for state_seq, control_seq in zip(state_seqs, control_seqs):
            length = min(len(state_seq), len(control_seq))
            if length < 3:
                continue
            states.append(np.asarray(state_seq[:length], dtype=np.float64))
            controls.append(np.asarray(control_seq[:length], dtype=np.float64))
        if not states:
            raise ValueError("EDMD needs trajectories with at least 3 samples.")
        return controls, states

    def _edmd_next(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """One physical EDMD step. state and control are (batch, dim)."""
        return self.edmd.step(state, control)

    def _edmd_next_tensor(self, velocity: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        predicted = self._edmd_next(
            velocity.detach().cpu().numpy().astype(np.float64),
            control.detach().cpu().numpy().astype(np.float64),
        )
        return torch.as_tensor(predicted, dtype=torch.float32, device=velocity.device)

    def _rollout(
        self,
        window_norm: torch.Tensor,
        init_velocity: torch.Tensor,
        future_control: torch.Tensor,
    ) -> torch.Tensor:
        """Free-run EDMD + one residual RK4 per step.

        ``window_norm`` is (batch, context, nx + nu). ``init_velocity`` and
        ``future_control`` are physical. The returned velocity is physical.
        The residual state is reset to zero every step; ``w`` keeps evolving,
        which is what replaces the old Fourier time feature.
        """
        w = self.ikoe(window_norm)
        velocity = init_velocity
        predicted = []
        for step in range(future_control.shape[1]):
            control = future_control[:, step, :]
            edmd_next = self._edmd_next_tensor(velocity, control)
            residual0 = torch.zeros(
                velocity.shape[0], self.nx, dtype=torch.float32, device=velocity.device
            )
            velocity_norm = (velocity - self._state_mean_t) / self._state_std_t
            control_norm = (control - self._control_mean_t) / self._control_std_t
            residual_norm, w = residual_rk4(
                self.field, residual0, w, velocity_norm, control_norm, self.dt
            )
            velocity = edmd_next + residual_norm * self._state_std_t
            predicted.append(velocity.unsqueeze(1))
        return torch.cat(predicted, dim=1)

    def _normalized_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(
            (predicted - self._state_mean_t) / self._state_std_t,
            (target - self._state_mean_t) / self._state_std_t,
        )

    def _collect_residual_windows(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
    ):
        context = self.config.context_length
        horizon = self.config.sequence_length
        stride = max(1, self.config.residual_stride)
        windows, initials, controls, targets, recent = [], [], [], [], []
        for state_seq, control_seq in zip(state_seqs, control_seqs):
            length = min(len(state_seq), len(control_seq))
            if length <= context + horizon:
                continue
            state_seq = np.asarray(state_seq[:length], dtype=np.float64)
            control_seq = np.asarray(control_seq[:length], dtype=np.float64)
            state_norm = utils.normalize(state_seq, self.state_mean, self.state_std)
            control_norm = utils.normalize(control_seq, self.control_mean, self.control_std)
            starts = list(range(context, length - horizon, stride))
            recent_cut = int(len(starts) * (1.0 - self.config.recent_fraction))
            for position, index in enumerate(starts):
                windows.append(
                    np.concatenate(
                        (
                            state_norm[index - context + 1 : index + 1],
                            control_norm[index - context : index],
                        ),
                        axis=-1,
                    )
                )
                initials.append(state_seq[index])
                controls.append(control_seq[index : index + horizon])
                targets.append(state_seq[index + 1 : index + 1 + horizon])
                recent.append(position >= recent_cut)
        if not windows:
            raise ValueError(
                "No KoNODE residual windows. Each trajectory must be longer than "
                f"context_length + sequence_length = {context + horizon}."
            )
        recent_mask = np.asarray(recent, dtype=bool)
        if not np.any(recent_mask):
            recent_mask[:] = True
        return (
            np.asarray(windows, dtype=np.float32),
            np.asarray(initials, dtype=np.float32),
            np.asarray(controls, dtype=np.float32),
            np.asarray(targets, dtype=np.float32),
            recent_mask,
        )

    def _run_residual_epoch(self, loader: data.DataLoader, fast: bool) -> float:
        self.ikoe.train()
        self.weight_generator.train()
        self._set_trainable(fast)
        optimizer = self.fast_optimizer if fast else self.slow_optimizer
        chosen = self._fast_parameters() if fast else self._slow_parameters()
        total = 0.0
        for window, init_velocity, future_control, target in loader:
            window = window.to(self.device)
            init_velocity = init_velocity.to(self.device)
            future_control = future_control.to(self.device)
            target = target.to(self.device)
            optimizer.zero_grad()
            predicted = self._rollout(window, init_velocity, future_control)
            loss = self._normalized_loss(predicted, target)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite KoNODE residual loss. Reduce fast_lr or slow_lr."
                )
            loss.backward()
            graded = [parameter for parameter in chosen if parameter.grad is not None]
            if graded:
                torch.nn.utils.clip_grad_norm_(graded, self.config.grad_clip)
            optimizer.step()
            total += float(loss.item())
        return total / max(1, len(loader))

    def _snapshot(self) -> Dict[str, torch.Tensor]:
        return {
            "ikoe": {key: value.detach().cpu().clone() for key, value in self.ikoe.state_dict().items()},
            "weight_generator": {
                key: value.detach().cpu().clone()
                for key, value in self.weight_generator.state_dict().items()
            },
            "eigenvalues": self.eigenvalues.detach().cpu().clone(),
        }

    def _restore(self, snapshot: Dict[str, torch.Tensor]) -> None:
        self.ikoe.load_state_dict(snapshot["ikoe"])
        self.weight_generator.load_state_dict(snapshot["weight_generator"])
        with torch.no_grad():
            self.eigenvalues.copy_(snapshot["eigenvalues"].to(self.device))

    def train(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
        initial_seqs: Optional[List[np.ndarray]] = None,
        tracker: BaseEventTracker = BaseEventTracker(),
    ) -> Optional[Dict[str, np.ndarray]]:
        del initial_seqs, tracker
        print("========== classical EDMD ==========")
        linear_controls, linear_states = self._linear_training_sequences(control_seqs, state_seqs)
        self.edmd.fit(linear_states, linear_controls)

        self.state_mean, self.state_std = utils.mean_stddev(state_seqs)
        self.control_mean, self.control_std = utils.mean_stddev(control_seqs)
        self.state_std = np.maximum(self.state_std, 1e-6)
        self.control_std = np.maximum(self.control_std, 1e-6)
        self._sync_norm_tensors()

        print("========== KoNODE residual ==========")
        windows, initials, controls, targets, recent = self._collect_residual_windows(
            control_seqs, state_seqs
        )
        window_t = torch.tensor(windows)
        initial_t = torch.tensor(initials)
        control_t = torch.tensor(controls)
        target_t = torch.tensor(targets)
        full_loader = data.DataLoader(
            data.TensorDataset(window_t, initial_t, control_t, target_t),
            batch_size=self.config.batch_size,
            shuffle=True,
        )
        recent_loader = data.DataLoader(
            data.TensorDataset(
                window_t[recent], initial_t[recent], control_t[recent], target_t[recent]
            ),
            batch_size=self.config.batch_size,
            shuffle=True,
        )
        print(
            f"residual windows={len(window_t)}, recent={int(np.sum(recent))}, "
            f"context={self.config.context_length}, horizon={self.config.sequence_length}"
        )

        self._rebuild_optimizers()
        fast_scheduler = optim.lr_scheduler.ExponentialLR(self.fast_optimizer, gamma=self.config.gamma)
        slow_scheduler = optim.lr_scheduler.ExponentialLR(self.slow_optimizer, gamma=self.config.gamma)
        epoch_losses = []
        best_loss = float("inf")
        best_state = None
        for epoch in range(self.config.residual_epochs):
            fast_loss = self._run_residual_epoch(recent_loader, fast=True)
            slow_loss = self._run_residual_epoch(full_loader, fast=False)
            epoch_losses.append([epoch, fast_loss, slow_loss])
            message = (
                f"KoNODE residual epoch {epoch + 1}/{self.config.residual_epochs} | "
                f"fast: {fast_loss:.6f} | slow: {slow_loss:.6f}"
            )
            print(message)
            logger.info(message)
            if slow_loss < best_loss:
                best_loss = slow_loss
                best_state = self._snapshot()
            fast_scheduler.step()
            slow_scheduler.step()
            for optimizer in (self.fast_optimizer, self.slow_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"], 1e-6)

        if best_state is not None:
            self._restore(best_state)
            print(f"Restored best KoNODE residual loss {best_loss:.6f}")
        self._rebuild_optimizers()
        self.reset_history()
        return dict(residual_epoch_loss=np.asarray(epoch_losses, dtype=np.float64))

    def _context(self, current_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        current_state = np.asarray(current_state, dtype=np.float64).reshape(1, -1)
        if len(self._hist_state) == 0:
            states = np.repeat(current_state, self.config.context_length, axis=0)
            controls = np.zeros((self.config.context_length, self.nu), dtype=np.float64)
            return states, controls
        states = np.vstack(self._hist_state)
        controls = np.vstack(self._hist_control)
        if np.linalg.norm(states[-1] - current_state.reshape(-1)) > 1e-5:
            states = np.vstack((states, current_state))
            controls = np.vstack((controls, controls[-1:]))
        return (
            _fit_window(states, self.config.context_length),
            _fit_window(controls, self.config.context_length),
        )

    def _predict_from_window(
        self,
        window_state: np.ndarray,
        window_control: np.ndarray,
        init_velocity: np.ndarray,
        future_control: np.ndarray,
    ) -> np.ndarray:
        self.ikoe.eval()
        self.weight_generator.eval()
        window = np.concatenate(
            (
                utils.normalize(window_state, self.state_mean, self.state_std),
                utils.normalize(window_control, self.control_mean, self.control_std),
            ),
            axis=-1,
        ).astype(np.float32)
        with torch.no_grad():
            predicted = self._rollout(
                torch.as_tensor(window, device=self.device).unsqueeze(0),
                torch.as_tensor(init_velocity, dtype=torch.float32, device=self.device).reshape(1, -1),
                torch.as_tensor(future_control, dtype=torch.float32, device=self.device).reshape(1, -1, self.nu),
            )
        return predicted.squeeze(0).cpu().numpy().astype(np.float64)

    def predict_step(self, state: np.ndarray, control: np.ndarray, t_seconds: float = 0.0) -> np.ndarray:
        """One closed-loop step. Does not update weights or the measured-history buffer.

        ``t_seconds`` is accepted so the call matches the EDMD residual controller.
        Time along a horizon is carried by ``w`` inside ``simulate``; a single
        call rebuilds ``w0`` from the measured window.
        """
        del t_seconds
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        control = np.asarray(control, dtype=np.float64).reshape(1, -1)
        window_state, window_control = self._context(state)
        return self._predict_from_window(window_state, window_control, state, control).reshape(-1)

    def observe(self, state: np.ndarray, control: np.ndarray) -> None:
        """Record that this thrust produced this velocity, for the next GRU window."""
        self._hist_state.append(np.asarray(state, dtype=np.float64).reshape(-1).copy())
        self._hist_control.append(np.asarray(control, dtype=np.float64).reshape(-1).copy())

    def reset_history(self) -> None:
        self._hist_state.clear()
        self._hist_control.clear()

    def adapt_residual(
        self,
        state: np.ndarray,
        control: np.ndarray,
        t_seconds: float,
        next_state: np.ndarray,
        fast: bool,
        record: bool = True,
    ) -> float:
        """One Adam step from a measured transition.

        ``fast=True`` updates only the hypernetwork output head. ``fast=False``
        updates the GRU, the eigenvalues and the earlier hypernetwork layers.
        ``record=True`` appends the transition to the GRU window. The closed-loop
        script records the measured velocity itself after the update, so it
        passes ``record=False``.
        """
        del t_seconds
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        control = np.asarray(control, dtype=np.float64).reshape(-1)
        next_state = np.asarray(next_state, dtype=np.float64).reshape(-1)
        window_state, window_control = self._context(state)
        window = np.concatenate(
            (
                utils.normalize(window_state, self.state_mean, self.state_std),
                utils.normalize(window_control, self.control_mean, self.control_std),
            ),
            axis=-1,
        ).astype(np.float32)

        self.ikoe.train()
        self.weight_generator.train()
        self._set_trainable(fast)
        optimizer = self.fast_optimizer if fast else self.slow_optimizer
        chosen = self._fast_parameters() if fast else self._slow_parameters()
        optimizer.zero_grad()
        predicted = self._rollout(
            torch.as_tensor(window, device=self.device).unsqueeze(0),
            torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1),
            torch.as_tensor(control, dtype=torch.float32, device=self.device).reshape(1, 1, -1),
        )
        target = torch.as_tensor(next_state, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
        loss = self._normalized_loss(predicted, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite online KoNODE residual loss. Reduce fast_lr or slow_lr.")
        loss.backward()
        graded = [parameter for parameter in chosen if parameter.grad is not None]
        if graded:
            torch.nn.utils.clip_grad_norm_(graded, self.config.grad_clip)
        optimizer.step()
        self._enable_all_grads()
        if record:
            self.observe(next_state, control)
        return float(loss.detach().cpu())

    def simulate(
        self,
        initial_control: np.ndarray,
        initial_state: np.ndarray,
        control: np.ndarray,
        x0: Optional[np.ndarray] = None,
        initial_x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del x0, initial_x0
        if control.shape[0] == 0:
            return np.zeros((0, self.nx), dtype=np.float64)
        window_state = _fit_window(np.asarray(initial_state, dtype=np.float64), self.config.context_length)
        window_control = _fit_window(np.asarray(initial_control, dtype=np.float64), self.config.context_length)
        init_velocity = np.asarray(initial_state[-1], dtype=np.float64)
        return self._predict_from_window(window_state, window_control, init_velocity, np.asarray(control, dtype=np.float64))

    def save(self, file_path: Tuple[str, ...], tracker: BaseEventTracker = BaseEventTracker()) -> None:
        del tracker
        torch.save(
            {
                "edmd": self.edmd.to_dict(),
                "dictionary_degree": self.edmd.degree,
                "state_mean": self.state_mean,
                "state_std": self.state_std,
                "control_mean": self.control_mean,
                "control_std": self.control_std,
                "ikoe": self.ikoe.state_dict(),
                "weight_generator": self.weight_generator.state_dict(),
                "eigenvalues": self.eigenvalues.detach().cpu(),
                "w_size": self.config.w_size,
                "hidden_dim": self.config.hidden_dim,
                "num_layers": self.config.num_layers,
                "encoder_dim": self.config.encoder_dim,
                "ikoe_hidden": self.config.ikoe_hidden,
                "context_length": self.config.context_length,
            },
            file_path[0],
        )

    def load(self, file_path: Tuple[str, ...]) -> None:
        checkpoint = torch.load(file_path[0], map_location=self.device, weights_only=False)
        if "edmd" not in checkpoint:
            raise RuntimeError("这份权重里的名义模型是深度 Koopman，需要用经典 EDMD 重新训练。")
        self.edmd = ClassicalEDMD.from_dict(checkpoint["edmd"])
        self.config.dictionary_degree = int(self.edmd.degree)
        for name in (
            "w_size",
            "hidden_dim",
            "num_layers",
            "encoder_dim",
            "ikoe_hidden",
            "context_length",
        ):
            setattr(self.config, name, int(checkpoint[name]))
        self._build_residual()
        self.ikoe.load_state_dict(checkpoint["ikoe"])
        self.weight_generator.load_state_dict(checkpoint["weight_generator"])
        with torch.no_grad():
            self.eigenvalues.copy_(checkpoint["eigenvalues"].to(self.device))
        self.state_mean = np.asarray(checkpoint["state_mean"], dtype=np.float64)
        self.state_std = np.asarray(checkpoint["state_std"], dtype=np.float64)
        self.control_mean = np.asarray(checkpoint["control_mean"], dtype=np.float64)
        self.control_std = np.asarray(checkpoint["control_std"], dtype=np.float64)
        self._sync_norm_tensors()
        self._rebuild_optimizers()

    def get_file_extension(self) -> Tuple[str, ...]:
        return ("pth",)

    def get_parameter_count(self) -> int:
        count = sum(parameter.numel() for parameter in self.ikoe.parameters())
        count += sum(parameter.numel() for parameter in self.weight_generator.parameters())
        count += int(self.eigenvalues.numel())
        return count
