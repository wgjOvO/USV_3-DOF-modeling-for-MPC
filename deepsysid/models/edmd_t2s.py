"""EDMD linear model plus a T2S residual for the 3-DOF unmanned surface vehicle.

The linear part is classical EDMD. The dictionary is a fixed polynomial
basis, and A, B come from least squares:

    Psi(x_{k+1}) = A Psi(x_k) + B u_k,    x = C Psi.

deepsysid only runs open-loop training and prediction. The saved checkpoint is
the initial model for the later simulation and real-boat controllers: those
scripts load this file and call ``predict_step``. Online two-speed updates are
not part of the open-loop run. A controller that has a measured next state can
call ``adapt_residual``; hidden layers are the slow update and the output
layer is the fast update.

Row k of the MPC-ship dataset is the velocity before the thrust on that row.
That thrust produces row k+1, so the one-step map is
``state[k+1] = f(state[k], thrust[k])``. Residual training free-runs
``sequence_length`` steps from a measured velocity and compares every predicted
velocity with the measured one. Time passed to the residual is seconds since
the start of that rollout, ``step * dt``, not the mission clock. Controllers
must use that same clock.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils import data

from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.models.classical_edmd import ClassicalEDMD
from deepsysid.tracker.base import BaseEventTracker

logger = logging.getLogger(__name__)


class EDMDT2SConfig(DynamicIdentificationModelConfig):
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
    residual_hidden_dim: int = 64
    time_feat_dim: int = 16
    residual_epochs: int = 50
    sequence_length: int = 40
    residual_stride: int = 10
    recent_fraction: float = 0.3
    fast_lr: float = 1e-3
    slow_lr: float = 1e-3
    batch_size: int = 64


class TwoSpeedResidual(nn.Module):
    """Paper TwoSpeedMLP: layer1 and layer2 are slow, layer3 is fast."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, output_dim)
        self.act = nn.ReLU()
        nn.init.zeros_(self.layer3.weight)
        nn.init.zeros_(self.layer3.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.act(self.layer1(features))
        hidden = self.act(self.layer2(hidden))
        return self.layer3(hidden)


def time_embedding(t: torch.Tensor, dimension: int) -> torch.Tensor:
    """phi(t) = [sin(pi t / i), cos(pi t / i)] for i = 1..dimension/2."""
    if dimension % 2 != 0:
        raise ValueError("time_feat_dim must be even")
    half = dimension // 2
    index = torch.arange(1, half + 1, device=t.device, dtype=t.dtype)
    angle = t.unsqueeze(1) * (torch.pi / index).unsqueeze(0)
    return torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)


class EDMDT2SModel(DynamicIdentificationModel):
    CONFIG = EDMDT2SConfig

    def __init__(self, config: Optional[EDMDT2SConfig]) -> None:
        super().__init__(config)
        if config is None:
            return
        self.config = config
        self.device = torch.device(config.device_name)
        self.nx = len(config.state_names)
        self.nu = len(config.control_names)
        self.dt = float(config.time_delta)
        if config.time_feat_dim % 2 != 0:
            raise ValueError("time_feat_dim must be even")

        self.edmd = ClassicalEDMD(self.nx, self.nu, degree=int(config.dictionary_degree))
        self.residual = self._new_residual().to(self.device)
        self.loss_fn = nn.MSELoss()
        self.state_std: Optional[np.ndarray] = None
        self._rebuild_optimizers()

    def _new_residual(self) -> TwoSpeedResidual:
        return TwoSpeedResidual(
            self.nx + self.nu + self.config.time_feat_dim,
            self.config.residual_hidden_dim,
            self.nx,
        )

    def _rebuild_optimizers(self) -> None:
        self.fast_optimizer = optim.Adam(self.residual.layer3.parameters(), lr=self.config.fast_lr)
        self.slow_optimizer = optim.Adam(
            list(self.residual.layer1.parameters()) + list(self.residual.layer2.parameters()),
            lr=self.config.slow_lr,
        )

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

    def _set_trainable(self, fast: bool) -> None:
        for parameter in self.residual.layer1.parameters():
            parameter.requires_grad = not fast
        for parameter in self.residual.layer2.parameters():
            parameter.requires_grad = not fast
        for parameter in self.residual.layer3.parameters():
            parameter.requires_grad = fast

    def _edmd_next(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """One physical EDMD step. state and control are (batch, dim)."""
        return self.edmd.step(state, control)

    def _collect_residual_windows(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
    ):
        horizon = int(self.config.sequence_length)
        if horizon < 1:
            raise ValueError("sequence_length must be positive")
        stride = max(1, self.config.residual_stride)
        initials, controls, targets, recent = [], [], [], []
        for state_seq, control_seq in zip(state_seqs, control_seqs):
            length = min(len(state_seq), len(control_seq))
            if length <= horizon:
                continue
            state_seq = np.asarray(state_seq[:length], dtype=np.float64)
            control_seq = np.asarray(control_seq[:length], dtype=np.float64)
            starts = list(range(0, length - horizon, stride))
            recent_cut = int(len(starts) * (1.0 - self.config.recent_fraction))
            for position, index in enumerate(starts):
                initials.append(state_seq[index])
                controls.append(control_seq[index : index + horizon])
                targets.append(state_seq[index + 1 : index + 1 + horizon])
                recent.append(position >= recent_cut)
        if not initials:
            raise ValueError(
                "No residual windows. Each trajectory must be longer than sequence_length."
            )
        recent_mask = np.asarray(recent, dtype=bool)
        if not np.any(recent_mask):
            recent_mask[:] = True
        return (
            np.asarray(initials, dtype=np.float32),
            np.asarray(controls, dtype=np.float32),
            np.asarray(targets, dtype=np.float32),
            recent_mask,
        )

    def _sync_edmd_tensors(self) -> None:
        device = self.device
        self._x_mean_t = torch.as_tensor(self.edmd.x_mean, dtype=torch.float32, device=device).view(1, -1)
        self._x_scale_t = torch.as_tensor(self.edmd.x_scale, dtype=torch.float32, device=device).view(1, -1)
        self._u_mean_t = torch.as_tensor(self.edmd.u_mean, dtype=torch.float32, device=device).view(1, -1)
        self._u_scale_t = torch.as_tensor(self.edmd.u_scale, dtype=torch.float32, device=device).view(1, -1)
        self._A_t = torch.as_tensor(self.edmd.A, dtype=torch.float32, device=device)
        self._B_t = torch.as_tensor(self.edmd.B, dtype=torch.float32, device=device)
        self._C_t = torch.as_tensor(self.edmd.C, dtype=torch.float32, device=device)
        self._state_std_t = torch.as_tensor(self.state_std, dtype=torch.float32, device=device).view(1, -1)

    def _lift_torch(self, state_scaled: torch.Tensor) -> torch.Tensor:
        columns = [torch.ones(state_scaled.shape[0], 1, dtype=state_scaled.dtype, device=state_scaled.device)]
        for exponent in self.edmd.exponents:
            term = torch.ones(state_scaled.shape[0], 1, dtype=state_scaled.dtype, device=state_scaled.device)
            for dim, power in enumerate(exponent):
                if power:
                    term = term * state_scaled[:, dim : dim + 1].pow(power)
            columns.append(term)
        return torch.cat(columns, dim=1)

    def _edmd_next_tensor(self, state: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        state_scaled = (state - self._x_mean_t) / self._x_scale_t
        control_scaled = (control - self._u_mean_t) / self._u_scale_t
        lifted_next = self._lift_torch(state_scaled) @ self._A_t.T + control_scaled @ self._B_t.T
        return lifted_next @ self._C_t.T * self._x_scale_t + self._x_mean_t

    def _residual_features(
        self,
        state: torch.Tensor,
        control: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        state_scaled = (state - self._x_mean_t) / self._x_scale_t
        control_scaled = (control - self._u_mean_t) / self._u_scale_t
        embedding = time_embedding(t, self.config.time_feat_dim)
        return torch.cat((state_scaled, control_scaled, embedding), dim=-1)

    def _rollout_residual(self, init_velocity: torch.Tensor, control_seq: torch.Tensor) -> torch.Tensor:
        """Free-run EDMD plus the residual for ``sequence_length`` steps."""
        velocity = init_velocity
        predicted = []
        for step in range(control_seq.shape[1]):
            control = control_seq[:, step, :]
            clock = torch.full((velocity.shape[0],), step * self.dt, dtype=velocity.dtype, device=velocity.device)
            correction = self.residual(self._residual_features(velocity, control, clock))
            velocity = self._edmd_next_tensor(velocity, control) + correction * self._state_std_t
            predicted.append(velocity.unsqueeze(1))
        return torch.cat(predicted, dim=1)

    def _run_residual_epoch(self, loader: data.DataLoader, fast: bool) -> float:
        self._set_trainable(fast)
        optimizer = self.fast_optimizer if fast else self.slow_optimizer
        scale = self._state_std_t.view(1, 1, -1)
        total = 0.0
        for batch_init, batch_control, batch_target in loader:
            batch_init = batch_init.to(self.device)
            batch_control = batch_control.to(self.device)
            batch_target = batch_target.to(self.device)
            optimizer.zero_grad()
            predicted = self._rollout_residual(batch_init, batch_control)
            loss = self.loss_fn(predicted / scale, batch_target / scale)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite T2S residual loss. Reduce fast_lr or slow_lr.")
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        return total / max(1, len(loader))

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
        self.state_std = np.maximum(np.asarray(self.edmd.x_scale, dtype=np.float64), 1e-6)

        print("========== T2S residual ==========")
        self._sync_edmd_tensors()
        initial, control, target, recent = self._collect_residual_windows(control_seqs, state_seqs)
        initial_t = torch.tensor(initial, dtype=torch.float32)
        control_t = torch.tensor(control, dtype=torch.float32)
        target_t = torch.tensor(target, dtype=torch.float32)
        full_set = data.TensorDataset(initial_t, control_t, target_t)
        recent_set = data.TensorDataset(initial_t[recent], control_t[recent], target_t[recent])
        full_loader = data.DataLoader(full_set, batch_size=self.config.batch_size, shuffle=True)
        recent_loader = data.DataLoader(recent_set, batch_size=self.config.batch_size, shuffle=True)
        print(
            f"residual windows={len(full_set)}, recent={len(recent_set)}, "
            f"horizon={self.config.sequence_length}, time_feat={self.config.time_feat_dim}"
        )

        self.residual.train()
        epoch_losses = []
        for epoch in range(self.config.residual_epochs):
            fast_loss = self._run_residual_epoch(recent_loader, fast=True)
            slow_loss = self._run_residual_epoch(full_loader, fast=False)
            epoch_losses.append([epoch, fast_loss, slow_loss])
            message = (
                f"Residual epoch {epoch + 1}/{self.config.residual_epochs} | "
                f"fast: {fast_loss:.6f} | slow: {slow_loss:.6f}"
            )
            print(message)
            logger.info(message)
        self._set_trainable(False)
        for parameter in self.residual.parameters():
            parameter.requires_grad = True
        self._rebuild_optimizers()
        return dict(residual_epoch_loss=np.asarray(epoch_losses, dtype=np.float64))

    def predict_step(self, state: np.ndarray, control: np.ndarray, t_seconds: float) -> np.ndarray:
        """One open-loop step used by deepsysid and by the later controllers.

        ``state`` is the current body velocity, ``control`` is the thrust applied
        during this 0.1 s interval, and ``t_seconds`` is the time since the start
        of this prediction. Returns the next body velocity.
        """
        self.residual.eval()
        state_batch = np.asarray(state, dtype=np.float64).reshape(1, -1)
        control_batch = np.asarray(control, dtype=np.float64).reshape(1, -1)
        edmd_state = self._edmd_next(state_batch, control_batch)
        self._sync_edmd_tensors()
        with torch.no_grad():
            features = self._residual_features(
                torch.tensor(state_batch, dtype=torch.float32, device=self.device),
                torch.tensor(control_batch, dtype=torch.float32, device=self.device),
                torch.tensor([t_seconds], dtype=torch.float32, device=self.device),
            )
            correction = self.residual(features).cpu().numpy() * self.state_std
        return (edmd_state + correction).reshape(-1)

    def adapt_residual(
        self,
        state: np.ndarray,
        control: np.ndarray,
        t_seconds: np.ndarray,
        next_state: np.ndarray,
        fast: bool,
    ) -> float:
        """One Adam step from measured transitions. Not used by open-loop training.

        ``fast=True`` updates only the output layer. ``fast=False`` updates the
        two hidden layers. Arrays are a single sample ``(dim,)`` or a batch
        ``(batch, dim)``. ``t_seconds`` uses the same prediction clock as
        ``predict_step``. The gradient is clipped to norm 1 before the Adam step.
        """
        state_batch = np.atleast_2d(np.asarray(state, dtype=np.float64))
        control_batch = np.atleast_2d(np.asarray(control, dtype=np.float64))
        next_batch = np.atleast_2d(np.asarray(next_state, dtype=np.float64))
        time_batch = np.atleast_1d(np.asarray(t_seconds, dtype=np.float32)).reshape(-1)
        if time_batch.shape[0] == 1 and state_batch.shape[0] > 1:
            time_batch = np.repeat(time_batch, state_batch.shape[0])
        target = (next_batch - self._edmd_next(state_batch, control_batch)) / self.state_std

        self._sync_edmd_tensors()
        self.residual.train()
        self._set_trainable(fast)
        optimizer = self.fast_optimizer if fast else self.slow_optimizer
        optimizer.zero_grad()
        prediction = self.residual(
            self._residual_features(
                torch.tensor(state_batch, dtype=torch.float32, device=self.device),
                torch.tensor(control_batch, dtype=torch.float32, device=self.device),
                torch.tensor(time_batch, dtype=torch.float32, device=self.device),
            )
        )
        loss = self.loss_fn(
            prediction,
            torch.tensor(target, dtype=torch.float32, device=self.device),
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite online residual loss. Reduce fast_lr or slow_lr.")
        loss.backward()
        trainable = [
            parameter
            for parameter in self.residual.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if trainable:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        for parameter in self.residual.parameters():
            parameter.requires_grad = True
        return float(loss.detach().cpu())

    def simulate(
        self,
        initial_control: np.ndarray,
        initial_state: np.ndarray,
        control: np.ndarray,
        x0: Optional[np.ndarray] = None,
        initial_x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del initial_control, x0, initial_x0
        if control.shape[0] == 0:
            return np.zeros((0, self.nx), dtype=np.float64)
        state = np.asarray(initial_state[-1], dtype=np.float64)
        predicted = []
        for step in range(control.shape[0]):
            state = self.predict_step(state, control[step], step * self.dt)
            predicted.append(state.copy())
        return np.asarray(predicted, dtype=np.float64)

    def save(self, file_path: Tuple[str, ...], tracker: BaseEventTracker = BaseEventTracker()) -> None:
        del tracker
        torch.save(
            {
                "edmd": self.edmd.to_dict(),
                "dictionary_degree": self.edmd.degree,
                "residual": self.residual.state_dict(),
                "residual_hidden_dim": self.config.residual_hidden_dim,
                "time_feat_dim": self.config.time_feat_dim,
                "state_std": self.state_std,
            },
            file_path[0],
        )

    def load(self, file_path: Tuple[str, ...]) -> None:
        checkpoint = torch.load(file_path[0], map_location=self.device, weights_only=False)
        if "edmd" not in checkpoint:
            raise RuntimeError("这份权重里的名义模型是深度 Koopman，需要用经典 EDMD 重新训练。")
        self.edmd = ClassicalEDMD.from_dict(checkpoint["edmd"])
        self.config.dictionary_degree = int(self.edmd.degree)
        self.config.residual_hidden_dim = int(checkpoint["residual_hidden_dim"])
        self.config.time_feat_dim = int(checkpoint["time_feat_dim"])
        self.residual = self._new_residual().to(self.device)
        self.residual.load_state_dict(checkpoint["residual"])
        self.state_std = np.asarray(checkpoint["state_std"], dtype=np.float64)
        self._rebuild_optimizers()

    def get_file_extension(self) -> Tuple[str, ...]:
        return ("pth",)

    def get_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.residual.parameters())
