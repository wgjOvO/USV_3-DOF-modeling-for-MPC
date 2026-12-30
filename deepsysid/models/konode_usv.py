"""KoNODE for the 3-DOF unmanned surface vehicle.

The continuous model follows KoNODE (Bai & Ding, ICML 2025):

    d x / d t = f(x, u; theta(t))
    theta(t) = h(w(t); psi)
    d w / d t = A w

``w`` is a Koopman observable whose linear generator ``A`` is a block-diagonal
matrix of complex-conjugate eigenvalues, the same parameterization as the
released KoNODE code. ``h`` is a hypernetwork that turns ``w`` into the weights
of the state vector field.

Two adaptations make this a ship model rather than an autonomous oscillator:

* The sampled thrusts are an exogenous input. They are concatenated with the
  body velocities and held constant over each sample interval.
* deepsysid always supplies an initial window, so the initial observable
  ``w0`` is produced by the paper's sequence encoder (IKOE, a GRU) instead of
  being drawn from a normal distribution.
"""

import json
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils import data

from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.models import utils
from deepsysid.tracker.base import BaseEventTracker

logger = logging.getLogger(__name__)


class KoNODEUSVConfig(DynamicIdentificationModelConfig):
    window_size: int = 20
    horizon_size: int = 40
    w_size: int = 10
    hidden_dim: int = 32
    num_layers: int = 3
    encoder_dim: int = 50
    ikoe_hidden: int = 32
    context_length: int = 20
    sequence_length: int = 20
    epochs: int = 100
    lr: float = 1e-4
    batch_size: int = 64
    gamma: float = 0.98
    grad_clip: float = 1.0
    train_stride: int = 1


def koopman_dw(w: torch.Tensor, eigenvalues: torch.Tensor) -> torch.Tensor:
    """dw/dt = A w with A = diag of 2x2 blocks [[alpha, beta], [-beta, alpha]].

    ``eigenvalues`` stores [alpha_0, ..., alpha_{m/2-1}, beta_0, ..., beta_{m/2-1}].
    ``w`` stores interleaved real and imaginary parts of each mode.
    """
    half = w.shape[-1] // 2
    alpha = eigenvalues[:half]
    beta = eigenvalues[half:]
    w_real = w[..., 0::2]
    w_imag = w[..., 1::2]
    dw = torch.empty_like(w)
    dw[..., 0::2] = alpha * w_real + beta * w_imag
    dw[..., 1::2] = -beta * w_real + alpha * w_imag
    return dw


class InitialKoopmanEstimator(nn.Module):
    """IKOE: map an initial window of (state, thrust) onto w(t0)."""

    def __init__(self, input_dim: int, hidden_dim: int, w_size: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, w_size)
        nn.init.normal_(self.fc.weight, std=1e-2)
        nn.init.zeros_(self.fc.bias)

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(window)
        return self.fc(hidden[-1])


class KoopmanWeightGenerator(nn.Module):
    """h(w; psi): hypernetwork from the Koopman observable to ODE weights."""

    def __init__(
        self,
        w_size: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        encoder_dim: int,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")
        # num_layers linear maps: input -> hidden -> ... -> hidden -> output
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.shapes = list(zip(dims[:-1], dims[1:]))
        self.encoder_dim = encoder_dim
        self.encoder = nn.Sequential(
            nn.Linear(w_size, encoder_dim),
            nn.SiLU(),
            nn.Linear(encoder_dim, len(self.shapes) * encoder_dim),
        )
        self.heads = nn.ModuleList()
        for in_features, out_features in self.shapes:
            n_params = in_features * out_features + out_features
            head = nn.Sequential(
                nn.Linear(encoder_dim, encoder_dim),
                nn.SiLU(),
                nn.Linear(encoder_dim, n_params),
            )
            nn.init.normal_(head[-1].weight, std=1e-3)
            nn.init.zeros_(head[-1].bias)
            self.heads.append(head)

    def forward(self, w: torch.Tensor):
        encoded = self.encoder(w).split(self.encoder_dim, dim=-1)
        weights = []
        biases = []
        for chunk, head, (in_features, out_features) in zip(encoded, self.heads, self.shapes):
            theta = head(chunk)
            n_weight = in_features * out_features
            weights.append(theta[:, :n_weight].reshape(-1, in_features, out_features))
            biases.append(theta[:, n_weight:].reshape(-1, 1, out_features))
        return weights, biases


def apply_generated_field(
    features: torch.Tensor,
    weights: List[torch.Tensor],
    biases: List[torch.Tensor],
) -> torch.Tensor:
    hidden = features.unsqueeze(1)
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        hidden = torch.matmul(hidden, weight) + bias
        if index < len(weights) - 1:
            hidden = torch.tanh(hidden)
    return hidden.squeeze(1)


class KoNODEVectorField(nn.Module):
    def __init__(self, weight_generator: KoopmanWeightGenerator, eigenvalues: nn.Parameter):
        super().__init__()
        self.weight_generator = weight_generator
        self.eigenvalues = eigenvalues

    def forward(self, state: torch.Tensor, control: torch.Tensor, w: torch.Tensor):
        weights, biases = self.weight_generator(w)
        features = torch.cat((state, control), dim=-1)
        dstate = apply_generated_field(features, weights, biases)
        dw = koopman_dw(w, self.eigenvalues)
        return dstate, dw


def rk4_step(field: KoNODEVectorField, state, w, control, dt: float):
    k1_x, k1_w = field(state, control, w)
    k2_x, k2_w = field(state + 0.5 * dt * k1_x, control, w + 0.5 * dt * k1_w)
    k3_x, k3_w = field(state + 0.5 * dt * k2_x, control, w + 0.5 * dt * k2_w)
    k4_x, k4_w = field(state + dt * k3_x, control, w + dt * k3_w)
    next_state = state + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
    next_w = w + (dt / 6.0) * (k1_w + 2 * k2_w + 2 * k3_w + k4_w)
    return next_state, next_w


def _fit_window(sequence: np.ndarray, length: int) -> np.ndarray:
    if sequence.shape[0] >= length:
        return sequence[-length:]
    pad = np.repeat(sequence[:1], length - sequence.shape[0], axis=0)
    return np.concatenate((pad, sequence), axis=0)


class KoNODEUSVModel(DynamicIdentificationModel):
    CONFIG = KoNODEUSVConfig

    def __init__(self, config: Optional[KoNODEUSVConfig]) -> None:
        super().__init__(config)
        if config is None:
            return
        self.config = config
        if config.w_size % 2 != 0:
            raise ValueError("w_size must be even: KoNODE stores conjugate eigenvalue pairs")
        if config.context_length < 1:
            raise ValueError("context_length must be positive")

        self.device = torch.device(config.device_name)
        self.state_dim = len(config.state_names)
        self.control_dim = len(config.control_names)
        self.dt = float(config.time_delta)

        self.ikoe = InitialKoopmanEstimator(
            self.state_dim + self.control_dim,
            config.ikoe_hidden,
            config.w_size,
        ).to(self.device)
        self.weight_generator = KoopmanWeightGenerator(
            w_size=config.w_size,
            input_dim=self.state_dim + self.control_dim,
            hidden_dim=config.hidden_dim,
            output_dim=self.state_dim,
            num_layers=config.num_layers,
            encoder_dim=config.encoder_dim,
        ).to(self.device)
        self.eigenvalues = nn.Parameter(torch.zeros(config.w_size, device=self.device))
        self.field = KoNODEVectorField(self.weight_generator, self.eigenvalues).to(self.device)

        self.optimizer = optim.Adam(
            list(self.ikoe.parameters())
            + list(self.weight_generator.parameters())
            + [self.eigenvalues],
            lr=config.lr,
        )
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=config.gamma)
        self.loss_fn = nn.MSELoss()

        self.state_mean: Optional[np.ndarray] = None
        self.state_std: Optional[np.ndarray] = None
        self.control_mean: Optional[np.ndarray] = None
        self.control_std: Optional[np.ndarray] = None

    def _rollout(
        self,
        window: torch.Tensor,
        future_control: torch.Tensor,
    ) -> torch.Tensor:
        w = self.ikoe(window)
        state = window[:, -1, : self.state_dim]
        predicted = []
        for step in range(future_control.shape[1]):
            state, w = rk4_step(self.field, state, w, future_control[:, step, :], self.dt)
            predicted.append(state.unsqueeze(1))
        return torch.cat(predicted, dim=1)

    def train(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
        initial_seqs: Optional[List[np.ndarray]] = None,
        tracker: BaseEventTracker = BaseEventTracker(),
    ) -> Optional[Dict[str, np.ndarray]]:
        del initial_seqs, tracker
        self.state_mean, self.state_std = utils.mean_stddev(state_seqs)
        self.control_mean, self.control_std = utils.mean_stddev(control_seqs)
        self.state_std = np.maximum(self.state_std, 1e-6)
        self.control_std = np.maximum(self.control_std, 1e-6)

        context = self.config.context_length
        horizon = self.config.sequence_length
        stride = max(1, self.config.train_stride)
        windows, controls, targets = [], [], []
        for state_seq, control_seq in zip(state_seqs, control_seqs):
            state_norm = utils.normalize(state_seq, self.state_mean, self.state_std)
            control_norm = utils.normalize(control_seq, self.control_mean, self.control_std)
            last_start = len(state_norm) - horizon
            for index in range(context, last_start + 1, stride):
                window_state = state_norm[index - context : index]
                window_control = control_norm[index - context : index]
                windows.append(np.concatenate((window_state, window_control), axis=-1))
                controls.append(control_norm[index : index + horizon])
                targets.append(state_norm[index : index + horizon])
        if not windows:
            raise ValueError(
                f"No training windows: each trajectory must be longer than "
                f"context_length + sequence_length = {context + horizon}"
            )

        dataset = data.TensorDataset(
            torch.tensor(np.asarray(windows), dtype=torch.float32),
            torch.tensor(np.asarray(controls), dtype=torch.float32),
            torch.tensor(np.asarray(targets), dtype=torch.float32),
        )
        loader = data.DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False,
        )
        print(
            f"========== KoNODE-USV (context={context}, horizon={horizon}, "
            f"windows={len(windows)}, w={self.config.w_size}) =========="
        )

        self.ikoe.train()
        self.weight_generator.train()
        epoch_losses = []
        best_loss = float("inf")
        best_state = None
        min_lr = 1e-6

        for epoch in range(self.config.epochs):
            total_loss = 0.0
            for batch_window, batch_control, batch_target in loader:
                batch_window = batch_window.to(self.device)
                batch_control = batch_control.to(self.device)
                batch_target = batch_target.to(self.device)
                self.optimizer.zero_grad()
                prediction = self._rollout(batch_window, batch_control)
                loss = self.loss_fn(prediction, batch_target)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at epoch {epoch + 1}. "
                        "Reduce lr or hidden_dim and train again."
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.ikoe.parameters())
                    + list(self.weight_generator.parameters())
                    + [self.eigenvalues],
                    self.config.grad_clip,
                )
                self.optimizer.step()
                total_loss += loss.item()

            mean_loss = total_loss / len(loader)
            epoch_losses.append([epoch, mean_loss])
            lr = self.optimizer.param_groups[0]["lr"]
            half = self.config.w_size // 2
            alpha = self.eigenvalues[:half].detach()
            beta = self.eigenvalues[half:].detach()
            print(
                f"Epoch {epoch + 1}/{self.config.epochs} | Loss: {mean_loss:.6f} | "
                f"lr: {lr:.3e} | alpha: {alpha.tolist()} | beta: {beta.tolist()}"
            )
            logger.info("Epoch %s/%s | Loss: %.6f", epoch + 1, self.config.epochs, mean_loss)
            if mean_loss < best_loss:
                best_loss = mean_loss
                best_state = {
                    "ikoe": {key: value.detach().cpu().clone() for key, value in self.ikoe.state_dict().items()},
                    "weight_generator": {
                        key: value.detach().cpu().clone()
                        for key, value in self.weight_generator.state_dict().items()
                    },
                    "eigenvalues": self.eigenvalues.detach().cpu().clone(),
                }
            self.scheduler.step()
            for group in self.optimizer.param_groups:
                group["lr"] = max(group["lr"], min_lr)

        if best_state is not None:
            self.ikoe.load_state_dict(best_state["ikoe"])
            self.weight_generator.load_state_dict(best_state["weight_generator"])
            with torch.no_grad():
                self.eigenvalues.copy_(best_state["eigenvalues"].to(self.device))
            print(f"Restored best training loss {best_loss:.6f}")
        return dict(epoch_loss=np.asarray(epoch_losses, dtype=np.float64))

    def simulate(
        self,
        initial_control: np.ndarray,
        initial_state: np.ndarray,
        control: np.ndarray,
        x0: Optional[np.ndarray] = None,
        initial_x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del x0, initial_x0
        self.ikoe.eval()
        self.weight_generator.eval()
        if control.shape[0] == 0:
            return np.zeros((0, self.state_dim), dtype=np.float64)

        context = self.config.context_length
        state_window = utils.normalize(
            _fit_window(initial_state, context), self.state_mean, self.state_std
        )
        control_window = utils.normalize(
            _fit_window(initial_control, context), self.control_mean, self.control_std
        )
        future_control = utils.normalize(control, self.control_mean, self.control_std)
        window = np.concatenate((state_window, control_window), axis=-1)

        with torch.no_grad():
            window_tensor = torch.tensor(window, dtype=torch.float32, device=self.device).unsqueeze(0)
            control_tensor = torch.tensor(
                future_control, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            prediction = self._rollout(window_tensor, control_tensor)
            prediction_np = prediction.squeeze(0).cpu().numpy()
        return utils.denormalize(prediction_np, self.state_mean, self.state_std).astype(np.float64)

    def save(self, file_path: Tuple[str, ...], tracker: BaseEventTracker = BaseEventTracker()) -> None:
        del tracker
        torch.save(
            {
                "ikoe": self.ikoe.state_dict(),
                "weight_generator": self.weight_generator.state_dict(),
                "eigenvalues": self.eigenvalues.detach().cpu(),
                "state_dim": self.state_dim,
                "control_dim": self.control_dim,
                "w_size": self.config.w_size,
                "hidden_dim": self.config.hidden_dim,
                "num_layers": self.config.num_layers,
                "encoder_dim": self.config.encoder_dim,
                "ikoe_hidden": self.config.ikoe_hidden,
            },
            file_path[0],
        )
        with open(file_path[1], "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "state_mean": self.state_mean.tolist(),
                    "state_std": self.state_std.tolist(),
                    "control_mean": self.control_mean.tolist(),
                    "control_std": self.control_std.tolist(),
                    "dt": self.dt,
                },
                handle,
            )

    def load(self, file_path: Tuple[str, ...]) -> None:
        checkpoint = torch.load(file_path[0], map_location=self.device, weights_only=False)
        self.ikoe.load_state_dict(checkpoint["ikoe"])
        self.weight_generator.load_state_dict(checkpoint["weight_generator"])
        with torch.no_grad():
            self.eigenvalues.copy_(checkpoint["eigenvalues"].to(self.device))
        with open(file_path[1], "r", encoding="utf-8") as handle:
            stats = json.load(handle)
        self.state_mean = np.asarray(stats["state_mean"], dtype=np.float64)
        self.state_std = np.asarray(stats["state_std"], dtype=np.float64)
        self.control_mean = np.asarray(stats["control_mean"], dtype=np.float64)
        self.control_std = np.asarray(stats["control_std"], dtype=np.float64)
        self.dt = float(stats["dt"])

    def get_file_extension(self) -> Tuple[str, ...]:
        return ("pth", "json")

    def get_parameter_count(self) -> int:
        module_count = sum(parameter.numel() for parameter in self.ikoe.parameters())
        module_count += sum(parameter.numel() for parameter in self.weight_generator.parameters())
        return module_count + int(self.eigenvalues.numel())
