"""Classical EDMD with control for a fixed polynomial dictionary.

The dictionary is chosen before any data are seen. There is no encoder and no
gradient step. On standardized velocity the observables are

    Psi(x) = [1, monomials of x of total degree 1 through ``degree``].

The linear monomials sit in columns 1..nx, so the state is read back by a
fixed selector C. The one-step model is the controlled EDMD equation

    Psi(x_{k+1}) = A Psi(x_k) + B u_k,

and [A, B] is the least-squares solution of that equation on the training
pairs. ``u`` is standardized with its own mean and standard deviation.
"""

from itertools import combinations_with_replacement
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.tracker.base import BaseEventTracker


def polynomial_exponents(state_dim: int, degree: int) -> List[Tuple[int, ...]]:
    """Monomial exponents of total degree 1..degree, linear terms first."""
    if degree < 1:
        raise ValueError("dictionary degree must be at least 1")
    exponents: List[Tuple[int, ...]] = []
    for total in range(1, degree + 1):
        for picks in combinations_with_replacement(range(state_dim), total):
            exponent = [0] * state_dim
            for index in picks:
                exponent[index] += 1
            exponents.append(tuple(exponent))
    return exponents


class ClassicalEDMD:
    def __init__(self, state_dim: int, control_dim: int, degree: int = 2) -> None:
        self.nx = int(state_dim)
        self.nu = int(control_dim)
        self.degree = int(degree)
        self.exponents = polynomial_exponents(self.nx, self.degree)
        self.n_lift = 1 + len(self.exponents)
        self.x_mean = np.zeros(self.nx, dtype=np.float64)
        self.x_scale = np.ones(self.nx, dtype=np.float64)
        self.u_mean = np.zeros(self.nu, dtype=np.float64)
        self.u_scale = np.ones(self.nu, dtype=np.float64)
        self.A = np.eye(self.n_lift, dtype=np.float64)
        self.B = np.zeros((self.n_lift, self.nu), dtype=np.float64)
        self.C = np.zeros((self.nx, self.n_lift), dtype=np.float64)
        self.C[:, 1 : 1 + self.nx] = np.eye(self.nx, dtype=np.float64)
        self.fit_residual = np.nan

    def lift(self, state_scaled: np.ndarray) -> np.ndarray:
        """Psi of standardized states. Rows are samples."""
        state_scaled = np.asarray(state_scaled, dtype=np.float64).reshape(-1, self.nx)
        columns = [np.ones((state_scaled.shape[0], 1), dtype=np.float64)]
        for exponent in self.exponents:
            term = np.ones((state_scaled.shape[0], 1), dtype=np.float64)
            for dim, power in enumerate(exponent):
                if power:
                    term = term * np.power(state_scaled[:, dim : dim + 1], power)
            columns.append(term)
        return np.concatenate(columns, axis=1)

    def fit(self, state_seqs: Sequence[np.ndarray], control_seqs: Sequence[np.ndarray]) -> float:
        """Least squares on pairs (state[k], control[k]) -> state[k+1]."""
        inputs: List[np.ndarray] = []
        controls: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        for state_seq, control_seq in zip(state_seqs, control_seqs):
            state_seq = np.asarray(state_seq, dtype=np.float64)
            control_seq = np.asarray(control_seq, dtype=np.float64)
            if state_seq.shape[0] < 2 or control_seq.shape[0] < 1:
                continue
            inputs.append(state_seq[:-1])
            targets.append(state_seq[1:])
            controls.append(control_seq[: state_seq.shape[0] - 1])
        if not inputs:
            raise ValueError("Classical EDMD needs at least one one-step pair.")
        state = np.vstack(inputs)
        nxt = np.vstack(targets)
        control = np.vstack(controls)
        observed = np.vstack((state, nxt))
        self.x_mean = observed.mean(axis=0)
        self.x_scale = np.maximum(observed.std(axis=0), 1e-6)
        self.u_mean = control.mean(axis=0)
        self.u_scale = np.maximum(control.std(axis=0), 1e-6)
        state_scaled = (state - self.x_mean) / self.x_scale
        next_scaled = (nxt - self.x_mean) / self.x_scale
        control_scaled = (control - self.u_mean) / self.u_scale
        lifted = self.lift(state_scaled)
        lifted_next = self.lift(next_scaled)
        regressor = np.concatenate((lifted, control_scaled), axis=1)
        operator_t, _, _, _ = np.linalg.lstsq(regressor, lifted_next, rcond=None)
        operator = np.asarray(operator_t, dtype=np.float64).T
        self.A = operator[:, : self.n_lift]
        self.B = operator[:, self.n_lift :]
        residual = lifted_next - regressor @ operator_t
        self.fit_residual = float(np.linalg.norm(residual) / max(np.linalg.norm(lifted_next), 1e-12))
        print(
            f"classical EDMD: degree {self.degree}, lift {self.n_lift}, "
            f"pairs {state.shape[0]}, relative residual {self.fit_residual:.4e}"
        )
        return self.fit_residual

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Physical next velocity. state and control are (batch, dim)."""
        state = np.asarray(state, dtype=np.float64).reshape(-1, self.nx)
        control = np.asarray(control, dtype=np.float64).reshape(-1, self.nu)
        state_scaled = (state - self.x_mean) / self.x_scale
        control_scaled = (control - self.u_mean) / self.u_scale
        lifted_next = self.lift(state_scaled) @ self.A.T + control_scaled @ self.B.T
        return lifted_next @ self.C.T * self.x_scale + self.x_mean

    def to_dict(self) -> Dict[str, np.ndarray]:
        return {
            "nx": np.asarray(self.nx),
            "nu": np.asarray(self.nu),
            "degree": np.asarray(self.degree),
            "exponents": np.asarray(self.exponents, dtype=np.int64),
            "A": np.asarray(self.A, dtype=np.float64),
            "B": np.asarray(self.B, dtype=np.float64),
            "C": np.asarray(self.C, dtype=np.float64),
            "x_mean": np.asarray(self.x_mean, dtype=np.float64),
            "x_scale": np.asarray(self.x_scale, dtype=np.float64),
            "u_mean": np.asarray(self.u_mean, dtype=np.float64),
            "u_scale": np.asarray(self.u_scale, dtype=np.float64),
            "fit_residual": np.asarray(self.fit_residual, dtype=np.float64),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, np.ndarray]) -> "ClassicalEDMD":
        model = cls(int(payload["nx"]), int(payload["nu"]), int(payload["degree"]))
        model.exponents = [tuple(int(value) for value in row) for row in np.asarray(payload["exponents"])]
        model.n_lift = 1 + len(model.exponents)
        model.A = np.asarray(payload["A"], dtype=np.float64)
        model.B = np.asarray(payload["B"], dtype=np.float64)
        model.C = np.asarray(payload["C"], dtype=np.float64)
        model.x_mean = np.asarray(payload["x_mean"], dtype=np.float64).reshape(-1)
        model.x_scale = np.asarray(payload["x_scale"], dtype=np.float64).reshape(-1)
        model.u_mean = np.asarray(payload["u_mean"], dtype=np.float64).reshape(-1)
        model.u_scale = np.asarray(payload["u_scale"], dtype=np.float64).reshape(-1)
        model.fit_residual = float(np.asarray(payload["fit_residual"]))
        return model


class ClassicalEDMDConfig(DynamicIdentificationModelConfig):
    """Pure EDMD baseline. ``dictionary_degree`` is the only nominal hyperparameter."""

    dictionary_degree: int = 2


class ClassicalEDMDModel(DynamicIdentificationModel):
    """Classical EDMD with control and no residual.

    The one-step map is ``state[k+1] = C Psi^{-1}(A Psi(state[k]) + B u[k])``.
    Row k of the MPC-ship dataset is the velocity before the thrust on that row.
    """

    CONFIG = ClassicalEDMDConfig

    def __init__(self, config: Optional[ClassicalEDMDConfig]) -> None:
        super().__init__(config)
        if config is None:
            return
        self.config = config
        self.nx = len(config.state_names)
        self.nu = len(config.control_names)
        self.dt = float(config.time_delta)
        self.edmd = ClassicalEDMD(self.nx, self.nu, degree=int(config.dictionary_degree))

    def train(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
        initial_seqs: Optional[List[np.ndarray]] = None,
        tracker: BaseEventTracker = BaseEventTracker(),
    ) -> None:
        del initial_seqs, tracker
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
        print("========== classical EDMD baseline ==========")
        self.edmd.fit(states, controls)
        return None

    def predict_step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        predicted = self.edmd.step(
            np.asarray(state, dtype=np.float64).reshape(1, -1),
            np.asarray(control, dtype=np.float64).reshape(1, -1),
        )
        return np.asarray(predicted, dtype=np.float64).reshape(self.nx)

    def simulate(
        self,
        initial_control: np.ndarray,
        initial_state: np.ndarray,
        control: np.ndarray,
        x0: Optional[np.ndarray] = None,
        initial_x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        del initial_control, x0, initial_x0
        control = np.asarray(control, dtype=np.float64)
        if control.shape[0] == 0:
            return np.zeros((0, self.nx), dtype=np.float64)
        state = np.asarray(initial_state[-1], dtype=np.float64).reshape(self.nx)
        predicted = np.zeros((control.shape[0], self.nx), dtype=np.float64)
        for step in range(control.shape[0]):
            state = self.predict_step(state, control[step])
            predicted[step] = state
        return predicted

    def save(self, file_path: Tuple[str, ...], tracker: BaseEventTracker = BaseEventTracker()) -> None:
        del tracker
        torch.save({"edmd": self.edmd.to_dict(), "dictionary_degree": self.edmd.degree}, file_path[0])

    def load(self, file_path: Tuple[str, ...]) -> None:
        checkpoint = torch.load(file_path[0], map_location="cpu", weights_only=False)
        if "edmd" not in checkpoint:
            raise RuntimeError("这份权重不是经典 EDMD。")
        self.edmd = ClassicalEDMD.from_dict(checkpoint["edmd"])
        self.config.dictionary_degree = int(self.edmd.degree)

    def get_file_extension(self) -> Tuple[str, ...]:
        return ("pth",)

    def get_parameter_count(self) -> int:
        return int(self.edmd.A.size + self.edmd.B.size)
