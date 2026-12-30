"""Closed-loop tracking of the hydrodynamic ship with one offline model.

The plant is ``MpcShip``. The chosen model replaces only the one-step
velocity map. Pose still follows the plant: new velocity, then new heading,
then position. Row alignment matches the collected dataset: the thrust on
this step produces the next velocity.

Windowed models read the measured history. The MPC finite differences call
the predictor many times, so a prediction does not write that history and
does not change weights. After the ship steps, the measured velocity is
recorded. Online residual updates, when switched on, use that measured
transition and then the next solve sees the updated network.

Set COMPARE_ALL to True to run every model on every trajectory and
save the comparison figures. Weight paths are edited in WEIGHT_PATH.
Set COMPARE_ALL to False to run only MODEL, TRAJ and ADAPT.

    python sim_mpc/track_closed_loop.py
"""

from __future__ import annotations

import csv
import json
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# 小批量前向用单线程更稳。默认的多线程会让个别控制步突然变慢。
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from mpc_ship_plant import (
    DT,
    HORIZON,
    SEA_CURRENT_VELOCITY,
    SEA_WAVE_AMPLITUDE,
    SEA_WAVE_FROM_DEG,
    SEA_WAVE_PERIOD,
    SEA_WIND_FROM_DEG,
    SEA_WIND_SPEED,
    MpcShip,
    clip_thrust,
    sea_disturbance,
)
from track_mpc_ship import (
    OneStepMpc,
    TARGET_SPEED,
    _period,
    _save_figure,
    format_state_error,
    initial_state,
    print_state_error_summary,
    reference_state,
    print_solve_deadline,
    reference_window,
    run_tracking,
    state_error,
    use_tracking_weights,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "mpc_ship_data" / "closed_loop"

# EDMD-T2S 仍每 5 步快更新一次，和已有闭环结果保持同一套节奏。
FAST_EVERY = 5
# EDMD-KoNODE 的残差要经过 GRU、超网络和 RK4，每 5 步更新一次补不上海况。
# 海况回放里，改成每步快更新并把学习率提到 5e-3 后，单步误差能降到 T2S 在线附近。
KONODE_FAST_EVERY = 1
SLOW_EVERY = 50
CONTEXT = 20
# 闭环在线更新用的学习率。检查点配置里没有这两项，模型类默认快更新是 1e-4。
KONODE_ONLINE_FAST_LR = 5e-3
KONODE_ONLINE_SLOW_LR = 1e-4

# ---------------------------------------------------------------------------
# 在这里改。改完后直接运行本脚本，不用再在命令后面加参数。
# COMPARE_ALL 为 True 时，一次跑完下面六个模型和四条轨迹，并保存对比图。
# 为 False 时，只跑 MODEL、TRAJ、ADAPT 这一组。EDMD-T2S 和 EDMD-KoNODE 默认带残差更新。
# 权重路径在 WEIGHT_PATH 里改。换 1 步或 40 步检查点时，只改对应路径。
# MODEL 可选：koopman, mbd, konode, edmd, edmd-t2s, edmd-konode, analytic
# TRAJ 可选：circle, line, square, figure8
# ADAPT 只对 edmd-t2s 和 edmd-konode 有效。True 打开在线残差更新，False 冻结。
# DISTURB 为 True 时打开扰动。DISTURB_KIND 为 "sea" 时是大地坐标系里的流、风和浪。
# 改成 "constant" 就回到原来的定常船体坐标系力。采集数据和求解器模型不加扰动。
# 流是水流去向的速度，单位 m/s。风向、浪向是来向，0 度从 +x 轴起，逆时针为正。
# 下面是仿真 25 步检查点。要换 1 步或 40 步，把对应路径改成那一份即可。
# Koopman 和 MBD 的文件名里有两个点，这是训练时保存下来的名字。
# ---------------------------------------------------------------------------
COMPARE_ALL = True
MODEL = "edmd-konode"
TRAJ = "circle"
ADAPT = True
DISTURB = True
DISTURB_KIND = "sea"
DISTURB_FORCE = (40.0, 80.0, 35.0)
CURRENT_VELOCITY = SEA_CURRENT_VELOCITY
WIND_SPEED = SEA_WIND_SPEED
WIND_FROM_DEG = SEA_WIND_FROM_DEG
WAVE_PERIOD = SEA_WAVE_PERIOD
WAVE_FROM_DEG = SEA_WAVE_FROM_DEG
# 浪幅值依次是沿浪向的力、垂直浪向的力、艏摇力矩，单位 N、N、N·m。
WAVE_AMPLITUDE = SEA_WAVE_AMPLITUDE
# 闭环被控船相对训练船的失配。采集数据、开环预测和求解器仍用原来的水动力参数。
# 质量加大后惯性变大，阻力加大后同样推力下加速更慢。
# 默认关闭。改成 True 后，结果文件名会带 _mm。
PLANT_MISMATCH = False
MISMATCH_MASS_SCALE = 1.05
MISMATCH_DRAG_SCALE = 1.08

WEIGHT_PATH = {
    "koopman": "/home/wgj/deepsysid_3DOF/sim_model/Koopman-USV-32-12-25/Koopman-USV-32-12-25..pth",
    "mbd": "/home/wgj/deepsysid_3DOF/sim_model/MBD_NODE_USV_1-32-2-25/MBD_NODE_USV_1-32-2-25..pth",
    "konode": "/home/wgj/deepsysid_3DOF/sim_model/KoNODE_USV-64-25/KoNODE_USV-64-25.pth",
    "edmd": "/home/wgj/deepsysid_3DOF/sim_model/EDMD_USV-3/EDMD_USV-3.pth",
    "edmd-t2s": "/home/wgj/deepsysid_3DOF/sim_model/EDMD_T2S_USV-3-64-25/EDMD_T2S_USV-3-64-25.pth",
    "edmd-konode": "/home/wgj/deepsysid_3DOF/sim_model/EDMD_KoNODE_USV-3-64-25/EDMD_KoNODE_USV-3-64-25.pth",
}

# 同一模型的另外两份仿真检查点，需要时把上面的路径换成这里的路径：
# koopman  1 步  /home/wgj/deepsysid_3DOF/sim_model/Koopman-USV-32-12-1/Koopman-USV-32-12-1..pth
# koopman  40 步 /home/wgj/deepsysid_3DOF/sim_model/Koopman-USV-32-12-40/Koopman-USV-32-12-40..pth
# mbd      1 步  /home/wgj/deepsysid_3DOF/sim_model/MBD_NODE_USV_1-32-2-1/MBD_NODE_USV_1-32-2-1..pth
# mbd      40 步 /home/wgj/deepsysid_3DOF/sim_model/MBD_NODE_USV_1-32-2-40/MBD_NODE_USV_1-32-2-40..pth
# konode   1 步  /home/wgj/deepsysid_3DOF/sim_model/KoNODE_USV-64-1/KoNODE_USV-64-1.pth
# konode   40 步 /home/wgj/deepsysid_3DOF/sim_model/KoNODE_USV-64-40/KoNODE_USV-64-40.pth
# edmd-t2s 1 步  /home/wgj/deepsysid_3DOF/sim_model/EDMD_T2S_USV-3-64-1/EDMD_T2S_USV-3-64-1.pth
# edmd-t2s 40 步 /home/wgj/deepsysid_3DOF/sim_model/EDMD_T2S_USV-3-64-40/EDMD_T2S_USV-3-64-40.pth
# edmd-konode 1 步  /home/wgj/deepsysid_3DOF/sim_model/EDMD_KoNODE_USV-3-64-1/EDMD_KoNODE_USV-3-64-1.pth
# edmd-konode 40 步 /home/wgj/deepsysid_3DOF/sim_model/EDMD_KoNODE_USV-3-64-40/EDMD_KoNODE_USV-3-64-40.pth

ADAPTIVE_MODELS = {"edmd-t2s", "edmd-konode"}
MODEL_CHOICES = ("analytic",) + tuple(WEIGHT_PATH)
TRAJ_CHOICES = ("circle", "line", "square", "figure8")
DISTURB_KINDS = ("sea", "constant")
# 六个模型。EDMD-T2S 和 EDMD-KoNODE 的残差更新算作模型本身。路径仍从 WEIGHT_PATH 读取。
COMPARE_CASES = (
    ("koopman", False, "Koopman", "#1f77b4"),
    ("mbd", False, "MBD", "#ff7f0e"),
    ("konode", False, "KoNODE", "#2ca02c"),
    ("edmd", False, "EDMD", "#a65628"),
    ("edmd-t2s", True, "EDMD-T2S", "#9467bd"),
    ("edmd-konode", True, "EDMD-KoNODE", "#e377c2"),
)

def disturbance_at(state, time):
    """Return ``(body wrench, earth current)`` for the current script settings."""
    if not DISTURB:
        return None, None
    if DISTURB_KIND == "constant":
        return np.asarray(DISTURB_FORCE, dtype=np.float64), None
    if DISTURB_KIND == "sea":
        return sea_disturbance(state, time)
    raise SystemExit(f"DISTURB_KIND 只能是 {', '.join(DISTURB_KINDS)}，当前是 {DISTURB_KIND}")


def plant_scales() -> tuple[float, float]:
    if PLANT_MISMATCH:
        return MISMATCH_MASS_SCALE, MISMATCH_DRAG_SCALE
    return 1.0, 1.0


def mismatch_text() -> str:
    if not PLANT_MISMATCH:
        return "船模失配：关"
    return (
        f"船模失配：质量 ×{MISMATCH_MASS_SCALE:.2f}，"
        f"阻力 ×{MISMATCH_DRAG_SCALE:.2f}"
    )


def disturbance_text() -> str:
    if not DISTURB:
        disturb = "扰动：关"
    elif DISTURB_KIND == "constant":
        disturb = f"扰动：定常船体坐标系力 {DISTURB_FORCE}"
    else:
        disturb = (
            f"扰动：流 {CURRENT_VELOCITY} m/s，"
            f"风 {WIND_SPEED:.1f} m/s、来向 {WIND_FROM_DEG:.0f} deg，"
            f"浪周期 {WAVE_PERIOD:.1f} s、来向 {WAVE_FROM_DEG:.0f} deg"
        )
    return f"{disturb}\n  {mismatch_text()}"


def disturb_suffix() -> str:
    suffix = "" if not DISTURB else f"_{DISTURB_KIND}"
    if PLANT_MISMATCH:
        suffix += "_mm"
    return suffix


def _base_parameters() -> dict:
    return dict(
        device_name="cpu",
        control_names=["thrust_port", "thrust_stbd"],
        state_names=["curr_u", "curr_v", "curr_r"],
        initial_state_names=["curr_u", "curr_v", "curr_r"],
        time_delta=DT,
    )


def _config_fields(config_cls) -> set[str]:
    fields = getattr(config_cls, "model_fields", None) or config_cls.__fields__
    return set(fields)


def _read_saved_parameters(directory: Path) -> dict:
    configs = sorted(directory.glob("config-*.json"))
    if not configs:
        return {}
    payload = json.loads(configs[0].read_text(encoding="utf-8"))
    return dict(payload.get("parameters", payload))


def _fit_window(sequence: np.ndarray, length: int) -> np.ndarray:
    if sequence.shape[0] >= length:
        return sequence[-length:]
    pad = np.repeat(sequence[:1], length - sequence.shape[0], axis=0)
    return np.concatenate((pad, sequence), axis=0)


class MeasuredWindow:
    """Measured velocities and the thrusts that produced them."""

    def __init__(self, length: int) -> None:
        self.length = int(length)
        self.states: deque[np.ndarray] = deque(maxlen=self.length)
        self.controls: deque[np.ndarray] = deque(maxlen=self.length)

    def observe(self, state: np.ndarray, control: np.ndarray) -> None:
        self.states.append(np.asarray(state, dtype=np.float64).reshape(-1).copy())
        self.controls.append(np.asarray(control, dtype=np.float64).reshape(-1).copy())

    def window(self, current_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        current = np.asarray(current_state, dtype=np.float64).reshape(1, -1)
        if not self.states:
            states = np.repeat(current, self.length, axis=0)
            controls = np.zeros((self.length, 2), dtype=np.float64)
            return states, controls
        states = np.vstack(self.states)
        controls = np.vstack(self.controls)
        if np.linalg.norm(states[-1] - current.reshape(-1)) > 1e-5:
            states = np.vstack((states, current))
            controls = np.vstack((controls, controls[-1:]))
        return _fit_window(states, self.length), _fit_window(controls, self.length)


def load_model(model_name: str, weight_path: Path):
    saved = _read_saved_parameters(weight_path.parent)
    params = _base_parameters()
    params.update({key: value for key, value in saved.items() if key in params or key == "time_delta"})
    params["device_name"] = "cpu"

    if model_name == "koopman":
        from deepsysid.models.koopman_model import KoopmanConfig, KoopmanModel

        fields = _config_fields(KoopmanConfig)
        chosen = {key: value for key, value in saved.items() if key in fields}
        chosen.update(params)
        model = KoopmanModel(KoopmanConfig(**{key: chosen[key] for key in chosen if key in fields}))
        model.load((str(weight_path),))
        net = model.koop_dnn.net
        if hasattr(net, "cpu"):
            net.cpu()
        if hasattr(net, "eval"):
            net.eval()
        saved_params = getattr(net, "net_params", None)
        if saved_params:
            model.net_params = saved_params
            model.nx = int(saved_params["state_dim"])
            model.nu = int(saved_params["ctrl_dim"])
        return model

    if model_name == "mbd":
        from deepsysid.models.mnode_wrapper import MNODEWrapperModel, ShipMNODEConfig

        fields = _config_fields(ShipMNODEConfig)
        chosen = {key: value for key, value in saved.items() if key in fields}
        chosen.update(params)
        model = MNODEWrapperModel(ShipMNODEConfig(**{key: chosen[key] for key in chosen if key in fields}))
        model.load((str(weight_path),))
        model.internal_net.eval()
        model.ode_func.eval()
        return model

    if model_name == "konode":
        from deepsysid.models.konode_usv import KoNODEUSVConfig, KoNODEUSVModel

        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
        fields = _config_fields(KoNODEUSVConfig)
        chosen = {key: value for key, value in saved.items() if key in fields}
        chosen.update(params)
        for name in ("w_size", "hidden_dim", "num_layers", "encoder_dim", "ikoe_hidden"):
            chosen[name] = int(checkpoint[name])
        chosen.setdefault("context_length", CONTEXT)
        model = KoNODEUSVModel(KoNODEUSVConfig(**{key: chosen[key] for key in chosen if key in fields}))
        stats_path = weight_path.with_suffix(".json")
        model.load((str(weight_path), str(stats_path)))
        model.ikoe.eval()
        model.weight_generator.eval()
        return model

    if model_name == "edmd":
        from deepsysid.models.classical_edmd import ClassicalEDMDConfig, ClassicalEDMDModel

        fields = _config_fields(ClassicalEDMDConfig)
        chosen = {key: value for key, value in saved.items() if key in fields}
        chosen.update(params)
        model = ClassicalEDMDModel(ClassicalEDMDConfig(**{key: chosen[key] for key in chosen if key in fields}))
        model.load((str(weight_path),))
        return model

    if model_name == "edmd-t2s":
        from deepsysid.models.edmd_t2s import EDMDT2SConfig, EDMDT2SModel

        fields = _config_fields(EDMDT2SConfig)
        chosen = {key: value for key, value in saved.items() if key in fields}
        chosen.update(params)
        model = EDMDT2SModel(EDMDT2SConfig(**{key: chosen[key] for key in chosen if key in fields}))
        model.load((str(weight_path),))
        model.residual.eval()
        return model

    if model_name == "edmd-konode":
        from deepsysid.models.edmd_konode import EDMDKoNODEConfig, EDMDKoNODEModel

        fields = _config_fields(EDMDKoNODEConfig)
        chosen = {key: value for key, value in saved.items() if key in fields}
        chosen.update(params)
        model = EDMDKoNODEModel(EDMDKoNODEConfig(**{key: chosen[key] for key in chosen if key in fields}))
        model.load((str(weight_path),))
        model.config.fast_lr = KONODE_ONLINE_FAST_LR
        model.config.slow_lr = KONODE_ONLINE_SLOW_LR
        model._rebuild_optimizers()
        model.ikoe.eval()
        model.weight_generator.eval()
        model.reset_history()
        return model

    raise KeyError(model_name)


def _batch_inputs(velocities, thrusts):
    velocities = np.asarray(velocities, dtype=np.float64).reshape(-1, 3)
    thrusts = np.asarray(thrusts, dtype=np.float64).reshape(-1, 2)
    if velocities.shape[0] != thrusts.shape[0]:
        raise ValueError("batch velocity and thrust counts differ")
    return velocities, thrusts


def make_predictor(model_name: str, model):
    """Return a side-effect-free one-step velocity map and a history recorder.

    ``step.batch`` evaluates the same map on many velocity/thrust pairs. The
    MPC linearization uses that batch so one horizon stage is one forward pass.
    Neither call writes the measured history or updates weights.
    """

    if model_name == "konode":
        from deepsysid.models import utils

        history = MeasuredWindow(int(model.config.context_length))

        def step(velocity, thrust):
            window_state, window_control = history.window(velocity)
            predicted = model.simulate(
                window_control,
                window_state,
                np.asarray(thrust, dtype=np.float64).reshape(1, 2),
            )
            return np.asarray(predicted[-1], dtype=np.float64).reshape(3)

        def batch(velocities, thrusts):
            velocities, thrusts = _batch_inputs(velocities, thrusts)
            windows = []
            future = []
            for velocity, thrust in zip(velocities, thrusts):
                window_state, window_control = history.window(velocity)
                windows.append(
                    np.concatenate(
                        (
                            utils.normalize(window_state, model.state_mean, model.state_std),
                            utils.normalize(window_control, model.control_mean, model.control_std),
                        ),
                        axis=-1,
                    )
                )
                future.append(utils.normalize(thrust, model.control_mean, model.control_std))
            model.ikoe.eval()
            model.weight_generator.eval()
            with torch.no_grad():
                predicted = model._rollout(
                    torch.as_tensor(np.stack(windows), dtype=torch.float32, device=model.device),
                    torch.as_tensor(np.stack(future), dtype=torch.float32, device=model.device).unsqueeze(1),
                )
            physical = utils.denormalize(
                predicted[:, 0, :].detach().cpu().numpy(), model.state_mean, model.state_std
            )
            return np.asarray(physical, dtype=np.float64).reshape(-1, 3)

        def observe(velocity, thrust):
            history.observe(velocity, thrust)

        step.__name__ = model_name
        step.batch = batch
        return step, observe

    if model_name in {"edmd", "edmd-t2s", "edmd-konode"}:

        def step(velocity, thrust):
            velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
            thrust = np.asarray(thrust, dtype=np.float64).reshape(2)
            if model_name == "edmd":
                predicted = model.predict_step(velocity, thrust)
            else:
                predicted = model.predict_step(velocity, thrust, 0.0)
            return np.asarray(predicted, dtype=np.float64).reshape(3)

        def batch(velocities, thrusts):
            velocities, thrusts = _batch_inputs(velocities, thrusts)
            if model_name == "edmd":
                return np.asarray(model.edmd.step(velocities, thrusts), dtype=np.float64).reshape(-1, 3)
            if model_name == "edmd-t2s":
                model.residual.eval()
                edmd_state = model._edmd_next(velocities, thrusts)
                model._sync_edmd_tensors()
                with torch.no_grad():
                    features = model._residual_features(
                        torch.as_tensor(velocities, dtype=torch.float32, device=model.device),
                        torch.as_tensor(thrusts, dtype=torch.float32, device=model.device),
                        torch.zeros(velocities.shape[0], dtype=torch.float32, device=model.device),
                    )
                    correction = model.residual(features).detach().cpu().numpy() * model.state_std
                return np.asarray(edmd_state + correction, dtype=np.float64).reshape(-1, 3)

            from deepsysid.models import utils

            windows = []
            for velocity in velocities:
                window_state, window_control = model._context(velocity)
                windows.append(
                    np.concatenate(
                        (
                            utils.normalize(window_state, model.state_mean, model.state_std),
                            utils.normalize(window_control, model.control_mean, model.control_std),
                        ),
                        axis=-1,
                    )
                )
            model.ikoe.eval()
            model.weight_generator.eval()
            with torch.no_grad():
                predicted = model._rollout(
                    torch.as_tensor(np.stack(windows).astype(np.float32), device=model.device),
                    torch.as_tensor(velocities, dtype=torch.float32, device=model.device),
                    torch.as_tensor(thrusts, dtype=torch.float32, device=model.device).unsqueeze(1),
                )
            return predicted[:, 0, :].detach().cpu().numpy().astype(np.float64)

        def observe(velocity, thrust):
            if model_name == "edmd-konode":
                model.observe(velocity, thrust)

        step.__name__ = model_name
        step.batch = batch
        return step, observe

    def step(velocity, thrust):
        predicted = model.simulate(
            np.zeros((1, 2), dtype=np.float64),
            np.asarray(velocity, dtype=np.float64).reshape(1, 3),
            np.asarray(thrust, dtype=np.float64).reshape(1, 2),
        )
        return np.asarray(predicted[-1], dtype=np.float64).reshape(3)

    def batch(velocities, thrusts):
        velocities, thrusts = _batch_inputs(velocities, thrusts)
        if model_name == "mbd":
            from deepsysid.models.mnode_wrapper import rk4_step

            model.internal_net.eval()
            model.ode_func.eval()
            with torch.no_grad():
                predicted = rk4_step(
                    model.ode_func,
                    torch.as_tensor(velocities, dtype=torch.float32, device=model.device),
                    torch.as_tensor(thrusts, dtype=torch.float32, device=model.device),
                    model.dt,
                )
            return predicted.detach().cpu().numpy().astype(np.float64).reshape(-1, 3)

        scaled = model.koop_dnn.net.standardizer_x.transform(velocities)
        encoded = (
            model.koop_dnn.net.encode_forward_(torch.as_tensor(scaled.astype(np.float32)))
            .detach()
            .numpy()
        )
        first_obs_const = int(model.net_params["first_obs_const"])
        constant = np.ones((velocities.shape[0], first_obs_const), dtype=np.float64)
        if bool(model.net_params["override_C"]):
            lifted = np.concatenate((constant, scaled[:, : model.nx], encoded), axis=1)
        else:
            lifted = np.concatenate((constant, encoded), axis=1)
        control_scaled = model.koop_dnn.net.standardizer_u.transform(thrusts)
        bilinear = np.concatenate(
            [control_scaled[:, index : index + 1] * lifted for index in range(model.nu)],
            axis=1,
        )
        lifted_next = lifted @ np.asarray(model.koop_dnn.A).T + bilinear @ np.asarray(model.koop_dnn.B).T
        scaled_next = lifted_next @ np.asarray(model.koop_dnn.C).T
        physical = model.koop_dnn.net.standardizer_x.inverse_transform(scaled_next)
        return np.asarray(physical, dtype=np.float64).reshape(velocities.shape[0], -1)[:, :3]

    def observe(velocity, thrust):
        del velocity, thrust

    step.__name__ = model_name
    step.batch = batch
    return step, observe


def adapt_once(model_name: str, model, state_before, thrust, measured, fast: bool) -> float:
    if model_name == "edmd-konode":
        return float(model.adapt_residual(state_before, thrust, 0.0, measured, fast, record=False))
    if model_name == "edmd-t2s":
        return float(model.adapt_residual(state_before, thrust, 0.0, measured, fast))
    raise RuntimeError(f"{model_name} 没有在线残差更新")


def run(
    model_name: str,
    weight_path: Path | None,
    traj: str,
    speed: float,
    steps: int | None,
    horizon: int,
    adapt: bool,
) -> dict:
    if model_name == "analytic":
        if adapt:
            raise SystemExit("解析船模没有残差，不能打开在线更新。")
        print(
            f"解析船模，水动力船 dt={DT:.3f} s，预测 {horizon} 步\n"
            f"  轨迹 {traj}，目标速度 {speed:.2f} m/s\n"
            f"  {disturbance_text()}",
            flush=True,
        )
        mass_scale, drag_scale = plant_scales()
        result = run_tracking(
            traj=traj,
            step_fn=None,
            steps=steps,
            speed=speed,
            horizon=horizon,
            wrench_fn=disturbance_at,
            save=False,
            mass_scale=mass_scale,
            drag_scale=drag_scale,
        )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stem = f"analytic_{traj}{disturb_suffix()}"
        np.savez(
            OUTPUT_DIR / f"{stem}.npz",
            time=np.arange(len(result["state"])) * DT,
            state=result["state"],
            thrust=result["thrust"],
            reference=result["reference"],
            error=state_error(result["state"], result["reference"]),
            dt=DT,
            rmse=result["rmse"],
            model=model_name,
            adapt=False,
            disturb=DISTURB,
            disturb_kind="" if not DISTURB else DISTURB_KIND,
            disturb_force=np.asarray(DISTURB_FORCE, dtype=np.float64),
            current_velocity=np.asarray(CURRENT_VELOCITY, dtype=np.float64),
            wind_speed=WIND_SPEED,
            wind_from_deg=WIND_FROM_DEG,
            wave_period=WAVE_PERIOD,
            wave_from_deg=WAVE_FROM_DEG,
            wave_amplitude=np.asarray(WAVE_AMPLITUDE, dtype=np.float64),
            plant_mismatch=PLANT_MISMATCH,
            mass_scale=mass_scale,
            drag_scale=drag_scale,
        )
        figure_path = OUTPUT_DIR / f"{stem}.png"
        _save_figure(
            result["state"],
            result["reference"],
            result["thrust"],
            DT,
            traj,
            stem,
            result["rmse"],
            figure_path,
        )
        result["figure"] = figure_path
        return result

    if adapt and model_name not in ADAPTIVE_MODELS:
        raise SystemExit(f"{model_name} 没有在线残差。在线更新只用于 edmd-t2s 和 edmd-konode。")

    model = load_model(model_name, weight_path)
    dt = float(getattr(model, "dt", DT))
    if steps is None:
        steps = _period(traj, speed, dt)
    use_tracking_weights(traj)
    mass_scale, drag_scale = plant_scales()
    plant = MpcShip(
        dt=dt,
        state=initial_state(traj, speed),
        mass_scale=mass_scale,
        drag_scale=drag_scale,
    )
    step, observe = make_predictor(model_name, model)
    controller = OneStepMpc(step, horizon, dt, batch_fn=step.batch)
    history = np.zeros((steps, 6), dtype=np.float64)
    reference = np.zeros((steps, 6), dtype=np.float64)
    thrust_log = np.zeros((steps, 2), dtype=np.float64)
    predicted_velocity = np.zeros((steps, 3), dtype=np.float64)
    measured_velocity = np.zeros((steps, 3), dtype=np.float64)
    last_fast = None
    last_slow = None
    print(
        f"已加载 {weight_path}\n"
        f"  模型 {model_name}，水动力船 dt={dt:.3f} s，预测 {horizon} 步\n"
        f"  轨迹 {traj}，目标速度 {speed:.2f} m/s\n"
        f"  在线残差更新：{'开' if adapt else '关'}\n"
        + (
            f"  快更新每 {KONODE_FAST_EVERY if model_name == 'edmd-konode' else FAST_EVERY} 步，"
            f"慢更新每 {SLOW_EVERY} 步\n"
            if adapt
            else ""
        )
        + f"  {disturbance_text()}",
        flush=True,
    )
    # 先空解一次，让 Ipopt 完成首次初始化。清掉这次推力计划后，
    # 第一步仍从原来的定常推力猜测开始，第一步指令与不预热时相同。
    warmup = reference_window(0.0, horizon, dt, traj, speed, plant.state[2])
    controller.solve(plant.state, warmup)
    controller.last_seq[:] = 0.0
    controller.last_points = None
    controller.last_guess = None
    controller.failures = 0
    controller.deadline_misses = 0
    controller.last_failure = None
    print("求解器已预热", flush=True)
    for index in range(steps):
        state = plant.state.copy()
        history[index] = state
        x, y, psi, surge, sway, yaw_rate = reference_state(index * dt, traj, speed, state[2])
        reference[index] = (x, y, psi, surge, sway, yaw_rate)
        window = reference_window(index * dt, horizon, dt, traj, speed, state[2])
        thrust = clip_thrust(controller.solve(state, window))
        print_solve_deadline(controller, index * dt)
        thrust_log[index] = thrust
        predicted_velocity[index] = step(state[3:6], thrust)
        wrench, current = disturbance_at(plant.state, plant.time)
        plant.step(thrust, wrench, current)
        measured = plant.state[3:6].copy()
        measured_velocity[index] = measured
        fast_every = KONODE_FAST_EVERY if model_name == "edmd-konode" else FAST_EVERY
        if adapt and index > 0 and index % fast_every == 0:
            last_fast = adapt_once(model_name, model, state[3:6], thrust, measured, True)
        if adapt and index > 0 and index % SLOW_EVERY == 0:
            last_slow = adapt_once(model_name, model, state[3:6], thrust, measured, False)
        observe(measured, thrust)
        if index % 20 == 0 or index == steps - 1:
            error = float(np.hypot(state[0] - x, state[1] - y))
            message = (
                f"t={index * dt:5.1f}s  位置误差={error:6.2f} m  "
                f"推力=({thrust[0]:7.1f}, {thrust[1]:7.1f})"
            )
            if last_fast is not None:
                message += f"  快更新损失={last_fast:.2e}"
            if last_slow is not None:
                message += f"  慢更新损失={last_slow:.2e}"
            print(message, flush=True)
            print(
                f"         状态误差  {format_state_error(state_error(state, reference[index]))}",
                flush=True,
            )

    error = np.hypot(history[:, 0] - reference[:, 0], history[:, 1] - reference[:, 1])
    rmse = float(np.sqrt(np.mean(error**2)))
    print(
        f"位置 RMSE = {rmse:.3f} m，求解失败 {controller.failures} 次，"
        f"控制周期超时 {controller.deadline_misses} 次",
        flush=True,
    )
    state_errors = print_state_error_summary(history, reference)
    velocity_error = measured_velocity - predicted_velocity
    one_step_rmse = np.sqrt(np.mean(velocity_error**2, axis=0))
    one_step = float(np.sqrt(np.mean(np.sum(velocity_error**2, axis=1))))
    print(
        f"单步速度 RMSE  u={one_step_rmse[0]:.4f} m/s  "
        f"v={one_step_rmse[1]:.4f} m/s  r={one_step_rmse[2]:.4f} rad/s  "
        f"合计={one_step:.4f}",
        flush=True,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = "adapt" if adapt else "frozen"
    stem = f"{model_name}_{weight_path.parent.name}_{traj}_{mode}{disturb_suffix()}"
    np.savez(
        OUTPUT_DIR / f"{stem}.npz",
        time=np.arange(steps) * dt,
        state=history,
        thrust=thrust_log,
        reference=reference,
        error=state_errors,
        predicted_velocity=predicted_velocity,
        measured_velocity=measured_velocity,
        one_step_rmse=one_step_rmse,
        one_step=one_step,
        dt=dt,
        rmse=rmse,
        model=model_name,
        weight=str(weight_path),
        adapt=adapt,
        disturb=DISTURB,
        disturb_kind="" if not DISTURB else DISTURB_KIND,
        disturb_force=np.asarray(DISTURB_FORCE, dtype=np.float64),
        current_velocity=np.asarray(CURRENT_VELOCITY, dtype=np.float64),
        wind_speed=WIND_SPEED,
        wind_from_deg=WIND_FROM_DEG,
        wave_period=WAVE_PERIOD,
        wave_from_deg=WAVE_FROM_DEG,
        wave_amplitude=np.asarray(WAVE_AMPLITUDE, dtype=np.float64),
        plant_mismatch=PLANT_MISMATCH,
        mass_scale=mass_scale,
        drag_scale=drag_scale,
    )
    figure_path = OUTPUT_DIR / f"{stem}.png"
    figure_name = f"{model_name}_{weight_path.parent.name}_{traj}{disturb_suffix()}"
    _save_figure(history, reference, thrust_log, dt, traj, figure_name, rmse, figure_path)
    return {
        "rmse": rmse,
        "one_step": one_step,
        "failures": controller.failures,
        "deadline_misses": controller.deadline_misses,
        "figure": figure_path,
        "state": history,
        "reference": reference,
        "traj": traj,
        "model": model_name,
        "adapt": adapt,
    }


def _weight_path(model_name: str) -> Path:
    path = Path(WEIGHT_PATH[model_name])
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} 的权重不存在: {path}")
    return path


def save_trajectory_comparison(traj: str, curves: list[dict]) -> Path:
    figure, axis = plt.subplots(figsize=(8.2, 7.2))
    reference = curves[0]["reference"]
    axis.plot(reference[:, 0], reference[:, 1], color="black", linewidth=2.0, label="reference")
    for curve in curves:
        axis.plot(
            curve["state"][:, 0],
            curve["state"][:, 1],
            color=curve["color"],
            linewidth=1.3,
            label=f"{curve['label']}  {curve['rmse']:.2f} m",
        )
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_title(f"{traj} closed-loop comparison{disturb_suffix()}")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    path = OUTPUT_DIR / f"compare_{traj}{disturb_suffix()}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"对比图: {path}", flush=True)
    return path


def save_rmse_comparison(rows: list[dict]) -> Path:
    labels = [case[2] for case in COMPARE_CASES]
    figure, axis = plt.subplots(figsize=(11.5, 5.6))
    width = 0.18
    offsets = (np.arange(len(labels)) - 1.5 * width)
    for index, traj in enumerate(TRAJ_CHOICES):
        values = []
        for model_name, adapt, _label, _color in COMPARE_CASES:
            matched = [
                row["rmse"]
                for row in rows
                if row["traj"] == traj and row["model"] == model_name and row["adapt"] == adapt
            ]
            values.append(matched[0] if matched else np.nan)
        axis.bar(offsets + index * width, values, width=width, label=traj)
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_ylabel("position RMSE (m)")
    axis.set_title(f"closed-loop position RMSE{disturb_suffix()}")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    path = OUTPUT_DIR / f"compare_rmse{disturb_suffix()}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"误差对比图: {path}", flush=True)
    return path


def run_comparison() -> None:
    for model_name, _adapt, _label, _color in COMPARE_CASES:
        _weight_path(model_name)
    rows = []
    total = len(TRAJ_CHOICES) * len(COMPARE_CASES)
    done = 0
    for traj in TRAJ_CHOICES:
        curves = []
        for model_name, adapt, label, color in COMPARE_CASES:
            done += 1
            print(f"\n===== {done}/{total}  {label}  {traj} =====", flush=True)
            result = run(
                model_name,
                _weight_path(model_name),
                traj,
                TARGET_SPEED,
                None,
                HORIZON,
                adapt,
            )
            rows.append(
                {
                    "traj": traj,
                    "model": model_name,
                    "adapt": adapt,
                    "label": label,
                    "rmse": result["rmse"],
                    "one_step": result["one_step"],
                    "failures": result["failures"],
                    "deadline_misses": result["deadline_misses"],
                }
            )
            curves.append(
                {
                    "label": label,
                    "color": color,
                    "state": result["state"],
                    "reference": result["reference"],
                    "rmse": result["rmse"],
                }
            )
        save_trajectory_comparison(traj, curves)
    save_rmse_comparison(rows)
    table_path = OUTPUT_DIR / f"compare_rmse{disturb_suffix()}.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["traj", "model", "adapt", "label", "rmse", "one_step", "failures", "deadline_misses"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"误差表: {table_path}", flush=True)
    print("闭环对比位置 RMSE", flush=True)
    for traj in TRAJ_CHOICES:
        print(f"  {traj}", flush=True)
        for row in rows:
            if row["traj"] != traj:
                continue
            print(
                f"    {row['label']:<22s}  xy {row['rmse']:.3f} m  "
                f"one-step {row['one_step']:.4f}  "
                f"失败 {row['failures']}  超时 {row['deadline_misses']}",
                flush=True,
            )


def main() -> None:
    if DISTURB and DISTURB_KIND not in DISTURB_KINDS:
        raise SystemExit(f"DISTURB_KIND 只能是 {', '.join(DISTURB_KINDS)}，当前是 {DISTURB_KIND}")
    if COMPARE_ALL:
        run_comparison()
        return
    if MODEL not in MODEL_CHOICES:
        raise SystemExit(f"MODEL 只能是 {', '.join(MODEL_CHOICES)}，当前是 {MODEL}")
    if TRAJ not in TRAJ_CHOICES:
        raise SystemExit(f"TRAJ 只能是 {', '.join(TRAJ_CHOICES)}，当前是 {TRAJ}")

    weight_path = None
    if MODEL != "analytic":
        weight_path = _weight_path(MODEL)
    run(MODEL, weight_path, TRAJ, TARGET_SPEED, None, HORIZON, ADAPT)


if __name__ == "__main__":
    main()
