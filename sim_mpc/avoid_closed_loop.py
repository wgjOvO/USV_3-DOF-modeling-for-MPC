"""Closed-loop obstacle avoidance on the hydrodynamic ship.

The ship, sea disturbance, model loading and one-step MPC linearization are
the same as the tracking script. Two scenes are provided: one static
obstacle on the nominal line, and one dynamic obstacle crossing that line.
The reference leaves the line on a smooth bypass, then returns. The solver
also keeps a clearance around the obstacle.

The six models share the ship, the reference, the obstacle cost and the
avoidance MPC weights. Each model only replaces the one-step velocity prediction.
EDMD-T2S and EDMD-KoNODE include the residual update as part of the model.

    python sim_mpc/avoid_closed_loop.py
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import casadi as ca
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon

# 这台机器上的 matplotlib 默认字体表没有收录中文字体，只改字体名仍会画出方框。
_CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
font_manager.fontManager.addfont(_CJK_FONT)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
# 标题里同时有汉字、英文和单位。只写进全局字体表时，matplotlib 不会自动换字体。
CJK_FAMILY = ["DejaVu Sans", "Droid Sans Fallback"]
import numpy as np

from mpc_ship_plant import (
    DT,
    HORIZON,
    THRUST_MAX,
    THRUST_MIN,
    ConstantVelocityObstacle,
    MpcShip,
    clip_thrust,
    sea_disturbance,
)
from track_closed_loop import (
    FAST_EVERY,
    KONODE_FAST_EVERY,
    KONODE_ONLINE_FAST_LR,
    KONODE_ONLINE_SLOW_LR,
    SLOW_EVERY,
    adapt_once,
    load_model,
    make_predictor,
)
from track_mpc_ship import (
    TARGET_SPEED,
    _failure_text,
    _solver_options,
    _steady_surge,
    format_state_error,
    linearize_points,
    print_solve_deadline,
    print_state_error_summary,
    rollout_points,
    shift_points,
    state_error,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "mpc_ship_data" / "closed_loop" / "avoid"

# ---------------------------------------------------------------------------
# 在这里改。改完后直接运行本脚本。
# COMPARE_ALL 为 True 时，静态障碍和动态障碍两组场景都跑下面六个模型。
# 为 False 时，只跑 MODEL 和 SCENE。EDMD-T2S 和 EDMD-KoNODE 默认打开在线残差更新。
# SCENE 可选：static, dynamic
# 权重路径在 WEIGHT_PATH 里改。
# ---------------------------------------------------------------------------
COMPARE_ALL = True
MODEL = "edmd-konode"
SCENE = "static"
ADAPT = True
DISTURB = True
SPEED = TARGET_SPEED

WEIGHT_PATH = {
    "koopman": "/home/wgj/deepsysid_3DOF/sim_model/Koopman-USV-32-12-25/Koopman-USV-32-12-25..pth",
    "mbd": "/home/wgj/deepsysid_3DOF/sim_model/MBD_NODE_USV_1-32-2-25/MBD_NODE_USV_1-32-2-25..pth",
    "konode": "/home/wgj/deepsysid_3DOF/sim_model/KoNODE_USV-64-25/KoNODE_USV-64-25.pth",
    "edmd": "/home/wgj/deepsysid_3DOF/sim_model/EDMD_USV-3/EDMD_USV-3.pth",
    "edmd-t2s": "/home/wgj/deepsysid_3DOF/sim_model/EDMD_T2S_USV-3-64-25/EDMD_T2S_USV-3-64-25.pth",
    "edmd-konode": "/home/wgj/deepsysid_3DOF/sim_model/EDMD_KoNODE_USV-3-64-25/EDMD_KoNODE_USV-3-64-25.pth",
}

# 避障代价单独写在这里，不再从跟踪脚本导入。
# 绕行参考本身已经让出航线，控制器要先跟上这条绕行线，再靠障碍项保住间隙。
Q_POS = 24.0
Q_PSI = 6.0
Q_U = 1.0
Q_V = 1.0
Q_R = 20.0
R_THRUST = 1e-5
R_DU = 2e-5
# 船体等效半径。障碍约束按船心到障碍中心的距离计算。
SHIP_RADIUS = 2.0
CLEARANCE = 1.5
BYPASS_MARGIN = 1.0
BUMP_HALF_WIDTH = 16.0
LINE_LENGTH = 78.0
W_OBS = 250.0
# 静态场景：一个静止障碍放在名义航线上。
STATIC_OBSTACLE = {"along": 30.0, "offset": 0.0, "radius": 2.5}
# 动态场景：一个障碍横穿名义航线，并在船到达该处时经过航线。
DYNAMIC_OBSTACLE = {"along": 32.0, "radius": 2.2, "speed": 0.45}
# 绕行方向。-1 表示沿参考线右侧通过。
PASS_SIDE = -1.0
SCENE_CHOICES = ("static", "dynamic")
# 离开名义航线超过该距离，记为避障过程开始；回到该距离以内，记为避障结束。
AVOID_LATERAL = 1.0

ADAPTIVE_MODELS = {"edmd-t2s", "edmd-konode"}
MODEL_CHOICES = tuple(WEIGHT_PATH)
COMPARE_CASES = (
    ("koopman", False, "Koopman", "#1f77b4"),
    ("mbd", False, "MBD", "#ff7f0e"),
    ("konode", False, "KoNODE", "#2ca02c"),
    ("edmd", False, "EDMD", "#a65628"),
    ("edmd-t2s", True, "EDMD-T2S", "#9467bd"),
    ("edmd-konode", True, "EDMD-KoNODE", "#e377c2"),
)

PATH_ANGLE = np.pi / 4.0
TANGENT = np.array([np.cos(PATH_ANGLE), np.sin(PATH_ANGLE)])
NORMAL = np.array([-np.sin(PATH_ANGLE), np.cos(PATH_ANGLE)])


def safe_radius(obstacle_radius: float) -> float:
    return float(obstacle_radius) + SHIP_RADIUS + CLEARANCE


def _bump(along: float, center: float, amplitude: float) -> float:
    delta = float(along) - float(center)
    if abs(delta) >= BUMP_HALF_WIDTH or amplitude <= 0.0:
        return 0.0
    return float(amplitude) * 0.5 * (1.0 + np.cos(np.pi * delta / BUMP_HALF_WIDTH))


def bypass_plan(scene: str, speed: float) -> list[dict]:
    """One obstacle and the lateral bypass it needs."""
    if scene == "static":
        item = STATIC_OBSTACLE
        amplitude = abs(float(item["offset"]) - PASS_SIDE * (safe_radius(item["radius"]) + BYPASS_MARGIN))
        return [
            {
                "name": "static",
                "along": float(item["along"]),
                "offset": float(item["offset"]),
                "radius": float(item["radius"]),
                "amplitude": amplitude,
                "speed": 0.0,
            }
        ]
    if scene == "dynamic":
        item = DYNAMIC_OBSTACLE
        return [
            {
                "name": "dynamic",
                "along": float(item["along"]),
                "offset": 0.0,
                "radius": float(item["radius"]),
                "amplitude": safe_radius(item["radius"]) + BYPASS_MARGIN,
                "speed": float(item["speed"]),
                "arrive": float(item["along"]) / float(speed),
            }
        ]
    raise ValueError(f"SCENE 只能是 {', '.join(SCENE_CHOICES)}，当前是 {scene}")


def lateral_offset(along: float, plan: list[dict]) -> float:
    offset = 0.0
    for item in plan:
        offset = max(offset, _bump(along, item["along"], item["amplitude"]))
    return offset


def detour_xy(along: float, plan: list[dict]) -> np.ndarray:
    offset = lateral_offset(along, plan)
    return TANGENT * float(along) + NORMAL * PASS_SIDE * offset


class DetourPath:
    """Bypass sampled by arc length, so the reference speed stays constant."""

    def __init__(self, plan: list[dict], speed: float):
        self.plan = plan
        self.speed = float(speed)
        self.along = np.linspace(0.0, LINE_LENGTH, 900)
        self.xy = np.vstack([detour_xy(along, plan) for along in self.along])
        segment = np.hypot(np.diff(self.xy[:, 0]), np.diff(self.xy[:, 1]))
        self.arc = np.concatenate(([0.0], np.cumsum(segment)))
        self.length = float(self.arc[-1])

    def duration(self) -> float:
        return self.length / self.speed + 2.0

    def arrival_time(self, along: float) -> float:
        arc = float(np.interp(float(along), self.along, self.arc))
        return arc / self.speed

    def xy_at(self, time: float) -> np.ndarray:
        arc = min(max(self.speed * float(time), 0.0), self.length)
        return np.array(
            [np.interp(arc, self.arc, self.xy[:, 0]), np.interp(arc, self.arc, self.xy[:, 1])],
            dtype=np.float64,
        )

    def reference(self, time, psi_hint):
        point = self.xy_at(time)
        ahead = self.xy_at(float(time) + 0.05)
        behind = self.xy_at(max(float(time) - 0.05, 0.0))
        delta = ahead - behind
        course = float(np.arctan2(delta[1], delta[0])) if np.hypot(delta[0], delta[1]) > 1e-8 else PATH_ANGLE
        ahead_delta = ahead - point
        behind_delta = point - behind
        course_ahead = float(np.arctan2(ahead_delta[1], ahead_delta[0])) if np.hypot(*ahead_delta) > 1e-8 else course
        course_behind = float(np.arctan2(behind_delta[1], behind_delta[0])) if np.hypot(*behind_delta) > 1e-8 else course
        yaw_rate = float(np.arctan2(np.sin(course_ahead - course_behind), np.cos(course_ahead - course_behind))) / 0.10
        psi = course - 2.0 * np.pi * np.round((course - float(psi_hint)) / (2.0 * np.pi))
        return point[0], point[1], psi, self.speed, 0.0, yaw_rate


def detour_window(t0, horizon, dt, path: DetourPath, psi_now):
    ref = np.zeros((6, horizon), dtype=np.float64)
    psi_hint = float(psi_now)
    for stage in range(horizon):
        sample = path.reference(t0 + (stage + 1) * dt, psi_hint)
        psi_hint = sample[2]
        ref[:, stage] = sample
    return ref


def build_obstacles(path: DetourPath, plan: list[dict]) -> list[dict]:
    obstacles = []
    for item in plan:
        encounter = TANGENT * item["along"] + NORMAL * item["offset"]
        if item["speed"] <= 0.0:
            obstacles.append(
                {
                    "name": item["name"],
                    "radius": item["radius"],
                    "position": encounter,
                    "velocity": np.zeros(2),
                }
            )
            continue
        # 船沿绕行路径到达该沿程位置时，横穿障碍正好经过原参考线。
        arrive_time = path.arrival_time(item["along"])
        velocity = -NORMAL * item["speed"]
        obstacles.append(
            {
                "name": item["name"],
                "radius": item["radius"],
                "position": encounter - velocity * arrive_time,
                "velocity": velocity,
            }
        )
    return obstacles


def forecast_obstacles(obstacles: list[ConstantVelocityObstacle], horizon: int, dt: float) -> np.ndarray:
    predicted = np.zeros((len(obstacles), 2, horizon), dtype=np.float64)
    for index, obstacle in enumerate(obstacles):
        predicted[index] = obstacle.forecast(dt, horizon).T
    return predicted


def planned_clearance(path: DetourPath, specs: list[dict]) -> float:
    worst = np.inf
    for time_s in np.arange(0.0, path.duration(), 0.2):
        ship = path.xy_at(time_s)
        for item in specs:
            obstacle = item["position"] + item["velocity"] * time_s
            gap = float(np.hypot(*(ship - obstacle))) - item["radius"] - SHIP_RADIUS
            worst = min(worst, gap)
    return float(worst)


class AvoidMpc:
    """One-step tracking MPC with a clearance cost around moving obstacles."""

    def __init__(self, step_fn, obstacle_radii, horizon: int = HORIZON, dt: float = DT, batch_fn=None):
        self.step_fn = step_fn
        self.batch_fn = batch_fn
        self.N = int(horizon)
        self.dt = float(dt)
        self.obstacle_radii = [float(radius) for radius in obstacle_radii]
        opti = ca.Opti()
        self.opti = opti
        self.X = opti.variable(6, self.N + 1)
        self.U = opti.variable(2, self.N)
        self.X0 = opti.parameter(6)
        self.Ref = opti.parameter(6, self.N)
        self.U_prev = opti.parameter(2)
        self.Obs = opti.parameter(2 * len(self.obstacle_radii), self.N)
        self.A = [opti.parameter(3, 3) for _ in range(self.N)]
        self.B = [opti.parameter(3, 2) for _ in range(self.N)]
        self.c = [opti.parameter(3) for _ in range(self.N)]
        cost = 0
        opti.subject_to(self.X[:, 0] == self.X0)
        opti.subject_to(opti.bounded(THRUST_MIN, self.U, THRUST_MAX))
        for stage in range(self.N):
            velocity = self.X[3:6, stage]
            thrust = self.U[:, stage]
            velocity_next = ca.mtimes(self.A[stage], velocity) + ca.mtimes(self.B[stage], thrust) + self.c[stage]
            psi_next = self.X[2, stage] + velocity_next[2] * self.dt
            x_next = self.X[0, stage] + (
                velocity_next[0] * ca.cos(psi_next) - velocity_next[1] * ca.sin(psi_next)
            ) * self.dt
            y_next = self.X[1, stage] + (
                velocity_next[0] * ca.sin(psi_next) + velocity_next[1] * ca.cos(psi_next)
            ) * self.dt
            opti.subject_to(self.X[0, stage + 1] == x_next)
            opti.subject_to(self.X[1, stage + 1] == y_next)
            opti.subject_to(self.X[2, stage + 1] == psi_next)
            opti.subject_to(self.X[3:6, stage + 1] == velocity_next)
            previous = self.U_prev if stage == 0 else self.U[:, stage - 1]
            ref_k = self.Ref[:, stage]
            heading = ca.atan2(ca.sin(psi_next - ref_k[2]), ca.cos(psi_next - ref_k[2]))
            cost += Q_POS * ((x_next - ref_k[0]) ** 2 + (y_next - ref_k[1]) ** 2)
            cost += Q_PSI * heading**2 + Q_U * (velocity_next[0] - ref_k[3]) ** 2
            cost += Q_V * (velocity_next[1] - ref_k[4]) ** 2 + Q_R * (velocity_next[2] - ref_k[5]) ** 2
            cost += R_THRUST * ca.sumsqr(thrust)
            cost += R_DU * ca.sumsqr(thrust - previous)
            for obs_index, radius in enumerate(self.obstacle_radii):
                dx = x_next - self.Obs[2 * obs_index, stage]
                dy = y_next - self.Obs[2 * obs_index + 1, stage]
                gap = safe_radius(radius) - ca.sqrt(dx**2 + dy**2 + 1e-6)
                cost += W_OBS * ca.fmax(0, gap) ** 2
        opti.minimize(cost)
        opti.solver("ipopt", _solver_options())
        self.last_seq = np.zeros((2, self.N), dtype=np.float64)
        self.failures = 0
        self.deadline_misses = 0
        self.last_elapsed = 0.0
        self.last_linearize = 0.0
        self.last_ipopt = 0.0
        self.last_failure = None
        self.last_points = None
        self.last_guess = None

    def solve(self, state, ref, obstacle_xy) -> np.ndarray:
        started = time.perf_counter()
        state = np.asarray(state, dtype=np.float64).reshape(6)
        ref = np.asarray(ref, dtype=np.float64).reshape(6, self.N)
        obstacle_xy = np.asarray(obstacle_xy, dtype=np.float64).reshape(2 * len(self.obstacle_radii), self.N)
        if np.all(self.last_seq == 0.0):
            guess = np.repeat(_steady_surge(max(state[3], 0.5)).reshape(2, 1), self.N, axis=1)
        else:
            guess = np.hstack((self.last_seq[:, 1:], self.last_seq[:, -1:]))
        guess = np.clip(guess, THRUST_MIN, THRUST_MAX)
        if self.last_points is None or np.all(self.last_seq == 0.0):
            points = rollout_points(self.batch_fn, state[3:6], guess)
        else:
            points = shift_points(self.batch_fn, state[3:6], self.last_points, self.last_guess)
        for stage, (jacobian_v, jacobian_u, affine, _origin) in enumerate(
            linearize_points(self.batch_fn, points, guess)
        ):
            self.opti.set_value(self.A[stage], jacobian_v)
            self.opti.set_value(self.B[stage], jacobian_u)
            self.opti.set_value(self.c[stage], affine)
        self.last_points = points
        self.last_guess = guess.copy()
        predicted = np.zeros((6, self.N + 1), dtype=np.float64)
        predicted[:, 0] = state
        running = state.copy()
        for stage in range(self.N):
            velocity_next = np.asarray(self.step_fn(running[3:6], guess[:, stage]), dtype=np.float64).reshape(3)
            psi_next = running[2] + velocity_next[2] * self.dt
            running = np.array(
                [
                    running[0] + (velocity_next[0] * np.cos(psi_next) - velocity_next[1] * np.sin(psi_next)) * self.dt,
                    running[1] + (velocity_next[0] * np.sin(psi_next) + velocity_next[1] * np.cos(psi_next)) * self.dt,
                    psi_next,
                    velocity_next[0],
                    velocity_next[1],
                    velocity_next[2],
                ],
                dtype=np.float64,
            )
            predicted[:, stage + 1] = running
        previous = self.last_seq[:, 0] if np.any(self.last_seq) else guess[:, 0]
        self.opti.set_value(self.X0, state)
        self.opti.set_value(self.Ref, ref)
        self.opti.set_value(self.U_prev, previous)
        self.opti.set_value(self.Obs, obstacle_xy)
        self.opti.set_initial(self.U, guess)
        self.opti.set_initial(self.X, predicted)
        prepared = time.perf_counter()
        self.last_failure = None
        try:
            thrust_seq = np.array(self.opti.solve().value(self.U), dtype=np.float64).reshape(2, self.N)
        except Exception as error:
            self.failures += 1
            self.last_failure = _failure_text(error)
            debug = self.opti.debug.value(self.U)
            thrust_seq = guess if debug is None else np.array(debug, dtype=np.float64).reshape(2, self.N)
        thrust_seq = np.clip(thrust_seq, THRUST_MIN, THRUST_MAX)
        self.last_seq = thrust_seq
        finished = time.perf_counter()
        self.last_linearize = prepared - started
        self.last_ipopt = finished - prepared
        self.last_elapsed = finished - started
        if self.last_elapsed > self.dt:
            self.deadline_misses += 1
        return thrust_seq[:, 0].copy()


def _weight_path(model_name: str) -> Path:
    path = Path(WEIGHT_PATH[model_name])
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} 的权重不存在: {path}")
    return path


def _clearance(ship_xy, obstacle_xy, obstacle_radius: float) -> float:
    distance = float(np.hypot(ship_xy[0] - obstacle_xy[0], ship_xy[1] - obstacle_xy[1]))
    return distance - float(obstacle_radius) - SHIP_RADIUS


def _lateral_offset(history: np.ndarray) -> np.ndarray:
    return -np.sin(PATH_ANGLE) * history[:, 0] + np.cos(PATH_ANGLE) * history[:, 1]


def avoidance_metrics(history: np.ndarray, dt: float, target_speed: float) -> dict:
    """Avoidance indicators on the segment that leaves the nominal line.

    The returned values are the sailed path length, the duration, the average
    ground speed, the minimum ground speed, the target speed, and the speed
    drop ``(target - minimum) / target``.
    """
    lateral = np.abs(_lateral_offset(history))
    outside = np.flatnonzero(lateral >= AVOID_LATERAL)
    if outside.size == 0:
        start, stop = 0, len(history) - 1
    else:
        start = int(outside[0])
        recovered = np.flatnonzero(lateral[start:] < AVOID_LATERAL)
        stop = int(start + recovered[0]) if recovered.size else len(history) - 1
        stop = max(stop, start + 1)
    segment = history[start : stop + 1]
    step = np.hypot(np.diff(segment[:, 0]), np.diff(segment[:, 1]))
    ground_speed = np.hypot(segment[:, 3], segment[:, 4])
    target_speed = float(target_speed)
    minimum_speed = float(np.min(ground_speed))
    return {
        "tl": float(np.sum(step)),
        "ct": float((stop - start) * dt),
        "av": float(np.mean(ground_speed)),
        "mv": minimum_speed,
        "tv": target_speed,
        "vd": float(max(0.0, target_speed - minimum_speed) / target_speed),
        "avoid_start": float(start * dt),
        "avoid_stop": float(stop * dt),
    }


def _line_xy(along: float) -> np.ndarray:
    return TANGENT * float(along)


def run(model_name: str, adapt: bool, scene: str) -> dict:
    if adapt and model_name not in ADAPTIVE_MODELS:
        raise SystemExit(f"{model_name} 没有在线残差。在线更新只用于 edmd-t2s 和 edmd-konode。")
    weight_path = _weight_path(model_name)
    model = load_model(model_name, weight_path)
    if model_name == "edmd-konode":
        model.config.fast_lr = KONODE_ONLINE_FAST_LR
        model.config.slow_lr = KONODE_ONLINE_SLOW_LR
        model._rebuild_optimizers()
    dt = float(getattr(model, "dt", DT))
    if scene not in SCENE_CHOICES:
        raise SystemExit(f"SCENE 只能是 {', '.join(SCENE_CHOICES)}，当前是 {scene}")
    plan = bypass_plan(scene, SPEED)
    path = DetourPath(plan, SPEED)
    specs = build_obstacles(path, plan)
    steps = int(np.ceil(path.duration() / dt - 1e-9))
    planned = planned_clearance(path, specs)
    if planned <= 0.0:
        raise RuntimeError(f"绕行参考会碰到障碍，计划间隙 {planned:.2f} m")
    start = np.asarray(path.reference(0.0, 0.0), dtype=np.float64)
    plant = MpcShip(dt=dt, state=start)
    movers = [plant.add_obstacle(item["position"], item["velocity"]) for item in specs]
    for item, mover in zip(specs, movers):
        clearance = _clearance(start[0:2], mover.position, item["radius"])
        if clearance <= 0.0:
            raise RuntimeError(f"起点已经碰到障碍 {item['name']}")

    step, observe = make_predictor(model_name, model)
    controller = AvoidMpc(
        step,
        [item["radius"] for item in specs],
        HORIZON,
        dt,
        batch_fn=step.batch,
    )
    history = np.zeros((steps, 6), dtype=np.float64)
    reference = np.zeros((steps, 6), dtype=np.float64)
    line = np.zeros((steps, 2), dtype=np.float64)
    thrust_log = np.zeros((steps, 2), dtype=np.float64)
    obstacle_log = np.zeros((steps, len(specs), 2), dtype=np.float64)
    clearance_log = np.zeros((steps, len(specs)), dtype=np.float64)
    predicted_velocity = np.zeros((steps, 3), dtype=np.float64)
    measured_velocity = np.zeros((steps, 3), dtype=np.float64)
    solve_time = np.zeros(steps, dtype=np.float64)
    last_fast = None
    last_slow = None
    scene_text = "静态障碍" if scene == "static" else "动态障碍"
    print(
        f"已加载 {weight_path}\n"
        f"  模型 {model_name}，{scene_text}，dt={dt:.3f} s，预测 {HORIZON} 步\n"
        f"  名义直线，绕行参考，目标速度 {SPEED:.2f} m/s，计划间隙 {planned:.2f} m\n"
        f"  在线残差更新：{'开' if adapt else '关'}\n"
        f"  海况扰动：{'开' if DISTURB else '关'}\n"
        f"  权重 Q_POS={Q_POS:g} Q_PSI={Q_PSI:g} Q_U={Q_U:g} Q_V={Q_V:g} "
        f"Q_R={Q_R:g} R_DU={R_DU:g} W_OBS={W_OBS:g}",
        flush=True,
    )
    warmup_ref = detour_window(0.0, HORIZON, dt, path, plant.state[2])
    controller.solve(plant.state, warmup_ref, forecast_obstacles(movers, HORIZON, dt).reshape(-1, HORIZON))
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
        reference[index] = path.reference(index * dt, state[2])
        line[index] = _line_xy(LINE_LENGTH * index / max(steps - 1, 1))
        for obs_index, mover in enumerate(movers):
            obstacle_log[index, obs_index] = mover.position
            clearance_log[index, obs_index] = _clearance(state[0:2], mover.position, specs[obs_index]["radius"])
        window = detour_window(index * dt, HORIZON, dt, path, state[2])
        thrust = clip_thrust(
            controller.solve(state, window, forecast_obstacles(movers, HORIZON, dt).reshape(-1, HORIZON))
        )
        print_solve_deadline(controller, index * dt)
        solve_time[index] = controller.last_elapsed
        thrust_log[index] = thrust
        predicted_velocity[index] = step(state[3:6], thrust)
        if DISTURB:
            wrench, current = sea_disturbance(plant.state, plant.time)
            plant.step(thrust, wrench, current)
        else:
            plant.step(thrust)
        measured = plant.state[3:6].copy()
        measured_velocity[index] = measured
        fast_every = KONODE_FAST_EVERY if model_name == "edmd-konode" else FAST_EVERY
        if adapt and index > 0 and index % fast_every == 0:
            last_fast = adapt_once(model_name, model, state[3:6], thrust, measured, True)
        if adapt and index > 0 and index % SLOW_EVERY == 0:
            last_slow = adapt_once(model_name, model, state[3:6], thrust, measured, False)
        observe(measured, thrust)
        if index % 20 == 0 or index == steps - 1:
            error = float(np.hypot(state[0] - reference[index, 0], state[1] - reference[index, 1]))
            nearest = float(np.min(clearance_log[index]))
            message = (
                f"t={index * dt:5.1f}s  位置误差={error:6.2f} m  "
                f"最近间隙={nearest:5.2f} m  推力=({thrust[0]:7.1f}, {thrust[1]:7.1f})"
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

    position_error = np.hypot(history[:, 0] - reference[:, 0], history[:, 1] - reference[:, 1])
    rmse = float(np.sqrt(np.mean(position_error**2)))
    min_clearance = float(np.min(clearance_log))
    collisions = int(np.sum(np.min(clearance_log, axis=1) < 0.0))
    end_error = float(position_error[-1])
    velocity_error = measured_velocity - predicted_velocity
    one_step = float(np.sqrt(np.mean(np.sum(velocity_error**2, axis=1))))
    metrics = avoidance_metrics(history, dt, SPEED)
    mean_solve = float(np.mean(solve_time))
    print(
        f"绕行位置 RMSE = {rmse:.3f} m，最小间隙 = {min_clearance:.3f} m，"
        f"碰撞步数 = {collisions}，终点误差 = {end_error:.3f} m，"
        f"求解失败 {controller.failures} 次，控制周期超时 {controller.deadline_misses} 次",
        flush=True,
    )
    print(
        f"避障指标  避障航程={metrics['tl']:.2f} m  避障时间={metrics['ct']:.2f} s  "
        f"平均航速={metrics['av']:.2f} m/s  最小航速={metrics['mv']:.2f} m/s  "
        f"目标航速={metrics['tv']:.2f} m/s  航速下降={100.0 * metrics['vd']:.1f}%  "
        f"单步速度误差={one_step:.4f}  平均求解时间={mean_solve:.3f} s",
        flush=True,
    )
    print_state_error_summary(history, reference)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = "adapt" if adapt else "frozen"
    suffix = "_sea" if DISTURB else ""
    stem = f"avoid_{scene}_{model_name}_{weight_path.parent.name}_{mode}{suffix}"
    np.savez(
        OUTPUT_DIR / f"{stem}.npz",
        time=np.arange(steps) * dt,
        state=history,
        thrust=thrust_log,
        reference=reference,
        line=line,
        obstacle=obstacle_log,
        clearance=clearance_log,
        solve_time=solve_time,
        radius=np.array([item["radius"] for item in specs]),
        rmse=rmse,
        min_clearance=min_clearance,
        collisions=collisions,
        one_step=one_step,
        mean_solve=mean_solve,
        tl=metrics["tl"],
        ct=metrics["ct"],
        av=metrics["av"],
        mv=metrics["mv"],
        tv=metrics["tv"],
        vd=metrics["vd"],
        model=model_name,
        scene=scene,
        adapt=adapt,
    )
    figure_path = OUTPUT_DIR / f"{stem}.png"
    figure_title = f"{scene_text}  {model_name}"
    _save_run_figure(
        history,
        reference,
        line,
        obstacle_log,
        specs,
        thrust_log,
        dt,
        figure_title,
        rmse,
        min_clearance,
        figure_path,
    )
    return {
        "model": model_name,
        "scene": scene,
        "adapt": adapt,
        "rmse": rmse,
        "min_clearance": min_clearance,
        "collisions": collisions,
        "end_error": end_error,
        "one_step": one_step,
        "mean_solve": mean_solve,
        "tl": metrics["tl"],
        "ct": metrics["ct"],
        "av": metrics["av"],
        "mv": metrics["mv"],
        "tv": metrics["tv"],
        "vd": metrics["vd"],
        "failures": controller.failures,
        "deadline_misses": controller.deadline_misses,
        "state": history,
        "reference": reference,
        "line": line,
        "obstacle": obstacle_log,
        "clearance": clearance_log,
        "specs": specs,
        "figure": figure_path,
    }


def _ship_outline(center, heading: float, radius: float) -> np.ndarray:
    """Hull whose length matches the obstacle diameter, bow along ``heading``."""
    length = 2.0 * float(radius)
    beam = 0.34 * length
    local = np.array(
        [
            [0.50 * length, 0.0],
            [0.22 * length, 0.50 * beam],
            [-0.38 * length, 0.50 * beam],
            [-0.50 * length, 0.28 * beam],
            [-0.50 * length, -0.28 * beam],
            [-0.38 * length, -0.50 * beam],
            [0.22 * length, -0.50 * beam],
        ],
        dtype=np.float64,
    )
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    return local @ rotation.T + np.asarray(center, dtype=np.float64).reshape(2)


def _draw_obstacles(axis, specs, obstacle_log, clearance_log=None) -> None:
    drew_path = False
    drew_ship = False
    for index, item in enumerate(specs):
        radius = float(item["radius"])
        moving = np.linalg.norm(item["velocity"]) > 1e-9
        if moving:
            nearest = 0 if clearance_log is None else int(np.argmin(clearance_log[:, index]))
            center = obstacle_log[nearest, index]
            velocity = np.asarray(item["velocity"], dtype=np.float64).reshape(2)
            heading = float(np.arctan2(velocity[1], velocity[0]))
            axis.plot(
                obstacle_log[:, index, 0],
                obstacle_log[:, index, 1],
                color="black",
                linewidth=1.1,
                linestyle="--",
                label="obstacle path" if not drew_path else None,
                zorder=3,
            )
            axis.add_patch(
                Polygon(
                    _ship_outline(center, heading, radius),
                    closed=True,
                    facecolor="white",
                    edgecolor="black",
                    linewidth=1.3,
                    label="obstacle ship" if not drew_ship else None,
                    zorder=4,
                )
            )
            drew_path = True
            drew_ship = True
        else:
            center = obstacle_log[0, index]
            axis.add_patch(plt.Circle(center, radius, color="0.35", fill=False, linewidth=1.4))
        axis.add_patch(
            plt.Circle(center, safe_radius(radius), color="0.35", fill=False, linestyle="--", linewidth=0.8)
        )


def _save_run_figure(
    history, reference, line, obstacle_log, specs, thrust_log, dt, title, rmse, min_clearance, path: Path
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
    axes[0].plot(line[:, 0], line[:, 1], color="0.6", linewidth=1.2, label="nominal line")
    axes[0].plot(reference[:, 0], reference[:, 1], color="black", linewidth=1.6, label="bypass reference")
    axes[0].plot(history[:, 0], history[:, 1], color="#c0392b", linewidth=1.4, label="ship")
    clearance = np.zeros((len(history), len(specs)))
    for index in range(len(specs)):
        for step in range(len(history)):
            clearance[step, index] = _clearance(history[step, 0:2], obstacle_log[step, index], specs[index]["radius"])
    _draw_obstacles(axes[0], specs, obstacle_log, clearance)
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title(
        f"{title}\nRMSE {rmse:.2f} m, min clearance {min_clearance:.2f} m",
        fontfamily=CJK_FAMILY,
    )
    time_axis = np.arange(len(history)) * dt
    axes[1].plot(time_axis, thrust_log[:, 0], label="port")
    axes[1].plot(time_axis, thrust_log[:, 1], label="starboard")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("thrust (N)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"避障图: {path}", flush=True)


def save_comparison(results: list[dict], scene: str) -> None:
    figure, axis = plt.subplots(figsize=(7.6, 6.8))
    axis.plot(results[0]["line"][:, 0], results[0]["line"][:, 1], color="0.6", linewidth=1.2, label="nominal line")
    axis.plot(
        results[0]["reference"][:, 0],
        results[0]["reference"][:, 1],
        color="black",
        linewidth=2.0,
        label="bypass reference",
    )
    _draw_obstacles(axis, results[0]["specs"], results[0]["obstacle"], results[0]["clearance"])
    for result, case in zip(results, COMPARE_CASES):
        axis.plot(
            result["state"][:, 0],
            result["state"][:, 1],
            color=case[3],
            linewidth=1.3,
            label=f"{case[2]}  clear {result['min_clearance']:.2f} m",
        )
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_title(f"{scene} obstacle avoidance" + ("_sea" if DISTURB else ""))
    figure.tight_layout()
    path = OUTPUT_DIR / f"compare_{scene}_avoid{'_sea' if DISTURB else ''}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"对比图: {path}", flush=True)

    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    labels = [case[2] for case in COMPARE_CASES]
    values = [result["min_clearance"] for result in results]
    colors = [case[3] for case in COMPARE_CASES]
    axis.bar(labels, values, color=colors)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("minimum clearance (m)")
    axis.set_title(f"{scene} obstacle clearance" + ("_sea" if DISTURB else ""))
    axis.grid(True, axis="y", alpha=0.3)
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    bar_path = OUTPUT_DIR / f"compare_{scene}_clearance{'_sea' if DISTURB else ''}.png"
    figure.savefig(bar_path, dpi=150)
    plt.close(figure)
    print(f"间隙对比图: {bar_path}", flush=True)

    figure, axes = plt.subplots(2, 4, figsize=(16.4, 7.6))
    labels = [case[2] for case in COMPARE_CASES]
    colors = [case[3] for case in COMPARE_CASES]
    panels = (
        ("避障航程 (m)", [result["tl"] for result in results]),
        ("避障时间 (s)", [result["ct"] for result in results]),
        ("平均航速 (m/s)", [result["av"] for result in results]),
        ("最小航速 (m/s)", [result["mv"] for result in results]),
        ("航速下降 (%)", [result["vd"] * 100.0 for result in results]),
        ("单步速度误差 (m/s)", [result["one_step"] for result in results]),
        ("平均求解时间 (s)", [result["mean_solve"] for result in results]),
        ("最小间隙 (m)", [result["min_clearance"] for result in results]),
    )
    for axis, (title, values) in zip(axes.ravel(), panels):
        axis.bar(labels, values, color=colors)
        axis.set_title(title, fontfamily=CJK_FAMILY)
        axis.grid(True, axis="y", alpha=0.3)
        axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    metric_path = OUTPUT_DIR / f"compare_{scene}_metrics{'_sea' if DISTURB else ''}.png"
    figure.savefig(metric_path, dpi=150)
    plt.close(figure)
    print(f"指标对比图: {metric_path}", flush=True)


def run_scene(scene: str) -> list[dict]:
    results = []
    rows = []
    for index, (model_name, adapt, label, _color) in enumerate(COMPARE_CASES, start=1):
        print(f"\n===== {scene}  {index}/{len(COMPARE_CASES)}  {label} =====", flush=True)
        result = run(model_name, adapt, scene)
        result["label"] = label
        results.append(result)
        rows.append(
            {
                "scene": scene,
                "model": model_name,
                "adapt": adapt,
                "label": label,
                "rmse": result["rmse"],
                "min_clearance": result["min_clearance"],
                "collisions": result["collisions"],
                "end_error": result["end_error"],
                "tl": result["tl"],
                "ct": result["ct"],
                "av": result["av"],
                "mv": result["mv"],
                "tv": result["tv"],
                "vd": result["vd"],
                "one_step": result["one_step"],
                "mean_solve": result["mean_solve"],
                "failures": result["failures"],
                "deadline_misses": result["deadline_misses"],
            }
        )
    save_comparison(results, scene)
    table_path = OUTPUT_DIR / f"compare_{scene}_avoid{'_sea' if DISTURB else ''}.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"避障表: {table_path}", flush=True)
    print(f"{scene} 避障对比", flush=True)
    for row in rows:
        print(
            f"  {row['label']:<14s}  避障航程 {row['tl']:.2f} m  避障时间 {row['ct']:.2f} s  "
            f"平均航速 {row['av']:.2f}  最小航速 {row['mv']:.2f}  航速下降 {100.0 * row['vd']:.1f}%  "
            f"间隙 {row['min_clearance']:.3f} m  碰撞 {row['collisions']}  "
            f"单步 {row['one_step']:.4f}  求解 {row['mean_solve']:.3f} s",
            flush=True,
        )
    return rows


def run_comparison() -> None:
    rows = []
    for scene in SCENE_CHOICES:
        rows.extend(run_scene(scene))
    table_path = OUTPUT_DIR / f"compare_avoid{'_sea' if DISTURB else ''}.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"总表: {table_path}", flush=True)


def main() -> None:
    if COMPARE_ALL:
        run_comparison()
        return
    if MODEL not in MODEL_CHOICES:
        raise SystemExit(f"MODEL 只能是 {', '.join(MODEL_CHOICES)}，当前是 {MODEL}")
    if SCENE not in SCENE_CHOICES:
        raise SystemExit(f"SCENE 只能是 {', '.join(SCENE_CHOICES)}，当前是 {SCENE}")
    adapt = ADAPT and MODEL in ADAPTIVE_MODELS
    if ADAPT and MODEL not in ADAPTIVE_MODELS:
        raise SystemExit("在线残差更新只用于 edmd-t2s 和 edmd-konode。")
    run(MODEL, adapt, SCENE)


if __name__ == "__main__":
    main()
