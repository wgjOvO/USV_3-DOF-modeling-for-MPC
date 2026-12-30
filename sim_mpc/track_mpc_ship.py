"""Closed-loop tracking on the MPC ship.

The plant is always :class:`mpc_ship_plant.MpcShip`. The default
controller predicts with the same discrete model. A trained one-step model
replaces only that velocity map:

    def learned_step(velocity, thrust):
        # velocity is (u, v, r), thrust is (T_port, T_stbd)
        prediction = model.simulate(
            initial_control=np.zeros((1, 2)),
            initial_state=np.asarray(velocity, dtype=np.float64).reshape(1, 3),
            control=np.asarray(thrust, dtype=np.float64).reshape(1, 2),
        )
        return np.asarray(prediction[-1], dtype=np.float64)

    run_tracking(step_fn=learned_step, traj="circle")

``step_fn`` must use the velocity argument. Pose is still integrated with
the maneuvering kinematics: velocity first, then heading, then position.
Windowed networks can close over the measured history, but the newest
velocity in that window has to be the argument, because the solver also
calls the function at predicted future velocities.

Run from the repository root:

    python sim_mpc/track_mpc_ship.py --traj circle
    python sim_mpc/track_mpc_ship.py --predictor onestep --traj circle
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import casadi as ca
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mpc_ship_plant import (
    DT,
    HORIZON,
    M_R,
    M_U,
    THRUST_MAX,
    THRUST_MIN,
    MpcShip,
    casadi_step,
    clip_thrust,
    step_state,
    step_velocity,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "mpc_ship_data" / "closed_loop"

# 锚定线性化之后，海况下要把船拉回航迹，位置权重用 24。
Q_POS = 24.0
Q_PSI = 6.0
Q_U = 1.0
Q_V = 1.0
Q_R = 20.0
R_THRUST = 1e-5
R_DU = 2e-5
# 正方形出弯后，艏向权重偏低时船会为了拉回位置而左右摆。
# 圆和直线仍用上面的艏向和艏摇权重。
SQUARE_Q_PSI = 12.0
SQUARE_Q_R = 30.0

CIRCLE_RADIUS = 20.0
# 1.5 m/s、半径 20 m 的左转稳态：船头比航迹方向超前约 0.195 rad，横荡速度约 -0.29 m/s。
CIRCLE_SIDESLIP = 0.195
SQUARE_SIDE = 40.0
# 圆角半径。1.5 m/s、半径 8 m 时，船稳定转弯的艏向比航迹方向超前约 0.37 rad。
SQUARE_TURN_RADIUS = 8.0
SQUARE_TURN_SIDESLIP = 0.37
SQUARE_TURN_RAMP = 1.5
# 两个半径 18 m 的圆相切成八字。1.5 m/s 时艏摇约 0.083 rad/s，和圆轨迹接近。
FIGURE8_RADIUS = 18.0
FIGURE8_SIDESLIP = 0.195
TARGET_SPEED = 1.5


def _solver_options():
    return {
        "ipopt.print_level": 0,
        "print_time": 0,
        "ipopt.sb": "yes",
        "ipopt.max_iter": 100,
        "ipopt.tol": 1e-3,
        "ipopt.acceptable_tol": 1e-2,
        "ipopt.acceptable_iter": 4,
        "ipopt.max_cpu_time": 2.0,
    }


def as_velocity(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(3)


def _square_lap_time(speed: float) -> float:
    straight = SQUARE_SIDE - 2.0 * SQUARE_TURN_RADIUS
    return (4.0 * straight + 2.0 * np.pi * SQUARE_TURN_RADIUS) / float(speed)


def _square_reference(time, speed):
    """Rounded square: four straights and four quarter turns.

    ``SQUARE_SIDE`` is the outer side length. Each corner is a quarter circle
    of radius ``SQUARE_TURN_RADIUS``. Heading and yaw rate stay continuous.
    """
    speed = float(speed)
    radius = SQUARE_TURN_RADIUS
    straight = SQUARE_SIDE - 2.0 * radius
    if straight <= 0.0:
        raise ValueError("正方形边长必须大于两倍圆角半径")
    t_straight = straight / speed
    t_turn = 0.5 * np.pi * radius / speed
    phase = float(time) % (4.0 * (t_straight + t_turn))
    yaw_rate = speed / radius

    def arc(center_x, center_y, angle, angle_rate):
        x = center_x + radius * np.cos(angle)
        y = center_y + radius * np.sin(angle)
        x_dot = -radius * np.sin(angle) * angle_rate
        y_dot = radius * np.cos(angle) * angle_rate
        x_ddot = -radius * np.cos(angle) * angle_rate**2
        y_ddot = -radius * np.sin(angle) * angle_rate**2
        return x, y, x_dot, y_dot, x_ddot, y_ddot

    # 外边长为 SQUARE_SIDE。第一边从 (R, 0) 沿 +x，随后正向艏摇。
    if phase < t_straight:
        return radius + speed * phase, 0.0, speed, 0.0, 0.0, 0.0
    phase -= t_straight
    if phase < t_turn:
        return arc(radius + straight, radius, -0.5 * np.pi + yaw_rate * phase, yaw_rate)
    phase -= t_turn
    if phase < t_straight:
        return SQUARE_SIDE, radius + speed * phase, 0.0, speed, 0.0, 0.0
    phase -= t_straight
    if phase < t_turn:
        return arc(radius + straight, radius + straight, yaw_rate * phase, yaw_rate)
    phase -= t_turn
    if phase < t_straight:
        return radius + straight - speed * phase, SQUARE_SIDE, -speed, 0.0, 0.0, 0.0
    phase -= t_straight
    if phase < t_turn:
        return arc(radius, radius + straight, 0.5 * np.pi + yaw_rate * phase, yaw_rate)
    phase -= t_turn
    if phase < t_straight:
        return 0.0, radius + straight - speed * phase, 0.0, -speed, 0.0, 0.0
    phase -= t_straight
    return arc(radius, radius, np.pi + yaw_rate * phase, yaw_rate)


def figure8_length() -> float:
    """Path length of one figure-8 lap, in metres."""
    return 4.0 * np.pi * FIGURE8_RADIUS


def _figure8_reference(time, speed):
    """Two tangent circles, traversed at a constant path speed.

    The right circle is counter-clockwise and the left circle is clockwise,
    so the path crosses the origin with a continuous tangent.
    """
    radius = FIGURE8_RADIUS
    speed = float(speed)
    omega = speed / radius
    half = 2.0 * np.pi * radius / speed
    phase = float(time) % (2.0 * half)
    if phase < half:
        theta = np.pi + omega * phase
        direction = 1.0
        center = radius
    else:
        theta = -omega * (phase - half)
        direction = -1.0
        center = -radius
    x = center + radius * np.cos(theta)
    y = radius * np.sin(theta)
    theta_dot = direction * omega
    x_dot = -radius * np.sin(theta) * theta_dot
    y_dot = radius * np.cos(theta) * theta_dot
    x_ddot = -radius * np.cos(theta) * omega**2
    y_ddot = -radius * np.sin(theta) * omega**2
    return x, y, x_dot, y_dot, x_ddot, y_ddot


def get_reference(time, traj, speed):
    """Return ``x, y, x_dot, y_dot, x_ddot, y_ddot`` in the maneuvering frame."""
    time = float(time)
    speed = float(speed)
    if traj == "circle":
        omega = speed / CIRCLE_RADIUS
        x = CIRCLE_RADIUS * np.sin(omega * time)
        y = CIRCLE_RADIUS - CIRCLE_RADIUS * np.cos(omega * time)
        x_dot = CIRCLE_RADIUS * omega * np.cos(omega * time)
        y_dot = CIRCLE_RADIUS * omega * np.sin(omega * time)
        x_ddot = -CIRCLE_RADIUS * omega**2 * np.sin(omega * time)
        y_ddot = CIRCLE_RADIUS * omega**2 * np.cos(omega * time)
    elif traj == "line":
        angle = np.pi / 4.0
        x = speed * np.cos(angle) * time
        y = speed * np.sin(angle) * time
        x_dot = speed * np.cos(angle)
        y_dot = speed * np.sin(angle)
        x_ddot, y_ddot = 0.0, 0.0
    elif traj == "square":
        return _square_reference(time, speed)
    elif traj == "figure8":
        return _figure8_reference(time, speed)
    else:
        raise ValueError("traj 只能是 circle, line, square, figure8")
    return x, y, x_dot, y_dot, x_ddot, y_ddot


def _square_turn_blend(time, speed):
    """Sideslip blend and its time derivative on a rounded-square turn."""
    straight = SQUARE_SIDE - 2.0 * SQUARE_TURN_RADIUS
    t_straight = straight / float(speed)
    t_turn = 0.5 * np.pi * SQUARE_TURN_RADIUS / float(speed)
    ramp = min(SQUARE_TURN_RAMP, 0.4 * t_turn)
    phase = float(time) % (4.0 * (t_straight + t_turn))
    for _edge in range(4):
        if phase < t_straight:
            return 0.0, 0.0
        phase -= t_straight
        if phase < t_turn:
            if phase < ramp:
                return phase / ramp, 1.0 / ramp
            if phase > t_turn - ramp:
                return (t_turn - phase) / ramp, -1.0 / ramp
            return 1.0, 0.0
        phase -= t_turn
    return 0.0, 0.0


def reference_state(time, traj, speed, psi_hint):
    """Reference ``x, y, psi, u, v, r`` at one time.

    On a circle, a figure-8 and a square turn the bow leads the path, and the
    body velocity includes the sideslip measured for this boat at 1.5 m/s.
    """
    x, y, x_dot, y_dot, x_ddot, y_ddot = get_reference(time, traj, speed)
    course, surge, sway, yaw_rate = _body_reference(x_dot, y_dot, x_ddot, y_ddot, psi_hint)
    if traj == "circle":
        return _sideslip_reference(x, y, course, yaw_rate, x_dot, y_dot, CIRCLE_SIDESLIP, psi_hint)
    if traj == "figure8":
        beta = FIGURE8_SIDESLIP if yaw_rate >= 0.0 else -FIGURE8_SIDESLIP
        return _sideslip_reference(x, y, course, yaw_rate, x_dot, y_dot, beta, psi_hint)
    if traj != "square":
        return x, y, course, surge, sway, yaw_rate
    blend, blend_rate = _square_turn_blend(time, speed)
    beta = SQUARE_TURN_SIDESLIP * blend
    return _sideslip_reference(
        x, y, course, yaw_rate + SQUARE_TURN_SIDESLIP * blend_rate, x_dot, y_dot, beta, psi_hint
    )


def _sideslip_reference(x, y, course, yaw_rate, x_dot, y_dot, beta, psi_hint):
    """Heading leads the path by ``beta``, with body velocity along that heading."""
    psi = course + beta
    psi = psi - 2.0 * np.pi * np.round((psi - psi_hint) / (2.0 * np.pi))
    path_speed = float(np.hypot(x_dot, y_dot))
    surge = path_speed * np.cos(beta)
    sway = -path_speed * np.sin(beta)
    return x, y, psi, surge, sway, yaw_rate


def _body_reference(x_dot, y_dot, x_ddot, y_ddot, psi_hint):
    psi = np.arctan2(y_dot, x_dot)
    psi = psi - 2.0 * np.pi * np.round((psi - psi_hint) / (2.0 * np.pi))
    speed_sq = x_dot**2 + y_dot**2
    yaw_rate = (x_dot * y_ddot - y_dot * x_ddot) / speed_sq if speed_sq > 1e-8 else 0.0
    surge = x_dot * np.cos(psi) + y_dot * np.sin(psi)
    sway = -x_dot * np.sin(psi) + y_dot * np.cos(psi)
    return psi, surge, sway, yaw_rate


def reference_window(t0, horizon, dt, traj, speed, psi_now):
    """Reference at the end of each predicted step, shape ``(6, horizon)``."""
    ref = np.zeros((6, horizon), dtype=np.float64)
    psi_hint = float(psi_now)
    for stage in range(horizon):
        x, y, psi, surge, sway, yaw_rate = reference_state(
            t0 + (stage + 1) * dt, traj, speed, psi_hint
        )
        psi_hint = psi
        ref[:, stage] = (x, y, psi, surge, sway, yaw_rate)
    return ref


def initial_state(traj, speed) -> np.ndarray:
    return np.array(reference_state(0.0, traj, speed, 0.0), dtype=np.float64)


def _period(traj, speed, dt):
    if traj == "circle":
        duration = 2.0 * np.pi * CIRCLE_RADIUS / speed
    elif traj == "square":
        duration = _square_lap_time(speed)
    elif traj == "figure8":
        duration = figure8_length() / speed
    else:
        duration = 40.0
    return int(np.ceil(duration / dt - 1e-9))


def _steady_surge(speed):
    total = 100.0 * speed + 150.0 * abs(speed) * speed
    each = float(np.clip(total / 2.0, THRUST_MIN, THRUST_MAX))
    return np.full(2, each, dtype=np.float64)


def use_tracking_weights(traj):
    """Select heading and yaw-rate weights before the MPC problem is built.

    The same trajectory uses the same weights for every model.
    """
    global Q_PSI, Q_R
    if traj == "square":
        Q_PSI = SQUARE_Q_PSI
        Q_R = SQUARE_Q_R
    else:
        Q_PSI = 6.0
        Q_R = 20.0


def _stage_cost(predicted, thrust, ref_k):
    x, y, psi = predicted[0], predicted[1], predicted[2]
    u, v, r = predicted[3], predicted[4], predicted[5]
    heading = ca.atan2(ca.sin(psi - ref_k[2]), ca.cos(psi - ref_k[2]))
    cost = Q_POS * ((x - ref_k[0]) ** 2 + (y - ref_k[1]) ** 2)
    cost += Q_PSI * heading**2 + Q_U * (u - ref_k[3]) ** 2
    cost += Q_V * (v - ref_k[4]) ** 2 + Q_R * (r - ref_k[5]) ** 2
    cost += R_THRUST * ca.sumsqr(thrust)
    return cost


def _rate_cost(thrust, previous):
    return R_DU * ca.sumsqr(thrust - previous)


def _failure_text(error: Exception) -> str:
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[-1] if lines else error.__class__.__name__


def _is_solver_timeout(reason: str) -> bool:
    text = reason.lower()
    return "maximum_cputime" in text or "cpu time" in text or "max_cpu_time" in text


STATE_NAMES = ("x", "y", "psi", "u", "v", "r")
STATE_UNITS = ("m", "m", "rad", "m/s", "m/s", "rad/s")
STATE_ERROR_LABELS = (
    "x error (m)",
    "y error (m)",
    "psi error (rad)",
    "u error (m/s)",
    "v error (m/s)",
    "r error (rad/s)",
)


def state_error(state, reference):
    """State minus reference. Heading error is wrapped to [-pi, pi]."""
    error = np.asarray(state, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    error = np.array(error, dtype=np.float64, copy=True)
    error[..., 2] = np.arctan2(np.sin(error[..., 2]), np.cos(error[..., 2]))
    return error


def format_state_error(error) -> str:
    error = np.asarray(error, dtype=np.float64).reshape(6)
    return (
        f"x={error[0]:+7.3f} m  y={error[1]:+7.3f} m  psi={error[2]:+7.3f} rad  "
        f"u={error[3]:+7.3f} m/s  v={error[4]:+7.3f} m/s  r={error[5]:+7.3f} rad/s"
    )


def print_state_error_summary(history, reference) -> np.ndarray:
    """Print RMSE and peak absolute error of x, y, psi, u, v and r."""
    error = state_error(history, reference)
    rmse = np.sqrt(np.mean(error**2, axis=0))
    peak = np.max(np.abs(error), axis=0)
    print(
        "状态 RMSE  "
        + "  ".join(
            f"{name}={value:.3f} {unit}"
            for name, value, unit in zip(STATE_NAMES, rmse, STATE_UNITS)
        ),
        flush=True,
    )
    print(
        "状态最大误差  "
        + "  ".join(
            f"{name}={value:.3f} {unit}"
            for name, value, unit in zip(STATE_NAMES, peak, STATE_UNITS)
        ),
        flush=True,
    )
    return error


def print_solve_deadline(controller, sim_time: float) -> None:
    """Print a missed control deadline or a solver failure at this step."""
    if controller.last_failure is not None:
        kind = "求解器超时" if _is_solver_timeout(controller.last_failure) else "求解失败"
        print(
            f"t={sim_time:5.1f}s  {kind}: {controller.last_failure}  "
            f"用时 {controller.last_elapsed:.3f} s",
            flush=True,
        )
    if controller.last_elapsed > controller.dt:
        print(
            f"t={sim_time:5.1f}s  控制周期超时: 本步计算 {controller.last_elapsed:.3f} s，"
            f"周期 {controller.dt:.3f} s，线性化 {controller.last_linearize:.3f} s，"
            f"Ipopt {controller.last_ipopt:.3f} s",
            flush=True,
        )


class AnalyticMpc:
    """Multiple shooting on the same discrete map the plant integrates."""

    def __init__(self, horizon: int = HORIZON, dt: float = DT):
        self.N = int(horizon)
        self.dt = float(dt)
        opti = ca.Opti()
        self.opti = opti
        self.X = opti.variable(6, self.N + 1)
        self.U = opti.variable(2, self.N)
        self.X0 = opti.parameter(6)
        self.Ref = opti.parameter(6, self.N)
        self.U_prev = opti.parameter(2)
        cost = 0
        opti.subject_to(self.X[:, 0] == self.X0)
        opti.subject_to(opti.bounded(THRUST_MIN, self.U, THRUST_MAX))
        for stage in range(self.N):
            nxt = casadi_step(self.X[:, stage], self.U[:, stage], self.dt)
            opti.subject_to(self.X[:, stage + 1] == nxt)
            previous = self.U_prev if stage == 0 else self.U[:, stage - 1]
            cost += _stage_cost(nxt, self.U[:, stage], self.Ref[:, stage])
            cost += _rate_cost(self.U[:, stage], previous)
        opti.minimize(cost)
        opti.solver("ipopt", _solver_options())
        self.last_seq = np.zeros((2, self.N), dtype=np.float64)
        self.failures = 0
        self.deadline_misses = 0
        self.last_elapsed = 0.0
        self.last_linearize = 0.0
        self.last_ipopt = 0.0
        self.last_failure = None

    def solve(self, state, ref) -> np.ndarray:
        started = time.perf_counter()
        state = np.asarray(state, dtype=np.float64).reshape(6)
        if np.all(self.last_seq == 0.0):
            guess = np.repeat(_steady_surge(state[3]).reshape(2, 1), self.N, axis=1)
        else:
            guess = np.hstack((self.last_seq[:, 1:], self.last_seq[:, -1:]))
        guess = np.clip(guess, THRUST_MIN, THRUST_MAX)
        predicted = np.zeros((6, self.N + 1), dtype=np.float64)
        predicted[:, 0] = state
        running = state.copy()
        for stage in range(self.N):
            running = step_state(running, guess[:, stage], self.dt)
            predicted[:, stage + 1] = running
        applied = self.last_seq[:, 0] if np.any(self.last_seq) else guess[:, 0]
        self.opti.set_value(self.X0, state)
        self.opti.set_value(self.Ref, ref)
        self.opti.set_value(self.U_prev, applied)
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


def _difference_offsets(value, step, lower, upper):
    backward = step
    forward = step
    if value - backward < lower:
        backward = 0.0
        forward = min(step, upper - value)
    elif value + forward > upper:
        forward = 0.0
        backward = min(step, value - lower)
    if backward == 0.0 and forward == 0.0:
        forward = min(step, max(upper - value, 0.0))
    return backward, forward


def _difference_probes(velocity, thrust):
    """Operating point plus the central-difference probes used by ``linearize``."""
    velocity = as_velocity(velocity)
    thrust = clip_thrust(thrust)
    state_step = 1e-5
    thrust_step = 5.0
    velocities = [velocity.copy()]
    thrusts = [thrust.copy()]
    spans = []
    for index in range(3):
        delta = np.zeros(3)
        delta[index] = state_step
        velocities.extend((velocity + delta, velocity - delta))
        thrusts.extend((thrust.copy(), thrust.copy()))
    for index in range(2):
        backward, forward = _difference_offsets(thrust[index], thrust_step, THRUST_MIN, THRUST_MAX)
        plus_thrust = thrust.copy()
        minus_thrust = thrust.copy()
        plus_thrust[index] += forward
        minus_thrust[index] -= backward
        velocities.extend((velocity.copy(), velocity.copy()))
        thrusts.extend((plus_thrust, minus_thrust))
        spans.append(forward + backward)
    return velocity, thrust, np.stack(velocities), np.stack(thrusts), spans


def _affine_from_predictions(predicted, velocity, thrust, spans):
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 3)
    if predicted.shape[0] != 11:
        raise ValueError(f"linearization expected 11 predictions, got {predicted.shape[0]}")
    origin = predicted[0]
    jacobian_v = np.zeros((3, 3), dtype=np.float64)
    jacobian_u = np.zeros((3, 2), dtype=np.float64)
    for index in range(3):
        plus = predicted[1 + 2 * index]
        minus = predicted[2 + 2 * index]
        jacobian_v[:, index] = (plus - minus) / (2.0 * 1e-5)
    for index in range(2):
        plus = predicted[7 + 2 * index]
        minus = predicted[8 + 2 * index]
        jacobian_u[:, index] = (plus - minus) / spans[index]
    affine = origin - jacobian_v @ velocity - jacobian_u @ thrust
    return jacobian_v, jacobian_u, affine, origin


def linearize_stage(step_fn, velocity, thrust, batch_fn=None):
    """Linearize one stage and return the next velocity at the operating point.

    ``batch_fn(velocities, thrusts)`` evaluates the same one-step map on a
    batch. The 11 probes of one stage then share a single forward pass.
    """
    velocity, thrust, velocities, thrusts, spans = _difference_probes(velocity, thrust)
    if batch_fn is None:
        predicted = np.stack([as_velocity(step_fn(item_v, item_u)) for item_v, item_u in zip(velocities, thrusts)])
    else:
        predicted = batch_fn(velocities, thrusts)
    return _affine_from_predictions(predicted, velocity, thrust, spans)


def linearize(step_fn, velocity, thrust, batch_fn=None):
    """Affine map ``A v + B u + c`` of a one-step velocity model."""
    jacobian_v, jacobian_u, affine, _origin = linearize_stage(step_fn, velocity, thrust, batch_fn)
    return jacobian_v, jacobian_u, affine


def rollout_points(batch_fn, velocity, guess):
    """Operating velocities along ``guess``. Each step uses the batched one-step map."""
    points = [as_velocity(velocity)]
    current = points[0].copy()
    for stage in range(guess.shape[1] - 1):
        predicted = np.asarray(
            batch_fn(current.reshape(1, 3), guess[:, stage].reshape(1, 2)),
            dtype=np.float64,
        ).reshape(-1, 3)
        current = predicted[0].copy()
        points.append(current.copy())
    return points


def shift_points(batch_fn, velocity, previous_points, previous_guess):
    """Move the previous operating points forward by one control step.

    Stage 0 uses the newly measured velocity. Later stages keep the previous
    horizon shifted by one step, then move by the velocity innovation
    ``measured - previous_points[1]``. The last stage is the previous final
    operating point advanced by the previous final guess, then moved by the
    same innovation. Later linearization points therefore stay near the
    measured velocity.
    """
    if len(previous_points) == 1:
        return [as_velocity(velocity)]
    tail = np.asarray(
        batch_fn(previous_points[-1].reshape(1, 3), previous_guess[:, -1].reshape(1, 2)),
        dtype=np.float64,
    ).reshape(3)
    measured = as_velocity(velocity)
    innovation = measured - np.asarray(previous_points[1], dtype=np.float64).reshape(3)
    points = [measured]
    points.extend(
        np.asarray(point, dtype=np.float64).reshape(3) + innovation for point in previous_points[2:]
    )
    points.append(tail + innovation)
    return points


def linearize_points(batch_fn, points, guess):
    """Linearize every horizon stage in one batched forward pass."""
    velocities = []
    thrusts = []
    spans = []
    clipped = []
    for stage, point in enumerate(points):
        item_v, item_u, probe_v, probe_u, stage_spans = _difference_probes(point, guess[:, stage])
        velocities.append(probe_v)
        thrusts.append(probe_u)
        spans.append(stage_spans)
        clipped.append((item_v, item_u))
    predicted = np.asarray(batch_fn(np.vstack(velocities), np.vstack(thrusts)), dtype=np.float64).reshape(-1, 3)
    packed = []
    for stage in range(len(points)):
        block = predicted[stage * 11 : (stage + 1) * 11]
        packed.append(_affine_from_predictions(block, clipped[stage][0], clipped[stage][1], spans[stage]))
    return packed


def check_linearization() -> None:
    """Thrust enters the discrete model linearly; the finite difference must recover it."""
    velocity = np.array([1.0, 0.2, 0.1])
    thrust = np.array([200.0, 100.0])
    jacobian_v, jacobian_u, affine = linearize(step_velocity, velocity, thrust)
    origin = step_velocity(velocity, thrust)
    if not np.allclose(jacobian_v @ velocity + jacobian_u @ thrust + affine, origin, atol=1e-8):
        raise AssertionError("linearization missed the operating point")
    expected_input = np.array(
        [
            [DT / M_U, DT / M_U],
            [0.0, 0.0],
            [DT / M_R * 1.25, -DT / M_R * 1.25],
        ]
    )
    if not np.allclose(jacobian_u, expected_input, atol=1e-8):
        raise AssertionError(f"thrust Jacobian\n{jacobian_u}\n{expected_input}")
    # u > 0, so d(|u|u)/du = 2u. du+/du = 1 + dt/M_u * (-100 - 300 u)
    expected_uu = 1.0 + DT / M_U * (-100.0 - 300.0 * velocity[0])
    expected_vu = DT / 400.0 * (-380.0 * velocity[2])
    if not np.allclose(jacobian_v[0, 0], expected_uu, atol=1e-6):
        raise AssertionError(f"du+/du = {jacobian_v[0, 0]}, expected {expected_uu}")
    if not np.allclose(jacobian_v[1, 0], expected_vu, atol=1e-6):
        raise AssertionError(f"dv+/du = {jacobian_v[1, 0]}, expected {expected_vu}")


class OneStepMpc:
    """Tracking MPC whose velocity prediction is any one-step callable.

    The callable is linearized along the previous thrust plan. Pose uses the
    same updated-heading kinematics as the plant, so a learned model only has
    to return the next ``u, v, r``.

    With ``batch_fn``, the first solve rolls the guess to get every operating
    velocity and linearizes all stages in one batch. Later solves shift those
    operating points forward by one step and anchor them to the measured
    velocity, so the horizon stays one batch.
    """

    def __init__(self, step_fn, horizon: int = HORIZON, dt: float = DT, batch_fn=None):
        self.step_fn = step_fn
        self.batch_fn = batch_fn
        self.N = int(horizon)
        self.dt = float(dt)
        opti = ca.Opti()
        self.opti = opti
        self.X = opti.variable(6, self.N + 1)
        self.U = opti.variable(2, self.N)
        self.X0 = opti.parameter(6)
        self.Ref = opti.parameter(6, self.N)
        self.U_prev = opti.parameter(2)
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
            cost += _stage_cost(
                ca.vertcat(x_next, y_next, psi_next, velocity_next),
                thrust,
                self.Ref[:, stage],
            )
            cost += _rate_cost(thrust, previous)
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

    def solve(self, state, ref) -> np.ndarray:
        started = time.perf_counter()
        state = np.asarray(state, dtype=np.float64).reshape(6)
        if np.all(self.last_seq == 0.0):
            guess = np.repeat(_steady_surge(max(state[3], 0.5)).reshape(2, 1), self.N, axis=1)
        else:
            guess = np.hstack((self.last_seq[:, 1:], self.last_seq[:, -1:]))
        guess = np.clip(guess, THRUST_MIN, THRUST_MAX)
        if self.batch_fn is None:
            velocity = state[3:6].copy()
            for stage in range(self.N):
                jacobian_v, jacobian_u, affine, velocity = linearize_stage(
                    self.step_fn, velocity, guess[:, stage], None
                )
                self.opti.set_value(self.A[stage], jacobian_v)
                self.opti.set_value(self.B[stage], jacobian_u)
                self.opti.set_value(self.c[stage], affine)
                velocity = as_velocity(velocity)
        else:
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
        self.opti.set_value(self.X0, state)
        self.opti.set_value(self.Ref, ref)
        previous = self.last_seq[:, 0] if np.any(self.last_seq) else guess[:, 0]
        self.opti.set_value(self.U_prev, previous)
        self.opti.set_initial(self.U, guess)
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


def run_tracking(
    traj: str = "circle",
    step_fn=None,
    steps: int | None = None,
    speed: float = TARGET_SPEED,
    dt: float = DT,
    horizon: int = HORIZON,
    save: bool = True,
    force=None,
    current=None,
    wrench_fn=None,
    mass_scale: float = 1.0,
    drag_scale: float = 1.0,
) -> dict:
    """Track ``traj`` with the analytic ship. ``step_fn`` replaces the predictor."""
    if steps is None:
        steps = _period(traj, speed, dt)
    use_tracking_weights(traj)
    plant = MpcShip(
        dt=dt,
        state=initial_state(traj, speed),
        mass_scale=mass_scale,
        drag_scale=drag_scale,
    )
    if step_fn is None:
        controller = AnalyticMpc(horizon, dt)
        name = "analytic"
    else:
        controller = OneStepMpc(step_fn, horizon, dt)
        name = "onestep" if step_fn is step_velocity else getattr(step_fn, "__name__", "onestep")
    history = np.zeros((steps, 6), dtype=np.float64)
    reference = np.zeros((steps, 6), dtype=np.float64)
    thrust_log = np.zeros((steps, 2), dtype=np.float64)
    for index in range(steps):
        state = plant.state.copy()
        history[index] = state
        x, y, psi, surge, sway, yaw_rate = reference_state(index * dt, traj, speed, state[2])
        reference[index] = (x, y, psi, surge, sway, yaw_rate)
        window = reference_window(index * dt, horizon, dt, traj, speed, state[2])
        thrust = clip_thrust(controller.solve(state, window))
        print_solve_deadline(controller, index * dt)
        thrust_log[index] = thrust
        if wrench_fn is None:
            plant.step(thrust, force, current)
        else:
            wrench, current_now = wrench_fn(plant.state, plant.time)
            plant.step(thrust, wrench, current_now)
        if index % 20 == 0 or index == steps - 1:
            error = float(np.hypot(state[0] - x, state[1] - y))
            print(
                f"t={index * dt:5.1f}s  位置误差={error:6.2f} m  "
                f"推力=({thrust[0]:7.1f}, {thrust[1]:7.1f})",
                flush=True,
            )
            print(f"         状态误差  {format_state_error(state_error(state, reference[index]))}", flush=True)
    error = np.hypot(history[:, 0] - reference[:, 0], history[:, 1] - reference[:, 1])
    rmse = float(np.sqrt(np.mean(error**2)))
    print(
        f"位置 RMSE = {rmse:.3f} m，求解失败 {controller.failures} 次，"
        f"控制周期超时 {controller.deadline_misses} 次",
        flush=True,
    )
    state_errors = print_state_error_summary(history, reference)
    figure_path = None
    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stem = f"{name}_{traj}"
        np.savez(
            OUTPUT_DIR / f"{stem}.npz",
            time=np.arange(steps) * dt,
            state=history,
            thrust=thrust_log,
            reference=reference,
            error=state_errors,
            dt=dt,
            rmse=rmse,
        )
        figure_path = OUTPUT_DIR / f"{stem}.png"
        _save_figure(history, reference, thrust_log, dt, traj, name, rmse, figure_path)
    return {
        "state": history,
        "thrust": thrust_log,
        "reference": reference,
        "rmse": rmse,
        "failures": controller.failures,
        "figure": figure_path,
        "plant": plant,
    }


def _save_figure(history, reference, thrust_log, dt, traj, name, rmse, path: Path) -> None:
    figure, axes = plt.subplots(4, 2, figsize=(11, 12))
    axes[0, 0].plot(reference[:, 0], reference[:, 1], "g-", label="reference")
    axes[0, 0].plot(history[:, 0], history[:, 1], "r--", label="ship")
    xs = np.concatenate([reference[:, 0], history[:, 0]])
    ys = np.concatenate([reference[:, 1], history[:, 1]])
    span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) + 4.0
    center_x = 0.5 * float(xs.min() + xs.max())
    center_y = 0.5 * float(ys.min() + ys.max())
    axes[0, 0].set_xlim(center_x - 0.5 * span, center_x + 0.5 * span)
    axes[0, 0].set_ylim(center_y - 0.5 * span, center_y + 0.5 * span)
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    axes[0, 0].set_title(f"{traj}  {name}  RMSE {rmse:.2f} m")
    time = np.arange(len(history)) * dt
    axes[0, 1].plot(time, thrust_log[:, 0], label="port")
    axes[0, 1].plot(time, thrust_log[:, 1], label="starboard")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    axes[0, 1].set_xlabel("time (s)")
    axes[0, 1].set_ylabel("N")
    error = state_error(history, reference)
    for index, label in enumerate(STATE_ERROR_LABELS):
        axis = axes[1 + index // 2, index % 2]
        axis.plot(time, error[:, index])
        axis.axhline(0.0, color="0.5", linewidth=0.8)
        axis.grid(True, alpha=0.3)
        axis.set_ylabel(label)
        if index >= 4:
            axis.set_xlabel("time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    print(f"轨迹图: {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="在 MPC 船模型上做闭环轨迹跟踪")
    parser.add_argument("--traj", default="circle", choices=("circle", "line", "square", "figure8"))
    parser.add_argument("--predictor", default="analytic", choices=("analytic", "onestep"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--speed", type=float, default=TARGET_SPEED)
    args = parser.parse_args()
    check_linearization()
    step_fn = step_velocity if args.predictor == "onestep" else None
    run_tracking(args.traj, step_fn, args.steps, args.speed)


if __name__ == "__main__":
    main()
