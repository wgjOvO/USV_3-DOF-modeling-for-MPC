"""Forward-Euler plant integrated by the MPC solver.

State is the maneuvering frame ``[x, y, psi, u, v, r]``. Rudder is fixed at
zero, and the only controls are port and starboard thrust. Sway has no
thrust. One step updates velocity first, then heading, then position with
the new velocity and the new heading.

ROS body velocity maps in as ``u = v_x``, ``v = -v_y``, ``r = -omega_z``.
``y`` here is maneuvering sway and is opposite the ROS lateral axis. A
prediction window in the solver starts at the origin with heading zero;
this plant integrates pose continuously and does not do that reset.
"""

from __future__ import annotations

import numpy as np

DT = 0.1
HORIZON = 15
THRUST_MIN = -500.0
THRUST_MAX = 1000.0

# Same sea disturbance as the closed-loop tracking test.
# Current is the earth velocity of the water. Wind and wave directions
# are the directions they come from, 0 deg from +x, counterclockwise.
SEA_CURRENT_VELOCITY = (0.40, 0.16)
SEA_WIND_SPEED = 5.0
SEA_WIND_FROM_DEG = 40.0
SEA_WAVE_PERIOD = 4.0
SEA_WAVE_FROM_DEG = 70.0
SEA_WAVE_AMPLITUDE = (20.0, 40.0, 15.0)
SEA_AIR_DENSITY = 1.225
SEA_WIND_FRONT_AREA = 1.0
SEA_WIND_SIDE_AREA = 2.0
SEA_WIND_LENGTH = 4.0
SEA_WIND_CX = 0.8
SEA_WIND_CY = 1.0
SEA_WIND_CN = 0.12

MASS = 400.0
I_ZZ = 450.0
BEAM = 2.5
X_U_DOT = 20.0
Y_V_DOT = 0.0
X_U = -100.0
X_ABS_U = -150.0
Y_V = -100.0
Y_ABS_V = -150.0
N_R = -980.0
N_ABS_R = -950.0

# N_r is the solver coefficient -980 in both the yaw inertia and the linear
# yaw damping. M_r = I_zz - N_r = 1430, which is the discrete-update divisor.
M_U = MASS - X_U_DOT
M_V = MASS - Y_V_DOT
M_R = I_ZZ - N_R
LEVER = BEAM / 2.0

assert (M_U, M_V, M_R, LEVER) == (380.0, 400.0, 1430.0, 1.25)


def clip_thrust(thrust) -> np.ndarray:
    """Clip ``[T_port, T_stbd]`` with ``T_port = T_L`` and ``T_stbd = T_R``."""
    return np.clip(np.asarray(thrust, dtype=np.float64).reshape(2), THRUST_MIN, THRUST_MAX)


def earth_to_body(east_force, north_force, psi: float) -> np.ndarray:
    """Rotate an earth-frame planar vector into surge and sway."""
    psi = float(psi)
    surge = east_force * np.cos(psi) + north_force * np.sin(psi)
    sway = -east_force * np.sin(psi) + north_force * np.cos(psi)
    return np.array([surge, sway], dtype=np.float64)


def current_to_body(current, psi: float) -> np.ndarray:
    """Body-frame current ``[u_c, v_c]``. ``current`` is earth velocity ``[x_dot, y_dot]``."""
    current = np.asarray(current, dtype=np.float64).reshape(2)
    return earth_to_body(current[0], current[1], psi)


def _flow_toward(speed, from_deg):
    """Earth velocity of a flow that comes from ``from_deg``."""
    toward = np.deg2rad(float(from_deg)) + np.pi
    return float(speed) * np.cos(toward), float(speed) * np.sin(toward)


def sea_wind_wrench(state) -> np.ndarray:
    """Body wind load from the closed-loop earth-frame wind."""
    state = np.asarray(state, dtype=np.float64).reshape(6)
    psi, u, v = float(state[2]), float(state[3]), float(state[4])
    ship_x = u * np.cos(psi) - v * np.sin(psi)
    ship_y = u * np.sin(psi) + v * np.cos(psi)
    wind_x, wind_y = _flow_toward(SEA_WIND_SPEED, SEA_WIND_FROM_DEG)
    relative = earth_to_body(wind_x - ship_x, wind_y - ship_y, psi)
    speed = float(np.hypot(relative[0], relative[1]))
    if speed < 1e-9:
        return np.zeros(3, dtype=np.float64)
    beta = float(np.arctan2(relative[1], relative[0]))
    pressure = 0.5 * SEA_AIR_DENSITY * speed * speed
    surge = pressure * SEA_WIND_CX * SEA_WIND_FRONT_AREA * np.cos(beta)
    sway = pressure * SEA_WIND_CY * SEA_WIND_SIDE_AREA * np.sin(beta)
    yaw = pressure * SEA_WIND_CN * SEA_WIND_SIDE_AREA * SEA_WIND_LENGTH * np.sin(2.0 * beta)
    return np.array([surge, sway, yaw], dtype=np.float64)


def sea_wave_wrench(state, time) -> np.ndarray:
    """Periodic wave load. Direction stays fixed in the earth frame."""
    psi = float(np.asarray(state, dtype=np.float64).reshape(6)[2])
    toward = np.deg2rad(SEA_WAVE_FROM_DEG) + np.pi
    phase = 2.0 * np.pi * float(time) / SEA_WAVE_PERIOD
    along = SEA_WAVE_AMPLITUDE[0] * np.sin(phase)
    across = SEA_WAVE_AMPLITUDE[1] * np.sin(phase)
    earth_x = along * np.cos(toward) - across * np.sin(toward)
    earth_y = along * np.sin(toward) + across * np.cos(toward)
    surge, sway = earth_to_body(earth_x, earth_y, psi)
    yaw = SEA_WAVE_AMPLITUDE[2] * np.sin(psi - toward) * np.cos(phase)
    return np.array([surge, sway, yaw], dtype=np.float64)


def sea_disturbance(state, time):
    """Body wrench and earth current used by collection and closed-loop tracking."""
    return sea_wind_wrench(state) + sea_wave_wrench(state, time), SEA_CURRENT_VELOCITY


def hydro_coefficients(mass_scale: float = 1.0, drag_scale: float = 1.0) -> dict:
    """Plant coefficients. Scale 1 keeps the solver and the training ship."""
    mass = MASS * float(mass_scale)
    inertia = I_ZZ * float(mass_scale)
    drag = float(drag_scale)
    n_r = N_R * drag
    return {
        "mass": mass,
        "m_u": mass - X_U_DOT,
        "m_v": mass - Y_V_DOT,
        "m_r": inertia - n_r,
        "x_u": X_U * drag,
        "x_abs_u": X_ABS_U * drag,
        "y_v": Y_V * drag,
        "y_abs_v": Y_ABS_V * drag,
        "n_r": n_r,
        "n_abs_r": N_ABS_R * drag,
    }


def step_velocity(velocity, thrust, dt: float = DT, mass_scale: float = 1.0, drag_scale: float = 1.0) -> np.ndarray:
    """One velocity update. ``velocity`` is ``[u, v, r]``, thrust is ``[T_L, T_R]``."""
    u, v, r = np.asarray(velocity, dtype=np.float64).reshape(3)
    thrust_port, thrust_stbd = np.asarray(thrust, dtype=np.float64).reshape(2)
    hydro = hydro_coefficients(mass_scale, drag_scale)
    drag_u = -hydro["x_u"] * u - hydro["x_abs_u"] * np.abs(u) * u
    drag_v = -hydro["y_v"] * v - hydro["y_abs_v"] * np.abs(v) * v - X_U_DOT * u * r
    drag_r = -hydro["n_r"] * r - hydro["n_abs_r"] * np.abs(r) * r + X_U_DOT * u * v
    u_next = u + dt / hydro["m_u"] * (hydro["mass"] * v * r - drag_u + thrust_port + thrust_stbd)
    v_next = v + dt / hydro["m_v"] * (-hydro["mass"] * u * r - drag_v)
    r_next = r + dt / hydro["m_r"] * (-drag_r + (thrust_port - thrust_stbd) * LEVER)
    return np.array([u_next, v_next, r_next], dtype=np.float64)


def step_pose(pose, velocity_next, dt: float = DT) -> np.ndarray:
    """Pose update using the already updated velocity and the updated heading."""
    x, y, psi = np.asarray(pose, dtype=np.float64).reshape(3)
    u_next, v_next, r_next = np.asarray(velocity_next, dtype=np.float64).reshape(3)
    psi_next = psi + r_next * dt
    x_next = x + (u_next * np.cos(psi_next) - v_next * np.sin(psi_next)) * dt
    y_next = y + (u_next * np.sin(psi_next) + v_next * np.cos(psi_next)) * dt
    return np.array([x_next, y_next, psi_next], dtype=np.float64)


def step_state(
    state,
    thrust,
    dt: float = DT,
    clip: bool = True,
    mass_scale: float = 1.0,
    drag_scale: float = 1.0,
) -> np.ndarray:
    """Full state step. Thrust is saturated unless ``clip`` is false."""
    applied = clip_thrust(thrust) if clip else np.asarray(thrust, dtype=np.float64).reshape(2)
    state = np.asarray(state, dtype=np.float64).reshape(6)
    velocity_next = step_velocity(state[3:6], applied, dt, mass_scale, drag_scale)
    pose_next = step_pose(state[0:3], velocity_next, dt)
    return np.concatenate((pose_next, velocity_next))


def rollout(state, thrusts, dt: float = DT) -> np.ndarray:
    """Return ``(len(thrusts) + 1, 6)`` states, including the initial state."""
    state = np.asarray(state, dtype=np.float64).reshape(6).copy()
    thrusts = np.asarray(thrusts, dtype=np.float64).reshape(-1, 2)
    states = np.zeros((thrusts.shape[0] + 1, 6), dtype=np.float64)
    states[0] = state
    for index, thrust in enumerate(thrusts):
        state = step_state(state, thrust, dt)
        states[index + 1] = state
    return states


def casadi_step(state, thrust, dt: float = DT):
    """Same discrete map as :func:`step_state`, as a CasADi column. Does not clip."""
    import casadi as ca

    x, y, psi, u, v, r = (state[0], state[1], state[2], state[3], state[4], state[5])
    thrust_port, thrust_stbd = thrust[0], thrust[1]
    drag_u = -X_U * u - X_ABS_U * ca.fabs(u) * u
    drag_v = -Y_V * v - Y_ABS_V * ca.fabs(v) * v - X_U_DOT * u * r
    drag_r = -N_R * r - N_ABS_R * ca.fabs(r) * r + X_U_DOT * u * v
    u_next = u + dt / M_U * (MASS * v * r - drag_u + thrust_port + thrust_stbd)
    v_next = v + dt / M_V * (-MASS * u * r - drag_v)
    r_next = r + dt / M_R * (-drag_r + (thrust_port - thrust_stbd) * LEVER)
    psi_next = psi + r_next * dt
    x_next = x + (u_next * ca.cos(psi_next) - v_next * ca.sin(psi_next)) * dt
    y_next = y + (u_next * ca.sin(psi_next) + v_next * ca.cos(psi_next)) * dt
    return ca.vertcat(x_next, y_next, psi_next, u_next, v_next, r_next)


def state_from_ros(vx, vy, omega_z, x=0.0, y_ros=0.0, psi_ros=0.0, zero_pose=True) -> np.ndarray:
    """Map one ROS odometry sample into the maneuvering state.

    Body velocity is ``u = v_x``, ``v = -v_y``, ``r = -omega_z``. With
    ``zero_pose=True`` the pose is the solver's prediction origin. Otherwise
    the horizontal frame is mirrored: ``y = -y_ros`` and ``psi = -psi_ros``.
    """
    velocity = np.array([float(vx), -float(vy), -float(omega_z)], dtype=np.float64)
    if zero_pose:
        pose = np.zeros(3, dtype=np.float64)
    else:
        pose = np.array([float(x), -float(y_ros), -float(psi_ros)], dtype=np.float64)
    return np.concatenate((pose, velocity))


class ConstantVelocityObstacle:
    """Obstacle motion used by the solver: hold the current velocity, ignore the ship model."""

    def __init__(self, position, velocity):
        self.position = np.asarray(position, dtype=np.float64).reshape(2).copy()
        self.velocity = np.asarray(velocity, dtype=np.float64).reshape(2).copy()
        self._position0 = self.position.copy()

    def reset(self) -> np.ndarray:
        self.position = self._position0.copy()
        return self.position.copy()

    def step(self, dt: float = DT) -> np.ndarray:
        self.position = self.position + self.velocity * float(dt)
        return self.position.copy()

    def forecast(self, dt: float = DT, steps: int = HORIZON) -> np.ndarray:
        """Positions at ``dt, 2 dt, ...``. The current position is not included."""
        times = (np.arange(1, int(steps) + 1, dtype=np.float64) * float(dt))[:, None]
        return self.position + times * self.velocity


class MpcShip:
    """The ship the dataset and the closed loop both step."""

    def __init__(self, dt: float = DT, state=None, mass_scale: float = 1.0, drag_scale: float = 1.0):
        self.dt = float(dt)
        self.mass_scale = float(mass_scale)
        self.drag_scale = float(drag_scale)
        self.hydro = hydro_coefficients(self.mass_scale, self.drag_scale)
        self.obstacles: list[ConstantVelocityObstacle] = []
        self.velocity_history: list[np.ndarray] = []
        self.thrust_history: list[np.ndarray] = []
        self.reset(state)

    def add_obstacle(self, position, velocity) -> ConstantVelocityObstacle:
        obstacle = ConstantVelocityObstacle(position, velocity)
        self.obstacles.append(obstacle)
        return obstacle

    def reset(self, state=None, reset_obstacles: bool = True) -> np.ndarray:
        if state is None:
            self.state = np.zeros(6, dtype=np.float64)
        else:
            self.state = np.asarray(state, dtype=np.float64).reshape(6).copy()
        self.time = 0.0
        self.last_thrust = np.zeros(2, dtype=np.float64)
        self.velocity_history = [self.state[3:6].copy()]
        self.thrust_history = []
        if reset_obstacles:
            for obstacle in self.obstacles:
                obstacle.reset()
        return self.state.copy()

    def step(self, thrust, force=None, current=None) -> np.ndarray:
        """Advance one step.

        ``force`` is an optional body wrench ``[X, Y, N]``. ``current`` is an
        optional earth-frame water velocity ``[x_dot, y_dot]``. Hydrodynamics
        then use velocity through the water, and the stored state stays the
        ground velocity. The wrench and the current act before the pose
        update. Dataset collection and the solver model leave both unset.
        """
        applied = clip_thrust(thrust)
        if force is None and current is None:
            self.state = step_state(
                self.state,
                applied,
                self.dt,
                clip=False,
                mass_scale=self.mass_scale,
                drag_scale=self.drag_scale,
            )
        else:
            psi = float(self.state[2])
            ground = self.state[3:6].copy()
            if current is None:
                relative = ground
            else:
                current_body = current_to_body(current, psi)
                relative = ground.copy()
                relative[0] -= current_body[0]
                relative[1] -= current_body[1]
            relative_next = step_velocity(
                relative, applied, self.dt, self.mass_scale, self.drag_scale
            )
            if force is not None:
                wrench = np.asarray(force, dtype=np.float64).reshape(3)
                inertia = np.array(
                    [self.hydro["m_u"], self.hydro["m_v"], self.hydro["m_r"]],
                    dtype=np.float64,
                )
                relative_next = relative_next + self.dt * wrench / inertia
            if current is None:
                ground_next = relative_next
            else:
                # Heading uses the new yaw rate. The current is then rotated
                # with that heading and added back, so the stored velocity
                # stays the ground velocity.
                psi_next = psi + float(relative_next[2]) * self.dt
                current_body_next = current_to_body(current, psi_next)
                ground_next = relative_next.copy()
                ground_next[0] += current_body_next[0]
                ground_next[1] += current_body_next[1]
            pose_next = step_pose(self.state[0:3], ground_next, self.dt)
            self.state = np.concatenate((pose_next, ground_next))
        self.time += self.dt
        self.last_thrust = applied.copy()
        self.velocity_history.append(self.state[3:6].copy())
        self.thrust_history.append(applied.copy())
        for obstacle in self.obstacles:
            obstacle.step(self.dt)
        return self.state.copy()


def _substituted_step(u, v, r, thrust_port, thrust_stbd, dt):
    """The plugged-in scalar update, written out separately from the coefficient form."""
    u_next = u + dt / 380.0 * (
        400.0 * v * r - 100.0 * u - 150.0 * np.abs(u) * u + thrust_port + thrust_stbd
    )
    v_next = v + dt / 400.0 * (-380.0 * u * r - 100.0 * v - 150.0 * np.abs(v) * v)
    r_next = r + dt / 1430.0 * (
        -20.0 * u * v - 980.0 * r - 950.0 * np.abs(r) * r + 1.25 * (thrust_port - thrust_stbd)
    )
    psi_next = r_next * dt
    x_next = (u_next * np.cos(psi_next) - v_next * np.sin(psi_next)) * dt
    y_next = (u_next * np.sin(psi_next) + v_next * np.cos(psi_next)) * dt
    return np.array([x_next, y_next, psi_next, u_next, v_next, r_next], dtype=np.float64)


def self_check() -> None:
    got = step_state(np.array([0.0, 0.0, 0.0, 1.0, 0.2, 0.1]), np.array([200.0, 100.0]))
    expect = _substituted_step(1.0, 0.2, 0.1, 200.0, 100.0, DT)
    if not np.allclose(got, expect, rtol=0.0, atol=1e-12):
        raise AssertionError(f"substituted step mismatch\n{got}\n{expect}")
    if not np.allclose(got[3:], [1.0152631578947368, 0.184, 0.10094405594405594], rtol=0.0, atol=1e-12):
        raise AssertionError(f"numeric velocity mismatch {got[3:]}")

    straight = step_state(np.zeros(6), np.array([500.0, 500.0]))
    if not np.allclose(straight, [0.02631578947368421, 0.0, 0.0, 0.2631578947368421, 0.0, 0.0], atol=1e-12):
        raise AssertionError(f"equal thrust step mismatch {straight}")

    yaw = step_state(np.zeros(6), np.array([500.0, -500.0]))
    if not np.allclose(yaw[:2], 0.0, atol=1e-12) or yaw[5] <= 0.0 or yaw[4] != 0.0:
        raise AssertionError(f"pure yaw step mismatch {yaw}")

    coast_u = step_state(np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0]), np.zeros(2))
    coast_v = step_state(np.array([0.0, 0.0, 0.0, 0.0, -0.8, 0.0]), np.zeros(2))
    coast_r = step_state(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5]), np.zeros(2))
    if not (0.0 < coast_u[3] < 2.0 and -0.8 < coast_v[4] < 0.0 and 0.0 < coast_r[5] < 0.5):
        raise AssertionError("damping did not oppose a pure velocity")

    base = np.array([1.2, -0.2, 0.05])
    if step_velocity(base, [0.0, 0.0])[1] != step_velocity(base, [800.0, -300.0])[1]:
        raise AssertionError("sway equation changed with thrust")

    if not np.allclose(clip_thrust([2000.0, -800.0]), [1000.0, -500.0]):
        raise AssertionError("thrust limits mismatch")

    origin = state_from_ros(1.5, 0.4, 0.2)
    mirrored = state_from_ros(1.5, 0.4, 0.2, x=3.0, y_ros=4.0, psi_ros=0.5, zero_pose=False)
    if not np.allclose(origin, [0.0, 0.0, 0.0, 1.5, -0.4, -0.2]):
        raise AssertionError(f"ROS origin map mismatch {origin}")
    if not np.allclose(mirrored, [3.0, -4.0, -0.5, 1.5, -0.4, -0.2]):
        raise AssertionError(f"ROS mirror map mismatch {mirrored}")

    obstacle = ConstantVelocityObstacle([1.0, 2.0], [0.5, -0.25])
    forecast = obstacle.forecast(0.2, 2)
    if not np.allclose(forecast, [[1.1, 1.95], [1.2, 1.9]]):
        raise AssertionError(f"obstacle forecast mismatch {forecast}")
    obstacle.step(0.2)
    if not np.allclose(obstacle.position, [1.1, 1.95]):
        raise AssertionError("obstacle did not step at constant velocity")

    import casadi as ca

    symbol_x = ca.MX.sym("x", 6)
    symbol_u = ca.MX.sym("u", 2)
    discrete = ca.Function("ship_step", [symbol_x, symbol_u], [casadi_step(symbol_x, symbol_u, DT)])
    rng = np.random.default_rng(0)
    for _ in range(20):
        state = rng.normal(scale=[5.0, 5.0, 1.0, 1.0, 0.4, 0.2])
        thrust = rng.uniform(THRUST_MIN, THRUST_MAX, size=2)
        numeric = step_state(state, thrust, DT, clip=False)
        symbolic = np.array(discrete(state, thrust), dtype=np.float64).reshape(6)
        if not np.allclose(numeric, symbolic, rtol=1e-9, atol=1e-9):
            raise AssertionError(f"CasADi step mismatch\n{numeric}\n{symbolic}")

    sequence = rng.uniform(THRUST_MIN, THRUST_MAX, size=(5, 2))
    chained = rollout(np.zeros(6), sequence)
    state = np.zeros(6)
    for index, thrust in enumerate(sequence):
        state = step_state(state, thrust)
        if not np.allclose(state, chained[index + 1]):
            raise AssertionError("rollout diverged from repeated steps")


if __name__ == "__main__":
    self_check()
    print("plant self-check passed")
