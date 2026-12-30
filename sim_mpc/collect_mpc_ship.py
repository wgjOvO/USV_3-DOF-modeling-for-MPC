"""Collect identification data from the MPC ship.

Each CSV is one episode. Row ``k`` is the maneuvering state at that instant
and the thrust applied over the next ``0.1 s``. Training that pairs
``state[k], control[k] -> state[k+1]`` therefore sees the transition this
plant actually integrates. Files are written to ``sim_mpc/mpc_ship_data/processed``,
which is the layout ``DATASET_DIRECTORY`` already expects.

Run from the repository root:

    python sim_mpc/collect_mpc_ship.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mpc_ship_plant import THRUST_MAX, THRUST_MIN, MpcShip, step_state

DATA_DIR = Path(__file__).resolve().parent / "mpc_ship_data"
SAMPLE_DT = 0.1
STEPS_PER_EPISODE = 1000
COLUMNS = [
    "timestamp_ns",
    "time_s",
    "actual_dt",
    "curr_x",
    "curr_y",
    "curr_psi",
    "curr_u",
    "curr_v",
    "curr_r",
    "thrust_port",
    "thrust_stbd",
]


def make_thrust(n_steps: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Piecewise surge, differential, spin, independent and coasting thrust."""
    thrust = np.zeros((n_steps, 2), dtype=np.float64)
    index = 0
    while index < n_steps:
        mode = int(rng.integers(0, 6))
        hold = max(1, int(round(float(rng.uniform(0.2, 2.0)) / dt)))
        end = min(n_steps, index + hold)
        if mode == 0:
            base = float(rng.uniform(-400.0, 850.0))
            split = float(rng.uniform(-60.0, 60.0))
            thrust[index:end] = (base + split, base - split)
        elif mode == 1:
            base = float(rng.uniform(-100.0, 700.0))
            difference = float(rng.uniform(-900.0, 900.0))
            thrust[index:end] = (base + 0.5 * difference, base - 0.5 * difference)
        elif mode == 2:
            thrust[index:end] = rng.uniform(THRUST_MIN, THRUST_MAX, size=(end - index, 2))
        elif mode == 3:
            phase = rng.uniform(0.0, 2.0 * np.pi, size=4)
            frequency = rng.uniform(0.15, 1.2, size=4)
            for sample, time_index in enumerate(range(index, end)):
                time = time_index * dt
                port = (
                    200.0
                    + 450.0 * np.sin(frequency[0] * time + phase[0])
                    + 200.0 * np.sin(frequency[1] * time + phase[1])
                )
                starboard = (
                    200.0
                    + 450.0 * np.sin(frequency[2] * time + phase[2])
                    + 200.0 * np.sin(frequency[3] * time + phase[3])
                )
                thrust[time_index] = (port, starboard)
                del sample
        elif mode == 4:
            magnitude = float(rng.uniform(300.0, 900.0))
            sign = float(rng.choice([-1.0, 1.0]))
            thrust[index:end] = (sign * magnitude, -sign * magnitude)
        index = end
    return np.clip(thrust, THRUST_MIN, THRUST_MAX)


def initial_state(rng: np.random.Generator, at_rest: bool) -> np.ndarray:
    if at_rest:
        return np.zeros(6, dtype=np.float64)
    return np.array(
        [
            0.0,
            0.0,
            float(rng.uniform(-np.pi, np.pi)),
            float(rng.uniform(-1.5, 2.5)),
            float(rng.uniform(-0.6, 0.6)),
            float(rng.uniform(-0.4, 0.4)),
        ],
        dtype=np.float64,
    )


def simulate_episode(seed: int, n_steps: int, dt: float, at_rest: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    thrust = make_thrust(n_steps, dt, rng)
    ship = MpcShip(dt=dt, state=initial_state(rng, at_rest))
    rows = []
    for index in range(n_steps):
        state = ship.state
        applied = thrust[index]
        rows.append(
            {
                "timestamp_ns": int(round(index * dt * 1e9)),
                "time_s": index * dt,
                "actual_dt": dt,
                "curr_x": state[0],
                "curr_y": state[1],
                "curr_psi": state[2],
                "curr_u": state[3],
                "curr_v": state[4],
                "curr_r": state[5],
                "thrust_port": applied[0],
                "thrust_stbd": applied[1],
            }
        )
        ship.step(applied)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    _check_alignment(frame, dt)
    speed = frame[["curr_u", "curr_v", "curr_r"]].to_numpy()
    if np.max(np.abs(speed)) > 15.0:
        raise RuntimeError(f"episode seed {seed} left the expected speed range")
    return frame


def _check_alignment(frame: pd.DataFrame, dt: float) -> None:
    state = frame[["curr_x", "curr_y", "curr_psi", "curr_u", "curr_v", "curr_r"]].to_numpy()
    thrust = frame[["thrust_port", "thrust_stbd"]].to_numpy()
    for index in range(min(8, len(frame) - 1)):
        nxt = step_state(state[index], thrust[index], dt)
        if not np.allclose(nxt, state[index + 1], rtol=1e-9, atol=1e-9):
            raise AssertionError(f"row {index} thrust does not produce row {index + 1}")


def _write_split(directory: Path, prefix: str, seeds: list[int], n_steps: int, dt: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.csv"):
        old.unlink()
    for number, seed in enumerate(seeds):
        frame = simulate_episode(seed, n_steps, dt, at_rest=(number % 5 == 0))
        path = directory / f"{prefix}_{number:02d}.csv"
        frame.to_csv(path, index=False)
        print(f"  {path.name}  {len(frame)} 行  seed={seed}", flush=True)


def generate_dataset(
    train: int = 20,
    validation: int = 4,
    test: int = 4,
    steps: int = STEPS_PER_EPISODE,
    dt: float = SAMPLE_DT,
    output_dir: Path = DATA_DIR,
) -> Path:
    output_dir = Path(output_dir)
    splits = {
        "train": [1000 + index for index in range(train)],
        "validation": [2000 + index for index in range(validation)],
        "test": [3000 + index for index in range(test)],
    }
    for name, seeds in splits.items():
        print(f"{name}: {len(seeds)} 段, 每段 {steps} 步, dt={dt}", flush=True)
        _write_split(output_dir / "processed" / name, name, seeds, steps, dt)
    meta = {
        "time_delta": dt,
        "horizon_steps": 25,
        "dataset_directory": str(output_dir),
        "state_names": ["curr_u", "curr_v", "curr_r"],
        "initial_state_names": ["curr_u", "curr_v", "curr_r"],
        "control_names": ["thrust_port", "thrust_stbd"],
        "thrust_min": THRUST_MIN,
        "thrust_max": THRUST_MAX,
        "alignment": "row k is the state before thrust_port/thrust_stbd on that row is applied; that thrust produces row k+1",
        "frame": "maneuvering frame. u forward, v opposite ROS lateral velocity, r opposite ROS yaw rate. Pose uses the updated velocity and updated heading.",
        "rudder": 0,
        "episodes": {name: len(seeds) for name, seeds in splits.items()},
        "steps_per_episode": steps,
        "seeds": splits,
    }
    meta_path = output_dir / "dataset.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"数据集目录: {output_dir}", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="用 MPC 船模型采集辨识数据")
    parser.add_argument("--train", type=int, default=20)
    parser.add_argument("--validation", type=int, default=4)
    parser.add_argument("--test", type=int, default=4)
    parser.add_argument("--steps", type=int, default=STEPS_PER_EPISODE)
    parser.add_argument("--dt", type=float, default=SAMPLE_DT)
    args = parser.parse_args()
    generate_dataset(args.train, args.validation, args.test, args.steps, args.dt)


if __name__ == "__main__":
    main()
