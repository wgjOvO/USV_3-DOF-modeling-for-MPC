#!/usr/bin/env python3
"""Open-loop prediction of the trained models on this ship's test set.

Each model is rolled with the recorded port and starboard thrust and without
feeding the measured velocity back. Predicted velocity is then integrated with
the same pose update as the plant: new velocity first, then the new heading.
The plant itself is drawn as a check; on this dataset it lies on the recorded
trajectory.

Run from the repository root:

    python sim_mpc/open_loop_mpc_ship.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mpc_ship_plant import rollout, step_pose

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "mpc_ship_data"
MODEL_ROOT = ROOT / "sim_model"
OUTPUT_DIR = DATA_DIR / "open_loop"
STATE_COLUMNS = ["curr_u", "curr_v", "curr_r"]
POSE_COLUMNS = ["curr_x", "curr_y", "curr_psi"]
CONTROL_COLUMNS = ["thrust_port", "thrust_stbd"]
CONTEXT = 20
SHORT_HORIZON = 40
SCORE_HORIZONS = (1, 15, 25, 40)

PREDICTORS = (
    ("plant", "plant", "#222222"),
    ("EDMD", "causal", "#a65628"),
    ("MBD", "causal", "#377eb8"),
    ("KoNODE", "window", "#4daf4a"),
    ("Koopman", "causal", "#e41a1c"),
    ("EDMD-KoNODE", "window", "#984ea3"),
    ("EDMD-T2S", "causal", "#ff7f00"),
)
MODEL_DIRS = {
    "EDMD": "EDMD_USV-3",
    "MBD": "MBD_NODE_USV_1-32-2-25",
    "KoNODE": "KoNODE_USV-64-25",
    "Koopman": "Koopman-USV-32-12-25",
    "EDMD-KoNODE": "EDMD_KoNODE_USV-3-64-25",
    "EDMD-T2S": "EDMD_T2S_USV-3-64-25",
}


def base_config():
    return dict(
        device_name="cpu",
        control_names=CONTROL_COLUMNS,
        state_names=STATE_COLUMNS,
        time_delta=0.1,
    )


def weight_file(directory: Path) -> Path:
    files = sorted(path for path in directory.glob("*.pth") if path.is_file())
    if len(files) != 1:
        raise FileNotFoundError(f"{directory} 里应有且只有一个 .pth，实际是 {files}")
    return files[0]


def context_length(config_path: Path) -> int:
    if not config_path.is_file():
        return CONTEXT
    with config_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    parameters = payload.get("parameters", payload)
    return int(parameters.get("context_length", CONTEXT))


def load_predictors(model_root: Path):
    from deepsysid.models.classical_edmd import ClassicalEDMDConfig, ClassicalEDMDModel
    from deepsysid.models.edmd_konode import EDMDKoNODEConfig, EDMDKoNODEModel
    from deepsysid.models.edmd_t2s import EDMDT2SConfig, EDMDT2SModel
    from deepsysid.models.konode_usv import KoNODEUSVConfig, KoNODEUSVModel
    from deepsysid.models.koopman_model import KoopmanConfig, KoopmanModel
    from deepsysid.models.mnode_wrapper import MNODEWrapperModel, ShipMNODEConfig

    import torch

    loaded = {"plant": None}
    for name, _kind, _color in PREDICTORS:
        if name == "plant":
            continue
        directory = model_root / MODEL_DIRS[name]
        path = weight_file(directory)
        print(f"加载 {name}: {path}")
        if name == "EDMD":
            model = ClassicalEDMDModel(ClassicalEDMDConfig(**base_config()))
            model.load((str(path),))
        elif name == "MBD":
            model = MNODEWrapperModel(ShipMNODEConfig(**base_config()))
            model.load((str(path),))
            model.internal_net.eval()
            model.ode_func.eval()
        elif name == "KoNODE":
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            config = KoNODEUSVConfig(
                **base_config(),
                w_size=int(checkpoint["w_size"]),
                hidden_dim=int(checkpoint["hidden_dim"]),
                num_layers=int(checkpoint["num_layers"]),
                encoder_dim=int(checkpoint["encoder_dim"]),
                ikoe_hidden=int(checkpoint["ikoe_hidden"]),
                context_length=context_length(directory / f"config-{path.stem}.json"),
            )
            model = KoNODEUSVModel(config)
            model.load((str(path), str(path.with_suffix(".json"))))
            model.ikoe.eval()
            model.weight_generator.eval()
        elif name == "Koopman":
            model = KoopmanModel(KoopmanConfig(**base_config()))
            model.load((str(path),))
            net = model.koop_dnn.net
            if hasattr(net, "cpu"):
                net.cpu()
            if hasattr(net, "eval"):
                net.eval()
            saved = getattr(net, "net_params", None)
            if saved:
                model.net_params = saved
                model.nx = int(saved["state_dim"])
                model.nu = int(saved["ctrl_dim"])
        elif name == "EDMD-KoNODE":
            model = EDMDKoNODEModel(EDMDKoNODEConfig(**base_config()))
            model.load((str(path),))
            model.ikoe.eval()
            model.weight_generator.eval()
        elif name == "EDMD-T2S":
            model = EDMDT2SModel(EDMDT2SConfig(**base_config()))
            model.load((str(path),))
            model.residual.eval()
        else:
            raise KeyError(name)
        loaded[name] = model
    return loaded


def read_episode(path: Path):
    frame = pd.read_csv(path)
    velocity = frame[STATE_COLUMNS].to_numpy(dtype=np.float64)
    pose = frame[POSE_COLUMNS].to_numpy(dtype=np.float64)
    thrust = frame[CONTROL_COLUMNS].to_numpy(dtype=np.float64)
    time = frame["time_s"].to_numpy(dtype=np.float64)
    dt = float(np.median(frame["actual_dt"].to_numpy(dtype=np.float64)))
    return time, pose, velocity, thrust, dt


def integrate_pose(pose0, velocities, dt: float) -> np.ndarray:
    """Pose at each predicted sample, starting from the pose before the first one."""
    pose = np.asarray(pose0, dtype=np.float64).reshape(3).copy()
    predicted = np.empty((len(velocities), 3), dtype=np.float64)
    for index, velocity in enumerate(velocities):
        pose = step_pose(pose, velocity, dt)
        predicted[index] = pose
    return predicted


def predict_window(model, velocity, thrust, pose, dt, origin, end):
    """KoNODE: this checkpoint was trained with future control[k] against state[k]."""
    context = int(model.config.context_length)
    if origin < context:
        raise ValueError(f"预测起点 {origin} 短于上下文 {context}")
    initial_state = velocity[origin - context : origin]
    initial_control = thrust[origin - context : origin]
    control = thrust[origin:end]
    predicted = np.asarray(
        model.simulate(initial_control, initial_state, control), dtype=np.float64
    )
    predicted = predicted.reshape(-1, predicted.shape[-1])[:, :3]
    count = min(len(predicted), end - origin)
    predicted = predicted[:count]
    return predicted, integrate_pose(pose[origin - 1], predicted, dt)


def predict_edmd_konode(model, velocity, thrust, pose, dt, origin, end):
    """EDMD-KoNODE: row k is the state before thrust[k], and that thrust produces row k+1."""
    context = int(model.config.context_length)
    if origin < context + 1:
        raise ValueError(f"EDMD-KoNODE 预测起点 {origin} 短于上下文加一 {context + 1}")
    initial_state = velocity[origin - context : origin]
    initial_control = thrust[origin - context - 1 : origin - 1]
    control = thrust[origin - 1 : end - 1]
    predicted = np.asarray(
        model.simulate(initial_control, initial_state, control), dtype=np.float64
    )
    predicted = predicted.reshape(-1, predicted.shape[-1])[:, :3]
    count = min(len(predicted), end - origin)
    predicted = predicted[:count]
    return predicted, integrate_pose(pose[origin - 1], predicted, dt)


def predict_causal(model, velocity, thrust, pose, dt, origin, end):
    """One-step models: thrust at sample k produces the state at sample k+1."""
    initial_state = velocity[origin - 1 : origin]
    control = thrust[origin - 1 : end - 1]
    predicted = np.asarray(
        model.simulate(np.zeros((1, 2), dtype=np.float64), initial_state, control),
        dtype=np.float64,
    )
    predicted = predicted.reshape(-1, predicted.shape[-1])[:, :3]
    count = min(len(predicted), end - origin)
    predicted = predicted[:count]
    return predicted, integrate_pose(pose[origin - 1], predicted, dt)


def predict_plant(velocity, thrust, pose, dt, origin, end):
    state0 = np.concatenate((pose[origin - 1], velocity[origin - 1]))
    rolled = rollout(state0, thrust[origin - 1 : end - 1], dt)[1:]
    return rolled[:, 3:6], rolled[:, 0:3]


def predict(name, kind, model, velocity, thrust, pose, time, dt, origin, end):
    if kind == "plant":
        return predict_plant(velocity, thrust, pose, dt, origin, end)
    if name == "EDMD-KoNODE":
        return predict_edmd_konode(model, velocity, thrust, pose, dt, origin, end)
    if kind == "window":
        return predict_window(model, velocity, thrust, pose, dt, origin, end)
    if kind == "causal":
        return predict_causal(model, velocity, thrust, pose, dt, origin, end)
    raise KeyError(kind)


def rmse(predicted, truth) -> float:
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(error * error, axis=1))))


def channel_rmse(predicted, truth) -> np.ndarray:
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return np.sqrt(np.mean(error * error, axis=0))


def score_row(episode, horizon, name, velocity, pose, truth_velocity, truth_pose):
    velocity_error = channel_rmse(velocity, truth_velocity)
    pose_error = channel_rmse(pose, truth_pose)
    return {
        "episode": episode,
        "horizon": horizon,
        "model": name,
        "rmse_u": velocity_error[0],
        "rmse_v": velocity_error[1],
        "rmse_r": velocity_error[2],
        "rmse_xy": rmse(pose[:, :2], truth_pose[:, :2]),
        "rmse_psi": pose_error[2],
    }


def draw_series(axis, time, truth, curves, ylabel):
    axis.plot(time, truth, color="black", linewidth=1.8, label="truth", zorder=3)
    for curve in curves:
        axis.plot(
            curve["time"],
            curve["values"],
            color=curve["color"],
            linewidth=1.2,
            label=curve["name"],
        )
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)


def save_rollout_figure(path, title, truth_time, truth_pose, truth_velocity, curves):
    figure = plt.figure(figsize=(12.5, 10.5))
    grid = figure.add_gridspec(4, 2, height_ratios=[1.45, 1.0, 1.0, 1.0])
    axis_xy = figure.add_subplot(grid[0, :])
    axis_xy.plot(truth_pose[:, 0], truth_pose[:, 1], color="black", linewidth=1.8, label="truth")
    for curve in curves:
        axis_xy.plot(
            curve["pose"][:, 0],
            curve["pose"][:, 1],
            color=curve["color"],
            linewidth=1.2,
            label=f"{curve['name']}  xy {curve['rmse_xy']:.2f} m",
        )
    axis_xy.set_aspect("equal", adjustable="datalim")
    axis_xy.set_xlabel("x (m)")
    axis_xy.set_ylabel("y (m)")
    axis_xy.set_title(title)
    axis_xy.grid(True, alpha=0.3)
    axis_xy.legend(loc="best", fontsize=8)

    panels = (
        (figure.add_subplot(grid[1, 0]), 0, "u (m/s)", "velocity"),
        (figure.add_subplot(grid[1, 1]), 1, "v (m/s)", "velocity"),
        (figure.add_subplot(grid[2, 0]), 2, "r (rad/s)", "velocity"),
        (figure.add_subplot(grid[2, 1]), 2, "psi (rad)", "pose"),
        (figure.add_subplot(grid[3, 0]), 0, "x (m)", "pose"),
        (figure.add_subplot(grid[3, 1]), 1, "y (m)", "pose"),
    )
    for axis, channel, ylabel, source in panels:
        truth = truth_velocity[:, channel] if source == "velocity" else truth_pose[:, channel]
        drawn = []
        for curve in curves:
            values = curve["velocity"][:, channel] if source == "velocity" else curve["pose"][:, channel]
            drawn.append(
                {"name": curve["name"], "color": curve["color"], "time": curve["time"], "values": values}
            )
        draw_series(axis, truth_time, truth, drawn, ylabel)
    panels[-2][0].set_xlabel("time (s)")
    panels[-1][0].set_xlabel("time (s)")
    panels[0][0].legend(loc="best", fontsize=7, ncol=3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_segment_figure(path, title, truth_pose, segments):
    figure, axis = plt.subplots(figsize=(8.2, 7.2))
    axis.plot(truth_pose[:, 0], truth_pose[:, 1], color="black", linewidth=1.6, label="truth", zorder=2)
    seen = set()
    for segment in segments:
        label = segment["name"] if segment["name"] not in seen else None
        seen.add(segment["name"])
        axis.plot(
            segment["pose"][:, 0],
            segment["pose"][:, 1],
            color=segment["color"],
            linewidth=1.15,
            alpha=0.9,
            label=label,
        )
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def rollout_curves(predictors, models, velocity, thrust, pose, time, dt, origin, end):
    curves = []
    rows = []
    truth_velocity = velocity[origin:end]
    truth_pose = pose[origin:end]
    truth_time = time[origin:end]
    for name, kind, color in PREDICTORS:
        if name != "plant" and models.get(name) is None:
            continue
        try:
            predicted_velocity, predicted_pose = predict(
                name, kind, models.get(name), velocity, thrust, pose, time, dt, origin, end
            )
        except Exception as error:
            print(f"  {name} 预测失败: {error}")
            continue
        count = min(len(predicted_velocity), len(predicted_pose), len(truth_velocity))
        predicted_velocity = predicted_velocity[:count]
        predicted_pose = predicted_pose[:count]
        row = score_row(
            "",
            end - origin,
            name,
            predicted_velocity,
            predicted_pose,
            truth_velocity[:count],
            truth_pose[:count],
        )
        if name == "plant" and row["rmse_xy"] > 1e-6:
            raise RuntimeError(f"船模开环没有复现记录轨迹，位置 RMSE {row['rmse_xy']}")
        curves.append(
            {
                "name": name,
                "color": color,
                "time": truth_time[:count],
                "velocity": predicted_velocity,
                "pose": predicted_pose,
                "rmse_xy": row["rmse_xy"],
            }
        )
        rows.append(row)
    return curves, rows, truth_time, truth_pose, truth_velocity


def main():
    parser = argparse.ArgumentParser(description="开环预测这条船的测试集并保存轨迹图")
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--test-dir", type=Path, default=DATA_DIR / "processed" / "test")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--short-horizon", type=int, default=SHORT_HORIZON)
    args = parser.parse_args()

    episodes = sorted(args.test_dir.glob("*.csv"))
    if not episodes:
        raise FileNotFoundError(f"没有测试集: {args.test_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = load_predictors(args.model_root)

    rows = []
    for episode in episodes:
        time, pose, velocity, thrust, dt = read_episode(episode)
        origin = args.context + 1
        print(f"{episode.name}: {len(velocity)} 步, dt={dt:.3f} s, 从第 {origin} 步开环")

        curves, scored, truth_time, truth_pose, truth_velocity = rollout_curves(
            PREDICTORS, models, velocity, thrust, pose, time, dt, origin, len(velocity)
        )
        for row in scored:
            row["episode"] = episode.stem
            row["horizon"] = "full"
        rows.extend(scored)
        save_rollout_figure(
            args.output_dir / f"{episode.stem}_openloop.png",
            f"{episode.stem} open-loop, full episode",
            truth_time,
            truth_pose,
            truth_velocity,
            curves,
        )

        for horizon in SCORE_HORIZONS:
            short_end = min(len(velocity), origin + int(horizon))
            curves, scored, truth_time, truth_pose, truth_velocity = rollout_curves(
                PREDICTORS, models, velocity, thrust, pose, time, dt, origin, short_end
            )
            for row in scored:
                row["episode"] = episode.stem
                row["horizon"] = int(horizon)
            rows.extend(scored)
            if int(horizon) == args.short_horizon:
                save_rollout_figure(
                    args.output_dir / f"{episode.stem}_horizon{args.short_horizon}.png",
                    f"{episode.stem} open-loop, first {args.short_horizon} steps",
                    truth_time,
                    truth_pose,
                    truth_velocity,
                    curves,
                )

        segments = []
        for start in range(origin, len(velocity) - 1, args.short_horizon):
            end = min(len(velocity), start + args.short_horizon)
            window_curves, _, _, _, _ = rollout_curves(
                PREDICTORS, models, velocity, thrust, pose, time, dt, start, end
            )
            segments.extend(window_curves)
        save_segment_figure(
            args.output_dir / f"{episode.stem}_segments.png",
            f"{episode.stem} open-loop segments of {args.short_horizon} steps",
            pose,
            segments,
        )

    table_path = args.output_dir / "open_loop_rmse.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["episode", "horizon", "model", "rmse_u", "rmse_v", "rmse_r", "rmse_xy", "rmse_psi"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"图和误差表在 {args.output_dir}")
    models_seen = []
    for row in rows:
        if row["model"] not in models_seen:
            models_seen.append(row["model"])
    for horizon in ("full",) + SCORE_HORIZONS:
        print(f"开环 {horizon} 步，测试集平均")
        for name in models_seen:
            chosen = [row for row in rows if row["model"] == name and row["horizon"] == horizon]
            if not chosen:
                continue
            print(
                f"  {name:12s} "
                f"u {np.mean([row['rmse_u'] for row in chosen]):.4f}  "
                f"v {np.mean([row['rmse_v'] for row in chosen]):.4f}  "
                f"r {np.mean([row['rmse_r'] for row in chosen]):.4f}  "
                f"xy {np.mean([row['rmse_xy'] for row in chosen]):.3f} m"
            )


if __name__ == "__main__":
    main()
