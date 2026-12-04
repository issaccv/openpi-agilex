"""Fast, zero-JAX norm_stats computation for LeRobotAlohaDataConfig (adapt_to_pi=False)."""

import argparse
import json
import pathlib
import time

import numpy as np
import polars as pl


def to_2d_array(series: pl.Series, dtype: np.dtype) -> np.ndarray:
    arr = series.to_numpy()
    if arr.dtype == object:
        arr = np.vstack(arr)
    return np.asarray(arr, dtype=dtype)


def compute_stats(arr: np.ndarray) -> dict[str, list[float]]:
    # OpenPI RunningStats 使用总体标准差 (ddof=0)
    mean = arr.mean(axis=0, dtype=np.float64)
    std = arr.std(axis=0, ddof=0, dtype=np.float64)
    q01, q99 = np.quantile(arr, [0.01, 0.99], axis=0)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=pathlib.Path("/home/agilex/data_lerobot"))
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("./assets/pi05_aloha_lora_16g/cobot_magic_local"),
    )
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--no-delta", action="store_true", help="Disable DeltaActions (use_delta_joint_actions=False)")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    args = parser.parse_args()

    t0 = time.perf_counter()
    parquet_files = sorted((args.dataset_dir / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {args.dataset_dir / 'data'}")

    # Polars 底层 Rayon 多线程自动并行读取所有 Parquet，无需 Python 多进程
    df = pl.read_parquet(
        parquet_files,
        columns=["episode_index", "observation.state", "action"],
    )
    np_dtype = np.dtype(args.dtype)
    ep_ids = df["episode_index"].to_numpy()
    states = to_2d_array(df["observation.state"], np_dtype)
    actions = to_2d_array(df["action"], np_dtype)
    n_frames, dim = states.shape

    # 1. state 统计（直接全量向量化）
    state_stats = compute_stats(states)

    # 2. actions 统计（按 episode 向量化构建 action_horizon 窗口 + DeltaActions）
    # make_bool_mask(6, -1, 6, -1): 关节维 True，夹爪维 (6, 13) False
    delta_mask = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
    if dim != len(delta_mask):
        raise ValueError(f"Expected 14-dim state/action for ALOHA, got {dim}")

    change_points = np.flatnonzero(ep_ids[1:] != ep_ids[:-1]) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points, [n_frames]))

    h = args.action_horizon
    all_actions = np.empty((n_frames, h, dim), dtype=np_dtype)
    offsets = np.arange(h)[None, :]

    for start, end in zip(starts, ends, strict=True):
        length = end - start
        win_idx = np.minimum(np.arange(length)[:, None] + offsets, length - 1)
        ep_actions = actions[start:end][win_idx]  # (L, H, D)
        if not args.no_delta:
            ep_actions[:, :, delta_mask] -= states[start:end, None, delta_mask]
        all_actions[start:end] = ep_actions

    action_stats = compute_stats(all_actions.reshape(-1, dim))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "norm_stats.json"
    out_file.write_text(json.dumps({"norm_stats": {"state": state_stats, "actions": action_stats}}, indent=2))
    print(f"Done: {n_frames} frames ({len(starts)} episodes) in {time.perf_counter() - t0:.2f}s -> {out_file}")


if __name__ == "__main__":
    main()
