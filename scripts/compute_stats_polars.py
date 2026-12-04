"""Fast, zero-JAX norm_stats computation for LeRobotAlohaDataConfig (adapt_to_pi=False)."""

import argparse
import json
import pathlib
import time

import numpy as np
import polars as pl

ALOHA_DIM = 14


def to_2d_array(series: pl.Series, dtype: np.dtype) -> np.ndarray:
    arr = series.to_numpy()
    if arr.ndim == 1 and arr.dtype == object:
        arr = np.vstack(arr)
    return np.asarray(arr, dtype=dtype)


def compute_stats(arr: np.ndarray) -> dict[str, list[float]]:
    d = arr.shape[1]
    cols = [f"c{i}" for i in range(d)]
    # 单次 Lazy 查询合并 4*D 个聚合表达式，由 Polars Rayon 线程池全并行计算并做 CSE 优化
    res = (
        pl.from_numpy(arr, schema=cols)
        .lazy()
        .select(
            pl.all().cast(pl.Float64).mean().name.suffix("__mean"),
            pl.all().cast(pl.Float64).std(ddof=0).name.suffix("__std"),
            pl.all().quantile(0.01, interpolation="linear").name.suffix("__q01"),
            pl.all().quantile(0.99, interpolation="linear").name.suffix("__q99"),
        )
        .collect()
    )
    row = res.row(0)
    return {
        "mean": list(row[0:d]),
        "std": list(row[d : 2 * d]),
        "q01": list(row[2 * d : 3 * d]),
        "q99": list(row[3 * d : 4 * d]),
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

    np_dtype = np.dtype(args.dtype)
    pl_dtype = pl.Float32 if args.dtype == "float32" else pl.Float64

    # Lazy scan: 列裁剪 + List->定长 Array + 类型转换全部下推到 Rust 侧单次 collect
    df = (
        pl.scan_parquet([str(p) for p in parquet_files])
        .select(
            pl.col("episode_index"),
            pl.col("observation.state").cast(pl.Array(pl_dtype, ALOHA_DIM)),
            pl.col("action").cast(pl.Array(pl_dtype, ALOHA_DIM)),
        )
        .collect()
    )
    ep_ids = df["episode_index"].to_numpy()
    states = to_2d_array(df["observation.state"], np_dtype)
    actions = to_2d_array(df["action"], np_dtype)
    n_frames, dim = states.shape

    # 1. state 统计（Polars Lazy 并行聚合）
    state_stats = compute_stats(states)

    # 2. actions 统计（按 episode 向量化构建 action_horizon 窗口 + DeltaActions）
    # make_bool_mask(6, -1, 6, -1): 关节维 True，夹爪维 (6, 13) False
    delta_mask = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
    if dim != len(delta_mask):
        raise ValueError(f"Expected {ALOHA_DIM}-dim state/action for ALOHA, got {dim}")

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
