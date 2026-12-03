"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

import concurrent.futures
import importlib.util
import json
import os
import pathlib
import sys
from typing import Any

import flax.traverse_util
import numpy as np
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
        framework="pytorch",
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def _build_key_mapping(repack_transform: transforms.RepackTransform | None) -> dict[str, str]:
    """Build reverse mapping from dataset keys to model keys.
    
    RepackTransform.structure defines the logical model keys, and these keys
    are preserved throughout the pipeline (AlohaInputsWithDepthAndTactile no
    longer renames them). The keys flow as:
    
        LeRobot dataset -> RepackTransform -> AlohaInputs -> Normalize
        
    Examples:
        - "observation.images.pikaDepthCamera" -> "images/cam_left_wrist"
        - "observation.depths.pikaDepthCamera_right_arm_tactile_left" -> "depths/tactile_depth_0"
        - "observation.force3d.right_arm_tactile_left_force" -> "tactile_force3d/tactile_force3d_0"
        - "observation.force6d.right_arm_tactile_left_forceresultant" -> "force6d/force6d_0"
    
    Returns:
        {dataset_key: model_key} mapping
    """
    key_mapping = {}
    
    if repack_transform is None:
        return key_mapping
    
    # Flatten the structure to get all mappings
    flat_structure = transforms.flatten_dict(repack_transform.structure)
    
    # Build reverse mapping: dataset_key -> model_key
    for model_key, dataset_key in flat_structure.items():
        if isinstance(dataset_key, str):
            # Keys are no longer renamed by AlohaInputs, so we use them as-is
            key_mapping[dataset_key] = model_key
    
    return key_mapping


def _load_lerobot_stats(directory: pathlib.Path, repack_transform: transforms.RepackTransform | None = None) -> dict[str, normalize.NormStats] | None:
    """Load stats from meta/stats.json (lerobot format) if it exists.
    
    Converts dataset keys to model keys using repack_transform mapping.
    
    Args:
        directory: Directory containing meta/stats.json
        repack_transform: RepackTransform containing key mappings (optional)
    
    Returns None if the file doesn't exist.
    """
    lerobot_stats_path = directory / "meta" / "stats.json"
    if not lerobot_stats_path.exists():
        return None
    
    lerobot_stats = json.loads(lerobot_stats_path.read_text())
    
    # Build key mapping from dataset keys to model keys
    key_mapping = _build_key_mapping(repack_transform)
    
    # Extract key types from repack_transform structure
    # Keys are preserved from RepackTransform, so we can directly infer types
    key_types = {}
    if repack_transform is not None:
        for top_level_key, value in repack_transform.structure.items():
            if isinstance(value, dict):
                # Nested structure: images, depths, tactile_force3d, force6d
                for sub_key in value.keys():
                    model_key = f"{top_level_key}/{sub_key}"
                    key_types[model_key] = top_level_key
            else:
                # Flat structure: state, actions
                key_types[top_level_key] = top_level_key
    
    # Convert lerobot format to openpi format
    # Lerobot format: {"key": {"mean": [...], "std": [...], "min": [...], "max": [...]}}
    # Openpi format: {"key": NormStats(mean=..., std=..., q01=..., q99=...)}
    result = {}
    
    # Process each key in lerobot_stats
    for dataset_key, stats_dict in lerobot_stats.items():
        if not isinstance(stats_dict, dict):
            continue
        
        # Skip non-statistic keys (count, etc.)
        if "mean" not in stats_dict:
            continue
        
        # Map dataset key to model key
        model_key = key_mapping.get(dataset_key, dataset_key)
        
        # Extract mean and std
        mean = np.array(stats_dict.get("mean", []))
        std = np.array(stats_dict.get("std", []))
        
        # For quantiles, use min/max if available, otherwise set to None
        q01 = None
        q99 = None
        if "min" in stats_dict and "max" in stats_dict:
            # Use min/max as approximate quantiles
            q01 = np.array(stats_dict["min"])
            q99 = np.array(stats_dict["max"])
        elif "q01" in stats_dict and "q99" in stats_dict:
            q01 = np.array(stats_dict["q01"])
            q99 = np.array(stats_dict["q99"])
        
        # Reshape statistics based on key type (inferred from repack_transform)
        # Normalize transform expects: stats[..., : x.shape[-1]]
        # Only reshape if the current shape doesn't match expectations
        
        key_type = key_types.get(model_key, None)
        
        # Handle different data types based on repack_transform structure
        if key_type == "images":
            # RGB images: stats should be (3,) for channel-wise normalization
            # Lerobot may store as (3, 1, 1), reshape to (3,) only if needed
            if mean.ndim == 3 and mean.shape[1] == 1 and mean.shape[2] == 1:
                mean = mean[:, 0, 0]  # (C, 1, 1) -> (C,)
                std = std[:, 0, 0]
                if q01 is not None:
                    q01 = q01[:, 0, 0]
                if q99 is not None:
                    q99 = q99[:, 0, 0]
            elif mean.ndim == 2 and mean.shape[1] == 1:
                mean = mean[:, 0]  # (C, 1) -> (C,)
                std = std[:, 0]
                if q01 is not None:
                    q01 = q01[:, 0]
                if q99 is not None:
                    q99 = q99[:, 0]
        
        elif key_type == "depths":
            # Depth images: stats should be (1,) for single-channel normalization
            # Lerobot may store as (3, 1, 1) or (1, 1, 1), reshape to (1,)
            if mean.ndim == 3 and mean.shape[1] == 1 and mean.shape[2] == 1:
                # Take first channel if stored as RGB
                mean = mean[0:1, 0, 0]  # (C, 1, 1) -> (1,)
                std = std[0:1, 0, 0]
                if q01 is not None:
                    q01 = q01[0:1, 0, 0]
                if q99 is not None:
                    q99 = q99[0:1, 0, 0]
            elif mean.ndim == 2 and mean.shape[1] == 1:
                mean = mean[0:1, 0]  # (C, 1) -> (1,)
                std = std[0:1, 0]
                if q01 is not None:
                    q01 = q01[0:1, 0]
                if q99 is not None:
                    q99 = q99[0:1, 0]
            elif mean.ndim == 1 and mean.shape[0] != 1:
                # Already 1D but wrong channel count, take first channel
                mean = mean[0:1]  # (C,) -> (1,)
                std = std[0:1]
                if q01 is not None:
                    q01 = q01[0:1]
                if q99 is not None:
                    q99 = q99[0:1]
        
        elif key_type == "tactile_force3d":
            # Tactile force3d: stats should be (3,) for channel-wise normalization
            # Lerobot may store as (H, W, 3), aggregate over spatial dimensions
            if mean.ndim == 3 and mean.shape[2] == 3:
                # (H, W, 3) -> (3,) by averaging over spatial dimensions
                mean = np.mean(mean, axis=(0, 1))  # (3,)
                std = np.mean(std, axis=(0, 1))  # (3,) - approximate
                if q01 is not None:
                    q01 = np.min(q01, axis=(0, 1))  # (3,) - take min across spatial dims
                if q99 is not None:
                    q99 = np.max(q99, axis=(0, 1))  # (3,) - take max across spatial dims
        
        # For force6d, state, actions: usually already correct shape (1D vector), no special handling needed
        
        # Ensure arrays are at least 1D
        if mean.ndim == 0:
            mean = mean[None]
        if std.ndim == 0:
            std = std[None]
        if q01 is not None and q01.ndim == 0:
            q01 = q01[None]
        if q99 is not None and q99.ndim == 0:
            q99 = q99[None]
        
        result[model_key] = normalize.NormStats(mean=mean, std=std, q01=q01, q99=q99)
    
    return result


def _is_valid_lerobot_root(root: pathlib.Path) -> bool:
    """Return True if root looks like a LeRobot dataset directory with Parquet files."""
    if not (root / "meta" / "info.json").is_file():
        return False
    data_dir = root / "data"
    return data_dir.is_dir() and any(data_dir.rglob("*.parquet"))


def _resolve_lerobot_root(repo_id: str | None) -> pathlib.Path | None:
    """Locate a local or cached LeRobot Parquet dataset directory without video loading."""
    if not repo_id or repo_id == "fake":
        return None

    local_path = pathlib.Path(repo_id)
    if local_path.exists():
        return local_path if _is_valid_lerobot_root(local_path) else None

    if local_path.is_absolute() or repo_id.startswith((".", "/", "~")):
        return None

    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: PLC0415

        meta = LeRobotDatasetMetadata(repo_id)
        root = pathlib.Path(meta.root)
        if _is_valid_lerobot_root(root):
            return root
    except Exception:
        return None
    return None


def _load_lerobot_tasks(dataset_root: pathlib.Path) -> dict[int, str]:
    """Load task_index -> task text mapping from meta/tasks.jsonl if present."""
    tasks_path = dataset_root / "meta" / "tasks.jsonl"
    if not tasks_path.is_file():
        return {}
    tasks: dict[int, str] = {}
    for raw_line in tasks_path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        entry = json.loads(line)
        if "task_index" in entry and "task" in entry:
            tasks[int(entry["task_index"])] = str(entry["task"])
    return tasks


def _make_visual_placeholder(key: str, feature_meta: dict[str, Any] | None) -> np.ndarray:
    """Create a tiny (C, 1, 1) dummy image/depth placeholder so visual transforms pass without decoding video."""
    shape = feature_meta.get("shape") if isinstance(feature_meta, dict) else None
    is_depth = "depth" in key.lower() or (
        isinstance(shape, list | tuple) and len(shape) == 3 and (shape[-1] == 1 or shape[0] == 1)
    )
    if is_depth:
        return np.zeros((1, 1, 1), dtype=np.uint16)
    return np.zeros((3, 1, 1), dtype=np.uint8)


def _infer_needed_parquet_columns(
    data_config: _config.DataConfig,
    info_json: dict[str, Any],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Determine non-visual Parquet columns to read and tiny dummy placeholders for visual keys."""
    features: dict[str, Any] = info_json.get("features", {}) or {}
    needed_cols: list[str] = []
    seen_cols: set[str] = set()
    dummy_placeholders: dict[str, np.ndarray] = {}

    def _add_col(col: str) -> None:
        if col not in seen_cols:
            seen_cols.add(col)
            needed_cols.append(col)

    # Always include episode_index (and frame_index if available) for episode boundary clamping.
    _add_col("episode_index")
    if "frame_index" in features:
        _add_col("frame_index")

    if getattr(data_config, "prompt_from_task", False):
        _add_col("task_index")

    referenced_keys: list[str] = []
    repack_transforms = getattr(data_config, "repack_transforms", None)
    if repack_transforms is not None:
        for transform in repack_transforms.inputs:
            if isinstance(transform, transforms.RepackTransform):
                flat = transforms.flatten_dict(transform.structure)
                referenced_keys.extend(k for k in flat.values() if isinstance(k, str))

    action_sequence_keys = getattr(data_config, "action_sequence_keys", ("action",))
    referenced_keys.extend(k for k in action_sequence_keys if isinstance(k, str))

    # If no RepackTransform was specified, include all features from info.json.
    if not referenced_keys:
        referenced_keys.extend(features.keys())

    for key in referenced_keys:
        feat_meta = features.get(key)
        feat_dtype = feat_meta.get("dtype") if isinstance(feat_meta, dict) else None
        if feat_dtype in ("video", "image"):
            dummy_placeholders[key] = _make_visual_placeholder(key, feat_meta)
        elif key == "prompt" and key not in features:
            # Synthesized from task_index + meta/tasks.jsonl when prompt_from_task=True.
            continue
        elif feat_meta is not None or not features:
            _add_col(key)
        elif any(tok in key.lower() for tok in ("image", "rgb", "depth", "video")):
            dummy_placeholders[key] = _make_visual_placeholder(key, None)

    return needed_cols, dummy_placeholders


def _series_to_ndarray(series: Any, target_dtype: str | None = None) -> np.ndarray:
    """Convert a Polars Series (including List/Array columns) to a dense numpy ndarray."""
    arr = series.to_numpy()
    if arr.dtype == object and len(arr) > 0:
        arr = np.stack([np.asarray(x) for x in arr], axis=0)
    if target_dtype is not None:
        try:
            np_dtype = np.dtype(target_dtype)
            if arr.dtype != np_dtype:
                arr = arr.astype(np_dtype)
        except TypeError:
            pass
    return arr


def _process_parquet_chunk(
    args: tuple[
        list[tuple[str, list[int] | None]],
        list[str],
        dict[str, str],
        tuple[str, ...],
        int,
        dict[str, np.ndarray],
        dict[int, str],
        bool,
        list[Any],
    ],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Top-level picklable worker that reads Parquet files and runs openpi transforms."""
    import polars as pl  # noqa: PLC0415

    (
        file_specs,
        cols_to_read,
        col_dtypes,
        action_sequence_keys,
        action_horizon,
        dummy_placeholders,
        tasks_map,
        prompt_from_task,
        transform_fns,
    ) = args

    action_key_set = set(action_sequence_keys)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []

    for file_path, selected_indices in file_specs:
        frame_df = pl.read_parquet(file_path, columns=cols_to_read)
        n_rows = len(frame_df)
        if n_rows == 0:
            continue

        col_arrays = {col: _series_to_ndarray(frame_df[col], col_dtypes.get(col)) for col in cols_to_read}

        # Precompute each row's episode exclusive end index for action_horizon clamping.
        row_ep_end = np.full(n_rows, n_rows, dtype=np.int64)
        if "episode_index" in col_arrays:
            ep_ids = np.asarray(col_arrays["episode_index"]).reshape(-1)
            change_points = np.flatnonzero(ep_ids[1:] != ep_ids[:-1]) + 1
            starts = np.concatenate(([0], change_points))
            ends = np.concatenate((change_points, [n_rows]))
            for start, end in zip(starts, ends, strict=True):
                row_ep_end[start:end] = end

        indices_iter = range(n_rows) if selected_indices is None else selected_indices
        for row_idx in indices_iter:
            ep_end = int(row_ep_end[row_idx])
            win_idx = np.minimum(np.arange(row_idx, row_idx + action_horizon), ep_end - 1)
            sample: dict[str, Any] = {}
            for col, arr in col_arrays.items():
                if col in action_key_set:
                    sample[col] = arr[win_idx]
                else:
                    sample[col] = arr[row_idx]
            for ph_key, ph_val in dummy_placeholders.items():
                sample[ph_key] = ph_val.copy()
            if prompt_from_task and tasks_map and "task_index" in sample:
                task_idx = int(sample["task_index"])
                if task_idx in tasks_map:
                    sample["prompt"] = tasks_map[task_idx]

            for fn in transform_fns:
                sample = fn(sample)

            if "state" in sample:
                states.append(np.asarray(sample["state"]))
            if "actions" in sample:
                actions.append(np.asarray(sample["actions"]))

    state_arr = np.stack(states, axis=0) if states else None
    action_arr = np.stack(actions, axis=0) if actions else None
    return state_arr, action_arr


def _build_file_chunks(
    file_specs: list[tuple[str, list[int] | None]],
    num_workers: int,
) -> list[list[tuple[str, list[int] | None]]]:
    """Group Parquet file specs into balanced chunks for multiprocessing."""
    if not file_specs:
        return []
    if num_workers <= 0:
        return [[spec] for spec in file_specs]
    target_chunks = max(num_workers * 4, 1)
    chunk_size = max(1, min(8, len(file_specs) // target_chunks))
    return [file_specs[i : i + chunk_size] for i in range(0, len(file_specs), chunk_size)]


def _compute_stats_fast_parquet(
    dataset_root: pathlib.Path,
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    num_workers: int,
    max_frames: int | None = None,
) -> dict[str, normalize.NormStats]:
    """Compute state/actions NormStats directly from LeRobot Parquet files using Polars."""
    import polars as pl  # noqa: PLC0415

    info_json = json.loads((dataset_root / "meta" / "info.json").read_text())
    parquet_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {dataset_root / 'data'}")

    needed_cols, dummy_placeholders = _infer_needed_parquet_columns(data_config, info_json)
    available_cols = set(pl.read_parquet_schema(parquet_files[0]).keys())
    cols_to_read = [c for c in needed_cols if c in available_cols]

    features_meta: dict[str, Any] = info_json.get("features", {}) or {}
    col_dtypes = {
        col: str(features_meta[col]["dtype"])
        for col in cols_to_read
        if isinstance(features_meta.get(col), dict) and "dtype" in features_meta[col]
    }

    prompt_from_task = bool(getattr(data_config, "prompt_from_task", False))
    tasks_map = _load_lerobot_tasks(dataset_root) if prompt_from_task else {}
    action_sequence_keys = tuple(getattr(data_config, "action_sequence_keys", ("action",)))
    transform_fns: list[Any] = [
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        RemoveStrings(),
    ]

    # Compute exact row counts per file so total_frames and max_frames sampling are exact.
    count_col = cols_to_read[0] if cols_to_read else next(iter(available_cols))
    file_lengths = [len(pl.read_parquet(f, columns=[count_col])) for f in parquet_files]
    total_frames = sum(file_lengths)

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    if max_frames is not None and max_frames < total_frames:
        num_batches = max_frames // batch_size
        target_frames = num_batches * batch_size
        if target_frames == 0:
            return {key: s.get_statistics() for key, s in stats.items()}

        try:
            import torch  # noqa: PLC0415

            gen = torch.Generator()
            gen.manual_seed(0)
            selected_global = torch.randperm(total_frames, generator=gen)[:target_frames].tolist()
        except ImportError:
            rng = np.random.default_rng(0)
            selected_global = rng.permutation(total_frames)[:target_frames].tolist()

        cumulative_ends = np.cumsum(file_lengths)
        per_file_positions: dict[int, list[tuple[int, int]]] = {}
        for out_pos, g_idx in enumerate(selected_global):
            f_idx = int(np.searchsorted(cumulative_ends, g_idx, side="right"))
            f_start = int(cumulative_ends[f_idx - 1]) if f_idx > 0 else 0
            per_file_positions.setdefault(f_idx, []).append((out_pos, int(g_idx) - f_start))

        ordered_f_indices = sorted(per_file_positions.keys())
        file_specs: list[tuple[str, list[int] | None]] = [
            (str(parquet_files[f_idx]), [local_idx for _, local_idx in per_file_positions[f_idx]])
            for f_idx in ordered_f_indices
        ]
        chunk_out_positions: list[list[int]] = []
        file_chunks = _build_file_chunks(file_specs, num_workers)
        spec_idx = 0
        for chunk in file_chunks:
            positions: list[int] = []
            for _ in chunk:
                f_idx = ordered_f_indices[spec_idx]
                positions.extend(out_pos for out_pos, _ in per_file_positions[f_idx])
                spec_idx += 1
            chunk_out_positions.append(positions)

        worker_args = [
            (
                chunk,
                cols_to_read,
                col_dtypes,
                action_sequence_keys,
                action_horizon,
                dummy_placeholders,
                tasks_map,
                prompt_from_task,
                transform_fns,
            )
            for chunk in file_chunks
        ]

        if num_workers > 0 and len(worker_args) > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
                chunk_results = list(executor.map(_process_parquet_chunk, worker_args))
        else:
            chunk_results = [_process_parquet_chunk(arg) for arg in worker_args]

        ordered_states: list[np.ndarray | None] = [None] * target_frames
        ordered_actions: list[np.ndarray | None] = [None] * target_frames
        for positions, (c_states, c_actions) in zip(chunk_out_positions, chunk_results, strict=True):
            if c_states is not None:
                for i, out_pos in enumerate(positions):
                    ordered_states[out_pos] = c_states[i]
            if c_actions is not None:
                for i, out_pos in enumerate(positions):
                    ordered_actions[out_pos] = c_actions[i]

        for b in tqdm.tqdm(range(num_batches), total=num_batches, desc="Computing stats (fast parquet)"):
            start = b * batch_size
            end = start + batch_size
            if ordered_states[start] is not None:
                stats["state"].update(np.stack(ordered_states[start:end], axis=0))
            if ordered_actions[start] is not None:
                stats["actions"].update(np.stack(ordered_actions[start:end], axis=0))

        return {key: s.get_statistics() for key, s in stats.items()}

    # Full sequential dataset mode: stream chunks in strict order with O(chunk) memory.
    num_batches = total_frames // batch_size
    file_specs = [(str(f), None) for f in parquet_files]
    file_chunks = _build_file_chunks(file_specs, num_workers)
    worker_args = [
        (
            chunk,
            cols_to_read,
            col_dtypes,
            action_sequence_keys,
            action_horizon,
            dummy_placeholders,
            tasks_map,
            prompt_from_task,
            transform_fns,
        )
        for chunk in file_chunks
    ]

    state_buf: np.ndarray | None = None
    action_buf: np.ndarray | None = None
    batches_fed = 0

    def _consume_chunk(chunk_states: np.ndarray | None, chunk_actions: np.ndarray | None) -> None:
        nonlocal state_buf, action_buf, batches_fed
        if chunk_states is not None:
            state_buf = chunk_states if state_buf is None else np.concatenate([state_buf, chunk_states], axis=0)
        if chunk_actions is not None:
            action_buf = chunk_actions if action_buf is None else np.concatenate([action_buf, chunk_actions], axis=0)

        avail = len(state_buf) if state_buf is not None else (len(action_buf) if action_buf is not None else 0)
        while avail >= batch_size and batches_fed < num_batches:
            if state_buf is not None:
                stats["state"].update(state_buf[:batch_size])
                state_buf = state_buf[batch_size:]
            if action_buf is not None:
                stats["actions"].update(action_buf[:batch_size])
                action_buf = action_buf[batch_size:]
            batches_fed += 1
            avail -= batch_size

    if num_workers > 0 and len(worker_args) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            for c_states, c_actions in tqdm.tqdm(
                executor.map(_process_parquet_chunk, worker_args),
                total=len(worker_args),
                desc="Computing stats (fast parquet)",
            ):
                _consume_chunk(c_states, c_actions)
    else:
        for arg in tqdm.tqdm(worker_args, total=len(worker_args), desc="Computing stats (fast parquet)"):
            c_states, c_actions = _process_parquet_chunk(arg)
            _consume_chunk(c_states, c_actions)

    return {key: s.get_statistics() for key, s in stats.items()}


def main(
    config_name: str,
    max_frames: int | None = None,
    num_workers: int | None = None,
    batch_size: int | None = None,
    use_full_dataloader: bool = False,  # noqa: FBT001, FBT002
):
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    effective_batch_size = batch_size if batch_size is not None else config.batch_size
    fallback_num_workers = num_workers if num_workers is not None else config.num_workers

    # Try to load existing stats from meta/stats.json
    output_path = config.assets_dirs / (data_config.asset_id or data_config.repo_id)
    # Get RepackTransform from data_config to map dataset keys to model keys
    repack_transform = None
    if hasattr(data_config, 'repack_transforms') and data_config.repack_transforms:
        for transform in data_config.repack_transforms.inputs:
            if isinstance(transform, transforms.RepackTransform):
                repack_transform = transform
                break
    existing_stats = _load_lerobot_stats(output_path, repack_transform)
    
    if existing_stats is not None:
        print(f"Loaded existing stats from {output_path / 'meta' / 'stats.json'}")
        print(f"Found {len(existing_stats)} keys in existing stats")
    else:
        print(f"No existing stats found at {output_path / 'meta' / 'stats.json'}")
        existing_stats = {}

    has_polars = "polars" in sys.modules or importlib.util.find_spec("polars") is not None
    lerobot_root = (
        _resolve_lerobot_root(data_config.repo_id)
        if not use_full_dataloader and data_config.rlds_data_dir is None and has_polars
        else None
    )

    if lerobot_root is not None:
        fast_num_workers = num_workers if num_workers is not None else min(os.cpu_count() or 1, 8)
        print(f"Using fast Parquet path at {lerobot_root} (num_workers={fast_num_workers}, batch_size={effective_batch_size})")
        norm_stats = _compute_stats_fast_parquet(
            dataset_root=lerobot_root,
            data_config=data_config,
            action_horizon=config.model.action_horizon,
            batch_size=effective_batch_size,
            num_workers=fast_num_workers,
            max_frames=max_frames,
        )
    else:
        if data_config.rlds_data_dir is not None:
            data_loader, num_batches = create_rlds_dataloader(
                data_config, config.model.action_horizon, effective_batch_size, max_frames
            )
        else:
            if use_full_dataloader:
                print("Using full DataLoader (CPU-only).")
            data_loader, num_batches = create_torch_dataloader(
                data_config,
                config.model.action_horizon,
                effective_batch_size,
                config.model,
                fallback_num_workers,
                max_frames,
            )

        # Only compute stats for state and actions
        keys = ["state", "actions"]
        stats = {key: normalize.RunningStats() for key in keys}

        for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
            for key in keys:
                if key in batch:
                    stats[key].update(np.asarray(batch[key]))

        # Combine computed statistics
        norm_stats = {key: s.get_statistics() for key, s in stats.items()}
    
    # Copy other keys from existing stats (excluding state and actions which must be recomputed)
    excluded_keys = {"state", "actions"}
    for key, value in existing_stats.items():
        if key not in excluded_keys:
            norm_stats[key] = value
            print(f"Copied stats for key: {key}")
    
    # Ensure state and actions are always recomputed (not copied from existing stats)
    if "state" in existing_stats:
        print("Note: 'state' stats were found in meta/stats.json but will be recomputed")
    if "actions" in existing_stats:
        print("Note: 'actions' stats were found in meta/stats.json but will be recomputed")

    print(f"Writing stats to: {output_path}")
    print(f"Total keys in output: {len(norm_stats)}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    tyro.cli(main)
