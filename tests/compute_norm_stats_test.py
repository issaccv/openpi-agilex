"""TDD unit tests for scripts/compute_norm_stats.py.

Covers:
- PR 1: CPU-only DataLoader (framework="pytorch") & CLI overrides.
- PR 2: Polars Parquet fast path, episode-clamped action_horizon windows,
  Aloha/Pose transforms with dummy image placeholders, multiprocessing order
  preservation, max_frames truncation, strict RunningStats numerical alignment
  (atol=1e-6, rtol=1e-6), and safe fallbacks.

Runs cleanly on CPU-only hosts (without JAX/CUDA/Flax/Torch/Tyro/Polars) using
lightweight stubs backed by real pyarrow.parquet I/O and real RunningStats math.
"""

from __future__ import annotations

from collections.abc import Sequence
import concurrent.futures
import dataclasses
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "compute_norm_stats.py"


def _flatten_dict(d: dict[str, Any], sep: str = "/") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for sub_k, sub_v in _flatten_dict(v, sep=sep).items():
                out[f"{k}{sep}{sub_k}"] = sub_v
        else:
            out[k] = v
    return out


@dataclasses.dataclass
class _StubNormStats:
    mean: np.ndarray
    std: np.ndarray
    q01: np.ndarray | None = None
    q99: np.ndarray | None = None


class _StubRunningStats:
    """Faithful numpy implementation of openpi.shared.normalize.RunningStats."""

    def __init__(self) -> None:
        self._count = 0
        self._mean: np.ndarray | None = None
        self._mean_of_squares: np.ndarray | None = None
        self._min: np.ndarray | None = None
        self._max: np.ndarray | None = None
        self._histograms: list[np.ndarray] | None = None
        self._bin_edges: list[np.ndarray] | None = None
        self._num_quantile_bins = 5000

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch)
        batch = batch.reshape(-1, batch.shape[-1])
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [np.zeros(self._num_quantile_bins) for _ in range(vector_length)]
            self._bin_edges = [
                np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1)
                for i in range(vector_length)
            ]
        else:
            assert self._mean is not None
            assert self._min is not None
            assert self._max is not None
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)
            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements
        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)
        assert self._mean is not None
        assert self._mean_of_squares is not None
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)
        self._update_histograms(batch)

    def _adjust_histograms(self) -> None:
        assert self._histograms is not None
        assert self._bin_edges is not None
        assert self._min is not None
        assert self._max is not None
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)
            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])
            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        assert self._histograms is not None
        assert self._bin_edges is not None
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles: list[float]) -> list[np.ndarray]:
        assert self._histograms is not None
        assert self._bin_edges is not None
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results

    def get_statistics(self) -> _StubNormStats:
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")
        assert self._mean is not None
        assert self._mean_of_squares is not None
        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return _StubNormStats(mean=self._mean, std=stddev, q01=q01, q99=q99)


class _StubDataTransformFn:
    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        return data


@dataclasses.dataclass(frozen=True)
class _StubRepackTransform(_StubDataTransformFn):
    structure: dict[str, Any]

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        def _extract(spec: Any) -> Any:
            if isinstance(spec, dict):
                return {k: _extract(v) for k, v in spec.items()}
            return data[spec]

        return _extract(self.structure)


@dataclasses.dataclass
class _StubGroup:
    inputs: tuple[Any, ...] = ()
    outputs: tuple[Any, ...] = ()


class _StubTransformedDataset:
    def __init__(self, dataset: Any, transforms: list[Any]) -> None:
        self._dataset = dataset
        self._transforms = list(transforms)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self._dataset[idx]
        for fn in self._transforms:
            sample = fn(sample)
        return sample


class _StubIterableTransformedDataset:
    def __init__(self, dataset: Any, transforms: list[Any], *, is_batched: bool = False) -> None:
        self._dataset = dataset
        self._transforms = list(transforms)
        self._is_batched = is_batched

    def __len__(self) -> int:
        return len(self._dataset)

    def __iter__(self):
        yield from self._dataset


@dataclasses.dataclass
class _StubDataConfig:
    repo_id: str | None = "test_repo"
    asset_id: str | None = None
    rlds_data_dir: str | None = None
    action_sequence_keys: Sequence[str] = ("action",)
    prompt_from_task: bool = False
    repack_transforms: _StubGroup = dataclasses.field(default_factory=_StubGroup)
    data_transforms: _StubGroup = dataclasses.field(default_factory=_StubGroup)


class _StubPromptFromLeRobotTask(_StubDataTransformFn):
    def __init__(self, tasks: dict[int, str]) -> None:
        self.tasks = tasks

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "task_index" not in data:
            raise ValueError("Cannot extract prompt without task_index")
        task_index = int(data["task_index"])
        data["prompt"] = self.tasks[task_index]
        return data


class _StubPolarsSeries:
    """PyArrow-backed Polars Series shim for CPU-only Mac test runs."""

    def __init__(self, name: str, values: list[Any]) -> None:
        self.name = name
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def __iter__(self):
        return iter(self._values)

    def to_list(self) -> list[Any]:
        return list(self._values)

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._values)


class _StubPolarsDataFrame:
    """PyArrow-backed Polars DataFrame shim supporting standard Parquet reads."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = {k: list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.height = len(next(iter(self._data.values()), []))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, len(self.columns))

    def __len__(self) -> int:
        return self.height

    def __getitem__(self, key: str) -> _StubPolarsSeries:
        return _StubPolarsSeries(key, self._data[key])

    def select(self, cols: Sequence[str]) -> _StubPolarsDataFrame:
        return _StubPolarsDataFrame({c: self._data[c] for c in cols})

    def slice(self, offset: int, length: int | None = None) -> _StubPolarsDataFrame:
        end = None if length is None else offset + length
        return _StubPolarsDataFrame({c: vals[offset:end] for c, vals in self._data.items()})

    def sort(self, by: str | Sequence[str]) -> _StubPolarsDataFrame:
        keys = [by] if isinstance(by, str) else list(by)
        order = sorted(range(self.height), key=lambda i: tuple(self._data[k][i] for k in keys))
        return _StubPolarsDataFrame({c: [vals[i] for i in order] for c, vals in self._data.items()})

    def to_dict(self, *, as_series: bool = True) -> dict[str, Any]:
        if as_series:
            return {k: _StubPolarsSeries(k, v) for k, v in self._data.items()}
        return {k: list(v) for k, v in self._data.items()}

    def iter_rows(self, *, named: bool = False):
        for i in range(self.height):
            if named:
                yield {k: self._data[k][i] for k in self.columns}
            else:
                yield tuple(self._data[k][i] for k in self.columns)


def _build_polars_shim() -> types.ModuleType:
    pl_mod = types.ModuleType("polars")

    def _read_parquet(source: str | Path | Sequence[str | Path], columns: Sequence[str] | None = None, **_: Any):
        paths = [Path(source)] if isinstance(source, (str, Path)) else [Path(p) for p in source]
        tables = [pq.read_table(p, columns=list(columns) if columns is not None else None) for p in paths]
        merged = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        return _StubPolarsDataFrame(merged.to_pydict())

    def _read_parquet_schema(source: str | Path) -> dict[str, str]:
        schema = pq.read_schema(Path(source))
        return {field.name: str(field.type) for field in schema}

    class _StubLazyFrame:
        def __init__(self, source: str | Path | Sequence[str | Path]) -> None:
            self._source = source
            self._columns: Sequence[str] | None = None

        def select(self, cols: Sequence[str]) -> _StubLazyFrame:
            self._columns = list(cols)
            return self

        def collect_schema(self) -> types.SimpleNamespace:
            first = Path(self._source) if isinstance(self._source, (str, Path)) else Path(self._source[0])
            schema = _read_parquet_schema(first)
            return types.SimpleNamespace(names=lambda: list(schema.keys()))

        def collect(self) -> _StubPolarsDataFrame:
            return _read_parquet(self._source, columns=self._columns)

    pl_mod.DataFrame = _StubPolarsDataFrame
    pl_mod.Series = _StubPolarsSeries
    pl_mod.read_parquet = _read_parquet
    pl_mod.read_parquet_schema = _read_parquet_schema
    pl_mod.scan_parquet = _StubLazyFrame
    return pl_mod


def _build_torch_shim() -> types.ModuleType:
    torch_mod = types.ModuleType("torch")

    class _StubGenerator:
        def __init__(self) -> None:
            self.seed = 0

        def manual_seed(self, seed: int) -> _StubGenerator:
            self.seed = int(seed)
            return self

    class _StubTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)

        def tolist(self) -> list[Any]:
            return self._arr.tolist()

        def numpy(self) -> np.ndarray:
            return self._arr

        def __len__(self) -> int:
            return len(self._arr)

        def __getitem__(self, idx: Any) -> Any:
            val = self._arr[idx]
            return _StubTensor(val) if isinstance(val, np.ndarray) else val

        def __iter__(self):
            return iter(self._arr.tolist())

    def _randperm(n: int, *, generator: _StubGenerator | None = None) -> _StubTensor:
        seed = 0 if generator is None else generator.seed
        rng = np.random.default_rng(seed)
        return _StubTensor(rng.permutation(n))

    torch_mod.Generator = _StubGenerator
    torch_mod.randperm = _randperm
    torch_mod.as_tensor = lambda x: x
    return torch_mod


class _SyntheticDataset:
    """Deterministic dataset yielding known state/actions arrays + a string prompt."""

    def __init__(self, num_samples: int = 24, action_horizon: int = 4) -> None:
        self._num_samples = num_samples
        self._action_horizon = action_horizon
        self.samples = []
        for i in range(num_samples):
            state = np.array([float(i), float(i * 2 + 1)], dtype=np.float32)
            actions = np.stack(
                [np.array([float(i + h) * 0.5, float(-(i + h))], dtype=np.float32) for h in range(action_horizon)],
                axis=0,
            )
            self.samples.append(
                {
                    "observation.state": state,
                    "action": actions,
                    "prompt": f"task_{i}",
                }
            )

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return dict(self.samples[idx])


class _SyntheticRldsDataset:
    """Deterministic batched iterable dataset for RLDS fallback testing."""

    def __init__(self, num_samples: int, batch_size: int, action_horizon: int = 4) -> None:
        self._num_samples = num_samples
        self._batch_size = batch_size
        self._action_horizon = action_horizon

    def __len__(self) -> int:
        return self._num_samples

    def __iter__(self):
        num_batches = self._num_samples // self._batch_size
        for b in range(num_batches):
            base = b * self._batch_size
            states = np.stack(
                [np.array([float(base + i), float((base + i) * 2)], dtype=np.float32) for i in range(self._batch_size)]
            )
            actions = np.stack(
                [
                    np.full((self._action_horizon, 2), float(base + i), dtype=np.float32)
                    for i in range(self._batch_size)
                ]
            )
            yield {"state": states, "actions": actions}


def _install_compute_norm_stats_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    num_samples: int = 24,
    config_batch_size: int = 4,
    config_num_workers: int = 2,
    action_horizon: int = 4,
    rlds_data_dir: str | None = None,
    repo_id: str | None = "test_repo",
    asset_id: str | None = None,
    repack_structure: dict[str, Any] | None = None,
    data_transforms: Sequence[Any] = (),
    action_sequence_keys: Sequence[str] = ("action",),
    prompt_from_task: bool = False,
    lerobot_meta_map: dict[str, Path] | None = None,
) -> tuple[types.ModuleType, dict[str, Any]]:
    """Load scripts/compute_norm_stats.py with faithful stubs and return (module, recorder)."""
    recorder: dict[str, Any] = {
        "jax_devices_calls": 0,
        "jax_device_put_calls": 0,
        "torch_dataloader_calls": [],
        "rlds_dataset_calls": [],
        "rlds_dataloader_calls": [],
        "saved_calls": [],
        "lerobot_metadata_calls": [],
        "running_stats_counts": {},
        "dataset": _SyntheticDataset(num_samples=num_samples, action_horizon=action_horizon),
    }

    def _forbidden_jax_devices() -> None:
        recorder["jax_devices_calls"] += 1
        raise RuntimeError("JAX GPU device init (jax.devices) must not be called in CPU-only TorchDataLoader")

    def _forbidden_make_array(*args: Any, **kwargs: Any) -> None:
        recorder["jax_device_put_calls"] += 1
        raise RuntimeError("JAX GPU transfer (make_array_from_process_local_data) must not be called")

    class _StubTorchDataLoader:
        """Mirrors openpi.training.data_loader.TorchDataLoader framework='jax' vs 'pytorch' behavior."""

        def __init__(
            self,
            dataset: Any,
            local_batch_size: int,
            *,
            sharding: Any = None,
            shuffle: bool = False,
            sampler: Any = None,
            num_batches: int | None = None,
            num_workers: int = 0,
            seed: int = 0,
            framework: str = "jax",
        ) -> None:
            recorder["torch_dataloader_calls"].append(
                {
                    "dataset": dataset,
                    "local_batch_size": local_batch_size,
                    "sharding": sharding,
                    "shuffle": shuffle,
                    "sampler": sampler,
                    "num_batches": num_batches,
                    "num_workers": num_workers,
                    "seed": seed,
                    "framework": framework,
                }
            )
            self._dataset = dataset
            self._local_batch_size = local_batch_size
            self._num_batches = num_batches
            self._sharding = sharding
            # Match real TorchDataLoader.__init__ in src/openpi/training/data_loader.py:420
            if sharding is None and framework == "jax":
                _forbidden_jax_devices()
                self._sharding = "jax_sharding"

        def __iter__(self):
            n = len(self._dataset)
            for count, start in enumerate(range(0, n - self._local_batch_size + 1, self._local_batch_size)):
                if self._num_batches is not None and count >= self._num_batches:
                    return
                items = [self._dataset[i] for i in range(start, start + self._local_batch_size)]
                keys = items[0].keys()
                batch = {k: np.stack([np.asarray(item[k]) for item in items], axis=0) for k in keys}
                if self._sharding is not None:
                    _forbidden_make_array(self._sharding, batch)
                yield batch

    class _StubRLDSDataLoader:
        def __init__(self, dataset: Any, *, sharding: Any = None, num_batches: int | None = None) -> None:
            recorder["rlds_dataloader_calls"].append(
                {"dataset": dataset, "sharding": sharding, "num_batches": num_batches}
            )
            self._dataset = dataset
            self._num_batches = num_batches

        def __iter__(self):
            for count, batch in enumerate(self._dataset):
                if self._num_batches is not None and count >= self._num_batches:
                    return
                yield batch

    if repack_structure is None:
        repack_structure = {
            "state": "observation.state",
            "actions": "action",
        }

    repack_transform = _StubRepackTransform(structure=repack_structure)

    data_config = _StubDataConfig(
        repo_id=repo_id,
        asset_id=asset_id,
        rlds_data_dir=rlds_data_dir,
        action_sequence_keys=tuple(action_sequence_keys),
        prompt_from_task=prompt_from_task,
        repack_transforms=_StubGroup(inputs=(repack_transform,)),
        data_transforms=_StubGroup(inputs=tuple(data_transforms)),
    )
    model_config = types.SimpleNamespace(action_horizon=action_horizon)
    train_config = types.SimpleNamespace(
        assets_dirs=tmp_path,
        model=model_config,
        batch_size=config_batch_size,
        num_workers=config_num_workers,
        data=types.SimpleNamespace(create=lambda assets_dirs, model: data_config),
    )
    recorder["data_config"] = data_config
    recorder["model_config"] = model_config
    recorder["train_config"] = train_config

    # Build stub modules
    flax_mod = types.ModuleType("flax")
    flax_traverse = types.ModuleType("flax.traverse_util")
    flax_traverse.flatten_dict = _flatten_dict
    flax_mod.traverse_util = flax_traverse

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda iterable, **kwargs: iterable

    tyro_mod = types.ModuleType("tyro")
    tyro_mod.cli = lambda fn: fn

    openpi_mod = types.ModuleType("openpi")
    openpi_models = types.ModuleType("openpi.models")
    openpi_model = types.ModuleType("openpi.models.model")
    openpi_model.BaseModelConfig = object

    openpi_shared = types.ModuleType("openpi.shared")
    openpi_normalize = types.ModuleType("openpi.shared.normalize")
    openpi_normalize.NormStats = _StubNormStats

    class _TrackingRunningStats(_StubRunningStats):
        def get_statistics(self) -> _StubNormStats:
            recorder["running_stats_counts"][id(self)] = self._count
            return super().get_statistics()

    openpi_normalize.RunningStats = _TrackingRunningStats

    def _stub_save(directory: Path | str, norm_stats: dict[str, _StubNormStats]) -> None:
        recorder["saved_calls"].append({"directory": Path(directory), "norm_stats": norm_stats})
        out_path = Path(directory) / "norm_stats.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "norm_stats": {
                k: {
                    "mean": np.asarray(v.mean).tolist(),
                    "std": np.asarray(v.std).tolist(),
                    "q01": None if v.q01 is None else np.asarray(v.q01).tolist(),
                    "q99": None if v.q99 is None else np.asarray(v.q99).tolist(),
                }
                for k, v in norm_stats.items()
            }
        }
        out_path.write_text(json.dumps(payload, indent=2))

    openpi_normalize.save = _stub_save

    openpi_training = types.ModuleType("openpi.training")
    openpi_config = types.ModuleType("openpi.training.config")
    openpi_config.DataConfig = _StubDataConfig
    openpi_config.get_config = lambda name: train_config

    openpi_data_loader = types.ModuleType("openpi.training.data_loader")
    openpi_data_loader.Dataset = Any
    openpi_data_loader.TransformedDataset = _StubTransformedDataset
    openpi_data_loader.IterableTransformedDataset = _StubIterableTransformedDataset
    openpi_data_loader.TorchDataLoader = _StubTorchDataLoader
    openpi_data_loader.RLDSDataLoader = _StubRLDSDataLoader
    openpi_data_loader.create_torch_dataset = lambda dc, ah, mc: recorder["dataset"]

    def _stub_create_rlds_dataset(dc: Any, ah: int, bs: int, *, shuffle: bool = False) -> _SyntheticRldsDataset:
        recorder["rlds_dataset_calls"].append(
            {"data_config": dc, "action_horizon": ah, "batch_size": bs, "shuffle": shuffle}
        )
        return _SyntheticRldsDataset(num_samples=num_samples, batch_size=bs, action_horizon=ah)

    openpi_data_loader.create_rlds_dataset = _stub_create_rlds_dataset

    openpi_transforms = types.ModuleType("openpi.transforms")
    openpi_transforms.DataTransformFn = _StubDataTransformFn
    openpi_transforms.RepackTransform = _StubRepackTransform
    openpi_transforms.PromptFromLeRobotTask = _StubPromptFromLeRobotTask
    openpi_transforms.flatten_dict = _flatten_dict

    lerobot_mod = types.ModuleType("lerobot")
    lerobot_common = types.ModuleType("lerobot.common")
    lerobot_datasets = types.ModuleType("lerobot.common.datasets")
    lerobot_dataset_mod = types.ModuleType("lerobot.common.datasets.lerobot_dataset")

    class _StubLeRobotDatasetMetadata:
        def __init__(self, rid: str) -> None:
            recorder["lerobot_metadata_calls"].append(rid)
            if lerobot_meta_map is not None and rid in lerobot_meta_map:
                self.root = lerobot_meta_map[rid]
            else:
                raise FileNotFoundError(f"Remote repo not cached: {rid}")

    lerobot_dataset_mod.LeRobotDatasetMetadata = _StubLeRobotDatasetMetadata

    stub_modules = {
        "flax": flax_mod,
        "flax.traverse_util": flax_traverse,
        "tqdm": tqdm_mod,
        "tyro": tyro_mod,
        "lerobot": lerobot_mod,
        "lerobot.common": lerobot_common,
        "lerobot.common.datasets": lerobot_datasets,
        "lerobot.common.datasets.lerobot_dataset": lerobot_dataset_mod,
        "openpi": openpi_mod,
        "openpi.models": openpi_models,
        "openpi.models.model": openpi_model,
        "openpi.shared": openpi_shared,
        "openpi.shared.normalize": openpi_normalize,
        "openpi.training": openpi_training,
        "openpi.training.config": openpi_config,
        "openpi.training.data_loader": openpi_data_loader,
        "openpi.transforms": openpi_transforms,
    }
    if "polars" not in sys.modules and importlib.util.find_spec("polars") is None:
        stub_modules["polars"] = _build_polars_shim()
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        stub_modules["torch"] = _build_torch_shim()
    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    module_name = "_compute_norm_stats_under_test"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, mod)
    spec.loader.exec_module(mod)
    return mod, recorder


class TestCliSignature:
    """Verify main() CLI parameters and default values."""

    def test_main_signature_and_defaults(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        mod, _ = _install_compute_norm_stats_env(monkeypatch, tmp_path)
        sig = inspect.signature(mod.main)
        params = sig.parameters

        assert "config_name" in params
        assert params["config_name"].default is inspect.Parameter.empty

        assert "max_frames" in params
        assert params["max_frames"].default is None

        assert "num_workers" in params
        assert params["num_workers"].default is None

        assert "batch_size" in params
        assert params["batch_size"].default is None

        assert "use_full_dataloader" in params
        assert params["use_full_dataloader"].default is False

    def test_main_annotations_for_tyro_cli(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        mod, _ = _install_compute_norm_stats_env(monkeypatch, tmp_path)
        sig = inspect.signature(mod.main)
        params = sig.parameters

        assert params["config_name"].annotation is str
        assert params["use_full_dataloader"].annotation is bool
        assert params["num_workers"].annotation == (int | None)
        assert params["batch_size"].annotation == (int | None)
        assert params["max_frames"].annotation == (int | None)


class TestCreateTorchDataloader:
    """Verify CPU-only TorchDataLoader (framework='pytorch') and argument forwarding."""

    def test_passes_framework_pytorch_and_avoids_jax_gpu_init(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path, num_samples=20)
        loader, num_batches = mod.create_torch_dataloader(
            rec["data_config"],
            action_horizon=4,
            batch_size=4,
            model_config=rec["model_config"],
            num_workers=2,
        )

        assert num_batches == 5
        assert rec["jax_devices_calls"] == 0
        assert len(rec["torch_dataloader_calls"]) == 1
        call = rec["torch_dataloader_calls"][0]
        assert call["framework"] == "pytorch"
        assert call["sharding"] is None
        assert call["local_batch_size"] == 4
        assert call["num_workers"] == 2
        assert call["shuffle"] is False
        assert call["num_batches"] == 5

        batches = list(loader)
        assert len(batches) == 5
        assert rec["jax_device_put_calls"] == 0
        assert batches[0]["state"].shape == (4, 2)
        assert batches[0]["actions"].shape == (4, 4, 2)

    def test_respects_max_frames_truncation_and_shuffle(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path, num_samples=20)

        # Case 1: max_frames < len(dataset) -> truncate and shuffle=True
        _, num_batches = mod.create_torch_dataloader(
            rec["data_config"],
            action_horizon=4,
            batch_size=4,
            model_config=rec["model_config"],
            num_workers=1,
            max_frames=12,
        )
        assert num_batches == 3
        assert rec["torch_dataloader_calls"][-1]["shuffle"] is True
        assert rec["torch_dataloader_calls"][-1]["framework"] == "pytorch"

        # Case 2: max_frames >= len(dataset) -> full dataset and shuffle=False
        _, num_batches_full = mod.create_torch_dataloader(
            rec["data_config"],
            action_horizon=4,
            batch_size=4,
            model_config=rec["model_config"],
            num_workers=1,
            max_frames=20,
        )
        assert num_batches_full == 5
        assert rec["torch_dataloader_calls"][-1]["shuffle"] is False

    def test_respects_zero_num_workers_and_custom_batch_size(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path, num_samples=20)
        _, num_batches = mod.create_torch_dataloader(
            rec["data_config"],
            action_horizon=4,
            batch_size=5,
            model_config=rec["model_config"],
            num_workers=0,
        )
        assert num_batches == 4
        call = rec["torch_dataloader_calls"][0]
        assert call["local_batch_size"] == 5
        assert call["num_workers"] == 0
        assert call["framework"] == "pytorch"

    def test_raises_when_repo_id_is_none(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path, repo_id=None)
        with pytest.raises(ValueError, match="repo_id"):
            mod.create_torch_dataloader(
                rec["data_config"],
                action_horizon=4,
                batch_size=4,
                model_config=rec["model_config"],
                num_workers=0,
            )

    def test_removes_string_fields_from_batches(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path,
            num_samples=8,
            repack_structure={"state": "observation.state", "actions": "action", "prompt": "prompt"},
        )
        loader, num_batches = mod.create_torch_dataloader(
            rec["data_config"],
            action_horizon=4,
            batch_size=4,
            model_config=rec["model_config"],
            num_workers=0,
        )
        assert num_batches == 2
        batches = list(loader)
        assert "prompt" not in batches[0]
        assert "state" in batches[0]
        assert "actions" in batches[0]


class TestMainOverridesAndStatsBehavior:
    """Verify main() CLI override handling, CPU-only execution, and meta/stats.json merge."""

    def test_main_uses_config_defaults_when_overrides_omitted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, num_samples=16, config_batch_size=4, config_num_workers=3
        )
        mod.main("test_cfg")

        assert rec["jax_devices_calls"] == 0
        assert len(rec["torch_dataloader_calls"]) == 1
        call = rec["torch_dataloader_calls"][0]
        assert call["local_batch_size"] == 4
        assert call["num_workers"] == 3
        assert call["framework"] == "pytorch"
        assert (tmp_path / "test_repo" / "norm_stats.json").exists()

    def test_main_respects_batch_size_and_num_workers_overrides(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, num_samples=24, config_batch_size=2, config_num_workers=2
        )
        mod.main("test_cfg", num_workers=6, batch_size=8)

        assert len(rec["torch_dataloader_calls"]) == 1
        call = rec["torch_dataloader_calls"][0]
        assert call["local_batch_size"] == 8
        assert call["num_workers"] == 6
        assert call["num_batches"] == 3
        assert call["framework"] == "pytorch"

    def test_main_respects_zero_num_workers_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Explicit num_workers=0 must override a non-zero config.num_workers (not falsy-fallback)."""
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, num_samples=12, config_batch_size=4, config_num_workers=4
        )
        mod.main("test_cfg", num_workers=0)

        call = rec["torch_dataloader_calls"][0]
        assert call["num_workers"] == 0
        assert call["framework"] == "pytorch"

    def test_main_accepts_use_full_dataloader_flag(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, num_samples=16, config_batch_size=4, config_num_workers=2
        )
        mod.main("test_cfg", batch_size=4, num_workers=1, use_full_dataloader=True)

        assert len(rec["torch_dataloader_calls"]) == 1
        call = rec["torch_dataloader_calls"][0]
        assert call["framework"] == "pytorch"
        assert call["local_batch_size"] == 4
        assert call["num_workers"] == 1
        assert len(rec["saved_calls"]) == 1

    def test_main_respects_max_frames_with_batch_size_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, num_samples=24, config_batch_size=2, config_num_workers=2
        )
        mod.main("test_cfg", max_frames=12, batch_size=4, num_workers=0)

        call = rec["torch_dataloader_calls"][0]
        assert call["local_batch_size"] == 4
        assert call["num_batches"] == 3  # 12 // 4, not 12 // 2
        assert call["shuffle"] is True

    def test_main_preserves_meta_stats_copy_and_recomputes_state_and_actions(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        repack_structure = {
            "images": {"cam_high": "observation.images.cam_high"},
            "depths": {"cam_depth": "observation.depths.cam_depth"},
            "state": "observation.state",
            "actions": "action",
        }
        # Dataset doesn't need image arrays when only repack of state/actions is iterated;
        # provide image placeholders in the synthetic dataset so RepackTransform succeeds.
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path,
            num_samples=8,
            config_batch_size=4,
            config_num_workers=2,
            action_horizon=3,
            repack_structure=repack_structure,
        )
        for sample in rec["dataset"].samples:
            sample["observation.images.cam_high"] = np.zeros((3, 1, 1), dtype=np.uint8)
            sample["observation.depths.cam_depth"] = np.zeros((1, 1, 1), dtype=np.uint16)

        # Write existing meta/stats.json with image/depth stats + intentionally stale state/action stats.
        meta_dir = tmp_path / "test_repo" / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        existing_meta_stats = {
            "observation.images.cam_high": {
                "mean": [[[0.485]], [[0.456]], [[0.406]]],
                "std": [[[0.229]], [[0.224]], [[0.225]]],
                "min": [[[0.0]], [[0.0]], [[0.0]]],
                "max": [[[1.0]], [[1.0]], [[1.0]]],
            },
            "observation.depths.cam_depth": {
                "mean": [[[0.5]], [[0.5]], [[0.5]]],
                "std": [[[0.1]], [[0.1]], [[0.1]]],
                "min": [[[0.0]], [[0.0]], [[0.0]]],
                "max": [[[2.0]], [[2.0]], [[2.0]]],
            },
            "observation.state": {
                "mean": [999.0, 999.0],
                "std": [999.0, 999.0],
                "min": [999.0, 999.0],
                "max": [999.0, 999.0],
            },
            "action": {
                "mean": [-999.0, -999.0],
                "std": [999.0, 999.0],
                "min": [-999.0, -999.0],
                "max": [-999.0, -999.0],
            },
        }
        (meta_dir / "stats.json").write_text(json.dumps(existing_meta_stats))

        mod.main("test_cfg", batch_size=4, num_workers=0, use_full_dataloader=True)

        assert len(rec["saved_calls"]) == 1
        saved = rec["saved_calls"][0]["norm_stats"]

        # Non-state/action modalities copied and reshaped from meta/stats.json
        assert "images/cam_high" in saved
        np.testing.assert_allclose(saved["images/cam_high"].mean, [0.485, 0.456, 0.406])
        np.testing.assert_allclose(saved["images/cam_high"].std, [0.229, 0.224, 0.225])
        assert saved["images/cam_high"].mean.shape == (3,)

        assert "depths/cam_depth" in saved
        np.testing.assert_allclose(saved["depths/cam_depth"].mean, [0.5])
        assert saved["depths/cam_depth"].mean.shape == (1,)

        # State and actions MUST be recomputed from actual batches, NOT copied from stale meta/stats.json
        all_states = np.stack([s["observation.state"] for s in rec["dataset"].samples], axis=0)
        all_actions = np.stack([s["action"] for s in rec["dataset"].samples], axis=0).reshape(-1, 2)
        np.testing.assert_allclose(saved["state"].mean, np.mean(all_states, axis=0), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(saved["state"].std, np.std(all_states, axis=0), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(saved["actions"].mean, np.mean(all_actions, axis=0), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(saved["actions"].std, np.std(all_actions, axis=0), atol=1e-6, rtol=1e-6)

    def test_main_rlds_path_respects_batch_size_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path,
            num_samples=24,
            config_batch_size=2,
            config_num_workers=2,
            rlds_data_dir="/fake/rlds",
        )
        mod.main("test_cfg", batch_size=6)

        assert len(rec["torch_dataloader_calls"]) == 0
        assert len(rec["rlds_dataset_calls"]) == 1
        assert rec["rlds_dataset_calls"][0]["batch_size"] == 6
        assert len(rec["rlds_dataloader_calls"]) == 1
        assert rec["rlds_dataloader_calls"][0]["num_batches"] == 4


# =============================================================================
# PR 2: Polars Parquet Fast Path Helpers & TDD Tests
# =============================================================================


def _make_lerobot_parquet_dataset(
    root: Path,
    episode_lengths: Sequence[int],
    *,
    state_dim: int = 14,
    action_dim: int = 14,
    fps: int = 30,
    include_videos_metadata: bool = True,
    include_depth_metadata: bool = False,
    include_force6d_column: bool = False,
    tasks: dict[int, str] | None = None,
    pose_mode: bool = False,
    episode_scale: float = 100.0,
) -> tuple[Path, list[dict[str, np.ndarray]]]:
    """Write a real multi-episode LeRobot v2 Parquet dataset (no video files) on disk.

    Returns (dataset_root, episodes_raw) where episodes_raw[ep] is a dict of numpy arrays
    for building exact reference per-sample statistics.
    """
    meta_dir = root / "meta"
    chunk_dir = root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [state_dim]},
        "action": {"dtype": "float32", "shape": [action_dim]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    if include_videos_metadata:
        features["observation.images.base_0_rgb"] = {"dtype": "video", "shape": [480, 640, 3]}
        features["observation.images.left_wrist_0_rgb"] = {"dtype": "video", "shape": [480, 640, 3]}
    if include_depth_metadata:
        features["observation.depths.cam_depth"] = {"dtype": "image", "shape": [480, 640, 1]}
    if include_force6d_column:
        features["observation.force6d.left"] = {"dtype": "float32", "shape": [6]}

    total_frames = sum(episode_lengths)
    info = {
        "codebase_version": "v2.0",
        "fps": fps,
        "total_episodes": len(episode_lengths),
        "total_frames": total_frames,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2))

    if tasks is not None:
        lines = [json.dumps({"task_index": idx, "task": text}) for idx, text in sorted(tasks.items())]
        (meta_dir / "tasks.jsonl").write_text("\n".join(lines) + "\n")

    episodes_raw: list[dict[str, np.ndarray]] = []
    global_idx = 0
    for ep_idx, ep_len in enumerate(episode_lengths):
        rng = np.random.default_rng(1000 + ep_idx)
        if pose_mode:
            # 20-dim valid 6D-pose + gripper for left (10) and right (10) arms
            states = np.zeros((ep_len, 20), dtype=np.float32)
            actions = np.zeros((ep_len, 20), dtype=np.float32)
            for t in range(ep_len):
                for arm_offset in (0, 10):
                    theta_s = 0.1 * (t + ep_idx + arm_offset * 0.1)
                    theta_a = theta_s + 0.05
                    # Valid orthonormal 2-column rotation (col0, col1)
                    states[t, arm_offset : arm_offset + 3] = [
                        ep_idx * 10.0 + t * 0.2,
                        -0.1 * t,
                        0.5 + 0.05 * t,
                    ]
                    states[t, arm_offset + 3 : arm_offset + 6] = [np.cos(theta_s), np.sin(theta_s), 0.0]
                    states[t, arm_offset + 6 : arm_offset + 9] = [-np.sin(theta_s), np.cos(theta_s), 0.0]
                    states[t, arm_offset + 9] = 0.02 + 0.01 * t

                    actions[t, arm_offset : arm_offset + 3] = [
                        ep_idx * 10.0 + (t + 0.5) * 0.2,
                        -0.1 * (t + 0.5),
                        0.5 + 0.05 * (t + 0.5),
                    ]
                    actions[t, arm_offset + 3 : arm_offset + 6] = [np.cos(theta_a), np.sin(theta_a), 0.0]
                    actions[t, arm_offset + 6 : arm_offset + 9] = [-np.sin(theta_a), np.cos(theta_a), 0.0]
                    actions[t, arm_offset + 9] = 0.03 + 0.01 * t
        else:
            # Distinct per-episode offsets make any cross-episode clamping bug immediately obvious
            base = ep_idx * episode_scale
            t_vec = np.arange(ep_len, dtype=np.float32)[:, None]
            dim_s = np.linspace(0.1, 0.9, state_dim, dtype=np.float32)[None, :]
            dim_a = np.linspace(0.2, 1.0, action_dim, dtype=np.float32)[None, :]
            states = (base + t_vec + dim_s + rng.uniform(-0.02, 0.02, size=(ep_len, state_dim))).astype(np.float32)
            actions = (base + t_vec * 1.5 + dim_a + rng.uniform(-0.02, 0.02, size=(ep_len, action_dim))).astype(
                np.float32
            )

        task_indices = np.full((ep_len,), ep_idx % max(1, len(tasks) if tasks else 1), dtype=np.int64)
        ep_dict: dict[str, Any] = {
            "observation.state": states.tolist(),
            "action": actions.tolist(),
            "episode_index": [ep_idx] * ep_len,
            "frame_index": list(range(ep_len)),
            "index": list(range(global_idx, global_idx + ep_len)),
            "task_index": task_indices.tolist(),
        }
        raw_entry: dict[str, np.ndarray] = {
            "observation.state": states,
            "action": actions,
            "episode_index": np.full((ep_len,), ep_idx, dtype=np.int64),
            "frame_index": np.arange(ep_len, dtype=np.int64),
            "task_index": task_indices,
        }
        if include_force6d_column:
            force = rng.normal(0.0, 1.0, size=(ep_len, 6)).astype(np.float32)
            ep_dict["observation.force6d.left"] = force.tolist()
            raw_entry["observation.force6d.left"] = force

        table = pa.table(ep_dict)
        pq.write_table(table, chunk_dir / f"episode_{ep_idx:06d}.parquet")
        episodes_raw.append(raw_entry)
        global_idx += ep_len

    return root, episodes_raw


def _compute_reference_stats(
    episodes_raw: list[dict[str, np.ndarray]],
    *,
    action_horizon: int,
    batch_size: int,
    repack_transform: _StubRepackTransform,
    data_transforms: Sequence[Any] = (),
    dummy_images: dict[str, np.ndarray] | None = None,
    tasks: dict[int, str] | None = None,
    prompt_from_task: bool = False,
) -> dict[str, _StubNormStats]:
    """Reference per-sample LeRobotDataset + RunningStats computation (ground truth)."""
    samples: list[dict[str, Any]] = []
    for ep in episodes_raw:
        ep_len = len(ep["observation.state"])
        for t in range(ep_len):
            win_idx = [min(t + h, ep_len - 1) for h in range(action_horizon)]
            sample: dict[str, Any] = {
                "observation.state": ep["observation.state"][t].copy(),
                "action": ep["action"][win_idx].copy(),
                "episode_index": int(ep["episode_index"][t]),
                "frame_index": int(ep["frame_index"][t]),
                "task_index": int(ep["task_index"][t]),
            }
            if "observation.force6d.left" in ep:
                sample["observation.force6d.left"] = ep["observation.force6d.left"][t].copy()
            if dummy_images:
                for k, v in dummy_images.items():
                    sample[k] = v.copy()
            if prompt_from_task and tasks is not None:
                sample["prompt"] = tasks[int(ep["task_index"][t])]
            sample = repack_transform(sample)
            for fn in data_transforms:
                sample = fn(sample)
            # RemoveStrings equivalent
            sample = {k: v for k, v in sample.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}
            samples.append(sample)

    num_batches = len(samples) // batch_size
    stats = {"state": _StubRunningStats(), "actions": _StubRunningStats()}
    for b in range(num_batches):
        chunk = samples[b * batch_size : (b + 1) * batch_size]
        stats["state"].update(np.stack([np.asarray(s["state"]) for s in chunk], axis=0))
        stats["actions"].update(np.stack([np.asarray(s["actions"]) for s in chunk], axis=0))
    return {k: v.get_statistics() for k, v in stats.items()}


def _assert_norm_stats_close(
    actual: dict[str, _StubNormStats],
    expected: dict[str, _StubNormStats],
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> None:
    for key in ("state", "actions"):
        assert key in actual
        assert key in expected
        np.testing.assert_allclose(actual[key].mean, expected[key].mean, atol=atol, rtol=rtol)
        np.testing.assert_allclose(actual[key].std, expected[key].std, atol=atol, rtol=rtol)
        np.testing.assert_allclose(actual[key].q01, expected[key].q01, atol=atol, rtol=rtol)
        np.testing.assert_allclose(actual[key].q99, expected[key].q99, atol=atol, rtol=rtol)


@dataclasses.dataclass(frozen=True)
class _TestAlohaInputs(_StubDataTransformFn):
    """Faithful AlohaInputs transform requiring non-empty (C, H, W) images and adapt_to_pi math."""

    adapt_to_pi: bool = False

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        in_images = data.get("images", {})
        if not in_images:
            raise ValueError("No images found in data")
        images = {}
        for k, img in in_images.items():
            arr = np.asarray(img)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D image (C,H,W), got {arr.shape}")
            images[k] = np.transpose(arr, (1, 2, 0))

        state = np.asarray(data["state"], dtype=np.float32).copy()
        actions = np.asarray(data["actions"], dtype=np.float32).copy()
        if self.adapt_to_pi:
            flip = np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1], dtype=np.float32)
            state = state * flip
            state[[6, 13]] = state[[6, 13]] / 0.10
            actions = actions * flip
            actions[:, [6, 13]] = actions[:, [6, 13]] / 0.10

        out: dict[str, Any] = {"image": images, "state": state, "actions": actions}
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class _TestDeltaActions(_StubDataTransformFn):
    mask: tuple[bool, ...]

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(data["state"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.float32).copy()
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions
        return data


def _pose6d_to_mat(pose: np.ndarray) -> np.ndarray:
    t = pose[:3]
    c1 = pose[3:6]
    c1 = c1 / (np.linalg.norm(c1) + 1e-8)
    c2 = pose[6:9]
    c2 = c2 - np.dot(c1, c2) * c1
    c2 = c2 / (np.linalg.norm(c2) + 1e-8)
    c3 = np.cross(c1, c2)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = c1
    mat[:3, 1] = c2
    mat[:3, 2] = c3
    mat[:3, 3] = t
    return mat


def _mat_to_pose6d(mat: np.ndarray) -> np.ndarray:
    return np.concatenate([mat[:3, 3], mat[:3, 0], mat[:3, 1]], axis=0)


@dataclasses.dataclass(frozen=True)
class _TestPoseDeltaActions(_StubDataTransformFn):
    """Faithful 20-dim SE(3) 6D-pose delta transform matching openpi.transforms.PoseDeltaActions."""

    mask: tuple[bool, ...]

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        actions = np.asarray(data["actions"], dtype=np.float64)
        state = np.asarray(data["state"], dtype=np.float64)

        def _process_arm(arm_act: np.ndarray, arm_st: np.ndarray, *, grip_delta: bool) -> np.ndarray:
            out = np.zeros((arm_act.shape[0], 10), dtype=np.float64)
            st_inv = np.linalg.inv(_pose6d_to_mat(arm_st[:9]))
            for i in range(arm_act.shape[0]):
                delta_mat = st_inv @ _pose6d_to_mat(arm_act[i, :9])
                out[i, :9] = _mat_to_pose6d(delta_mat)
                out[i, 9] = arm_act[i, 9] - arm_st[9] if grip_delta else arm_act[i, 9]
            return out

        left = _process_arm(actions[:, 0:10], state[0:10], grip_delta=self.mask[9])
        right = _process_arm(actions[:, 10:20], state[10:20], grip_delta=self.mask[19])
        data["actions"] = np.concatenate([left, right], axis=-1).astype(np.float32)
        return data


class TestResolveLerobotRoot:
    """Verify _resolve_lerobot_root locates local & cached LeRobot Parquet datasets safely."""

    def test_resolves_local_lerobot_directory(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ds_dir, _ = _make_lerobot_parquet_dataset(tmp_path / "local_ds", [4, 5])
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path)

        resolved = mod._resolve_lerobot_root(str(ds_dir))  # noqa: SLF001
        assert resolved == ds_dir
        assert rec["lerobot_metadata_calls"] == []

    def test_returns_none_when_meta_info_missing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ds_dir, _ = _make_lerobot_parquet_dataset(tmp_path / "no_meta", [4])
        (ds_dir / "meta" / "info.json").unlink()
        mod, _ = _install_compute_norm_stats_env(monkeypatch, tmp_path)

        assert mod._resolve_lerobot_root(str(ds_dir)) is None  # noqa: SLF001

    def test_returns_none_when_parquet_missing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ds_dir, _ = _make_lerobot_parquet_dataset(tmp_path / "no_parquet", [4])
        for pq_file in (ds_dir / "data").rglob("*.parquet"):
            pq_file.unlink()
        mod, _ = _install_compute_norm_stats_env(monkeypatch, tmp_path)

        assert mod._resolve_lerobot_root(str(ds_dir)) is None  # noqa: SLF001

    def test_returns_none_for_fake_repo_id(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path)

        assert mod._resolve_lerobot_root("fake") is None  # noqa: SLF001
        assert rec["lerobot_metadata_calls"] == []

    def test_resolves_cached_remote_repo_via_metadata_or_returns_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cached_dir, _ = _make_lerobot_parquet_dataset(tmp_path / "hf_cache_ds", [4])
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, lerobot_meta_map={"org/cached_ds": cached_dir}
        )

        assert mod._resolve_lerobot_root("org/cached_ds") == cached_dir  # noqa: SLF001
        assert "org/cached_ds" in rec["lerobot_metadata_calls"]
        assert mod._resolve_lerobot_root("org/missing_ds") is None  # noqa: SLF001


class TestInferNeededParquetColumns:
    """Verify _infer_needed_parquet_columns skips video/image columns and builds tiny placeholders."""

    def test_selects_non_video_columns_and_builds_image_placeholders(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        repack_structure = {
            "images": {"base_0_rgb": "observation.images.base_0_rgb"},
            "depths": {"cam_depth": "observation.depths.cam_depth"},
            "state": "observation.state",
            "actions": "action",
        }
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch, tmp_path, repack_structure=repack_structure, prompt_from_task=False
        )
        info_json = {
            "features": {
                "observation.images.base_0_rgb": {"dtype": "video", "shape": [480, 640, 3]},
                "observation.depths.cam_depth": {"dtype": "image", "shape": [480, 640, 1]},
                "observation.state": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [14]},
                "episode_index": {"dtype": "int64", "shape": [1]},
                "frame_index": {"dtype": "int64", "shape": [1]},
                "task_index": {"dtype": "int64", "shape": [1]},
            }
        }

        needed_cols, dummy_placeholders = mod._infer_needed_parquet_columns(rec["data_config"], info_json)  # noqa: SLF001

        assert "observation.state" in needed_cols
        assert "action" in needed_cols
        assert "episode_index" in needed_cols
        assert "observation.images.base_0_rgb" not in needed_cols
        assert "observation.depths.cam_depth" not in needed_cols

        assert "observation.images.base_0_rgb" in dummy_placeholders
        rgb_ph = np.asarray(dummy_placeholders["observation.images.base_0_rgb"])
        assert rgb_ph.ndim == 3
        assert rgb_ph.shape[0] == 3
        assert rgb_ph.size <= 16

        assert "observation.depths.cam_depth" in dummy_placeholders
        depth_ph = np.asarray(dummy_placeholders["observation.depths.cam_depth"])
        assert depth_ph.size <= 16

    def test_includes_task_index_when_prompt_from_task_enabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path, prompt_from_task=True)
        info_json = {
            "features": {
                "observation.state": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [14]},
                "episode_index": {"dtype": "int64", "shape": [1]},
                "task_index": {"dtype": "int64", "shape": [1]},
            }
        }
        needed_cols, _ = mod._infer_needed_parquet_columns(rec["data_config"], info_json)  # noqa: SLF001
        assert "task_index" in needed_cols

    def test_includes_extra_1d_sensor_columns_from_repack(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        repack_structure = {
            "state": "observation.state",
            "actions": "action",
            "force6d": {"left": "observation.force6d.left"},
        }
        mod, rec = _install_compute_norm_stats_env(monkeypatch, tmp_path, repack_structure=repack_structure)
        info_json = {
            "features": {
                "observation.state": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [14]},
                "observation.force6d.left": {"dtype": "float32", "shape": [6]},
                "episode_index": {"dtype": "int64", "shape": [1]},
            }
        }
        needed_cols, dummy_placeholders = mod._infer_needed_parquet_columns(rec["data_config"], info_json)  # noqa: SLF001
        assert "observation.force6d.left" in needed_cols
        assert "observation.force6d.left" not in dummy_placeholders


class TestFastParquetAccuracyAndEdgeCases:
    """Verify fast Parquet path numerical alignment (< 1e-6), transforms, MP ordering, and fallbacks."""

    def test_episode_boundary_clamping_strict_alignment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ds_dir, episodes_raw = _make_lerobot_parquet_dataset(
            tmp_path / "ep_clamp_ds",
            episode_lengths=[5, 7, 6],
            state_dim=6,
            action_dim=6,
            episode_scale=100.0,
        )
        repack_structure = {"state": "observation.state", "actions": "action"}
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=4,
            repo_id=str(ds_dir),
            asset_id="ep_clamp_asset",
            repack_structure=repack_structure,
        )

        mod.main("test_cfg", num_workers=0)

        assert rec["torch_dataloader_calls"] == []
        assert rec["jax_devices_calls"] == 0
        assert len(rec["saved_calls"]) == 1

        expected = _compute_reference_stats(
            episodes_raw,
            action_horizon=4,
            batch_size=4,
            repack_transform=_StubRepackTransform(repack_structure),
        )
        _assert_norm_stats_close(rec["saved_calls"][0]["norm_stats"], expected, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("adapt_to_pi", [False, True])
    def test_aloha_transforms_adapt_to_pi_false_and_true(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, adapt_to_pi: bool  # noqa: FBT001
    ) -> None:
        ds_dir, episodes_raw = _make_lerobot_parquet_dataset(
            tmp_path / f"aloha_ds_{adapt_to_pi}",
            episode_lengths=[6, 8, 6],
            state_dim=14,
            action_dim=14,
            include_videos_metadata=True,
        )
        repack_structure = {
            "images": {
                "base_0_rgb": "observation.images.base_0_rgb",
                "left_wrist_0_rgb": "observation.images.left_wrist_0_rgb",
            },
            "state": "observation.state",
            "actions": "action",
        }
        delta_mask = (True,) * 6 + (False,) + (True,) * 6 + (False,)
        transforms_list = (_TestAlohaInputs(adapt_to_pi=adapt_to_pi), _TestDeltaActions(mask=delta_mask))

        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=5,
            repo_id=str(ds_dir),
            asset_id=f"aloha_asset_{adapt_to_pi}",
            repack_structure=repack_structure,
            data_transforms=transforms_list,
        )

        mod.main("test_cfg", num_workers=0)

        assert rec["torch_dataloader_calls"] == []
        assert rec["jax_devices_calls"] == 0
        assert len(rec["saved_calls"]) == 1

        dummy_imgs = {
            "observation.images.base_0_rgb": np.zeros((3, 1, 1), dtype=np.uint8),
            "observation.images.left_wrist_0_rgb": np.zeros((3, 1, 1), dtype=np.uint8),
        }
        expected = _compute_reference_stats(
            episodes_raw,
            action_horizon=5,
            batch_size=4,
            repack_transform=_StubRepackTransform(repack_structure),
            data_transforms=transforms_list,
            dummy_images=dummy_imgs,
        )
        _assert_norm_stats_close(rec["saved_calls"][0]["norm_stats"], expected, atol=1e-6, rtol=1e-6)

    def test_pose_delta_actions_strict_alignment(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ds_dir, episodes_raw = _make_lerobot_parquet_dataset(
            tmp_path / "pose_ds",
            episode_lengths=[6, 7, 5],
            state_dim=20,
            action_dim=20,
            pose_mode=True,
        )
        repack_structure = {"state": "observation.state", "actions": "action"}
        pose_mask = (True,) * 9 + (False,) + (True,) * 9 + (False,)
        transforms_list = (_TestPoseDeltaActions(mask=pose_mask),)

        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=4,
            repo_id=str(ds_dir),
            asset_id="pose_asset",
            repack_structure=repack_structure,
            data_transforms=transforms_list,
        )

        mod.main("test_cfg", num_workers=0)

        assert rec["torch_dataloader_calls"] == []
        assert len(rec["saved_calls"]) == 1

        expected = _compute_reference_stats(
            episodes_raw,
            action_horizon=4,
            batch_size=4,
            repack_transform=_StubRepackTransform(repack_structure),
            data_transforms=transforms_list,
        )
        _assert_norm_stats_close(rec["saved_calls"][0]["norm_stats"], expected, atol=1e-6, rtol=1e-6)

    def test_multiprocessing_preserves_batch_order_and_matches_single_process(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Even when later chunks finish before earlier chunks, num_workers=2 must match num_workers=0."""
        ds_dir, _ = _make_lerobot_parquet_dataset(
            tmp_path / "mp_ds",
            episode_lengths=[12, 12, 12, 12],
            state_dim=8,
            action_dim=8,
            episode_scale=50.0,
        )
        repack_structure = {"state": "observation.state", "actions": "action"}
        executor_calls: list[int] = []

        class _OrderStressingExecutor:
            """Thread-backed ProcessPoolExecutor replacement that finishes later chunks first."""

            def __init__(self, max_workers: int | None = None, **_: Any) -> None:
                executor_calls.append(0 if max_workers is None else int(max_workers))
                self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

            def __enter__(self) -> _OrderStressingExecutor:
                return self

            def __exit__(self, *exc: Any) -> None:
                self._pool.shutdown(wait=True)

            def map(self, fn: Any, *iterables: Any):
                items = list(zip(*iterables, strict=True))
                total = len(items)

                def _delayed(idx_and_args: tuple[int, tuple[Any, ...]]) -> Any:
                    idx, args = idx_and_args
                    # Earlier items sleep longer so later workers complete first
                    time.sleep(max(0.0, (total - 1 - idx) * 0.003))
                    return fn(*args)

                futures = [self._pool.submit(_delayed, (i, args)) for i, args in enumerate(items)]
                for fut in futures:
                    yield fut.result()

            def submit(self, fn: Any, *args: Any, **kwargs: Any):
                return self._pool.submit(fn, *args, **kwargs)

        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _OrderStressingExecutor)

        mod0, rec0 = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets0",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=4,
            repo_id=str(ds_dir),
            asset_id="mp_asset",
            repack_structure=repack_structure,
        )
        mod0.main("test_cfg", num_workers=0)
        assert executor_calls == []

        mod2, rec2 = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets2",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=4,
            repo_id=str(ds_dir),
            asset_id="mp_asset",
            repack_structure=repack_structure,
        )
        mod2.main("test_cfg", num_workers=2)

        assert rec2["torch_dataloader_calls"] == []
        assert executor_calls == [2]
        _assert_norm_stats_close(
            rec2["saved_calls"][0]["norm_stats"],
            rec0["saved_calls"][0]["norm_stats"],
            atol=1e-6,
            rtol=1e-6,
        )

    def test_max_frames_truncation_mode(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ds_dir, _ = _make_lerobot_parquet_dataset(
            tmp_path / "max_frames_ds",
            episode_lengths=[8, 8, 8, 8],
            state_dim=4,
            action_dim=4,
        )
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=3,
            repo_id=str(ds_dir),
            asset_id="max_frames_asset",
        )

        mod.main("test_cfg", max_frames=12, batch_size=4, num_workers=0)

        assert rec["torch_dataloader_calls"] == []
        assert len(rec["saved_calls"]) == 1
        # RunningStats for state receives 12 vectors (3 batches * 4), actions receives 12 * 3 = 36 vectors
        counts = sorted(rec["running_stats_counts"].values())
        assert counts == [12, 36]

    def test_prompt_from_task_reads_tasks_jsonl(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        tasks = {0: "pick red cube", 1: "place blue cube"}
        ds_dir, _ = _make_lerobot_parquet_dataset(
            tmp_path / "task_ds",
            episode_lengths=[4, 4],
            state_dim=4,
            action_dim=4,
            tasks=tasks,
        )
        seen_prompts: list[str] = []

        class _RecordPromptTransform(_StubDataTransformFn):
            def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
                assert "prompt" in data
                seen_prompts.append(str(data["prompt"]))
                return data

        repack_structure = {"state": "observation.state", "actions": "action", "prompt": "prompt"}
        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets",
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=2,
            repo_id=str(ds_dir),
            asset_id="task_asset",
            repack_structure=repack_structure,
            data_transforms=(_RecordPromptTransform(),),
            prompt_from_task=True,
        )

        mod.main("test_cfg", num_workers=0)

        assert rec["torch_dataloader_calls"] == []
        assert seen_prompts == ["pick red cube"] * 4 + ["place blue cube"] * 4

    def test_fast_path_preserves_meta_stats_copy_and_recomputes_state_actions(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ds_dir, episodes_raw = _make_lerobot_parquet_dataset(
            tmp_path / "meta_merge_ds",
            episode_lengths=[4, 4],
            state_dim=4,
            action_dim=4,
            include_videos_metadata=True,
        )
        repack_structure = {
            "images": {"base_0_rgb": "observation.images.base_0_rgb"},
            "state": "observation.state",
            "actions": "action",
        }
        assets_root = tmp_path / "assets"
        meta_dir = assets_root / "meta_merge_asset" / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "stats.json").write_text(
            json.dumps(
                {
                    "observation.images.base_0_rgb": {
                        "mean": [[[0.5]], [[0.4]], [[0.3]]],
                        "std": [[[0.2]], [[0.2]], [[0.2]]],
                        "min": [[[0.0]], [[0.0]], [[0.0]]],
                        "max": [[[1.0]], [[1.0]], [[1.0]]],
                    },
                    "observation.state": {
                        "mean": [999.0, 999.0, 999.0, 999.0],
                        "std": [999.0, 999.0, 999.0, 999.0],
                    },
                    "action": {
                        "mean": [-999.0, -999.0, -999.0, -999.0],
                        "std": [999.0, 999.0, 999.0, 999.0],
                    },
                }
            )
        )

        mod, rec = _install_compute_norm_stats_env(
            monkeypatch,
            assets_root,
            config_batch_size=4,
            config_num_workers=0,
            action_horizon=3,
            repo_id=str(ds_dir),
            asset_id="meta_merge_asset",
            repack_structure=repack_structure,
        )

        mod.main("test_cfg", num_workers=0)

        assert rec["torch_dataloader_calls"] == []
        saved = rec["saved_calls"][0]["norm_stats"]
        assert "images/base_0_rgb" in saved
        np.testing.assert_allclose(saved["images/base_0_rgb"].mean, [0.5, 0.4, 0.3])

        expected = _compute_reference_stats(
            episodes_raw,
            action_horizon=3,
            batch_size=4,
            repack_transform=_StubRepackTransform(repack_structure),
            dummy_images={"observation.images.base_0_rgb": np.zeros((3, 1, 1), dtype=np.uint8)},
        )
        _assert_norm_stats_close(saved, expected, atol=1e-6, rtol=1e-6)

    def test_safe_fallbacks_to_full_dataloader(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ds_dir, _ = _make_lerobot_parquet_dataset(tmp_path / "fallback_ds", [4, 4], state_dim=2, action_dim=2)

        # Case A: use_full_dataloader=True forces CPU-only TorchDataLoader even when Parquet exists
        mod_a, rec_a = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets_a",
            num_samples=8,
            config_batch_size=4,
            config_num_workers=0,
            repo_id=str(ds_dir),
            asset_id="fb_a",
        )
        mod_a.main("test_cfg", use_full_dataloader=True, num_workers=0)
        assert len(rec_a["torch_dataloader_calls"]) == 1
        assert rec_a["torch_dataloader_calls"][0]["framework"] == "pytorch"

        # Case B: repo_id="fake" skips fast path and falls back to TorchDataLoader
        mod_b, rec_b = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets_b",
            num_samples=8,
            config_batch_size=4,
            config_num_workers=0,
            repo_id="fake",
            asset_id="fb_b",
        )
        mod_b.main("test_cfg", num_workers=0)
        assert len(rec_b["torch_dataloader_calls"]) == 1
        assert rec_b["torch_dataloader_calls"][0]["framework"] == "pytorch"

        # Case C: missing Parquet directory falls back safely to TorchDataLoader
        mod_c, rec_c = _install_compute_norm_stats_env(
            monkeypatch,
            tmp_path / "assets_c",
            num_samples=8,
            config_batch_size=4,
            config_num_workers=0,
            repo_id=str(tmp_path / "does_not_exist"),
            asset_id="fb_c",
        )
        mod_c.main("test_cfg", num_workers=0)
        assert len(rec_c["torch_dataloader_calls"]) == 1
        assert rec_c["torch_dataloader_calls"][0]["framework"] == "pytorch"
