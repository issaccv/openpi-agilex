"""TDD unit tests for scripts/compute_norm_stats.py (PR 1: CPU-only DataLoader & CLI overrides).

Runs cleanly on CPU-only hosts (without JAX/CUDA/Flax/Torch/Tyro) using lightweight
in-memory stubs that preserve the real RunningStats math and TorchDataLoader
framework="jax" vs "pytorch" sharding contract.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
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
    repack_transforms: _StubGroup = dataclasses.field(default_factory=_StubGroup)
    data_transforms: _StubGroup = dataclasses.field(default_factory=_StubGroup)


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
) -> tuple[types.ModuleType, dict[str, Any]]:
    """Load scripts/compute_norm_stats.py with faithful stubs and return (module, recorder)."""
    recorder: dict[str, Any] = {
        "jax_devices_calls": 0,
        "jax_device_put_calls": 0,
        "torch_dataloader_calls": [],
        "rlds_dataset_calls": [],
        "rlds_dataloader_calls": [],
        "saved_calls": [],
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
        repack_transforms=_StubGroup(inputs=(repack_transform,)),
        data_transforms=_StubGroup(),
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
    openpi_normalize.RunningStats = _StubRunningStats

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
    openpi_transforms.flatten_dict = _flatten_dict

    stub_modules = {
        "flax": flax_mod,
        "flax.traverse_util": flax_traverse,
        "tqdm": tqdm_mod,
        "tyro": tyro_mod,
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
