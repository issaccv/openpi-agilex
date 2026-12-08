"""Unit tests for Feature 1 (Issue #12): server timing logs & Policy D2H sync/timing cleanup.

Covers:
1. `WebsocketPolicyServer._handler`:
   - Logs `infer_ms` on the first request and both `infer_ms` and `prev_total_ms` on subsequent requests.
   - Continues populating `action["server_timing"]` with `infer_ms` (and `prev_total_ms` after the first request).
2. `Policy`:
   - `infer_with_rtc_guidance` and `infer_with_rtc_prefix` do NOT call `jnp.any` or `jnp.isnan` on the
     happy path, and transfer `actions` to NumPy once.
   - Both methods still detect NaNs via `np.isnan` and fall back to `_sample_actions` with finite outputs.
   - `infer`, `infer_with_rtc_guidance`, and `infer_with_rtc_prefix` stop `time.monotonic()` after D2H sync
     so `policy_timing["infer_ms"]` reflects true device completion latency.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from pathlib import Path
import pickle
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = REPO_ROOT / "src" / "openpi" / "policies" / "policy.py"
SERVER_PATH = REPO_ROOT / "src" / "openpi" / "serving" / "websocket_policy_server.py"


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_policy_stubs(monkeypatch: pytest.MonkeyPatch, *, forbid_jnp_nan: bool = True) -> dict[str, Any]:
    """Install minimal stubs for openpi/jax/flax/torch so `policy.py` runs without JAX."""

    def _tree_map(fn, tree):
        if isinstance(tree, dict):
            return {k: _tree_map(fn, v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_tree_map(fn, v) for v in tree]
        if isinstance(tree, tuple):
            return tuple(_tree_map(fn, v) for v in tree)
        return fn(tree)

    jax_mod = types.ModuleType("jax")
    jax_mod.tree = types.SimpleNamespace(map=_tree_map)
    jax_mod.random = types.SimpleNamespace(
        key=lambda seed: np.array([0, seed], dtype=np.uint32),
        split=lambda key: (key + 1, key + 2),
    )

    jnp_nan_calls = {"any": 0, "isnan": 0}

    def _jnp_any(*args, **kwargs):
        jnp_nan_calls["any"] += 1
        if forbid_jnp_nan:
            raise AssertionError("jnp.any should not be called on Policy inference paths")
        return np.any(*args, **kwargs)

    def _jnp_isnan(*args, **kwargs):
        jnp_nan_calls["isnan"] += 1
        if forbid_jnp_nan:
            raise AssertionError("jnp.isnan should not be called on Policy inference paths")
        return np.isnan(*args, **kwargs)

    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.asarray = np.asarray
    jnp_mod.float32 = np.float32
    jnp_mod.int32 = np.int32
    jnp_mod.any = _jnp_any
    jnp_mod.isnan = _jnp_isnan
    jax_mod.numpy = jnp_mod

    flax_mod = types.ModuleType("flax")
    flax_traverse = types.ModuleType("flax.traverse_util")
    flax_traverse.flatten_dict = lambda d, sep="/": d
    flax_mod.traverse_util = flax_traverse

    torch_mod = types.ModuleType("torch")
    torch_mod.from_numpy = lambda x: x

    typing_ext_mod = types.ModuleType("typing_extensions")
    typing_ext_mod.override = lambda fn: fn

    openpi_client_mod = types.ModuleType("openpi_client")
    base_policy_mod = types.ModuleType("openpi_client.base_policy")

    class _BasePolicy:
        def infer(self, obs: dict) -> dict:
            raise NotImplementedError

    base_policy_mod.BasePolicy = _BasePolicy
    openpi_client_mod.base_policy = base_policy_mod

    openpi_mod = types.ModuleType("openpi")
    transforms_mod = types.ModuleType("openpi.transforms")

    class _CompositeTransform:
        def __init__(self, transforms):
            self.transforms = tuple(transforms)

        def __call__(self, data):
            for t in self.transforms:
                data = t(data)
            return data

    class _Normalize:
        def __init__(self, norm_stats, *, use_quantiles=False, strict=False):
            self.norm_stats = norm_stats

        def __call__(self, data):
            return data

    transforms_mod.DataTransformFn = object
    transforms_mod.CompositeTransform = _CompositeTransform
    transforms_mod.Normalize = _Normalize
    transforms_mod.compose = lambda ts: _CompositeTransform(ts)

    models_mod = types.ModuleType("openpi.models")
    model_mod = types.ModuleType("openpi.models.model")

    class _Observation:
        def __init__(self, data):
            self.data = data

        @classmethod
        def from_dict(cls, data):
            return cls(data)

    model_mod.BaseModel = object
    model_mod.Observation = _Observation
    models_mod.model = model_mod

    shared_mod = types.ModuleType("openpi.shared")
    at_mod = types.ModuleType("openpi.shared.array_typing")
    at_mod.KeyArrayLike = Any
    nnx_utils_mod = types.ModuleType("openpi.shared.nnx_utils")
    nnx_utils_mod.module_jit = lambda fn: fn
    shared_mod.array_typing = at_mod
    shared_mod.nnx_utils = nnx_utils_mod

    openpi_mod.transforms = transforms_mod
    openpi_mod.models = models_mod
    openpi_mod.shared = shared_mod

    stubs = {
        "jax": jax_mod,
        "jax.numpy": jnp_mod,
        "flax": flax_mod,
        "flax.traverse_util": flax_traverse,
        "torch": torch_mod,
        "typing_extensions": typing_ext_mod,
        "openpi_client": openpi_client_mod,
        "openpi_client.base_policy": base_policy_mod,
        "openpi": openpi_mod,
        "openpi.transforms": transforms_mod,
        "openpi.models": models_mod,
        "openpi.models.model": model_mod,
        "openpi.shared": shared_mod,
        "openpi.shared.array_typing": at_mod,
        "openpi.shared.nnx_utils": nnx_utils_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return {"jnp_nan_calls": jnp_nan_calls}


def _install_ws_stubs(monkeypatch: pytest.MonkeyPatch):
    """Stub websockets and msgpack_numpy for in-memory WebsocketPolicyServer tests."""
    msgpack_mod = types.ModuleType("openpi_client.msgpack_numpy")

    class _Packer:
        def pack(self, obj):
            return pickle.dumps(obj)

    msgpack_mod.Packer = _Packer
    msgpack_mod.unpackb = pickle.loads

    base_policy_mod = types.ModuleType("openpi_client.base_policy")
    base_policy_mod.BasePolicy = object

    openpi_client_mod = types.ModuleType("openpi_client")
    openpi_client_mod.base_policy = base_policy_mod
    openpi_client_mod.msgpack_numpy = msgpack_mod

    class _ConnectionClosedError(Exception):
        pass

    ws_mod = types.ModuleType("websockets")
    ws_mod.__path__ = []
    ws_mod.ConnectionClosed = _ConnectionClosedError
    ws_frames = types.ModuleType("websockets.frames")
    ws_frames.CloseCode = types.SimpleNamespace(INTERNAL_ERROR=1011)
    ws_mod.frames = ws_frames
    ws_async = types.ModuleType("websockets.asyncio")
    ws_async.__path__ = []
    ws_server = types.ModuleType("websockets.asyncio.server")
    ws_server.ServerConnection = object
    ws_server.Request = object
    ws_server.Response = object
    ws_async.server = ws_server
    ws_mod.asyncio = ws_async

    for name, mod in {
        "openpi_client": openpi_client_mod,
        "openpi_client.base_policy": base_policy_mod,
        "openpi_client.msgpack_numpy": msgpack_mod,
        "websockets": ws_mod,
        "websockets.frames": ws_frames,
        "websockets.asyncio": ws_async,
        "websockets.asyncio.server": ws_server,
        "typing_extensions": types.SimpleNamespace(override=lambda fn: fn),
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return msgpack_mod, _ConnectionClosedError


class _SimulatedDeviceArray:
    """Array-like stub simulating a JAX device array with D2H sync tracking and latency."""

    def __init__(self, data: np.ndarray, *, on_sync=None):
        self._data = np.asarray(data, dtype=np.float32)
        self._on_sync = on_sync
        self.sync_count = 0

    def __getitem__(self, item):
        # Preserve lazy device semantics until np.asarray(...) triggers D2H sync.
        return _SimulatedDeviceArray(self._data[item], on_sync=self._on_sync)

    def __array__(self, dtype=None, copy=None):
        self.sync_count += 1
        if self._on_sync is not None:
            self._on_sync()
        if dtype is not None:
            return self._data.astype(dtype)
        return self._data


class TestWebsocketPolicyServerTimingLogs:
    def test_logs_infer_ms_and_prev_total_ms_and_sets_server_timing(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        msgpack_mod, conn_closed_exc = _install_ws_stubs(monkeypatch)
        server_mod = _load_module_from_path("_test_ws_server_timing", SERVER_PATH)

        class _StubPolicy:
            def infer(self, obs):
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

        srv = server_mod.WebsocketPolicyServer(policy=_StubPolicy())
        packer = msgpack_mod.Packer()
        obs = {"state": np.zeros(14, dtype=np.float32)}
        incoming = [packer.pack(obs), packer.pack(obs)]
        sent: list[dict[str, Any]] = []

        class _FakeConn:
            remote_address = ("127.0.0.1", 8000)

            async def send(self, data):
                sent.append(msgpack_mod.unpackb(data))

            async def recv(self):
                if not incoming:
                    raise conn_closed_exc()
                return incoming.pop(0)

            async def close(self, **kwargs):
                pass

        with caplog.at_level(logging.INFO, logger=server_mod.logger.name):
            asyncio.run(srv._handler(_FakeConn()))  # noqa: SLF001

        # sent[0] is metadata, sent[1] is request 1 response, sent[2] is request 2 response.
        assert len(sent) == 3
        assert "infer_ms" in sent[1]["server_timing"]
        assert sent[1]["server_timing"]["infer_ms"] >= 0.0
        assert "prev_total_ms" not in sent[1]["server_timing"]

        assert "infer_ms" in sent[2]["server_timing"]
        assert "prev_total_ms" in sent[2]["server_timing"]
        assert sent[2]["server_timing"]["infer_ms"] >= 0.0
        assert sent[2]["server_timing"]["prev_total_ms"] >= 0.0

        timing_logs = [rec.message for rec in caplog.records if "infer_ms=" in rec.message]
        assert len(timing_logs) == 2
        assert "prev_total_ms=" not in timing_logs[0]
        assert "prev_total_ms=" in timing_logs[1]


class TestPolicySyncAndTiming:
    def _make_policy(
        self,
        policy_module,
        *,
        guidance_factory,
        prefix_factory,
        standard_factory,
    ):
        class _DummyModel:
            action_horizon = 50
            action_dim = 32
            config = types.SimpleNamespace(rtc_training=True, rtc_max_delay=10)

            def sample_actions(self, rng, obs, **kwargs):
                return standard_factory()

            def sample_actions_with_rtc_guidance(
                self, rng, obs, prev_action_chunk, prefix_weights, max_guidance_weight, **kwargs
            ):
                return guidance_factory()

            def sample_actions_with_rtc_prefix(self, rng, obs, prev_action_chunk, inference_delay, **kwargs):
                return prefix_factory()

        return policy_module.Policy(_DummyModel())

    def test_rtc_guidance_happy_path_avoids_jnp_nan_and_syncs_once(self, monkeypatch: pytest.MonkeyPatch):
        info = _install_policy_stubs(monkeypatch, forbid_jnp_nan=True)
        policy_mod = _load_module_from_path("_test_policy_timing_guidance", POLICY_PATH)

        device_actions: list[_SimulatedDeviceArray] = []
        fallback_calls = {"count": 0}

        def _guidance():
            arr = _SimulatedDeviceArray(np.full((1, 50, 32), 0.25, dtype=np.float32))
            device_actions.append(arr)
            return arr

        def _standard():
            fallback_calls["count"] += 1
            return _SimulatedDeviceArray(np.zeros((1, 50, 32), dtype=np.float32))

        policy = self._make_policy(
            policy_mod,
            guidance_factory=_guidance,
            prefix_factory=_standard,
            standard_factory=_standard,
        )

        out = policy.infer_with_rtc_guidance(
            obs={"state": np.zeros(32, dtype=np.float32)},
            prev_action_chunk=np.zeros((50, 32), dtype=np.float32),
            inference_delay=5,
            prefix_attention_horizon=35,
        )

        assert info["jnp_nan_calls"] == {"any": 0, "isnan": 0}
        assert fallback_calls["count"] == 0
        assert len(device_actions) == 1
        assert device_actions[0].sync_count == 1
        assert out["actions"].shape == (50, 32)
        np.testing.assert_allclose(out["actions"], 0.25)

    def test_rtc_prefix_happy_path_avoids_jnp_nan_and_syncs_once(self, monkeypatch: pytest.MonkeyPatch):
        info = _install_policy_stubs(monkeypatch, forbid_jnp_nan=True)
        policy_mod = _load_module_from_path("_test_policy_timing_prefix", POLICY_PATH)

        device_actions: list[_SimulatedDeviceArray] = []
        fallback_calls = {"count": 0}

        def _prefix():
            arr = _SimulatedDeviceArray(np.full((1, 50, 32), 0.5, dtype=np.float32))
            device_actions.append(arr)
            return arr

        def _standard():
            fallback_calls["count"] += 1
            return _SimulatedDeviceArray(np.zeros((1, 50, 32), dtype=np.float32))

        policy = self._make_policy(
            policy_mod,
            guidance_factory=_standard,
            prefix_factory=_prefix,
            standard_factory=_standard,
        )

        out = policy.infer_with_rtc_prefix(
            obs={"state": np.zeros(32, dtype=np.float32)},
            prev_action_chunk=np.zeros((50, 32), dtype=np.float32),
            inference_delay=5,
        )

        assert info["jnp_nan_calls"] == {"any": 0, "isnan": 0}
        assert fallback_calls["count"] == 0
        assert len(device_actions) == 1
        assert device_actions[0].sync_count == 1
        assert out["actions"].shape == (50, 32)
        np.testing.assert_allclose(out["actions"], 0.5)

    def test_nan_fallback_uses_numpy_check_and_returns_finite_actions(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        info = _install_policy_stubs(monkeypatch, forbid_jnp_nan=True)
        policy_mod = _load_module_from_path("_test_policy_timing_nan_fallback", POLICY_PATH)

        fallback_calls = {"count": 0}

        def _nan_array():
            data = np.zeros((1, 50, 32), dtype=np.float32)
            data[0, 2, 1] = np.nan
            return _SimulatedDeviceArray(data)

        def _standard():
            fallback_calls["count"] += 1
            return _SimulatedDeviceArray(np.full((1, 50, 32), 0.75, dtype=np.float32))

        policy = self._make_policy(
            policy_mod,
            guidance_factory=_nan_array,
            prefix_factory=_nan_array,
            standard_factory=_standard,
        )
        obs = {"state": np.zeros(32, dtype=np.float32)}
        prev = np.zeros((50, 32), dtype=np.float32)

        with caplog.at_level(logging.WARNING):
            out_guidance = policy.infer_with_rtc_guidance(
                obs=obs, prev_action_chunk=prev, inference_delay=5, prefix_attention_horizon=35
            )
            out_prefix = policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=5)

        assert info["jnp_nan_calls"] == {"any": 0, "isnan": 0}
        assert fallback_calls["count"] == 2
        assert np.all(np.isfinite(out_guidance["actions"]))
        assert np.all(np.isfinite(out_prefix["actions"]))
        np.testing.assert_allclose(out_guidance["actions"], 0.75)
        np.testing.assert_allclose(out_prefix["actions"], 0.75)

    def test_policy_timing_measures_device_to_host_sync(self, monkeypatch: pytest.MonkeyPatch):
        _install_policy_stubs(monkeypatch, forbid_jnp_nan=True)
        policy_mod = _load_module_from_path("_test_policy_timing_clock", POLICY_PATH)

        fake_now = [100.0]
        monkeypatch.setattr(policy_mod.time, "monotonic", lambda: fake_now[0])

        def _advance_dispatch():
            fake_now[0] += 0.005  # 5 ms async dispatch

        def _advance_d2h():
            fake_now[0] += 0.025  # 25 ms device execution + D2H transfer

        def _make_delayed_actions():
            _advance_dispatch()
            return _SimulatedDeviceArray(np.zeros((1, 50, 32), dtype=np.float32), on_sync=_advance_d2h)

        policy = self._make_policy(
            policy_mod,
            guidance_factory=_make_delayed_actions,
            prefix_factory=_make_delayed_actions,
            standard_factory=_make_delayed_actions,
        )
        obs = {"state": np.zeros(32, dtype=np.float32)}
        prev = np.zeros((50, 32), dtype=np.float32)

        out_infer = policy.infer(obs)
        assert out_infer["policy_timing"]["infer_ms"] == pytest.approx(30.0, abs=1e-6)

        out_guidance = policy.infer_with_rtc_guidance(
            obs=obs, prev_action_chunk=prev, inference_delay=5, prefix_attention_horizon=35
        )
        assert out_guidance["policy_timing"]["infer_ms"] == pytest.approx(30.0, abs=1e-6)

        out_prefix = policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=5)
        assert out_prefix["policy_timing"]["infer_ms"] == pytest.approx(30.0, abs=1e-6)
