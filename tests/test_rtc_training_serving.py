"""Unit tests for Phase 2 Training-Time RTC serving, PolicyRecorder, and startup warmup.

Covers:
1. `Policy.infer_with_rtc_prefix` & shared `_prepare_rtc_inputs`:
   - 14D and 32D `Normalize` + `DeltaActions` single-transform roundtrip and last-row tail padding
   - `effective_delay` clamped to `min(inference_delay, remaining_steps, rtc_max_delay)` with warning
     when exceeding `rtc_max_delay`
   - Fallback to `infer(obs)` when `inference_delay <= 0` or `remaining_steps <= 0`
   - NaN output and exception fallback to standard `sample_actions`
   - Unsupported model / PyTorch policy raises `ValueError`
2. `PolicyRecorder`:
   - Preserves `hasattr(..., "infer_with_rtc_prefix")` and `hasattr(..., "infer_with_rtc_guidance")`
   - Forwards calls with full arguments and records outputs to disk without silent fallback
3. `WebsocketPolicyServer`:
   - `rtc_mode == "training"` routes chunk #1 (`prev_action_chunk is None`) to `infer(obs)` and
     subsequent chunks to `infer_with_rtc_prefix` with dynamic per-request `inference_delay`
     (falling back to `rtc_config["rtc_inference_delay"]`)
   - Works end-to-end when the policy is wrapped in `PolicyRecorder`
   - Falls back cleanly to `infer(obs)` with warning when policy lacks `infer_with_rtc_prefix`
4. `serve_policy.py`:
   - `Args.warmup: bool = True` (`--warmup` / `--no-warmup`)
   - Startup XLA warmup invokes `infer` then `infer_with_rtc_prefix` (`rtc_mode="training"`)
     or `infer_with_rtc_guidance` (`rtc_mode="inference"`) with ALOHA `uint8 (3, 224, 224)` images
     and `float32 (14,)` state
   - Warns when `rtc_mode="training"` on a model with `rtc_training=False`
   - Warmup failure logs warning without crashing server startup
   - Skips warmup when `warmup=False` or when serving Engine/ONNX policies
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
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = REPO_ROOT / "src" / "openpi" / "policies" / "policy.py"
SERVER_PATH = REPO_ROOT / "src" / "openpi" / "serving" / "websocket_policy_server.py"
SERVE_SCRIPT_PATH = REPO_ROOT / "scripts" / "serve_policy.py"


# ---------------------------------------------------------------------------
# Lightweight stubs (runnable without GPU / JAX / ROS / websockets)
# ---------------------------------------------------------------------------


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_policy_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install minimal stubs for openpi/jax/flax/torch so `policy.py` can be imported cleanly."""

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

    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.asarray = np.asarray
    jnp_mod.float32 = np.float32
    jnp_mod.int32 = np.int32
    jnp_mod.any = np.any
    jnp_mod.isnan = np.isnan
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
        def __init__(self, norm_stats, use_quantiles=False, strict=False):
            self.norm_stats = norm_stats
            self.use_quantiles = use_quantiles
            self.strict = strict

        def __call__(self, data):
            if self.norm_stats is None:
                return data
            out = dict(data)
            for key, stats in self.norm_stats.items():
                if key not in out:
                    continue
                x = np.asarray(out[key], dtype=np.float32)
                if self.use_quantiles:
                    q01 = stats.q01[..., : x.shape[-1]]
                    q99 = stats.q99[..., : x.shape[-1]]
                    out[key] = (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
                else:
                    mean = stats.mean[..., : x.shape[-1]]
                    std = stats.std[..., : x.shape[-1]]
                    out[key] = (x - mean) / (std + 1e-6)
            return out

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
            assert "actions" not in data, "'actions' must be popped before Observation.from_dict"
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
    return stubs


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

    class _ConnectionClosed(Exception):
        pass

    ws_mod = types.ModuleType("websockets")
    ws_mod.__path__ = []
    ws_mod.ConnectionClosed = _ConnectionClosed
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
    return msgpack_mod, _ConnectionClosed


@pytest.fixture()
def policy_module(monkeypatch: pytest.MonkeyPatch):
    _install_policy_stubs(monkeypatch)
    return _load_module_from_path("_test_openpi_policy_phase2", POLICY_PATH)


def _make_policy_with_pipeline(
    policy_module,
    *,
    action_horizon: int = 50,
    model_action_dim: int = 32,
    robot_dim: int = 14,
    rtc_training: bool = True,
    rtc_max_delay: int = 10,
    prefix_behavior: str = "echo",
):
    """Build a `Policy` with DeltaActions + Normalize(14D) + Pad(32D) and a mock model."""
    transforms_mod = sys.modules["openpi.transforms"]
    delta_mask = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
    q01 = np.full((robot_dim,), -1.0, dtype=np.float32)
    q99 = np.full((robot_dim,), 1.0, dtype=np.float32)
    norm_stats = {
        "state": types.SimpleNamespace(mean=np.zeros(robot_dim), std=np.ones(robot_dim), q01=q01, q99=q99),
        "actions": types.SimpleNamespace(mean=np.zeros(robot_dim), std=np.ones(robot_dim), q01=q01, q99=q99),
    }

    transform_calls = {"count": 0}

    def count_and_delta(data):
        transform_calls["count"] += 1
        out = dict(data)
        if "actions" in out:
            actions = np.array(out["actions"], dtype=np.float32, copy=True)
            state = np.asarray(out["state"], dtype=np.float32)
            dims = delta_mask.shape[-1]
            actions[..., :dims] -= np.where(delta_mask, state[..., :dims], 0.0)
            out["actions"] = actions
        return out

    def pad_to_model_dim(data):
        out = dict(data)
        state = np.asarray(out["state"], dtype=np.float32)
        if state.shape[-1] < model_action_dim:
            out["state"] = np.pad(state, [(0, model_action_dim - state.shape[-1])])
        if "actions" in out:
            act = np.asarray(out["actions"], dtype=np.float32)
            if act.shape[-1] < model_action_dim:
                out["actions"] = np.pad(act, [(0, 0), (0, model_action_dim - act.shape[-1])])
        return out

    def unnormalize_and_abs(data):
        out = dict(data)
        act = np.asarray(out["actions"], dtype=np.float32).copy()
        act[..., :robot_dim] = (act[..., :robot_dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        state = np.asarray(out["state"], dtype=np.float32)
        act[..., :robot_dim] += np.where(delta_mask, state[..., :robot_dim], 0.0)
        out["actions"] = act
        return out

    recorded_calls: list[dict[str, Any]] = []

    class _DummyModel:
        def __init__(self):
            self.action_horizon = action_horizon
            self.action_dim = model_action_dim
            self.config = types.SimpleNamespace(
                rtc_training=rtc_training,
                rtc_max_delay=rtc_max_delay,
            )

        def sample_actions(self, rng, obs, **kwargs):
            recorded_calls.append({"mode": "standard", "kwargs": kwargs})
            return np.zeros((1, action_horizon, model_action_dim), dtype=np.float32)

        def sample_actions_with_rtc_guidance(
            self, rng, obs, prev_action_chunk, prefix_weights, max_guidance_weight, **kwargs
        ):
            recorded_calls.append(
                {
                    "mode": "rtc_guidance",
                    "prev_shape": prev_action_chunk.shape,
                    "kwargs": kwargs,
                }
            )
            return np.asarray(prev_action_chunk, dtype=np.float32)

        def sample_actions_with_rtc_prefix(self, rng, obs, prev_action_chunk, inference_delay, **kwargs):
            recorded_calls.append(
                {
                    "mode": "rtc_prefix",
                    "prev_shape": prev_action_chunk.shape,
                    "prev_dtype": prev_action_chunk.dtype,
                    "delay_value": int(np.asarray(inference_delay).item()),
                    "delay_dtype": np.asarray(inference_delay).dtype,
                    "kwargs": kwargs,
                }
            )
            if prefix_behavior == "nan":
                out = np.zeros((1, action_horizon, model_action_dim), dtype=np.float32)
                out[0, 3, 0] = np.nan
                return out
            if prefix_behavior == "raise":
                raise RuntimeError("simulated prefix sampler failure")
            return np.asarray(prev_action_chunk, dtype=np.float32)

    policy = policy_module.Policy(
        _DummyModel(),
        transforms=[
            count_and_delta,
            transforms_mod.Normalize(norm_stats, use_quantiles=True),
            pad_to_model_dim,
        ],
        output_transforms=[unnormalize_and_abs],
        sample_kwargs={"num_steps": 10},
    )
    return policy, transform_calls, recorded_calls


# ---------------------------------------------------------------------------
# 1. Tests for Policy.infer_with_rtc_prefix
# ---------------------------------------------------------------------------


class TestPolicyInferWithRtcPrefix:
    def test_single_transform_roundtrip_14d_and_32d_and_tail_padding(self, policy_module):
        policy, transform_calls, recorded_calls = _make_policy_with_pipeline(policy_module)
        assert policy._has_rtc_prefix_support is True
        assert hasattr(policy, "_prepare_rtc_inputs")

        state = np.linspace(-0.2, 0.2, 14, dtype=np.float32)
        obs = {"state": state.copy()}

        base_14 = np.tile(state, (50, 1)) + np.linspace(0.0, 0.1, 50, dtype=np.float32)[:, None]
        base_14[:, 6] = 0.05
        base_14[:, 13] = 0.04
        base_32 = np.pad(base_14, [(0, 0), (0, 18)])

        for prev_chunk in (base_14, base_32):
            transform_calls["count"] = 0
            recorded_calls.clear()

            out = policy.infer_with_rtc_prefix(
                obs=obs,
                prev_action_chunk=prev_chunk,
                inference_delay=5,
                executed_steps=10,
            )

            assert transform_calls["count"] == 1
            assert len(recorded_calls) == 1
            call = recorded_calls[0]
            assert call["mode"] == "rtc_prefix"
            assert call["prev_shape"] == (1, 50, 32)
            assert call["prev_dtype"] == np.float32
            assert call["delay_value"] == 5
            assert call["delay_dtype"] == np.int32
            assert call["kwargs"] == {"num_steps": 10}
            assert out["policy_timing"]["infer_ms"] >= 0.0

            # Unexecuted steps [10:50] roundtrip accurately
            np.testing.assert_allclose(out["actions"][:40, :14], base_14[10:, :14], atol=1e-4)
            # Tail [40:50] repeats last valid row (step 49), not zeros
            np.testing.assert_allclose(out["actions"][40:, :14], np.tile(base_14[49:50, :14], (10, 1)), atol=1e-4)

    def test_effective_delay_clamped_to_rtc_max_delay_with_warning(self, policy_module, caplog):
        policy, _, recorded_calls = _make_policy_with_pipeline(
            policy_module, rtc_training=True, rtc_max_delay=10
        )
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.zeros((50, 14), dtype=np.float32)

        with caplog.at_level(logging.WARNING):
            policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=18, executed_steps=5)

        assert len(recorded_calls) == 1
        assert recorded_calls[0]["mode"] == "rtc_prefix"
        assert recorded_calls[0]["delay_value"] == 10
        assert any("rtc_max_delay" in rec.message or "10" in rec.message for rec in caplog.records)

    def test_effective_delay_clamped_to_remaining_steps(self, policy_module):
        policy, _, recorded_calls = _make_policy_with_pipeline(
            policy_module, rtc_training=True, rtc_max_delay=10
        )
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.zeros((50, 14), dtype=np.float32)

        # executed_steps=47 -> remaining_steps=3 < inference_delay=8 < rtc_max_delay=10
        policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=8, executed_steps=47)

        assert len(recorded_calls) == 1
        assert recorded_calls[0]["mode"] == "rtc_prefix"
        assert recorded_calls[0]["delay_value"] == 3

    def test_fallback_to_infer_when_delay_zero_or_remaining_zero(self, policy_module):
        policy, _, recorded_calls = _make_policy_with_pipeline(policy_module)
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.zeros((50, 14), dtype=np.float32)

        # delay == 0 -> standard infer
        policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=0, executed_steps=5)
        assert [c["mode"] for c in recorded_calls] == ["standard"]

        # negative delay -> standard infer
        recorded_calls.clear()
        policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=-3, executed_steps=5)
        assert [c["mode"] for c in recorded_calls] == ["standard"]

        # remaining_steps == 0 (executed_steps >= 50) -> standard infer
        recorded_calls.clear()
        policy.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=5, executed_steps=50)
        assert [c["mode"] for c in recorded_calls] == ["standard"]

    def test_nan_and_exception_fallback_to_standard_sampler(self, policy_module, caplog):
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.zeros((50, 14), dtype=np.float32)

        # NaN fallback
        policy_nan, _, calls_nan = _make_policy_with_pipeline(policy_module, prefix_behavior="nan")
        with caplog.at_level(logging.WARNING):
            out_nan = policy_nan.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=4)
        assert [c["mode"] for c in calls_nan] == ["rtc_prefix", "standard"]
        assert np.all(np.isfinite(out_nan["actions"]))
        assert any("NaN" in rec.message for rec in caplog.records)

        # Exception fallback
        caplog.clear()
        policy_err, _, calls_err = _make_policy_with_pipeline(policy_module, prefix_behavior="raise")
        with caplog.at_level(logging.WARNING):
            out_err = policy_err.infer_with_rtc_prefix(obs=obs, prev_action_chunk=prev, inference_delay=4)
        assert [c["mode"] for c in calls_err] == ["rtc_prefix", "standard"]
        assert np.all(np.isfinite(out_err["actions"]))
        assert any("failed" in rec.message.lower() for rec in caplog.records)

    def test_unsupported_model_and_pytorch_raise_value_error(self, policy_module):
        dummy_torch_model = MagicMock()
        dummy_torch_model.to.return_value = dummy_torch_model
        pt_policy = policy_module.Policy(dummy_torch_model, is_pytorch=True)
        assert pt_policy._has_rtc_prefix_support is False
        with pytest.raises(ValueError, match="RTC prefix"):
            pt_policy.infer_with_rtc_prefix(
                obs={"state": np.zeros(14)},
                prev_action_chunk=np.zeros((50, 14)),
                inference_delay=5,
            )

        class _NoPrefixModel:
            action_horizon = 50

            def sample_actions(self, rng, obs, **kwargs):
                return np.zeros((1, 50, 32), dtype=np.float32)

        no_prefix_policy = policy_module.Policy(_NoPrefixModel())
        assert no_prefix_policy._has_rtc_prefix_support is False
        with pytest.raises(ValueError, match="RTC prefix"):
            no_prefix_policy.infer_with_rtc_prefix(
                obs={"state": np.zeros(14)},
                prev_action_chunk=np.zeros((50, 14)),
                inference_delay=5,
            )


# ---------------------------------------------------------------------------
# 2. Tests for PolicyRecorder RTC forwarding
# ---------------------------------------------------------------------------


class TestPolicyRecorderRtcForwarding:
    def test_recorder_forwards_and_records_both_rtc_methods(self, policy_module, tmp_path):
        calls: list[tuple[str, dict]] = []

        class _StubPolicy:
            def __init__(self):
                self._model = types.SimpleNamespace(action_horizon=50)
                self._metadata = {"k": "v"}

            @property
            def metadata(self):
                return self._metadata

            def infer(self, obs):
                calls.append(("infer", {"obs": obs}))
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_prefix(self, obs, prev_action_chunk, inference_delay, executed_steps=0):
                calls.append(
                    (
                        "rtc_prefix",
                        {
                            "obs": obs,
                            "prev_action_chunk": prev_action_chunk,
                            "inference_delay": inference_delay,
                            "executed_steps": executed_steps,
                        },
                    )
                )
                return {"actions": np.full((50, 14), 2.0, dtype=np.float32)}

            def infer_with_rtc_guidance(
                self,
                obs,
                prev_action_chunk,
                inference_delay,
                prefix_attention_horizon,
                prefix_attention_schedule="exp",
                max_guidance_weight=5.0,
                executed_steps=0,
                delta_action_mask=None,
            ):
                calls.append(
                    (
                        "rtc_guidance",
                        {
                            "obs": obs,
                            "inference_delay": inference_delay,
                            "prefix_attention_horizon": prefix_attention_horizon,
                            "prefix_attention_schedule": prefix_attention_schedule,
                            "max_guidance_weight": max_guidance_weight,
                            "executed_steps": executed_steps,
                        },
                    )
                )
                return {"actions": np.full((50, 14), 3.0, dtype=np.float32)}

        inner = _StubPolicy()
        recorder = policy_module.PolicyRecorder(inner, str(tmp_path))

        assert hasattr(recorder, "infer_with_rtc_prefix")
        assert hasattr(recorder, "infer_with_rtc_guidance")

        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.ones((50, 14), dtype=np.float32)

        r0 = recorder.infer(obs)
        r1 = recorder.infer_with_rtc_prefix(obs, prev_action_chunk=prev, inference_delay=6, executed_steps=10)
        r2 = recorder.infer_with_rtc_guidance(
            obs,
            prev_action_chunk=prev,
            inference_delay=5,
            prefix_attention_horizon=35,
            prefix_attention_schedule="linear",
            max_guidance_weight=4.0,
            executed_steps=8,
        )

        assert [c[0] for c in calls] == ["infer", "rtc_prefix", "rtc_guidance"]
        assert calls[1][1]["inference_delay"] == 6
        assert calls[1][1]["executed_steps"] == 10
        assert calls[2][1]["prefix_attention_horizon"] == 35
        assert calls[2][1]["prefix_attention_schedule"] == "linear"
        np.testing.assert_allclose(r0["actions"], 0.0)
        np.testing.assert_allclose(r1["actions"], 2.0)
        np.testing.assert_allclose(r2["actions"], 3.0)

        # All 3 steps must be saved to disk
        assert (tmp_path / "step_0.npy").exists()
        assert (tmp_path / "step_1.npy").exists()
        assert (tmp_path / "step_2.npy").exists()


# ---------------------------------------------------------------------------
# 3. Tests for WebsocketPolicyServer rtc_mode="training" + PolicyRecorder
# ---------------------------------------------------------------------------


class TestWebsocketPolicyServerRtcTraining:
    def _run_session(self, server_mod, msgpack_mod, conn_closed_exc, policy, rtc_config, requests):
        srv = server_mod.WebsocketPolicyServer(policy=policy, rtc_config=rtc_config)
        packer = msgpack_mod.Packer()
        sent = []
        incoming = [packer.pack(r) for r in requests]

        class _FakeConn:
            remote_address = ("127.0.0.1", 9999)

            async def send(self, data):
                sent.append(msgpack_mod.unpackb(data))

            async def recv(self):
                if not incoming:
                    raise conn_closed_exc()
                return incoming.pop(0)

            async def close(self, **kwargs):
                pass

        asyncio.run(srv._handler(_FakeConn()))
        return sent

    def test_training_mode_routes_chunk1_to_infer_and_subsequent_to_prefix(self, monkeypatch):
        msgpack_mod, conn_closed_exc = _install_ws_stubs(monkeypatch)
        server_mod = _load_module_from_path("_test_ws_server_phase2", SERVER_PATH)

        class _TrainingRtcPolicy:
            def __init__(self):
                self._model = types.SimpleNamespace(action_horizon=50)
                self.calls: list[tuple[str, dict]] = []

            def infer(self, obs):
                self.calls.append(("infer", {"obs": obs}))
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_prefix(self, **kwargs):
                self.calls.append(("rtc_prefix", kwargs))
                return {"actions": np.ones((50, 14), dtype=np.float32)}

        policy = _TrainingRtcPolicy()
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.ones((50, 14), dtype=np.float32)

        sent = self._run_session(
            server_mod,
            msgpack_mod,
            conn_closed_exc,
            policy,
            rtc_config={"rtc_mode": "training", "rtc_inference_delay": 5},
            requests=[
                # Chunk #1: prev_action_chunk is None -> standard infer
                {"obs": obs, "prev_action_chunk": None, "executed_steps": 0},
                # Chunk #2: dynamic per-request inference_delay=7
                {"obs": obs, "prev_action_chunk": prev, "executed_steps": 12, "inference_delay": 7},
                # Chunk #3: omitted inference_delay -> falls back to rtc_config default (5)
                {"obs": obs, "prev_action_chunk": prev, "executed_steps": 15},
            ],
        )

        assert [c[0] for c in policy.calls] == ["infer", "rtc_prefix", "rtc_prefix"]
        assert policy.calls[1][1]["inference_delay"] == 7
        assert policy.calls[1][1]["executed_steps"] == 12
        assert policy.calls[2][1]["inference_delay"] == 5
        assert policy.calls[2][1]["executed_steps"] == 15
        # sent[0] is metadata, sent[1..3] are action responses
        assert sent[2]["server_timing"]["infer_ms"] >= 0.0
        assert sent[2]["server_timing"]["prev_total_ms"] >= 0.0

    def test_training_mode_works_when_wrapped_in_policy_recorder(self, monkeypatch, tmp_path):
        _install_policy_stubs(monkeypatch)
        policy_mod = _load_module_from_path("_test_openpi_policy_for_ws", POLICY_PATH)
        msgpack_mod, conn_closed_exc = _install_ws_stubs(monkeypatch)
        server_mod = _load_module_from_path("_test_ws_server_recorder", SERVER_PATH)

        class _InnerPolicy:
            def __init__(self):
                self._model = types.SimpleNamespace(action_horizon=50)
                self.calls: list[tuple[str, dict]] = []

            def infer(self, obs):
                self.calls.append(("infer", {"obs": obs}))
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_prefix(self, **kwargs):
                self.calls.append(("rtc_prefix", kwargs))
                return {"actions": np.ones((50, 14), dtype=np.float32)}

        inner = _InnerPolicy()
        recorder = policy_mod.PolicyRecorder(inner, str(tmp_path))
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.ones((50, 14), dtype=np.float32)

        self._run_session(
            server_mod,
            msgpack_mod,
            conn_closed_exc,
            recorder,
            rtc_config={"rtc_mode": "training", "rtc_inference_delay": 4},
            requests=[
                {"obs": obs, "prev_action_chunk": None, "executed_steps": 0},
                {"obs": obs, "prev_action_chunk": prev, "executed_steps": 9, "inference_delay": 6},
            ],
        )

        # Must NOT silently fall back to standard infer on chunk #2!
        assert [c[0] for c in inner.calls] == ["infer", "rtc_prefix"]
        assert inner.calls[1][1]["inference_delay"] == 6
        assert inner.calls[1][1]["executed_steps"] == 9
        assert (tmp_path / "step_0.npy").exists()
        assert (tmp_path / "step_1.npy").exists()


# ---------------------------------------------------------------------------
# 4. Tests for serve_policy.py warmup and non-RTC model warning
# ---------------------------------------------------------------------------


class TestServePolicyWarmupAndWarnings:
    def _load_serve_policy(self, monkeypatch: pytest.MonkeyPatch, created_policy: Any, server_spy: list):
        """Load `scripts/serve_policy.py` with minimal stubs for openpi & tyro."""
        tyro_mod = types.ModuleType("tyro")
        tyro_mod.cli = lambda cls: cls()

        policy_mod = types.ModuleType("openpi.policies.policy")
        policy_mod.Policy = object

        class _StubRecorder:
            def __init__(self, policy, record_dir):
                self._policy = policy
                self._record_dir = record_dir

            def infer(self, obs):
                return self._policy.infer(obs)

            def infer_with_rtc_prefix(self, *args, **kwargs):
                return self._policy.infer_with_rtc_prefix(*args, **kwargs)

            def infer_with_rtc_guidance(self, *args, **kwargs):
                return self._policy.infer_with_rtc_guidance(*args, **kwargs)

        policy_mod.PolicyRecorder = _StubRecorder

        policy_config_mod = types.ModuleType("openpi.policies.policy_config")
        policy_config_mod.create_trained_policy = lambda *args, **kwargs: created_policy

        droid_policy_mod = types.ModuleType("openpi.policies.droid_policy")
        droid_policy_mod.make_droid_example = lambda: {"observation/joint_position": np.zeros(7)}

        libero_policy_mod = types.ModuleType("openpi.policies.libero_policy")
        libero_policy_mod.make_libero_example = lambda: {"observation/state": np.zeros(8)}

        policies_pkg = types.ModuleType("openpi.policies")
        policies_pkg.policy = policy_mod
        policies_pkg.policy_config = policy_config_mod
        policies_pkg.droid_policy = droid_policy_mod
        policies_pkg.libero_policy = libero_policy_mod

        ws_server_mod = types.ModuleType("openpi.serving.websocket_policy_server")

        class _SpyServer:
            def __init__(self, policy, host, port, metadata, rtc_config):
                self.policy = policy
                self.host = host
                self.port = port
                self.metadata = metadata
                self.rtc_config = rtc_config
                self.served = False
                server_spy.append(self)

            def serve_forever(self):
                self.served = True

        ws_server_mod.WebsocketPolicyServer = _SpyServer
        serving_pkg = types.ModuleType("openpi.serving")
        serving_pkg.websocket_policy_server = ws_server_mod

        config_mod = types.ModuleType("openpi.training.config")
        config_mod.get_config = lambda name: types.SimpleNamespace(name=name)
        training_pkg = types.ModuleType("openpi.training")
        training_pkg.config = config_mod

        openpi_pkg = types.ModuleType("openpi")
        openpi_pkg.policies = policies_pkg
        openpi_pkg.serving = serving_pkg
        openpi_pkg.training = training_pkg

        for name, mod in {
            "tyro": tyro_mod,
            "openpi": openpi_pkg,
            "openpi.policies": policies_pkg,
            "openpi.policies.policy": policy_mod,
            "openpi.policies.policy_config": policy_config_mod,
            "openpi.policies.droid_policy": droid_policy_mod,
            "openpi.policies.libero_policy": libero_policy_mod,
            "openpi.serving": serving_pkg,
            "openpi.serving.websocket_policy_server": ws_server_mod,
            "openpi.training": training_pkg,
            "openpi.training.config": config_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        mod = _load_module_from_path("_test_serve_policy_phase2", SERVE_SCRIPT_PATH)
        monkeypatch.setattr(mod.socket, "gethostname", lambda: "localhost")
        monkeypatch.setattr(mod.socket, "gethostbyname", lambda host: "127.0.0.1")
        return mod

    def _make_fake_policy(self, *, rtc_training: bool = True, fail_on: str | None = None):
        calls: list[tuple[str, dict]] = []

        class _FakePolicy:
            def __init__(self):
                self._model = types.SimpleNamespace(
                    action_horizon=50,
                    config=types.SimpleNamespace(rtc_training=rtc_training, rtc_max_delay=10),
                )
                self.metadata = {"env": "aloha"}

            def infer(self, obs):
                calls.append(("infer", {"obs": obs}))
                if fail_on == "infer":
                    raise RuntimeError("custom obs mismatch")
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_prefix(self, obs, prev_action_chunk, inference_delay, executed_steps=0):
                calls.append(
                    (
                        "rtc_prefix",
                        {
                            "obs": obs,
                            "prev_shape": np.asarray(prev_action_chunk).shape,
                            "inference_delay": inference_delay,
                            "executed_steps": executed_steps,
                        },
                    )
                )
                if fail_on == "rtc_prefix":
                    raise RuntimeError("prefix warmup failed")
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_guidance(
                self,
                obs,
                prev_action_chunk,
                inference_delay,
                prefix_attention_horizon,
                prefix_attention_schedule="exp",
                max_guidance_weight=5.0,
                executed_steps=0,
            ):
                calls.append(
                    (
                        "rtc_guidance",
                        {
                            "obs": obs,
                            "prev_shape": np.asarray(prev_action_chunk).shape,
                            "inference_delay": inference_delay,
                            "prefix_attention_horizon": prefix_attention_horizon,
                            "executed_steps": executed_steps,
                        },
                    )
                )
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

        return _FakePolicy(), calls

    def test_args_warmup_default_true(self, monkeypatch):
        policy, _ = self._make_fake_policy()
        spies: list = []
        mod = self._load_serve_policy(monkeypatch, policy, spies)
        args = mod.Args()
        assert args.warmup is True

    def test_startup_warmup_training_mode_and_aloha_obs_spec(self, monkeypatch):
        policy, calls = self._make_fake_policy(rtc_training=True)
        spies: list = []
        mod = self._load_serve_policy(monkeypatch, policy, spies)

        args = mod.Args(env=mod.EnvMode.ALOHA, rtc_mode="training", warmup=True)
        mod.main(args)

        assert len(spies) == 1 and spies[0].served is True
        assert [c[0] for c in calls] == ["infer", "rtc_prefix"]

        dummy_obs = calls[0][1]["obs"]
        assert set(dummy_obs["images"].keys()) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
        for key, img in dummy_obs["images"].items():
            assert img.shape == (3, 224, 224), f"{key} shape mismatch: {img.shape}"
            assert img.dtype == np.uint8, f"{key} dtype mismatch: {img.dtype}"
        assert dummy_obs["state"].shape == (14,)
        assert dummy_obs["state"].dtype == np.float32
        assert isinstance(dummy_obs["prompt"], str) and len(dummy_obs["prompt"]) > 0

        assert calls[1][1]["prev_shape"] == (50, 14)
        assert calls[1][1]["inference_delay"] == 1
        assert calls[1][1]["executed_steps"] == 0

    def test_startup_warmup_inference_mode(self, monkeypatch):
        policy, calls = self._make_fake_policy(rtc_training=False)
        spies: list = []
        mod = self._load_serve_policy(monkeypatch, policy, spies)

        args = mod.Args(env=mod.EnvMode.ALOHA, rtc_mode="inference", warmup=True)
        mod.main(args)

        assert len(spies) == 1 and spies[0].served is True
        assert [c[0] for c in calls] == ["infer", "rtc_guidance"]
        assert calls[1][1]["prev_shape"] == (50, 14)

    def test_startup_warmup_disabled_with_no_warmup_flag(self, monkeypatch):
        policy, calls = self._make_fake_policy(rtc_training=True)
        spies: list = []
        mod = self._load_serve_policy(monkeypatch, policy, spies)

        args = mod.Args(env=mod.EnvMode.ALOHA, rtc_mode="training", warmup=False)
        mod.main(args)

        assert len(spies) == 1 and spies[0].served is True
        assert calls == []

    def test_warns_when_training_mode_used_with_non_rtc_model(self, monkeypatch, caplog):
        policy, _ = self._make_fake_policy(rtc_training=False)
        spies: list = []
        mod = self._load_serve_policy(monkeypatch, policy, spies)

        args = mod.Args(env=mod.EnvMode.ALOHA, rtc_mode="training", warmup=False)
        with caplog.at_level(logging.WARNING):
            mod.main(args)

        assert any("rtc_training" in rec.message for rec in caplog.records)

    def test_warmup_error_logs_warning_without_crashing_startup(self, monkeypatch, caplog):
        policy, calls = self._make_fake_policy(rtc_training=True, fail_on="infer")
        spies: list = []
        mod = self._load_serve_policy(monkeypatch, policy, spies)

        args = mod.Args(env=mod.EnvMode.ALOHA, rtc_mode="training", warmup=True)
        with caplog.at_level(logging.WARNING):
            mod.main(args)

        # Startup MUST continue and serve_forever() MUST be called
        assert len(spies) == 1 and spies[0].served is True
        assert len(calls) == 1
        assert any("warmup" in rec.message.lower() for rec in caplog.records)
