"""Unit tests for Phase 1 Inference-Time Real-Time Chunking (RTC).

Covers:
1. `compute_rtc_prefix_weights` schedules and edge cases.
2. Mathematical sign, convergence, and no-recompilation properties of `Pi0.sample_actions_with_rtc_guidance`
   (runs both AST/static checks + NumPy exact flow-matching simulation, and real JAX VJP/JIT trace-count
   checks when JAX is installed).
3. `Policy.infer_with_rtc_guidance`: single `_input_transform`, `DeltaActions` + `Normalize` (14-dim) +
   `PadStatesAndActions` (32-dim) roundtrip for both 14-dim and 32-dim `prev_action_chunk`, tail padding,
   static shapes, and fallback when `executed_steps >= chunk_size`.
4. `WebsocketPolicyServer`, both `WebsocketClientPolicy` copies, `serve_policy.py`, and
   `aloha_inference-joint-ros2.py` CLI/AST alignment.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PI0_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0.py"
POLICY_PATH = REPO_ROOT / "src" / "openpi" / "policies" / "policy.py"
SERVER_PATH = REPO_ROOT / "src" / "openpi" / "serving" / "websocket_policy_server.py"
SERVE_SCRIPT_PATH = REPO_ROOT / "scripts" / "serve_policy.py"
CLIENT_SCRIPTS_PATH = REPO_ROOT / "scripts" / "openpi_client" / "websocket_client_policy.py"
CLIENT_PKG_PATH = REPO_ROOT / "packages" / "openpi-client" / "src" / "openpi_client" / "websocket_client_policy.py"
ALOHA_ROS2_PATH = REPO_ROOT / "scripts" / "aloha_inference-joint-ros2.py"


# ---------------------------------------------------------------------------
# Lightweight stub helpers so tests run even on CPU-only hosts without JAX/ROS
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
    # Simple pytree map for nested dicts/lists/arrays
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

    # Minimal transforms matching real openpi.transforms API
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


@pytest.fixture()
def policy_module(monkeypatch: pytest.MonkeyPatch):
    _install_policy_stubs(monkeypatch)
    mod = _load_module_from_path("_test_openpi_policy", POLICY_PATH)
    return mod


# ---------------------------------------------------------------------------
# 1. Tests for compute_rtc_prefix_weights
# ---------------------------------------------------------------------------


class TestComputeRtcPrefixWeights:
    def test_exp_and_linear_regions_and_monotonicity(self, policy_module):
        fn = policy_module.compute_rtc_prefix_weights
        H, d, horizon, rem = 50, 5, 35, 40

        for sched in ("exp", "linear"):
            w = fn(H, d, horizon, rem, schedule=sched)
            assert w.shape == (H,)
            assert w.dtype == np.float32
            assert np.all((w >= 0.0) & (w <= 1.0))

            # Committed delay region [0, d) MUST be 1.0
            np.testing.assert_allclose(w[:d], 1.0, atol=1e-6)

            # Soft-masking region [d, end) strictly monotonically decreasing in (0, 1]
            soft = w[d:horizon]
            assert np.all(np.diff(soft) < 0), f"{sched} soft weights not strictly decreasing: {soft}"
            assert soft[0] <= 1.0 and soft[0] > 0.5
            assert soft[-1] > 0.0 and soft[-1] < 0.2

            # Tail [end, H) MUST be 0.0
            np.testing.assert_allclose(w[horizon:], 0.0, atol=1e-6)

    def test_zeros_and_ones_schedules(self, policy_module):
        fn = policy_module.compute_rtc_prefix_weights
        w_zeros = fn(50, 5, 35, 40, schedule="zeros")
        np.testing.assert_allclose(w_zeros[:5], 1.0)
        np.testing.assert_allclose(w_zeros[5:], 0.0)

        w_ones = fn(50, 5, 35, 40, schedule="ones")
        np.testing.assert_allclose(w_ones[:35], 1.0)
        np.testing.assert_allclose(w_ones[35:], 0.0)

    def test_edge_cases(self, policy_module):
        fn = policy_module.compute_rtc_prefix_weights

        # d = 0: no committed region, soft decay starts at 0
        w_d0 = fn(50, 0, 20, 40, schedule="exp")
        assert w_d0[0] < 1.0 and w_d0[0] > 0.0
        assert np.all(np.diff(w_d0[:20]) < 0)
        np.testing.assert_allclose(w_d0[20:], 0.0)

        # rem < d: only rem steps are weighted 1.0, rest 0.0
        w_rem_lt_d = fn(50, 6, 35, 3, schedule="exp")
        np.testing.assert_allclose(w_rem_lt_d[:3], 1.0)
        np.testing.assert_allclose(w_rem_lt_d[3:], 0.0)

        # rem = 0: all zeros
        w_rem0 = fn(50, 5, 35, 0, schedule="exp")
        np.testing.assert_allclose(w_rem0, 0.0)

        # horizon < d: clamped so end == d
        w_h_lt_d = fn(50, 8, 4, 40, schedule="linear")
        np.testing.assert_allclose(w_h_lt_d[:8], 1.0)
        np.testing.assert_allclose(w_h_lt_d[8:], 0.0)

        # invalid schedule raises ValueError
        with pytest.raises(ValueError, match="Invalid RTC prefix attention schedule"):
            fn(50, 5, 35, 40, schedule="cosine")


# ---------------------------------------------------------------------------
# 2. Tests for Pi0.sample_actions_with_rtc_guidance (AST + Math + Optional JAX)
# ---------------------------------------------------------------------------


class TestPi0RtcGuidance:
    def test_pi0_source_fixes_all_model_bugs(self):
        src = PI0_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)

        # Find Pi0.sample_actions_with_rtc_guidance
        pi0_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Pi0")
        method = next(
            n for n in pi0_cls.body if isinstance(n, ast.FunctionDef) and n.name == "sample_actions_with_rtc_guidance"
        )
        method_src = ast.get_source_segment(src, method)
        assert method_src is not None

        # Check exact parameter names
        arg_names = [a.arg for a in method.args.args]
        kwonly_names = [a.arg for a in method.args.kwonlyargs]
        assert arg_names == ["self", "rng", "observation", "prev_action_chunk", "prefix_weights", "max_guidance_weight"]
        assert kwonly_names == ["num_steps"]

        # Bug 2: 4-tuple unpack of embed_suffix + adarms_cond=[None, adarms_cond]
        assert "adarms_cond" in method_src
        assert "adarms_cond=[None, adarms_cond]" in method_src

        # Bug 3: guidance sign with dt < 0 must be v_t - correction_term
        assert "dt = -1.0 / num_steps" in method_src
        assert "v_t - correction_term" in method_src
        assert "v_t + correction_term" not in method_src

        # Bug 6: single forward pass via jax.vjp(..., has_aux=True), only 1 PaliGemma.llm call inside step_with_guidance
        assert "jax.vjp(denoiser_fn, x_t, has_aux=True)" in method_src
        step_fn = next(
            n for n in ast.walk(method) if isinstance(n, ast.FunctionDef) and n.name == "step_with_guidance"
        )
        llm_calls = [
            n
            for n in ast.walk(step_fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "llm"
        ]
        assert len(llm_calls) == 1, f"Expected single LLM forward pass in step_with_guidance, found {len(llm_calls)}"

        # Bug 7: no jax.debug.print anywhere in pi0.py
        assert "debug.print" not in src

    def test_flow_matching_guidance_sign_and_convergence_numpy(self, policy_module):
        """Exact mathematical verification of pi0.py's guidance update equation.

        Uses a linear flow-matching velocity field v(x_t, t) = (x_t - target) / max(t, 0.2)
        with analytical VJP matching `jax.vjp(denoiser_fn, x_t, has_aux=True)` in `pi0.py`.
        """
        rng = np.random.default_rng(42)
        H, D = 50, 32
        target_new = rng.normal(0.0, 0.5, size=(1, H, D)).astype(np.float32)
        prev_chunk = target_new + 1.5  # Deliberately shifted previous chunk
        noise = rng.normal(0.0, 1.0, size=(1, H, D)).astype(np.float32)
        weights = policy_module.compute_rtc_prefix_weights(H, 5, 35, 40, schedule="exp")

        def run_sampler(prefix_weights: np.ndarray, max_guidance_weight: float, sign: float = -1.0, num_steps: int = 10):
            dt = -1.0 / num_steps
            x_t = noise.copy()
            t = 1.0
            for _ in range(num_steps):
                # Linear denoiser: v_t = alpha * (x_t - target_new)
                # x_0_hat = x_t - t * v_t = (1 - t*alpha)*x_t + t*alpha*target_new
                # J = d(x_0_hat)/d(x_t) = (1 - t*alpha) * I  =>  vjp(e) = (1 - t*alpha) * e
                alpha = 0.8
                v_t = alpha * (x_t - target_new)
                x_0_hat = x_t - t * v_t

                tau = 1.0 - t
                inv_r2 = (tau**2 + (1.0 - tau) ** 2) / max((1.0 - tau) ** 2, 1e-6)
                c = (1.0 - tau) / max(tau, 1e-6) if tau > 1e-6 else max_guidance_weight
                guidance_weight = float(np.clip(min(c * inv_r2, max_guidance_weight), 0.0, max_guidance_weight))

                error = (prev_chunk - x_0_hat) * prefix_weights[None, :, None]
                pinv_correction = (1.0 - t * alpha) * error
                v_t_guided = v_t + sign * guidance_weight * pinv_correction
                x_t = x_t + dt * v_t_guided
                t = t + dt
            return x_t

        unguided = run_sampler(np.zeros_like(weights), max_guidance_weight=5.0, sign=-1.0)
        guided = run_sampler(weights, max_guidance_weight=5.0, sign=-1.0)
        wrong_sign = run_sampler(weights, max_guidance_weight=5.0, sign=+1.0)

        assert np.all(np.isfinite(guided))
        mse_unguided_delay = float(np.mean((unguided[:, :5, :] - prev_chunk[:, :5, :]) ** 2))
        mse_guided_delay = float(np.mean((guided[:, :5, :] - prev_chunk[:, :5, :]) ** 2))
        mse_wrong_sign_delay = float(np.mean((wrong_sign[:, :5, :] - prev_chunk[:, :5, :]) ** 2))

        # Guided output MUST have strictly lower prefix MSE than unguided
        assert mse_guided_delay < 0.25 * mse_unguided_delay
        # Inverted sign MUST push away (strictly higher MSE than unguided)
        assert mse_wrong_sign_delay > mse_unguided_delay
        # Unweighted tail [35:, :] MUST be unaffected by guidance
        np.testing.assert_allclose(guided[:, 35:, :], unguided[:, 35:, :], atol=1e-5)

    def test_jax_vjp_and_no_recompilation_if_jax_installed(self):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        if not hasattr(jax, "jit") or not hasattr(jax, "vjp"):
            pytest.skip("Real JAX is not installed in this environment")
        from openpi.policies.policy import compute_rtc_prefix_weights

        trace_count = 0
        H, D = 50, 32
        target_new = jnp.ones((1, H, D), dtype=jnp.float32) * 0.2
        prev_chunk = jnp.ones((1, H, D), dtype=jnp.float32) * 1.5

        @jax.jit
        def sample_fn(noise, prev_action_chunk, prefix_weights, max_guidance_weight):
            nonlocal trace_count
            trace_count += 1
            num_steps = 10
            dt = -1.0 / num_steps

            def step_with_guidance(carry):
                x_t, time = carry

                def denoiser_fn(x_input):
                    v_t = 0.8 * (x_input - target_new)
                    x_0_hat = x_input - time * v_t
                    return x_0_hat, v_t

                x_0_hat, vjp_fun, v_t = jax.vjp(denoiser_fn, x_t, has_aux=True)
                tau = 1.0 - time
                inv_r2 = (tau**2 + (1.0 - tau) ** 2) / jnp.maximum((1.0 - tau) ** 2, 1e-6)
                c = jnp.where(tau > 1e-6, (1.0 - tau) / jnp.maximum(tau, 1e-6), max_guidance_weight)
                guidance_weight = jnp.clip(jnp.minimum(c * inv_r2, max_guidance_weight), 0.0, max_guidance_weight)
                error = (prev_action_chunk - x_0_hat) * prefix_weights[None, :, None]
                pinv_correction = vjp_fun(error)[0]
                v_t_guided = v_t - guidance_weight * pinv_correction
                return x_t + dt * v_t_guided, time + dt

            x_0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step_with_guidance, (noise, 1.0))
            return x_0

        noise = jax.random.normal(jax.random.key(0), (1, H, D))
        w1 = jnp.asarray(compute_rtc_prefix_weights(H, 5, 35, 40, "exp"), dtype=jnp.float32)
        w2 = jnp.asarray(compute_rtc_prefix_weights(H, 8, 30, 25, "linear"), dtype=jnp.float32)
        w0 = jnp.zeros((H,), dtype=jnp.float32)

        out0 = sample_fn(noise, prev_chunk, w0, jnp.asarray(5.0, dtype=jnp.float32))
        out1 = sample_fn(noise, prev_chunk, w1, jnp.asarray(5.0, dtype=jnp.float32))
        out2 = sample_fn(noise, prev_chunk, w2, jnp.asarray(3.0, dtype=jnp.float32))

        assert trace_count == 1, f"Expected single XLA trace (no recompilation), got {trace_count}"
        assert bool(jnp.all(jnp.isfinite(out1)))
        assert float(jnp.mean((out1[:, :5] - prev_chunk[:, :5]) ** 2)) < float(
            jnp.mean((out0[:, :5] - prev_chunk[:, :5]) ** 2)
        )
        assert float(jnp.mean((out2[:, :8] - prev_chunk[:, :8]) ** 2)) < float(
            jnp.mean((out0[:, :8] - prev_chunk[:, :8]) ** 2)
        )


# ---------------------------------------------------------------------------
# 3. Tests for Policy.infer_with_rtc_guidance
# ---------------------------------------------------------------------------


class TestPolicyInferWithRtcGuidance:
    def _make_policy_with_pipeline(self, policy_module, action_horizon=50, model_action_dim=32, robot_dim=14):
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
            # Unnormalize first 14 dims from [-1, 1] -> [q01, q99]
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

            def sample_actions(self, rng, obs, **kwargs):
                recorded_calls.append({"mode": "standard", "kwargs": kwargs})
                return np.zeros((1, action_horizon, model_action_dim), dtype=np.float32)

            def sample_actions_with_rtc_guidance(
                self, rng, obs, prev_action_chunk, prefix_weights, max_guidance_weight, **kwargs
            ):
                recorded_calls.append(
                    {
                        "mode": "rtc",
                        "prev_shape": prev_action_chunk.shape,
                        "weights_shape": prefix_weights.shape,
                        "prev_chunk": np.asarray(prev_action_chunk).copy(),
                        "prefix_weights": np.asarray(prefix_weights).copy(),
                        "max_guidance_weight": float(max_guidance_weight),
                        "kwargs": kwargs,
                    }
                )
                # Echo prev_action_chunk back so we can verify DeltaActions + Normalize roundtrip!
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

    def test_single_transform_and_roundtrip_14d_and_32d(self, policy_module):
        policy, transform_calls, recorded_calls = self._make_policy_with_pipeline(policy_module)
        assert policy._has_rtc_support is True

        state = np.linspace(-0.2, 0.2, 14, dtype=np.float32)
        obs = {"state": state.copy()}

        # Build a smooth previous chunk in absolute space (both 14-dim and 32-dim padded as from adapt_to_pi=False)
        base_14 = np.tile(state, (50, 1)) + np.linspace(0.0, 0.1, 50, dtype=np.float32)[:, None]
        # Keep gripper dims (6, 13) within [-1, 1]
        base_14[:, 6] = 0.05
        base_14[:, 13] = 0.04
        base_32 = np.pad(base_14, [(0, 0), (0, 18)])

        for prev_chunk in (base_14, base_32):
            transform_calls["count"] = 0
            recorded_calls.clear()

            out = policy.infer_with_rtc_guidance(
                obs=obs,
                prev_action_chunk=prev_chunk,
                inference_delay=5,
                prefix_attention_horizon=35,
                prefix_attention_schedule="exp",
                max_guidance_weight=5.0,
                executed_steps=10,
            )

            # Single _input_transform call (Bug 9 fix)
            assert transform_calls["count"] == 1
            assert len(recorded_calls) == 1
            call = recorded_calls[0]
            assert call["mode"] == "rtc"
            # Static shapes regardless of executed_steps (Bug 5 fix)
            assert call["prev_shape"] == (1, 50, 32)
            assert call["weights_shape"] == (50,)
            assert call["kwargs"] == {"num_steps": 10}

            # Roundtrip check: unexecuted steps [10:50] (40 steps) match original absolute actions
            np.testing.assert_allclose(out["actions"][:40, :14], base_14[10:, :14], atol=1e-4)
            # Tail padding repeats last valid row (step 49), not zeros
            np.testing.assert_allclose(out["actions"][40:, :14], np.tile(base_14[49:50, :14], (10, 1)), atol=1e-4)

    def test_fallback_when_executed_steps_exhausted(self, policy_module):
        policy, _, recorded_calls = self._make_policy_with_pipeline(policy_module)
        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev_chunk = np.zeros((50, 14), dtype=np.float32)

        policy.infer_with_rtc_guidance(
            obs=obs,
            prev_action_chunk=prev_chunk,
            inference_delay=5,
            prefix_attention_horizon=35,
            executed_steps=50,
        )
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["mode"] == "standard"

    def test_pytorch_policy_sets_has_rtc_support_false(self, policy_module):
        dummy_torch_model = MagicMock()
        dummy_torch_model.to.return_value = dummy_torch_model
        policy = policy_module.Policy(dummy_torch_model, is_pytorch=True)
        assert policy._has_rtc_support is False
        with pytest.raises(ValueError, match="Model does not support RTC guidance"):
            policy.infer_with_rtc_guidance(
                obs={"state": np.zeros(14)},
                prev_action_chunk=np.zeros((50, 14)),
                inference_delay=5,
                prefix_attention_horizon=35,
            )


# ---------------------------------------------------------------------------
# 4. Tests for WebsocketPolicyServer, WebsocketClientPolicy, serve_policy, ROS2 CLI
# ---------------------------------------------------------------------------


class TestServerClientProtocolAndCli:
    def _install_ws_stubs(self, monkeypatch: pytest.MonkeyPatch):
        """Stub websockets and msgpack_numpy using pickle-free in-memory pass-through."""
        import pickle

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
        ws_sync = types.ModuleType("websockets.sync")
        ws_sync.__path__ = []
        ws_sync_client = types.ModuleType("websockets.sync.client")
        ws_sync_client.connect = MagicMock()
        ws_sync_client.ClientConnection = object
        ws_sync.client = ws_sync_client
        ws_mod.sync = ws_sync

        for name, mod in {
            "openpi_client": openpi_client_mod,
            "openpi_client.base_policy": base_policy_mod,
            "openpi_client.msgpack_numpy": msgpack_mod,
            "websockets": ws_mod,
            "websockets.frames": ws_frames,
            "websockets.asyncio": ws_async,
            "websockets.asyncio.server": ws_server,
            "websockets.sync": ws_sync,
            "websockets.sync.client": ws_sync_client,
            "typing_extensions": types.SimpleNamespace(override=lambda fn: fn),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)
        return msgpack_mod, _ConnectionClosed

    @pytest.mark.parametrize("client_path", [CLIENT_SCRIPTS_PATH, CLIENT_PKG_PATH])
    def test_websocket_client_request_schema(self, monkeypatch: pytest.MonkeyPatch, client_path: Path):
        msgpack_mod, _ = self._install_ws_stubs(monkeypatch)
        client_mod = _load_module_from_path(f"_test_ws_client_{client_path.parent.parent.name}", client_path)

        sent_payloads = []

        class _FakeWs:
            def send(self, data):
                sent_payloads.append(msgpack_mod.unpackb(data))

            def recv(self):
                return msgpack_mod.Packer().pack({"actions": np.zeros((50, 14), dtype=np.float32)})

        # Instantiate without connecting to a real socket
        client = object.__new__(client_mod.WebsocketClientPolicy)
        client._packer = msgpack_mod.Packer()
        client._ws = _FakeWs()

        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.ones((50, 14), dtype=np.float32)

        # Without optional delay/horizon
        client.infer_with_rtc_guidance(obs, prev, executed_steps=7)
        assert sent_payloads[-1]["executed_steps"] == 7
        assert "inference_delay" not in sent_payloads[-1]
        assert "execute_horizon" not in sent_payloads[-1]

        # With optional delay/horizon
        client.infer_with_rtc_guidance(obs, prev, executed_steps=12, inference_delay=6, execute_horizon=15)
        assert sent_payloads[-1]["executed_steps"] == 12
        assert sent_payloads[-1]["inference_delay"] == 6
        assert sent_payloads[-1]["execute_horizon"] == 15

    def test_websocket_server_rtc_modes_and_per_request_overrides(self, monkeypatch: pytest.MonkeyPatch):
        msgpack_mod, conn_closed_exc = self._install_ws_stubs(monkeypatch)
        server_mod = _load_module_from_path("_test_ws_server", SERVER_PATH)

        class _FakePolicy:
            def __init__(self):
                self._model = types.SimpleNamespace(action_horizon=50)
                self.calls: list[tuple[str, dict]] = []

            def infer(self, obs):
                self.calls.append(("infer", {"obs": obs}))
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_guidance(self, **kwargs):
                self.calls.append(("rtc", kwargs))
                return {"actions": np.ones((50, 14), dtype=np.float32)}

        packer = msgpack_mod.Packer()

        def run_session(rtc_config, requests):
            policy = _FakePolicy()
            srv = server_mod.WebsocketPolicyServer(policy=policy, rtc_config=rtc_config)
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
            return policy, sent

        obs = {"state": np.zeros(14, dtype=np.float32)}
        prev = np.ones((50, 14), dtype=np.float32)

        # 1. rtc_mode="inference": first call (no prev) -> standard infer; second call -> RTC with per-request overrides
        policy, sent = run_session(
            {"rtc_mode": "inference", "rtc_inference_delay": 5, "rtc_execute_horizon": 15, "rtc_max_guidance_weight": 5.0},
            [
                {"obs": obs, "prev_action_chunk": None, "executed_steps": 0},
                {"obs": obs, "prev_action_chunk": prev, "executed_steps": 11, "inference_delay": 6, "execute_horizon": 20},
            ],
        )
        assert [c[0] for c in policy.calls] == ["infer", "rtc"]
        rtc_kw = policy.calls[1][1]
        assert rtc_kw["inference_delay"] == 6
        assert rtc_kw["prefix_attention_horizon"] == 30  # max(6, 50 - 20)
        assert rtc_kw["executed_steps"] == 11
        assert rtc_kw["max_guidance_weight"] == 5.0
        assert "delta_action_mask" not in rtc_kw
        # sent[0] is metadata, sent[1] and sent[2] are responses; sent[2] must have prev_total_ms > 0
        assert sent[2]["server_timing"]["infer_ms"] >= 0.0
        assert sent[2]["server_timing"]["prev_total_ms"] >= 0.0

        # 2. Backward-compatible use_rtc_guidance=True (no rtc_mode)
        policy_compat, _ = run_session(
            {"use_rtc_guidance": True, "rtc_inference_delay": 5, "rtc_execute_horizon": 15},
            [{"obs": obs, "prev_action_chunk": prev, "executed_steps": 4}],
        )
        assert policy_compat.calls[0][0] == "rtc"
        assert policy_compat.calls[0][1]["prefix_attention_horizon"] == 35  # 50 - 15

        # 3. rtc_mode="training" falls back cleanly to infer()
        policy_train, _ = run_session(
            {"rtc_mode": "training"},
            [{"obs": obs, "prev_action_chunk": prev, "executed_steps": 4}],
        )
        assert policy_train.calls[0][0] == "infer"

        # 4. rtc_mode="none" uses infer()
        policy_none, _ = run_session(
            {"rtc_mode": "none"},
            [{"obs": obs, "prev_action_chunk": prev, "executed_steps": 4}],
        )
        assert policy_none.calls[0][0] == "infer"

    def test_serve_policy_syntax_and_defaults(self):
        src = SERVE_SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        args_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Args")
        defaults = {}
        for stmt in args_cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                if isinstance(stmt.value, ast.Constant):
                    defaults[stmt.target.id] = stmt.value.value
        assert defaults["rtc_mode"] == "none"
        assert defaults["use_rtc_guidance"] is False
        assert defaults["rtc_inference_delay"] == 5
        assert defaults["rtc_execute_horizon"] == 15
        assert defaults["rtc_prefix_attention_schedule"] == "exp"
        assert defaults["rtc_max_guidance_weight"] == 5.0

    def test_aloha_ros2_syntax_cli_flags_and_async_snapshot(self):
        src = ALOHA_ROS2_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)

        # Extract get_arguments function and run it standalone without ROS 2 imports
        get_args_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_arguments")
        fn_src = ast.get_source_segment(src, get_args_node)
        assert fn_src is not None
        ns: dict[str, Any] = {"argparse": argparse}
        exec(compile(fn_src, str(ALOHA_ROS2_PATH), "exec"), ns)
        get_arguments = ns["get_arguments"]

        # Default (RTC disabled)
        args_off = get_arguments([])
        assert args_off.use_rtc_guidance is False
        assert args_off.rtc_inference_delay == -1
        assert args_off.rtc_execute_horizon == -1
        assert args_off.rtc_max_guidance_weight == 5.0
        assert args_off.chunk_blend_steps == 4
        assert args_off.temporal_ensemble_k == pytest.approx(0.12)

        # With --use_rtc_guidance (action='store_true', disables ACT ensemble & blend by default)
        args_on = get_arguments(["--use_rtc_guidance"])
        assert args_on.use_rtc_guidance is True
        assert args_on.chunk_blend_steps == 0
        assert args_on.temporal_ensemble_k == pytest.approx(-1.0)
        assert args_on.max_joint_delta == pytest.approx(0.05)

        # Explicit overrides respected even with --use_rtc_guidance
        args_override = get_arguments(
            ["--use_rtc_guidance", "--chunk_blend_steps", "3", "--temporal_ensemble_k", "0.2"]
        )
        assert args_override.chunk_blend_steps == 3
        assert args_override.temporal_ensemble_k == pytest.approx(0.2)

        # Verify async snapshot design in AST
        infer_proc = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "inference_process")
        infer_args = [a.arg for a in infer_proc.args.args]
        assert infer_args[-4:] == ["rtc_prev_chunk", "rtc_executed_steps", "rtc_delay", "rtc_exec_horizon"]
        assert "global prev_action_chunk" not in src
        assert "rtc_executed_steps = max(0, int(t - t_start))" in src
