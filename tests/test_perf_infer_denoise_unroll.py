"""Dual-mode unit tests for Feature 3 of Issue #12: Denoising loop optimization
(loop-invariant hoisting + static `num_steps` unrolling) in `src/openpi/models/pi0.py`.

Covers:
1. Loop-invariant hoisting:
   - `make_attn_mask`, `einops.repeat` (prefix mask broadcast), and suffix `positions`
     are computed ONCE (not `num_steps` times) in `sample_actions`,
     `sample_actions_with_rtc_prefix`, and `sample_actions_with_rtc_guidance`.
   - In non-pi05 mode (`pi05=False`), `state_proj` and optional `force6d_encoder`
     are invoked ONCE outside the denoising loop (not `num_steps` times).
   - Both `pi05=True` and `pi05=False` (with and without `force6d`) produce exact
     mask and position arrays matching an independent reference oracle.
2. Static `num_steps` unrolling:
   - Static Python `int` `num_steps` in `sample_actions` and `sample_actions_with_rtc_prefix`
     unrolls via Python `for` loop (does NOT invoke `jax.lax.while_loop`) and executes
     exact `num_steps` steps with `time = 1.0 + step_idx * dt`.
   - Dynamic array `num_steps` falls back to `jax.lax.while_loop`.
   - `sample_actions_with_rtc_guidance` retains `jax.lax.while_loop` (avoiding unrolled VJP
     compile blowup) while hoisting loop-invariant masks/positions/state.
   - Numerical equivalence between static unrolled and dynamic `while_loop` paths.
3. Real JAX/Flax/Gemma differential test (auto-skipped on hosts without JAX):
   - Compiles and compares static unrolled (`num_steps=10`) vs dynamic `while_loop`
     (`num_steps=jnp.array(10)`) for `sample_actions` and `sample_actions_with_rtc_prefix`
     across `pi05=True` and `pi05=False`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PI0_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0_config.py"
PI0_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0.py"


def _load_module_from_path(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _install_pi0_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install lightweight NumPy-backed JAX/Flax/openpi stubs with call counters."""
    counters: dict[str, int] = {
        "while_loop": 0,
        "vjp": 0,
        "einops_repeat_prefix_mask": 0,
    }
    dense_weights: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_weights(in_f: int, out_f: int) -> tuple[np.ndarray, np.ndarray]:
        key = (in_f, out_f)
        if key not in dense_weights:
            rng = np.random.default_rng(777 + in_f * 17 + out_f)
            w = rng.normal(0.0, 0.1, size=(in_f, out_f)).astype(np.float32)
            b = rng.normal(0.0, 0.05, size=(out_f,)).astype(np.float32)
            dense_weights[key] = (w, b)
        return dense_weights[key]

    jnp_mod = types.ModuleType("jax.numpy")
    for attr in (
        "array",
        "asarray",
        "zeros",
        "ones",
        "arange",
        "linspace",
        "broadcast_to",
        "concatenate",
        "stack",
        "split",
        "reshape",
        "where",
        "clip",
        "mean",
        "sum",
        "cumsum",
        "square",
        "sqrt",
        "sin",
        "cos",
        "dot",
        "maximum",
        "minimum",
        "logical_and",
        "nan_to_num",
        "isfinite",
        "all",
        "any",
        "isnan",
        "pi",
        "float32",
        "float16",
        "int32",
        "uint32",
        "bool_",
    ):
        setattr(jnp_mod, attr, getattr(np, attr))
    jnp_mod.bfloat16 = np.float16

    def _while_loop(cond_fun, body_fun, init_val):
        counters["while_loop"] += 1
        val = init_val
        for _ in range(1000):
            if not bool(cond_fun(val)):
                break
            val = body_fun(val)
        return val

    def _stub_vjp(fn, x_input, *, has_aux=False):
        counters["vjp"] += 1
        out = fn(x_input)
        if has_aux:
            primals_out, aux = out
            return primals_out, (lambda cotangent: (np.asarray(cotangent, dtype=np.float32) * 0.5,)), aux
        return out, (lambda cotangent: (np.asarray(cotangent, dtype=np.float32) * 0.5,))

    lax_mod = types.ModuleType("jax.lax")
    lax_mod.while_loop = _while_loop

    def _rng_from_key(key) -> np.random.Generator:
        seed = int(np.asarray(key, dtype=np.uint64).sum() % (2**32 - 1))
        return np.random.default_rng(seed)

    random_mod = types.ModuleType("jax.random")
    random_mod.key = lambda seed: np.array([0, int(seed)], dtype=np.uint32)
    random_mod.normal = lambda key, shape=(), dtype=np.float32: _rng_from_key(key).standard_normal(size=shape).astype(
        dtype
    )

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = jnp_mod
    jax_mod.lax = lax_mod
    jax_mod.random = random_mod
    jax_mod.vjp = _stub_vjp
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: (tuple(shape), dtype)

    nnx_mod = types.ModuleType("flax.nnx")
    nnx_mod.Rngs = lambda rng: rng
    nnx_mod.Dict = lambda **kw: types.SimpleNamespace(**kw)
    nnx_mod.Nothing = "Nothing"
    nnx_mod.Not = lambda x: ("Not", x)
    nnx_mod.All = lambda *x: ("All", x)
    nnx_mod.filterlib = types.SimpleNamespace(Filter=Any)
    nnx_mod.swish = lambda x: x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    class _NNXLinear:
        def __init__(self, in_features: int, out_features: int, rngs=None):
            self.in_features = in_features
            self.out_features = out_features
            self.kernel, self.bias = _get_weights(in_features, out_features)
            self.call_count = 0

        def __call__(self, x):
            self.call_count += 1
            return (np.asarray(x, dtype=np.float32) @ self.kernel + self.bias).astype(np.float32)

    nnx_mod.Linear = _NNXLinear

    nnx_bridge_mod = types.ModuleType("flax.nnx.bridge")
    nnx_bridge_mod.ToNNX = lambda x: x
    nnx_mod.bridge = nnx_bridge_mod

    flax_mod = types.ModuleType("flax")
    flax_mod.nnx = nnx_mod

    einops_mod = types.ModuleType("einops")

    def _einops_repeat(tensor, pattern, **axes_lengths):
        arr = np.asarray(tensor)
        if pattern == "b p -> b s p":
            counters["einops_repeat_prefix_mask"] += 1
            return np.repeat(arr[:, None, :], axes_lengths["s"], axis=1)
        if pattern == "b emb -> b s emb":
            return np.repeat(arr[:, None, :], axes_lengths["s"], axis=1)
        if pattern == "b -> b s":
            return np.repeat(arr[:, None], axes_lengths["s"], axis=1)
        raise NotImplementedError(f"Unsupported pattern: {pattern}")

    einops_mod.repeat = _einops_repeat

    typing_ext_mod = types.ModuleType("typing_extensions")
    typing_ext_mod.override = lambda fn: fn

    openpi_mod = types.ModuleType("openpi")
    shared_mod = types.ModuleType("openpi.shared")
    at_mod = types.ModuleType("openpi.shared.array_typing")

    class _DummyTypeMeta(type):
        def __getitem__(cls, item):
            return Any

    class _DummyType(metaclass=_DummyTypeMeta):
        pass

    at_mod.typecheck = lambda fn: fn
    at_mod.Array = _DummyType
    at_mod.Float = _DummyType
    at_mod.Int = _DummyType
    at_mod.Bool = _DummyType
    at_mod.Real = _DummyType
    at_mod.KeyArrayLike = Any

    class _DisableTypechecking:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    at_mod.disable_typechecking = _DisableTypechecking

    nnx_utils_mod = types.ModuleType("openpi.shared.nnx_utils")
    nnx_utils_mod.PathRegex = lambda p: p
    shared_mod.array_typing = at_mod
    shared_mod.nnx_utils = nnx_utils_mod

    models_mod = types.ModuleType("openpi.models")
    gemma_mod = types.ModuleType("openpi.models.gemma")
    gemma_mod.Variant = Any
    siglip_mod = types.ModuleType("openpi.models.siglip")
    siglip_mod.Module = lambda **kw: types.SimpleNamespace(**kw)

    model_mod = types.ModuleType("openpi.models.model")
    model_mod.IMAGE_RESOLUTION = (224, 224)
    model_mod.ModelType = types.SimpleNamespace(PI0="pi0", PI05="pi05")
    model_mod.Actions = Any
    model_mod.Observation = types.SimpleNamespace
    model_mod.preprocess_observation = lambda rng, obs, train=False: obs

    class _BaseModelConfig:
        pass

    class _BaseModel:
        def __init__(self, action_dim: int, action_horizon: int, max_token_len: int):
            self.action_dim = action_dim
            self.action_horizon = action_horizon
            self.max_token_len = max_token_len

    model_mod.BaseModelConfig = _BaseModelConfig
    model_mod.BaseModel = _BaseModel

    models_mod.gemma = gemma_mod
    models_mod.siglip = siglip_mod
    models_mod.model = model_mod
    openpi_mod.shared = shared_mod
    openpi_mod.models = models_mod

    stubs = {
        "jax": jax_mod,
        "jax.numpy": jnp_mod,
        "jax.lax": lax_mod,
        "jax.random": random_mod,
        "flax": flax_mod,
        "flax.nnx": nnx_mod,
        "flax.nnx.bridge": nnx_bridge_mod,
        "einops": einops_mod,
        "typing_extensions": typing_ext_mod,
        "openpi": openpi_mod,
        "openpi.shared": shared_mod,
        "openpi.shared.array_typing": at_mod,
        "openpi.shared.nnx_utils": nnx_utils_mod,
        "openpi.models": models_mod,
        "openpi.models.gemma": gemma_mod,
        "openpi.models.siglip": siglip_mod,
        "openpi.models.model": model_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    pi0_config_mod = _load_module_from_path("openpi.models.pi0_config", PI0_CONFIG_PATH, monkeypatch)
    models_mod.pi0_config = pi0_config_mod
    pi0_mod = _load_module_from_path("openpi.models.pi0", PI0_PATH, monkeypatch)
    models_mod.pi0 = pi0_mod

    return {
        "pi0": pi0_mod,
        "pi0_config": pi0_config_mod,
        "jax": jax_mod,
        "jnp": jnp_mod,
        "nnx": nnx_mod,
        "counters": counters,
    }


@pytest.fixture
def pi0_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _install_pi0_stubs(monkeypatch)


def _make_stub_pi0(
    env: dict[str, Any],
    *,
    pi05: bool = True,
    action_horizon: int = 12,
    action_dim: int = 8,
    emb_dim: int = 16,
    prefix_len: int = 6,
    prefix_mask: np.ndarray | None = None,
    use_force6d: bool = False,
):
    pi0_mod = env["pi0"]
    pi0_config_mod = env["pi0_config"]
    nnx_mod = env["nnx"]

    cfg = pi0_config_mod.Pi0Config(
        pi05=pi05,
        action_horizon=action_horizon,
        action_dim=action_dim,
        use_force6d_encoder=use_force6d,
    )

    model = object.__new__(pi0_mod.Pi0)
    model.config = cfg
    model.pi05 = pi05
    model.action_dim = action_dim
    model.action_horizon = action_horizon
    model.max_token_len = cfg.max_token_len
    model.deterministic = True
    model.depth_encoder = None
    model.tactile_encoder = None

    force6d_calls = {"count": 0}
    if use_force6d:
        f6_linear = nnx_mod.Linear(6, emb_dim)

        def _force6d_enc(vec, *, train=False):
            force6d_calls["count"] += 1
            return f6_linear(vec)

        model.force6d_encoder = _force6d_enc
    else:
        model.force6d_encoder = None

    model.action_in_proj = nnx_mod.Linear(action_dim, emb_dim)
    model.action_out_proj = nnx_mod.Linear(emb_dim, action_dim)
    if pi05:
        model.time_mlp_in = nnx_mod.Linear(emb_dim, emb_dim)
        model.time_mlp_out = nnx_mod.Linear(emb_dim, emb_dim)
    else:
        model.state_proj = nnx_mod.Linear(action_dim, emb_dim)
        model.action_time_mlp_in = nnx_mod.Linear(2 * emb_dim, emb_dim)
        model.action_time_mlp_out = nnx_mod.Linear(emb_dim, emb_dim)

    recorded: dict[str, Any] = {
        "make_attn_mask_calls": 0,
        "suffix_mask_helper_calls": 0,
        "llm_suffix_calls": [],
        "timesteps": [],
        "force6d_calls": force6d_calls,
    }

    orig_make_attn_mask = pi0_mod.make_attn_mask

    def _spy_make_attn_mask(input_mask, mask_ar):
        recorded["make_attn_mask_calls"] += 1
        return orig_make_attn_mask(input_mask, mask_ar)

    pi0_mod.make_attn_mask = _spy_make_attn_mask

    orig_helper = pi0_mod.Pi0._make_suffix_attn_mask_and_positions  # noqa: SLF001

    def _spy_helper(prefix_m, *, num_state_tokens=0):
        recorded["suffix_mask_helper_calls"] += 1
        return orig_helper(model, prefix_m, num_state_tokens=num_state_tokens)

    model._make_suffix_attn_mask_and_positions = _spy_helper  # noqa: SLF001

    orig_embed_action_suffix = pi0_mod.Pi0._embed_action_suffix  # noqa: SLF001

    def _spy_embed_action_suffix(noisy_actions, timestep, *, state_token=None):
        recorded["timesteps"].append(np.asarray(timestep, dtype=np.float32).copy())
        return orig_embed_action_suffix(model, noisy_actions, timestep, state_token=state_token)

    model._embed_action_suffix = _spy_embed_action_suffix  # noqa: SLF001

    def _stub_embed_prefix(obs):
        b = obs.state.shape[0]
        p_mask = (
            np.ones((b, prefix_len), dtype=bool)
            if prefix_mask is None
            else np.asarray(prefix_mask, dtype=bool)
        )
        return (
            np.zeros((b, p_mask.shape[1], emb_dim), dtype=np.float32),
            p_mask,
            np.zeros((p_mask.shape[1],), dtype=bool),
        )

    model.embed_prefix = _stub_embed_prefix

    def _stub_llm(embedded, mask=None, positions=None, kv_cache=None, adarms_cond=None):
        prefix_tok, suffix_tok = embedded
        if suffix_tok is None:
            return (prefix_tok, None), {"kv": True}
        recorded["llm_suffix_calls"].append(
            {
                "suffix_shape": suffix_tok.shape,
                "mask": np.asarray(mask, dtype=bool).copy(),
                "positions": np.asarray(positions, dtype=np.int32).copy(),
                "mask_id": id(mask),
                "positions_id": id(positions),
            }
        )
        out = np.asarray(suffix_tok, dtype=np.float32).copy()
        if adarms_cond is not None and adarms_cond[1] is not None:
            cond = np.asarray(adarms_cond[1], dtype=np.float32)
            if cond.ndim == 2:
                cond = cond[:, None, :]
            out = out + 0.1 * cond
        return (prefix_tok, out), kv_cache

    model.PaliGemma = types.SimpleNamespace(llm=_stub_llm)
    return model, recorded


# ---------------------------------------------------------------------------
# 1. Loop-Invariant Hoisting Tests (CPU / Stubbed)
# ---------------------------------------------------------------------------


class TestLoopInvariantHoisting:
    @pytest.mark.parametrize("pi05", [True, False])
    def test_sample_actions_hoists_masks_positions_and_state(self, pi0_env, *, pi05: bool):
        jax_mod = pi0_env["jax"]
        counters = pi0_env["counters"]
        b, h, d = 2, 12, 8
        num_steps = 10

        # Non-uniform prefix padding mask to verify positions offset calculation
        p_mask = np.array(
            [
                [True, True, True, True, False, False],
                [True, True, False, False, False, False],
            ],
            dtype=bool,
        )
        model, rec = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d, prefix_mask=p_mask)
        obs = types.SimpleNamespace(state=np.ones((b, d), dtype=np.float32), force6d=None)
        noise = np.random.default_rng(0).normal(size=(b, h, d)).astype(np.float32)

        out = model.sample_actions(jax_mod.random.key(0), obs, num_steps=num_steps, noise=noise)
        assert out.shape == (b, h, d)
        assert np.all(np.isfinite(out))

        # make_attn_mask: 1 call for prefix + 1 hoisted call for suffix (NOT 1 + num_steps!)
        assert rec["make_attn_mask_calls"] == 2
        assert rec["suffix_mask_helper_calls"] == 1
        assert counters["einops_repeat_prefix_mask"] == 1
        assert len(rec["llm_suffix_calls"]) == num_steps

        # Every denoising step receives the exact same hoisted mask & positions objects
        mask_ids = {c["mask_id"] for c in rec["llm_suffix_calls"]}
        pos_ids = {c["positions_id"] for c in rec["llm_suffix_calls"]}
        assert len(mask_ids) == 1
        assert len(pos_ids) == 1

        # In non-pi05 mode, state_proj is called ONCE (hoisted outside loop)
        if not pi05:
            assert model.state_proj.call_count == 1

        # Verify exact mask and position shapes & values against original reference formula
        expected_num_state = 0 if pi05 else 1
        expected_suffix_len = expected_num_state + h
        call0 = rec["llm_suffix_calls"][0]
        assert call0["suffix_shape"] == (b, expected_suffix_len, 16)
        assert call0["mask"].shape == (b, expected_suffix_len, p_mask.shape[1] + expected_suffix_len)
        assert call0["positions"].shape == (b, expected_suffix_len)

        # Row 0 has 4 valid prefix tokens -> suffix positions [4, 5, ..., 4 + suffix_len - 1]
        np.testing.assert_array_equal(call0["positions"][0], np.arange(4, 4 + expected_suffix_len))
        # Row 1 has 2 valid prefix tokens -> suffix positions [2, 3, ..., 2 + suffix_len - 1]
        np.testing.assert_array_equal(call0["positions"][1], np.arange(2, 2 + expected_suffix_len))

    def test_non_pi05_with_force6d_hoists_state_and_force6d_and_matches_oracle(self, pi0_env):
        jax_mod = pi0_env["jax"]
        pi0_mod = pi0_env["pi0"]
        b, h, d = 2, 10, 8
        num_steps = 6
        p_mask = np.ones((b, 5), dtype=bool)
        p_mask[1, -1] = False

        model, rec = _make_stub_pi0(
            pi0_env,
            pi05=False,
            action_horizon=h,
            action_dim=d,
            prefix_mask=p_mask,
            use_force6d=True,
        )
        obs = types.SimpleNamespace(
            state=np.ones((b, d), dtype=np.float32),
            force6d={
                "left_wrist": np.ones((b, 6), dtype=np.float32) * 0.5,
                "right_wrist": np.ones((b, 6), dtype=np.float32) * -0.5,
            },
        )
        noise = np.random.default_rng(1).normal(size=(b, h, d)).astype(np.float32)

        model.sample_actions(jax_mod.random.key(0), obs, num_steps=num_steps, noise=noise)

        # state_proj called ONCE, force6d_encoder called ONCE per sensor (2 total, NOT 2 * num_steps!)
        assert model.state_proj.call_count == 1
        assert rec["force6d_calls"]["count"] == 2
        assert rec["make_attn_mask_calls"] == 2
        assert rec["suffix_mask_helper_calls"] == 1

        # Exact shape: 1 state token + 2 force6d tokens + h action tokens = 3 + h
        expected_suffix_len = 1 + 2 + h
        call0 = rec["llm_suffix_calls"][0]
        assert call0["suffix_shape"] == (b, expected_suffix_len, 16)
        assert call0["mask"].shape == (b, expected_suffix_len, 5 + expected_suffix_len)
        assert call0["positions"].shape == (b, expected_suffix_len)

        # Compare hoisted mask against independent embed_suffix oracle
        _, ref_suffix_mask, ref_suffix_ar_mask, _ = model.embed_suffix(obs, noise, np.ones((b,), dtype=np.float32))
        ref_suffix_attn = pi0_mod.make_attn_mask(ref_suffix_mask, ref_suffix_ar_mask)
        ref_prefix_attn = np.repeat(p_mask[:, None, :], expected_suffix_len, axis=1)
        ref_full_mask = np.concatenate([ref_prefix_attn, ref_suffix_attn], axis=-1)
        ref_positions = np.sum(p_mask, axis=-1)[:, None] + np.cumsum(ref_suffix_mask, axis=-1) - 1

        np.testing.assert_array_equal(call0["mask"], ref_full_mask)
        np.testing.assert_array_equal(call0["positions"], ref_positions)

    @pytest.mark.parametrize("pi05", [True, False])
    def test_sample_actions_with_rtc_prefix_hoists_masks_positions_and_state(self, pi0_env, *, pi05: bool):
        jax_mod = pi0_env["jax"]
        counters = pi0_env["counters"]
        b, h, d = 1, 12, 8
        num_steps = 8

        model, rec = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d)
        obs = types.SimpleNamespace(state=np.zeros((b, d), dtype=np.float32), force6d=None)
        prev_chunk = np.ones((b, h, d), dtype=np.float32) * 1.25
        noise = np.random.default_rng(2).normal(size=(b, h, d)).astype(np.float32)

        out = model.sample_actions_with_rtc_prefix(
            jax_mod.random.key(0),
            obs,
            prev_chunk,
            inference_delay=4,
            num_steps=num_steps,
            noise=noise,
        )
        assert out.shape == (b, h, d)
        np.testing.assert_array_equal(out[:, :4, :], prev_chunk[:, :4, :])
        assert rec["make_attn_mask_calls"] == 2
        assert rec["suffix_mask_helper_calls"] == 1
        assert counters["einops_repeat_prefix_mask"] == 1
        assert len(rec["llm_suffix_calls"]) == num_steps
        if not pi05:
            assert model.state_proj.call_count == 1

    @pytest.mark.parametrize("pi05", [True, False])
    def test_sample_actions_with_rtc_guidance_hoists_and_keeps_while_loop(self, pi0_env, *, pi05: bool):
        jax_mod = pi0_env["jax"]
        counters = pi0_env["counters"]
        b, h, d = 1, 12, 8
        num_steps = 6

        model, rec = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d)
        obs = types.SimpleNamespace(state=np.zeros((b, d), dtype=np.float32), force6d=None)
        prev_chunk = np.ones((b, h, d), dtype=np.float32) * 0.5
        weights = np.linspace(1.0, 0.0, h, dtype=np.float32)

        out = model.sample_actions_with_rtc_guidance(
            jax_mod.random.key(0),
            obs,
            prev_chunk,
            weights,
            max_guidance_weight=5.0,
            num_steps=num_steps,
        )
        assert out.shape == (b, h, d)
        assert np.all(np.isfinite(out))

        # Hoisted once (NOT recomputed inside VJP / while_loop body)
        assert rec["make_attn_mask_calls"] == 2
        assert rec["suffix_mask_helper_calls"] == 1
        assert counters["einops_repeat_prefix_mask"] == 1
        # Retains while_loop to avoid unrolling VJP 10x at compile time
        assert counters["while_loop"] == 1
        assert counters["vjp"] == num_steps
        assert len(rec["llm_suffix_calls"]) == num_steps
        if not pi05:
            assert model.state_proj.call_count == 1


# ---------------------------------------------------------------------------
# 2. Static Unrolling vs Dynamic while_loop Fallback Tests (CPU / Stubbed)
# ---------------------------------------------------------------------------


class TestStaticUnrollAndDynamicFallback:
    @pytest.mark.parametrize("pi05", [True, False])
    def test_sample_actions_static_int_unrolls_and_dynamic_array_uses_while_loop(self, pi0_env, *, pi05: bool):
        jax_mod = pi0_env["jax"]
        counters = pi0_env["counters"]
        b, h, d = 2, 10, 8
        num_steps = 10

        obs = types.SimpleNamespace(state=np.ones((b, d), dtype=np.float32) * 0.25, force6d=None)
        noise = np.random.default_rng(42).normal(size=(b, h, d)).astype(np.float32)

        # Static int num_steps -> Python for-loop unroll (0 while_loop calls)
        model_static, rec_static = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d)
        counters["while_loop"] = 0
        out_static = model_static.sample_actions(jax_mod.random.key(0), obs, num_steps=num_steps, noise=noise.copy())
        assert counters["while_loop"] == 0
        assert len(rec_static["timesteps"]) == num_steps

        # Verify exact timestep sequence: 1.0, 1.0 + dt, ..., 1.0 + (num_steps - 1) * dt
        dt = -1.0 / num_steps
        expected_times = [np.float32(1.0 + i * dt) for i in range(num_steps)]
        for step_idx, expected_t in enumerate(expected_times):
            np.testing.assert_allclose(rec_static["timesteps"][step_idx], expected_t, atol=1e-6)

        # Dynamic array num_steps -> falls back to jax.lax.while_loop
        model_dyn, rec_dyn = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d)
        counters["while_loop"] = 0
        out_dyn = model_dyn.sample_actions(
            jax_mod.random.key(0),
            obs,
            num_steps=np.array(num_steps, dtype=np.int32),
            noise=noise.copy(),
        )
        assert counters["while_loop"] == 1
        assert len(rec_dyn["timesteps"]) == num_steps

        # Outputs must match numerically
        np.testing.assert_allclose(out_static, out_dyn, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("pi05", [True, False])
    def test_sample_actions_with_rtc_prefix_static_vs_dynamic_equivalence(self, pi0_env, *, pi05: bool):
        jax_mod = pi0_env["jax"]
        counters = pi0_env["counters"]
        b, h, d = 1, 10, 8
        num_steps = 10
        delay = 4

        obs = types.SimpleNamespace(state=np.ones((b, d), dtype=np.float32) * 0.1, force6d=None)
        prev_chunk = np.random.default_rng(11).normal(loc=1.0, scale=0.5, size=(b, h, d)).astype(np.float32)
        noise = np.random.default_rng(12).normal(size=(b, h, d)).astype(np.float32)

        # Static int num_steps -> unrolled (no while_loop)
        model_static, rec_static = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d)
        counters["while_loop"] = 0
        out_static = model_static.sample_actions_with_rtc_prefix(
            jax_mod.random.key(0),
            obs,
            prev_chunk,
            delay,
            num_steps=num_steps,
            noise=noise.copy(),
        )
        assert counters["while_loop"] == 0
        assert len(rec_static["timesteps"]) == num_steps

        dt = -1.0 / num_steps
        for step_idx in range(num_steps):
            t_2d = rec_static["timesteps"][step_idx]
            assert t_2d.shape == (b, h)
            np.testing.assert_array_equal(t_2d[:, :delay], 0.0)
            np.testing.assert_allclose(t_2d[:, delay:], np.float32(1.0 + step_idx * dt), atol=1e-6)

        # Dynamic array num_steps -> falls back to jax.lax.while_loop
        model_dyn, rec_dyn = _make_stub_pi0(pi0_env, pi05=pi05, action_horizon=h, action_dim=d)
        counters["while_loop"] = 0
        out_dyn = model_dyn.sample_actions_with_rtc_prefix(
            jax_mod.random.key(0),
            obs,
            prev_chunk,
            delay,
            num_steps=np.array(num_steps, dtype=np.int32),
            noise=noise.copy(),
        )
        assert counters["while_loop"] == 1
        assert len(rec_dyn["timesteps"]) == num_steps

        np.testing.assert_allclose(out_static, out_dyn, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(out_static[:, :delay, :], prev_chunk[:, :delay, :])


# ---------------------------------------------------------------------------
# 3. Real JAX/Flax/Gemma Differential Test (auto-skipped without JAX)
# ---------------------------------------------------------------------------


class TestRealJaxDenoiseUnrollEquivalence:
    @pytest.mark.parametrize("pi05", [True, False])
    def test_real_jax_static_unroll_matches_dynamic_while_loop(self, *, pi05: bool):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        nnx = pytest.importorskip("flax.nnx")
        nnx_bridge = pytest.importorskip("flax.nnx.bridge")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        from openpi.models import gemma as real_gemma  # noqa: PLC0415
        from openpi.models import model as real_model  # noqa: PLC0415
        from openpi.models import pi0 as real_pi0  # noqa: PLC0415
        from openpi.models import pi0_config as real_pi0_config  # noqa: PLC0415

        b, h, d = 1, 8, 8
        cfg = real_pi0_config.Pi0Config(
            dtype="float32",
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            action_dim=d,
            action_horizon=h,
            max_token_len=8,
            pi05=pi05,
        )
        rngs = nnx.Rngs(jax.random.key(0))
        paligemma_cfg = real_gemma.get_config("dummy")
        action_cfg = real_gemma.get_config("dummy")

        prefix_tokens = jax.random.normal(jax.random.key(1), (b, 6, paligemma_cfg.width), dtype=jnp.float32)
        prefix_mask = jnp.array([[True, True, True, True, False, False]], dtype=jnp.bool_)
        prefix_ar_mask = jnp.zeros((6,), dtype=jnp.bool_)

        # Subclass Pi0 and instantiate normally so Flax NNX ObjectMeta.__call__ initializes `_object__state`,
        # while avoiding allocating 400M SigLIP weights in `Pi0.__init__`.
        class _TinyPi0(real_pi0.Pi0):
            def __init__(self, config, init_rngs):
                real_model.BaseModel.__init__(self, config.action_dim, config.action_horizon, config.max_token_len)
                self.pi05 = config.pi05
                self.config = config
                self.deterministic = True
                self.depth_encoder = None
                self.tactile_encoder = None
                self.force6d_encoder = None

                llm = nnx_bridge.ToNNX(
                    real_gemma.Module(
                        configs=[paligemma_cfg, action_cfg],
                        embed_dtype="float32",
                        adarms=config.pi05,
                    )
                )
                llm.lazy_init(rngs=init_rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
                self.PaliGemma = nnx.Dict(llm=llm)
                self.action_in_proj = nnx.Linear(config.action_dim, action_cfg.width, rngs=init_rngs)
                if config.pi05:
                    self.time_mlp_in = nnx.Linear(action_cfg.width, action_cfg.width, rngs=init_rngs)
                    self.time_mlp_out = nnx.Linear(action_cfg.width, action_cfg.width, rngs=init_rngs)
                else:
                    self.state_proj = nnx.Linear(config.action_dim, action_cfg.width, rngs=init_rngs)
                    self.action_time_mlp_in = nnx.Linear(2 * action_cfg.width, action_cfg.width, rngs=init_rngs)
                    self.action_time_mlp_out = nnx.Linear(action_cfg.width, action_cfg.width, rngs=init_rngs)
                self.action_out_proj = nnx.Linear(action_cfg.width, config.action_dim, rngs=init_rngs)

            def embed_prefix(self, obs):
                return prefix_tokens, prefix_mask, prefix_ar_mask

        model = _TinyPi0(cfg, rngs)

        obs = real_model.Observation(
            images={k: jnp.zeros((b, 224, 224, 3), dtype=jnp.float32) for k in real_model.IMAGE_KEYS},
            image_masks={k: jnp.ones((b,), dtype=jnp.bool_) for k in real_model.IMAGE_KEYS},
            state=jax.random.normal(jax.random.key(2), (b, d), dtype=jnp.float32),
            tokenized_prompt=jnp.zeros((b, 8), dtype=jnp.int32),
            tokenized_prompt_mask=jnp.ones((b, 8), dtype=jnp.bool_),
        )
        noise = jax.random.normal(jax.random.key(3), (b, h, d), dtype=jnp.float32)
        prev_chunk = jax.random.normal(jax.random.key(4), (b, h, d), dtype=jnp.float32)
        rng = jax.random.key(5)

        with jax.default_matmul_precision("highest"):
            # 1. sample_actions: static int=10 vs dynamic jnp.array(10)
            out_static = model.sample_actions(rng, obs, num_steps=10, noise=noise)
            out_dynamic = model.sample_actions(rng, obs, num_steps=jnp.array(10, dtype=jnp.int32), noise=noise)
            assert out_static.shape == (b, h, d)
            assert bool(jnp.all(jnp.isfinite(out_static)))
            np.testing.assert_allclose(
                np.asarray(out_static, dtype=np.float32),
                np.asarray(out_dynamic, dtype=np.float32),
                atol=1e-4,
                rtol=1e-4,
            )

            # 2. sample_actions_with_rtc_prefix: static int=10 vs dynamic jnp.array(10)
            rtc_static = model.sample_actions_with_rtc_prefix(
                rng, obs, prev_chunk, inference_delay=3, num_steps=10, noise=noise
            )
            rtc_dynamic = model.sample_actions_with_rtc_prefix(
                rng, obs, prev_chunk, inference_delay=3, num_steps=jnp.array(10, dtype=jnp.int32), noise=noise
            )
            assert rtc_static.shape == (b, h, d)
            assert bool(jnp.all(jnp.isfinite(rtc_static)))
            np.testing.assert_allclose(
                np.asarray(rtc_static[:, :3, :], dtype=np.float32),
                np.asarray(prev_chunk[:, :3, :], dtype=np.float32),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(rtc_static, dtype=np.float32),
                np.asarray(rtc_dynamic, dtype=np.float32),
                atol=1e-4,
                rtol=1e-4,
            )
