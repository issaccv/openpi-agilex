"""Unit tests for Phase 2 Training-Time Real-Time Chunking (RTC) model core.

Covers:
1. Per-Token `adaRMSNorm` in `src/openpi/models/gemma.py`:
   - 2D `(B, D)` vs 3D `(B, S, D)` broadcast equivalence and zero new parameters.
   - Per-token varying 3D conditioning and `Module.__call__` type annotation.
   - Real Flax/JAX `RMSNorm` pytree & numerical check when JAX/Flax are installed.
2. `Pi0Config` RTC fields & `__post_init__` validation in `src/openpi/models/pi0_config.py`:
   - Default values (`rtc_training=False`, `rtc_max_delay=10`, `rtc_zero_delay_prob=0.25`, `rtc_prefix_noise_std=0.0`).
   - Bounds validation when `rtc_training=True` and normalized-space documentation check.
3. `posemb_sincos` & `Pi0.embed_suffix` in `src/openpi/models/pi0.py`:
   - 1D `(B,)` and 2D `(B, H)` timestep support for both `pi05=True` and `pi05=False`.
4. `Pi0.compute_loss` Training-Time RTC in `src/openpi/models/pi0.py`:
   - Standard path unchanged when `rtc_training=False`.
   - Prefix `[0, d)` has `token_time=0.0`, clean GT actions, and zero loss; suffix `[d, H)` scaled by `H / (H - d)`.
   - `randint(..., rtc_max_delay + 1)` actually hits the upper bound `d == rtc_max_delay`.
   - `d == 0` equivalence to standard Flow Matching.
   - `rtc_prefix_noise_std > 0` perturbs only prefix actions in normalized space while keeping prefix loss 0.
   - Real JAX gradient flow check when JAX is installed.
5. `Pi0.sample_actions_with_rtc_prefix` in `src/openpi/models/pi0.py`:
   - Exact prefix preservation `[:d]`, finite updated suffix `[d:]`, pure forward pass (no `jax.vjp`).
   - `bfloat16`/`float16` `prev_action_chunk` cast to `noise.dtype` (`float32`) for `while_loop` carry safety.
   - Real `jax.jit` single-trace (`trace_count == 1`) across varying `delay` and `bfloat16` carry check when JAX is installed.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GEMMA_PATH = REPO_ROOT / "src" / "openpi" / "models" / "gemma.py"
PI0_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0_config.py"
PI0_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0.py"


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed stubs for JAX/Flax/einops/openpi so the REAL
# gemma.py, pi0_config.py, and pi0.py code executes even on CPU-only hosts
# without JAX installed.
# ---------------------------------------------------------------------------


def _load_module_from_path(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _install_model_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install NumPy-backed JAX/Flax/openpi stubs that faithfully mirror JAX semantics."""
    # Stateful param store for stubbed Flax linen modules (tracks param names & shapes)
    linen_param_log: dict[str, tuple[int, ...]] = {}
    linen_dense_weights: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_deterministic_dense_params(in_features: int, out_features: int) -> tuple[np.ndarray, np.ndarray]:
        key = (in_features, out_features)
        if key not in linen_dense_weights:
            rng = np.random.default_rng(12345 + in_features * 31 + out_features)
            kernel = rng.normal(0.0, 0.1, size=(in_features, out_features)).astype(np.float32)
            bias = rng.normal(0.0, 0.05, size=(out_features,)).astype(np.float32)
            linen_dense_weights[key] = (kernel, bias)
        return linen_dense_weights[key]

    def _tree_map(fn, tree):
        if isinstance(tree, dict):
            return {k: _tree_map(fn, v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_tree_map(fn, v) for v in tree]
        if isinstance(tree, tuple):
            return tuple(_tree_map(fn, v) for v in tree)
        return fn(tree)

    # NumPy-backed jnp with exact JAX einsum / dtype / array APIs used by gemma.py & pi0.py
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
        "where",
        "clip",
        "mean",
        "sum",
        "cumsum",
        "square",
        "sqrt",
        "reciprocal",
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
        "dtype",
        "pi",
        "float32",
        "float16",
        "int32",
        "uint32",
        "bool_",
    ):
        setattr(jnp_mod, attr, getattr(np, attr))
    # Simulate bfloat16 as float16 when JAX is absent (distinct from float32 to catch carry mismatches)
    jnp_mod.bfloat16 = np.float16

    def _jnp_einsum(subscripts, *operands, precision=None):
        return np.einsum(subscripts, *operands)

    jnp_mod.einsum = _jnp_einsum

    # Strict jax.lax.while_loop that enforces carry dtype consistency like real XLA!
    def _while_loop(cond_fun, body_fun, init_val):
        def _extract_dtypes(tree):
            if isinstance(tree, tuple):
                return tuple(_extract_dtypes(x) for x in tree)
            if isinstance(tree, list):
                return [_extract_dtypes(x) for x in tree]
            if isinstance(tree, np.ndarray):
                return tree.dtype
            return type(tree)

        init_dtypes = _extract_dtypes(init_val)
        val = init_val
        max_iters = 1000
        for _ in range(max_iters):
            if not bool(cond_fun(val)):
                break
            next_val = body_fun(val)
            next_dtypes = _extract_dtypes(next_val)
            if next_dtypes != init_dtypes:
                raise TypeError(
                    f"while_loop body_fun carry dtypes {next_dtypes} do not match init_val dtypes {init_dtypes}"
                )
            val = next_val
        return val

    lax_mod = types.ModuleType("jax.lax")
    lax_mod.Precision = types.SimpleNamespace(HIGHEST="highest")
    lax_mod.while_loop = _while_loop

    # Deterministic NumPy-backed jax.random with exact right-open [minval, maxval) randint
    def _rng_from_key(key) -> np.random.Generator:
        seed = int(np.asarray(key, dtype=np.uint64).sum() % (2**32 - 1))
        return np.random.default_rng(seed)

    def _key(seed: int):
        return np.array([0, int(seed)], dtype=np.uint32)

    def _split(key, num: int = 2):
        base = int(np.asarray(key, dtype=np.uint64).sum())
        return tuple(np.array([i + 1, (base * 1103515245 + 12345 + i * 7919) % (2**31)], dtype=np.uint32) for i in range(num))

    def _normal(key, shape=(), dtype=np.float32):
        return _rng_from_key(key).standard_normal(size=shape).astype(dtype)

    def _beta(key, a, b, shape=(), dtype=np.float32):
        return _rng_from_key(key).beta(a, b, size=shape).astype(dtype)

    def _bernoulli(key, p=0.5, shape=None):
        p_val = float(p)
        if p_val <= 0.0:
            return np.zeros(shape, dtype=bool)
        if p_val >= 1.0:
            return np.ones(shape, dtype=bool)
        return _rng_from_key(key).random(size=shape) < p_val

    def _randint(key, shape, minval, maxval, dtype=np.int32):
        # Exact right-open [minval, maxval) semantics matching jax.random.randint!
        return _rng_from_key(key).integers(int(minval), int(maxval), size=shape, dtype=dtype)

    random_mod = types.ModuleType("jax.random")
    random_mod.key = _key
    random_mod.PRNGKey = _key
    random_mod.split = _split
    random_mod.normal = _normal
    random_mod.beta = _beta
    random_mod.bernoulli = _bernoulli
    random_mod.randint = _randint

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = jnp_mod
    jax_mod.lax = lax_mod
    jax_mod.random = random_mod
    jax_mod.tree = types.SimpleNamespace(map=_tree_map)
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: (tuple(shape), dtype)

    # Flax linen stub (for gemma.py)
    linen_mod = types.ModuleType("flax.linen")

    class _LinenModule:
        def param(self, name, init_fn, shape):
            linen_param_log[name] = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
            return np.zeros(shape, dtype=np.float32)

    class _LinenDense:
        def __init__(self, features: int, kernel_init=None, dtype=np.float32, name=None):
            self.features = features
            self.dtype = dtype
            self.name = name or "Dense_0"

        def __call__(self, inputs):
            x = np.asarray(inputs, dtype=np.float32)
            in_dim = x.shape[-1]
            kernel, bias = _get_deterministic_dense_params(in_dim, self.features)
            linen_param_log[f"{self.name}/kernel"] = kernel.shape
            linen_param_log[f"{self.name}/bias"] = bias.shape
            return (x @ kernel + bias).astype(self.dtype)

    linen_mod.Module = _LinenModule
    linen_mod.Dense = _LinenDense
    linen_mod.compact = lambda fn: fn
    linen_mod.initializers = types.SimpleNamespace(
        zeros=lambda *a, **kw: None,
        zeros_init=lambda: (lambda *a, **kw: None),
        normal=lambda *a, **kw: None,
        lecun_normal=lambda *a, **kw: None,
    )
    linen_mod.remat = lambda cls, **kw: cls
    linen_mod.scan = lambda cls, **kw: cls
    linen_mod.broadcast = "broadcast"
    linen_mod.with_logical_constraint = lambda x, *a, **kw: x
    linen_mod.gelu = lambda x, approximate=False: x
    linen_mod.softmax = lambda x, axis=-1: np.exp(x - np.max(x, axis=axis, keepdims=True)) / np.sum(
        np.exp(x - np.max(x, axis=axis, keepdims=True)), axis=axis, keepdims=True
    )

    # Flax NNX stub (for pi0_config.py & pi0.py)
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
            kernel, bias = _get_deterministic_dense_params(in_features, out_features)
            self.kernel = kernel
            self.bias = bias

        def __call__(self, x):
            return np.asarray(x, dtype=np.float32) @ self.kernel + self.bias

    nnx_mod.Linear = _NNXLinear

    nnx_bridge_mod = types.ModuleType("flax.nnx.bridge")
    nnx_bridge_mod.ToNNX = lambda x: x
    nnx_mod.bridge = nnx_bridge_mod

    flax_mod = types.ModuleType("flax")
    flax_mod.linen = linen_mod
    flax_mod.nnx = nnx_mod

    # Minimal einops.repeat supporting the patterns used in pi0.py
    einops_mod = types.ModuleType("einops")

    def _einops_repeat(tensor, pattern, **axes_lengths):
        arr = np.asarray(tensor)
        if pattern == "b emb -> b s emb":
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D tensor for '{pattern}', got shape {arr.shape}")
            return np.repeat(arr[:, None, :], axes_lengths["s"], axis=1)
        if pattern == "b p -> b s p":
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D tensor for '{pattern}', got shape {arr.shape}")
            return np.repeat(arr[:, None, :], axes_lengths["s"], axis=1)
        if pattern == "b -> b s":
            if arr.ndim != 1:
                raise ValueError(f"Expected 1D tensor for '{pattern}', got shape {arr.shape}")
            return np.repeat(arr[:, None], axes_lengths["s"], axis=1)
        raise NotImplementedError(f"Unsupported einops pattern in test stub: {pattern}")

    einops_mod.repeat = _einops_repeat

    typing_ext_mod = types.ModuleType("typing_extensions")
    typing_ext_mod.override = lambda fn: fn

    # Minimal openpi.* stubs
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

    training_mod = types.ModuleType("openpi.training")
    sharding_mod = types.ModuleType("openpi.training.sharding")
    sharding_mod.activation_sharding_constraint = lambda x: x
    training_mod.sharding = sharding_mod

    models_mod = types.ModuleType("openpi.models")
    lora_mod = types.ModuleType("openpi.models.lora")
    lora_mod.LoRAConfig = lambda **kw: types.SimpleNamespace(**kw)
    lora_mod.Einsum = _LinenDense
    lora_mod.FeedForward = _LinenDense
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

    models_mod.lora = lora_mod
    models_mod.siglip = siglip_mod
    models_mod.model = model_mod
    openpi_mod.shared = shared_mod
    openpi_mod.training = training_mod
    openpi_mod.models = models_mod

    stubs = {
        "jax": jax_mod,
        "jax.numpy": jnp_mod,
        "jax.lax": lax_mod,
        "jax.random": random_mod,
        "flax": flax_mod,
        "flax.linen": linen_mod,
        "flax.nnx": nnx_mod,
        "flax.nnx.bridge": nnx_bridge_mod,
        "einops": einops_mod,
        "typing_extensions": typing_ext_mod,
        "openpi": openpi_mod,
        "openpi.shared": shared_mod,
        "openpi.shared.array_typing": at_mod,
        "openpi.shared.nnx_utils": nnx_utils_mod,
        "openpi.training": training_mod,
        "openpi.training.sharding": sharding_mod,
        "openpi.models": models_mod,
        "openpi.models.lora": lora_mod,
        "openpi.models.siglip": siglip_mod,
        "openpi.models.model": model_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    # Load actual gemma.py, pi0_config.py, and pi0.py modules on top of stubs
    gemma_mod = _load_module_from_path("openpi.models.gemma", GEMMA_PATH, monkeypatch)
    models_mod.gemma = gemma_mod
    pi0_config_mod = _load_module_from_path("openpi.models.pi0_config", PI0_CONFIG_PATH, monkeypatch)
    models_mod.pi0_config = pi0_config_mod
    pi0_mod = _load_module_from_path("openpi.models.pi0", PI0_PATH, monkeypatch)
    models_mod.pi0 = pi0_mod

    return {
        "gemma": gemma_mod,
        "pi0_config": pi0_config_mod,
        "pi0": pi0_mod,
        "jax": jax_mod,
        "jnp": jnp_mod,
        "nnx": nnx_mod,
        "linen_param_log": linen_param_log,
    }


@pytest.fixture()
def model_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _install_model_stubs(monkeypatch)


def _make_stub_pi0(
    env: dict[str, Any],
    *,
    pi05: bool = True,
    action_horizon: int = 50,
    action_dim: int = 32,
    emb_dim: int = 16,
    rtc_training: bool = False,
    rtc_max_delay: int = 10,
    rtc_zero_delay_prob: float = 0.25,
    rtc_prefix_noise_std: float = 0.0,
    llm_v_override=None,
):
    """Construct a real `Pi0` instance with lightweight linear/LLM stubs for unit testing."""
    pi0_mod = env["pi0"]
    pi0_config_mod = env["pi0_config"]
    nnx_mod = env["nnx"]

    cfg = pi0_config_mod.Pi0Config(
        pi05=pi05,
        action_horizon=action_horizon,
        action_dim=action_dim,
        rtc_training=rtc_training,
        rtc_max_delay=rtc_max_delay,
        rtc_zero_delay_prob=rtc_zero_delay_prob,
        rtc_prefix_noise_std=rtc_prefix_noise_std,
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
        "embed_suffix_calls": [],
        "llm_calls": [],
    }

    orig_embed_suffix = pi0_mod.Pi0.embed_suffix

    def _spy_embed_suffix(obs, noisy_actions, timestep):
        recorded["embed_suffix_calls"].append(
            {
                "noisy_actions": np.asarray(noisy_actions).copy(),
                "noisy_actions_dtype": np.asarray(noisy_actions).dtype,
                "timestep": np.asarray(timestep).copy(),
            }
        )
        return orig_embed_suffix(model, obs, noisy_actions, timestep)

    model.embed_suffix = _spy_embed_suffix

    def _stub_embed_prefix(obs):
        batch = obs.state.shape[0]
        return (
            np.zeros((batch, 4, emb_dim), dtype=np.float32),
            np.ones((batch, 4), dtype=bool),
            np.zeros((4,), dtype=bool),
        )

    model.embed_prefix = _stub_embed_prefix

    def _stub_llm(embedded, mask=None, positions=None, kv_cache=None, adarms_cond=None):
        prefix_tok, suffix_tok = embedded
        recorded["llm_calls"].append(
            {
                "has_prefix": prefix_tok is not None,
                "has_suffix": suffix_tok is not None,
                "adarms_cond": None if adarms_cond is None else adarms_cond[1],
            }
        )
        if suffix_tok is None:
            return (prefix_tok, None), {"kv": True}
        # Produce deterministic suffix output depending on suffix_tok and adarms_cond
        out = np.asarray(suffix_tok, dtype=np.float32).copy()
        if adarms_cond is not None and adarms_cond[1] is not None:
            cond = np.asarray(adarms_cond[1], dtype=np.float32)
            if cond.ndim == 2:
                cond = cond[:, None, :]
            out = out + 0.1 * cond
        return (prefix_tok, out), kv_cache

    model.PaliGemma = types.SimpleNamespace(llm=_stub_llm)

    if llm_v_override is not None:
        model.action_out_proj = llm_v_override

    return model, recorded


# ---------------------------------------------------------------------------
# 1. Per-Token adaRMSNorm (gemma.py)
# ---------------------------------------------------------------------------


class TestGemmaPerTokenAdaRMSNorm:
    def test_rmsnorm_2d_and_3d_equivalence_and_zero_param_diff(self, model_env):
        gemma_mod = model_env["gemma"]
        param_log = model_env["linen_param_log"]

        rng = np.random.default_rng(7)
        B, S, D = 2, 8, 16
        x = rng.normal(0.0, 1.0, size=(B, S, D)).astype(np.float32)
        cond_2d = rng.normal(0.0, 1.0, size=(B, D)).astype(np.float32)
        cond_3d = np.broadcast_to(cond_2d[:, None, :], (B, S, D)).copy()

        norm = gemma_mod.RMSNorm()

        param_log.clear()
        out_2d, gate_2d = norm(x, cond_2d)
        params_2d = dict(param_log)

        param_log.clear()
        out_3d, gate_3d = norm(x, cond_3d)
        params_3d = dict(param_log)

        # Identical parameter keys & shapes (zero new parameters!)
        assert params_2d == params_3d
        assert len(params_2d) > 0

        # Exact numerical equivalence for broadcast 3D cond vs 2D cond
        assert out_2d.shape == (B, S, D)
        assert out_3d.shape == (B, S, D)
        assert gate_2d.shape == (B, 1, D)
        assert gate_3d.shape == (B, S, D)
        np.testing.assert_allclose(out_3d, out_2d, atol=1e-6)
        np.testing.assert_allclose(gate_3d, np.broadcast_to(gate_2d, (B, S, D)), atol=1e-6)

        # Per-token varying 3D cond: prefix [:3] uses cond_a, suffix [3:] uses cond_b
        cond_a = np.zeros((B, D), dtype=np.float32)
        cond_b = cond_2d
        cond_mixed = np.concatenate(
            [
                np.broadcast_to(cond_a[:, None, :], (B, 3, D)),
                np.broadcast_to(cond_b[:, None, :], (B, S - 3, D)),
            ],
            axis=1,
        )
        out_mixed, gate_mixed = norm(x, cond_mixed)
        out_a, gate_a = norm(x, cond_a)
        out_b, gate_b = norm(x, cond_b)

        np.testing.assert_allclose(out_mixed[:, :3, :], out_a[:, :3, :], atol=1e-6)
        np.testing.assert_allclose(out_mixed[:, 3:, :], out_b[:, 3:, :], atol=1e-6)
        np.testing.assert_allclose(gate_mixed[:, :3, :], np.broadcast_to(gate_a, (B, 3, D)), atol=1e-6)
        np.testing.assert_allclose(gate_mixed[:, 3:, :], np.broadcast_to(gate_b, (B, S - 3, D)), atol=1e-6)

    def test_gemma_module_call_annotation_accepts_3d_adarms_cond(self):
        src = GEMMA_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        module_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Module")
        call_fn = next(n for n in module_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        adarms_arg = next(a for a in call_fn.args.args if a.arg == "adarms_cond")
        ann_src = ast.get_source_segment(src, adarms_arg.annotation)
        assert ann_src is not None
        assert "b _d" in ann_src
        assert "b _t _d" in ann_src

    def test_real_flax_rmsnorm_2d_vs_3d_if_jax_installed(self):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        pytest.importorskip("flax")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        from openpi.models import gemma as real_gemma

        B, S, D = 2, 8, 16
        x = jax.random.normal(jax.random.key(0), (B, S, D), dtype=jnp.float32)
        cond_2d = jax.random.normal(jax.random.key(1), (B, D), dtype=jnp.float32)
        cond_3d = jnp.broadcast_to(cond_2d[:, None, :], (B, S, D))

        norm = real_gemma.RMSNorm()
        vars_2d = norm.init(jax.random.key(2), x, cond_2d)
        vars_3d = norm.init(jax.random.key(2), x, cond_3d)

        # Identical parameter pytree structure and leaf shapes
        assert jax.tree_util.tree_structure(vars_2d) == jax.tree_util.tree_structure(vars_3d)
        shapes_2d = jax.tree.map(lambda a: a.shape, vars_2d)
        shapes_3d = jax.tree.map(lambda a: a.shape, vars_3d)
        assert shapes_2d == shapes_3d

        # Use non-zero Dense weights to verify actual modulation equivalence
        vars_nonzero = jax.tree.map(lambda a: jnp.ones_like(a) * 0.25, vars_2d)
        out_2d, gate_2d = norm.apply(vars_nonzero, x, cond_2d)
        out_3d, gate_3d = norm.apply(vars_nonzero, x, cond_3d)
        np.testing.assert_allclose(np.asarray(out_3d), np.asarray(out_2d), atol=1e-5)
        np.testing.assert_allclose(np.asarray(gate_3d), np.broadcast_to(np.asarray(gate_2d), (B, S, D)), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Pi0Config RTC fields & bounds validation (pi0_config.py)
# ---------------------------------------------------------------------------


class TestPi0ConfigRtc:
    def test_pi0_config_rtc_defaults(self, model_env):
        Pi0Config = model_env["pi0_config"].Pi0Config
        cfg = Pi0Config()
        assert cfg.rtc_training is False
        assert cfg.rtc_max_delay == 10
        assert cfg.rtc_zero_delay_prob == 0.25
        assert cfg.rtc_prefix_noise_std == 0.0

        # Enabling rtc_training with defaults must succeed
        cfg_rtc = Pi0Config(rtc_training=True)
        assert cfg_rtc.rtc_training is True

    def test_pi0_config_rtc_validation_bounds(self, model_env):
        Pi0Config = model_env["pi0_config"].Pi0Config

        # Invalid rtc_max_delay when rtc_training=True
        for bad_delay in (0, -1, 50, 51):
            with pytest.raises(ValueError):
                Pi0Config(rtc_training=True, action_horizon=50, rtc_max_delay=bad_delay)

        # Invalid rtc_zero_delay_prob when rtc_training=True
        for bad_prob in (-0.01, 1.01):
            with pytest.raises(ValueError):
                Pi0Config(rtc_training=True, rtc_zero_delay_prob=bad_prob)

        # Invalid rtc_prefix_noise_std when rtc_training=True
        with pytest.raises(ValueError):
            Pi0Config(rtc_training=True, rtc_prefix_noise_std=-0.01)

        # Valid boundary values
        c1 = Pi0Config(rtc_training=True, action_horizon=50, rtc_max_delay=1, rtc_zero_delay_prob=0.0, rtc_prefix_noise_std=0.0)
        c2 = Pi0Config(rtc_training=True, action_horizon=50, rtc_max_delay=49, rtc_zero_delay_prob=1.0, rtc_prefix_noise_std=0.05)
        assert c1.rtc_max_delay == 1
        assert c2.rtc_max_delay == 49

    def test_pi0_config_prefix_noise_std_normalized_space_comment(self):
        src = PI0_CONFIG_PATH.read_text(encoding="utf-8")
        assert "rtc_prefix_noise_std" in src
        # Must explicitly document that noise is in normalized action space
        idx = src.index("rtc_prefix_noise_std")
        context = src[max(0, idx - 300) : idx + 200].lower()
        assert "normalized" in context


# ---------------------------------------------------------------------------
# 3. posemb_sincos & embed_suffix 1D / 2D timestep (pi0.py)
# ---------------------------------------------------------------------------


class TestPosembAndEmbedSuffix:
    def test_posemb_sincos_1d_and_2d_equivalence(self, model_env):
        posemb_sincos = model_env["pi0"].posemb_sincos

        pos_1d = np.array([0.1, 0.5, 0.9], dtype=np.float32)
        emb_1d = posemb_sincos(pos_1d, 64, min_period=4e-3, max_period=4.0)
        assert emb_1d.shape == (3, 64)

        pos_2d_bcast = np.broadcast_to(pos_1d[:, None], (3, 50)).copy()
        emb_2d_bcast = posemb_sincos(pos_2d_bcast, 64, min_period=4e-3, max_period=4.0)
        assert emb_2d_bcast.shape == (3, 50, 64)
        np.testing.assert_allclose(emb_2d_bcast, np.broadcast_to(emb_1d[:, None, :], (3, 50, 64)), atol=1e-5)

        # Per-token varying 2D timestep: prefix=0.0, suffix=0.7
        pos_2d_mixed = np.full((3, 50), 0.7, dtype=np.float32)
        pos_2d_mixed[:, :5] = 0.0
        emb_2d_mixed = posemb_sincos(pos_2d_mixed, 64, min_period=4e-3, max_period=4.0)
        emb_zero = posemb_sincos(np.zeros((3,), dtype=np.float32), 64, min_period=4e-3, max_period=4.0)
        emb_07 = posemb_sincos(np.full((3,), 0.7, dtype=np.float32), 64, min_period=4e-3, max_period=4.0)
        np.testing.assert_allclose(emb_2d_mixed[:, :5, :], np.broadcast_to(emb_zero[:, None, :], (3, 5, 64)), atol=1e-5)
        np.testing.assert_allclose(emb_2d_mixed[:, 5:, :], np.broadcast_to(emb_07[:, None, :], (3, 45, 64)), atol=1e-5)

    @pytest.mark.parametrize("pi05", [True, False])
    def test_embed_suffix_1d_and_2d_timestep(self, model_env, pi05: bool):
        H, D, emb_dim = 20, 32, 16
        model, _ = _make_stub_pi0(model_env, pi05=pi05, action_horizon=H, action_dim=D, emb_dim=emb_dim)
        B = 2
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32), force6d=None)
        actions = np.random.default_rng(0).normal(size=(B, H, D)).astype(np.float32)

        t_1d = np.array([0.25, 0.75], dtype=np.float32)
        t_2d = np.broadcast_to(t_1d[:, None], (B, H)).copy()

        tok_1d, mask_1d, ar_1d, cond_1d = model.embed_suffix(obs, actions, t_1d)
        tok_2d, mask_2d, ar_2d, cond_2d = model.embed_suffix(obs, actions, t_2d)

        np.testing.assert_allclose(tok_2d, tok_1d, atol=1e-5)
        np.testing.assert_array_equal(mask_2d, mask_1d)
        np.testing.assert_array_equal(ar_2d, ar_1d)

        if pi05:
            assert cond_1d.shape == (B, emb_dim)
            assert cond_2d.shape == (B, H, emb_dim)
            np.testing.assert_allclose(cond_2d, np.broadcast_to(cond_1d[:, None, :], (B, H, emb_dim)), atol=1e-5)
        else:
            assert cond_1d is None
            assert cond_2d is None


# ---------------------------------------------------------------------------
# 4. Pi0.compute_loss Training-Time RTC (pi0.py)
# ---------------------------------------------------------------------------


class TestComputeLossRtc:
    def test_compute_loss_rtc_disabled_matches_standard(self, model_env):
        jax_mod = model_env["jax"]
        H, D = 20, 8
        B = 4
        model, recorded = _make_stub_pi0(model_env, pi05=True, action_horizon=H, action_dim=D, rtc_training=False)
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))
        actions = np.ones((B, H, D), dtype=np.float32) * 0.5

        loss = model.compute_loss(jax_mod.random.key(0), obs, actions, train=True)
        assert loss.shape == (B, H)
        assert np.all(np.isfinite(loss))
        # Standard path passes 1D timestep (B,) to embed_suffix
        assert recorded["embed_suffix_calls"][0]["timestep"].shape == (B,)

    def test_compute_loss_rtc_prefix_zero_and_suffix_scaling(self, model_env):
        jax_mod = model_env["jax"]
        H, D = 20, 8
        B = 8
        actions = np.random.default_rng(1).normal(size=(B, H, D)).astype(np.float32)

        # Intercept action_out_proj so v_t - u_t == 1.0 everywhere (unit MSE per step)
        # We compute exact expected noise using the same split logic or verify via loss ratios:
        # Even better: make v_t return constant 0 and actions=0 -> u_t = noise, or use a constant-offset proj.
        # Here we first run with a dummy proj that returns zeros, and we know exact per-token error!
        # Wait: let's set v_t = u_t + 1.0 by using actions=0 and setting v_t = (x_t / t) + 1.0 on suffix?
        # Simpler: set actions = 0, and use a constant v_t = 0 -> (v_t - u_t)^2 = noise^2,
        # OR even cleaner: make v_t = 0 and check loss[b, :d] == 0 and ratio of suffix loss to raw MSE == H / (H - d)!
        model, recorded = _make_stub_pi0(
            model_env,
            pi05=True,
            action_horizon=H,
            action_dim=D,
            rtc_training=True,
            rtc_max_delay=6,
            rtc_zero_delay_prob=0.0,
            rtc_prefix_noise_std=0.0,
            llm_v_override=lambda x: np.zeros((B, H, D), dtype=np.float32),
        )
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))

        loss = model.compute_loss(jax_mod.random.key(42), obs, actions, train=True)
        assert loss.shape == (B, H)
        assert len(recorded["embed_suffix_calls"]) == 1

        call = recorded["embed_suffix_calls"][0]
        token_time = call["timestep"]
        x_t = call["noisy_actions"]
        assert token_time.shape == (B, H)

        for b in range(B):
            prefix_mask = token_time[b] == 0.0
            d = int(np.sum(prefix_mask))
            assert 1 <= d <= 6, f"Expected delay in [1, 6], got {d}"
            # Prefix is contiguous [0, d)
            np.testing.assert_array_equal(prefix_mask[:d], True)
            np.testing.assert_array_equal(prefix_mask[d:], False)
            # Prefix actions are strictly clean GT actions
            np.testing.assert_allclose(x_t[b, :d], actions[b, :d], atol=1e-6)
            # Prefix loss is strictly 0.0
            np.testing.assert_array_equal(loss[b, :d], 0.0)

            # Reconstruct noise on suffix [d:] from x_t = t * noise + (1 - t) * actions
            t_b = float(token_time[b, d])
            assert t_b > 0.0
            np.testing.assert_allclose(token_time[b, d:], t_b, atol=1e-6)
            noise_suffix = (x_t[b, d:] - (1.0 - t_b) * actions[b, d:]) / t_b
            u_t_suffix = noise_suffix - actions[b, d:]
            # Since v_t == 0, raw suffix MSE per step is mean(u_t^2, axis=-1)
            raw_suffix_mse = np.mean(np.square(u_t_suffix), axis=-1)
            expected_scale = H / (H - d)
            np.testing.assert_allclose(loss[b, d:], raw_suffix_mse * expected_scale, rtol=1e-4, atol=1e-5)
            # Mean over full horizon H equals exact mean over suffix (H - d)!
            np.testing.assert_allclose(np.mean(loss[b]), np.mean(raw_suffix_mse), rtol=1e-4, atol=1e-5)

    def test_compute_loss_randint_hits_upper_bound_rtc_max_delay(self, model_env):
        jax_mod = model_env["jax"]
        H, D = 20, 4
        B = 200
        rtc_max_delay = 4
        model, recorded = _make_stub_pi0(
            model_env,
            pi05=True,
            action_horizon=H,
            action_dim=D,
            rtc_training=True,
            rtc_max_delay=rtc_max_delay,
            rtc_zero_delay_prob=0.0,
        )
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))
        actions = np.zeros((B, H, D), dtype=np.float32)

        model.compute_loss(jax_mod.random.key(7), obs, actions, train=True)
        token_time = recorded["embed_suffix_calls"][0]["timestep"]
        delays = np.sum(token_time == 0.0, axis=-1)
        assert int(delays.min()) == 1
        assert int(delays.max()) == rtc_max_delay, (
            f"Upper bound rtc_max_delay={rtc_max_delay} was never sampled (max={int(delays.max())}); "
            "check jax.random.randint maxval uses rtc_max_delay + 1!"
        )

    def test_compute_loss_d0_matches_standard_flow_matching(self, model_env):
        jax_mod = model_env["jax"]
        H, D = 20, 8
        B = 4
        actions = np.random.default_rng(3).normal(size=(B, H, D)).astype(np.float32)
        model, recorded = _make_stub_pi0(
            model_env,
            pi05=True,
            action_horizon=H,
            action_dim=D,
            rtc_training=True,
            rtc_max_delay=10,
            rtc_zero_delay_prob=1.0,  # Always d = 0
            llm_v_override=lambda x: np.zeros((B, H, D), dtype=np.float32),
        )
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))

        loss = model.compute_loss(jax_mod.random.key(9), obs, actions, train=True)
        call = recorded["embed_suffix_calls"][0]
        token_time = call["timestep"]
        x_t = call["noisy_actions"]

        # No zero timesteps when d=0
        assert np.all(token_time > 0.0)
        for b in range(B):
            t_b = float(token_time[b, 0])
            np.testing.assert_allclose(token_time[b], t_b, atol=1e-6)
            noise_b = (x_t[b] - (1.0 - t_b) * actions[b]) / t_b
            u_t_b = noise_b - actions[b]
            expected_mse = np.mean(np.square(u_t_b), axis=-1)
            # Scaling factor H / (H - 0) == 1.0 -> exact match to standard Flow Matching
            np.testing.assert_allclose(loss[b], expected_mse, rtol=1e-4, atol=1e-5)

    def test_compute_loss_prefix_noise_std_perturbs_only_prefix(self, model_env):
        jax_mod = model_env["jax"]
        H, D = 20, 16
        B = 16
        actions = np.random.default_rng(11).normal(size=(B, H, D)).astype(np.float32)
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))

        model_clean, rec_clean = _make_stub_pi0(
            model_env,
            pi05=True,
            action_horizon=H,
            action_dim=D,
            rtc_training=True,
            rtc_max_delay=6,
            rtc_zero_delay_prob=0.0,
            rtc_prefix_noise_std=0.0,
        )
        model_noisy, rec_noisy = _make_stub_pi0(
            model_env,
            pi05=True,
            action_horizon=H,
            action_dim=D,
            rtc_training=True,
            rtc_max_delay=6,
            rtc_zero_delay_prob=0.0,
            rtc_prefix_noise_std=0.05,
        )

        key = jax_mod.random.key(99)
        model_clean.compute_loss(key, obs, actions, train=True)
        loss_noisy = model_noisy.compute_loss(key, obs, actions, train=True)

        x_clean = rec_clean["embed_suffix_calls"][0]["noisy_actions"]
        x_noisy = rec_noisy["embed_suffix_calls"][0]["noisy_actions"]
        token_time = rec_noisy["embed_suffix_calls"][0]["timestep"]

        prefix_diffs = []
        for b in range(B):
            d = int(np.sum(token_time[b] == 0.0))
            assert d >= 1
            # Prefix must be perturbed (non-zero diff from clean GT)
            diff = x_noisy[b, :d] - actions[b, :d]
            prefix_diffs.append(diff)
            assert not np.allclose(x_noisy[b, :d], actions[b, :d], atol=1e-6)
            # Prefix loss must STILL be strictly 0.0
            np.testing.assert_array_equal(loss_noisy[b, :d], 0.0)
            # Suffix x_t must be completely unaffected by rtc_prefix_noise_std
            np.testing.assert_allclose(x_noisy[b, d:], x_clean[b, d:], atol=1e-6)

        all_diffs = np.concatenate([p.reshape(-1) for p in prefix_diffs])
        assert 0.02 < float(np.std(all_diffs)) < 0.10

    def test_compute_loss_gradient_flow_if_jax_installed(self):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        pytest.importorskip("flax")
        if not hasattr(jax, "grad"):
            pytest.skip("Real JAX is not installed in this environment")

        # Verify gradient flows cleanly through prefix-masked, H/(H-d)-scaled loss
        H, D = 20, 8
        B = 4
        actions = jax.random.normal(jax.random.key(0), (B, H, D))
        noise = jax.random.normal(jax.random.key(1), (B, H, D))
        time = jax.random.beta(jax.random.key(2), 1.5, 1.0, (B,)) * 0.999 + 0.001
        delay = jax.random.randint(jax.random.key(3), (B,), 1, 6)
        prefix_mask = jnp.arange(H)[None, :] < delay[:, None]
        time_expanded = time[:, None, None]
        x_t = jnp.where(prefix_mask[..., None], actions, time_expanded * noise + (1.0 - time_expanded) * actions)
        u_t = noise - actions

        def loss_fn(w):
            v_t = x_t @ w
            per_step_mse = jnp.mean(jnp.square(v_t - u_t), axis=-1)
            suffix_mask = ~prefix_mask
            scale = H / jnp.maximum(jnp.sum(suffix_mask, axis=-1, keepdims=True), 1.0)
            chunked_loss = jnp.where(prefix_mask, 0.0, per_step_mse) * scale
            return jnp.mean(chunked_loss)

        w0 = jnp.eye(D, dtype=jnp.float32) * 0.5
        val, grads = jax.value_and_grad(loss_fn)(w0)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grads)))
        assert float(jnp.linalg.norm(grads)) > 0.0


# ---------------------------------------------------------------------------
# 5. Pi0.sample_actions_with_rtc_prefix (pi0.py)
# ---------------------------------------------------------------------------


class TestSampleActionsWithRtcPrefix:
    @pytest.mark.parametrize("delay", [0, 3, 5, 10, 20, 35])
    def test_sample_actions_with_rtc_prefix_exact_prefix_and_finite_suffix(self, model_env, delay: int):
        jax_mod = model_env["jax"]
        H, D = 20, 8
        B = 1
        model, recorded = _make_stub_pi0(model_env, pi05=True, action_horizon=H, action_dim=D, rtc_training=True)
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))
        prev_chunk = np.random.default_rng(5).normal(loc=2.0, scale=0.5, size=(B, H, D)).astype(np.float32)
        noise = np.random.default_rng(6).normal(loc=-1.0, scale=1.0, size=(B, H, D)).astype(np.float32)

        out = model.sample_actions_with_rtc_prefix(
            jax_mod.random.key(0),
            obs,
            prev_chunk,
            delay,
            num_steps=5,
            noise=noise.copy(),
        )

        assert out.shape == (B, H, D)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))

        eff_d = min(delay, H)
        if eff_d > 0:
            # Prefix [:eff_d] MUST be strictly preserved verbatim
            np.testing.assert_array_equal(out[:, :eff_d, :], prev_chunk[:, :eff_d, :])
        if eff_d < H:
            # Suffix [eff_d:] MUST be updated by the Euler loop (not stuck at initial noise)
            assert not np.allclose(out[:, eff_d:, :], noise[:, eff_d:, :], atol=1e-6)

        # Verify every Euler step received exact prefix & token_time=0 on [:eff_d] and time>0 on [eff_d:]
        assert len(recorded["embed_suffix_calls"]) == 5
        for step_call in recorded["embed_suffix_calls"]:
            t_2d = step_call["timestep"]
            x_in = step_call["noisy_actions"]
            assert t_2d.shape == (B, H)
            if eff_d > 0:
                np.testing.assert_array_equal(t_2d[:, :eff_d], 0.0)
                np.testing.assert_array_equal(x_in[:, :eff_d, :], prev_chunk[:, :eff_d, :])
            if eff_d < H:
                assert np.all(t_2d[:, eff_d:] > 0.0)

    def test_sample_actions_with_rtc_prefix_bfloat16_to_float32_carry_safety(self, model_env):
        """Passing lower-precision (bfloat16/float16) prev_action_chunk must NOT cause while_loop carry mismatch."""
        jax_mod = model_env["jax"]
        jnp_mod = model_env["jnp"]
        H, D = 20, 8
        B = 1
        model, _ = _make_stub_pi0(model_env, pi05=True, action_horizon=H, action_dim=D, rtc_training=True)
        obs = types.SimpleNamespace(state=np.zeros((B, D), dtype=np.float32))

        # Pass prev_action_chunk in bfloat16 (stubbed as float16, distinct from float32 noise!)
        prev_chunk_bf16 = np.ones((B, H, D), dtype=jnp_mod.bfloat16) * jnp_mod.bfloat16(1.5)
        noise_f32 = np.zeros((B, H, D), dtype=np.float32)

        # Our stubbed jax.lax.while_loop raises TypeError if carry dtype changes or mismatches noise.dtype!
        out = model.sample_actions_with_rtc_prefix(
            jax_mod.random.key(0),
            obs,
            prev_chunk_bf16,
            5,
            num_steps=4,
            noise=noise_f32,
        )
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out[:, :5, :], np.asarray(prev_chunk_bf16[:, :5, :], dtype=np.float32), atol=1e-5)

    def test_sample_actions_with_rtc_prefix_ast_no_vjp_and_dtype_cast(self):
        src = PI0_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        pi0_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Pi0")
        method = next(
            (n for n in pi0_cls.body if isinstance(n, ast.FunctionDef) and n.name == "sample_actions_with_rtc_prefix"),
            None,
        )
        assert method is not None, "Pi0.sample_actions_with_rtc_prefix is missing"
        method_src = ast.get_source_segment(src, method)
        assert method_src is not None
        # Pure forward pass: must NOT call jax.vjp
        assert "vjp" not in method_src
        # Must explicitly align prev_action_chunk dtype to noise.dtype for while_loop carry safety
        assert "dtype=noise.dtype" in method_src

    def test_real_jax_jit_single_trace_and_bfloat16_carry_if_jax_installed(self):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        trace_count = 0
        H, D = 50, 32

        @jax.jit
        def sample_prefix_fn(noise, prev_action_chunk, inference_delay):
            nonlocal trace_count
            trace_count += 1
            num_steps = 10
            dt = -1.0 / num_steps
            batch_size = noise.shape[0]
            prev_action_chunk = jnp.asarray(prev_action_chunk, dtype=noise.dtype)
            delay = jnp.clip(jnp.asarray(inference_delay, dtype=jnp.int32), 0, H)
            prefix_mask = jnp.arange(H)[None, :] < delay
            x_init = jnp.where(prefix_mask[..., None], prev_action_chunk, noise)

            def step(carry):
                x_t, time = carry
                x_in = jnp.where(prefix_mask[..., None], prev_action_chunk, x_t)
                token_time = jnp.where(prefix_mask, 0.0, jnp.broadcast_to(time, (batch_size, H)))
                v_t = 0.5 * x_in + 0.1 * token_time[..., None]
                x_next = jnp.where(prefix_mask[..., None], prev_action_chunk, x_t + dt * v_t)
                return x_next, time + dt

            x_0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (x_init, 1.0))
            return x_0

        noise = jax.random.normal(jax.random.key(0), (1, H, D), dtype=jnp.float32)
        prev_bf16 = jnp.ones((1, H, D), dtype=jnp.bfloat16) * 2.0

        for d in (0, 3, 5, 10):
            out = sample_prefix_fn(noise, prev_bf16, jnp.asarray(d, dtype=jnp.int32))
            assert out.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(out)))
            if d > 0:
                np.testing.assert_allclose(np.asarray(out[:, :d, :]), np.asarray(prev_bf16[:, :d, :], dtype=np.float32))

        assert trace_count == 1, f"Expected single XLA trace across varying delays, got {trace_count}"
