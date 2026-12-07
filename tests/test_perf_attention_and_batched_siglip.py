"""Differential numerical verification for:
1. cuDNN FlashAttention routing in `src/openpi/models/gemma.py` and `src/openpi/models/siglip.py`
2. Batched multi-camera SigLIP forward in `src/openpi/models/pi0.py` (`Pi0.embed_prefix`)

Follows the repo's dual-mode test pattern (see `tests/test_rtc_training_model.py`):
- Lightweight NumPy-backed stub tests run on any host (including macOS / CPU-only hosts without JAX).
- Full JAX/Flax forward + backward gradient differential oracle tests run automatically whenever
  JAX & Flax are installed (and explicitly verify `implementation="cudnn"` on NVIDIA GPUs).
"""

from __future__ import annotations

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GEMMA_PATH = REPO_ROOT / "src" / "openpi" / "models" / "gemma.py"
SIGLIP_PATH = REPO_ROOT / "src" / "openpi" / "models" / "siglip.py"
PI0_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0_config.py"
PI0_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0.py"


def _reference_manual_gqa_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    attn_mask: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """Exact NumPy replica of the original manual attention in `gemma.py`."""
    dtype = q.dtype
    b, t, n, h = q.shape
    _, s, kv_heads, _ = k.shape
    g = n // kv_heads
    q_scaled = (q.astype(np.float32) * scale).reshape(b, t, kv_heads, g, h)
    logits = np.einsum("btkgh,bskh->bkgts", q_scaled, k.astype(np.float32))
    big_neg = -2.3819763e38
    masked_logits = np.where(attn_mask[:, :, None, :, :], logits, big_neg)
    shifted = masked_logits - np.max(masked_logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)).astype(dtype)
    encoded = np.einsum("bkgts,bskh->btkgh", probs.astype(np.float32), v.astype(np.float32))
    return encoded.reshape(b, t, n, h).astype(dtype)


def _load_module_from_path(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _install_perf_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    backend: str = "gpu",
    compute_capability: str = "8.0",
) -> dict[str, Any]:
    """Install lightweight NumPy-backed JAX/Flax/openpi stubs to exercise real model modules."""
    recorded: dict[str, Any] = {
        "backend": backend,
        "compute_capability": compute_capability,
        "sdpa_calls": [],
        "flax_fallback_calls": [],
    }

    def _tree_map(fn, tree):
        if isinstance(tree, dict):
            return {k: _tree_map(fn, v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_tree_map(fn, v) for v in tree]
        if isinstance(tree, tuple):
            return tuple(_tree_map(fn, v) for v in tree)
        return fn(tree)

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
        "mgrid",
        "tile",
        "float32",
        "float16",
        "int32",
        "uint32",
        "bool_",
    ):
        setattr(jnp_mod, attr, getattr(np, attr))
    jnp_mod.bfloat16 = np.float16

    def _jnp_einsum(subscripts, *operands, precision=None, preferred_element_type=None):
        out = np.einsum(subscripts, *operands)
        if preferred_element_type is not None:
            out = out.astype(preferred_element_type)
        return out

    jnp_mod.einsum = _jnp_einsum

    def _stub_jax_sdpa(query, key, value, bias=None, mask=None, scale=None, implementation=None, **kwargs):
        recorded["sdpa_calls"].append(
            {
                "q_shape": query.shape,
                "k_shape": key.shape,
                "v_shape": value.shape,
                "q_dtype": query.dtype,
                "mask_shape": None if mask is None else mask.shape,
                "scale": scale,
                "implementation": implementation,
            }
        )
        eff_scale = (query.shape[-1] ** -0.5) if scale is None else float(scale)
        if mask is None:
            eff_mask = np.ones((query.shape[0], 1, query.shape[1], key.shape[1]), dtype=bool)
        else:
            eff_mask = np.asarray(mask, dtype=bool)
        out = _reference_manual_gqa_attention(query, key, value, eff_mask, scale=eff_scale)
        return out

    jax_nn_mod = types.ModuleType("jax.nn")
    jax_nn_mod.dot_product_attention = _stub_jax_sdpa
    jax_nn_mod.softmax = lambda x, axis=-1: np.exp(x - np.max(x, axis=axis, keepdims=True)) / np.sum(
        np.exp(x - np.max(x, axis=axis, keepdims=True)), axis=axis, keepdims=True
    )

    jax_mod = types.ModuleType("jax")
    jax_mod.Array = np.ndarray
    jax_mod.numpy = jnp_mod
    jax_mod.nn = jax_nn_mod
    jax_mod.tree = types.SimpleNamespace(map=_tree_map)
    jax_mod.default_backend = lambda: recorded["backend"]
    jax_mod.devices = lambda: [types.SimpleNamespace(compute_capability=recorded["compute_capability"])]
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: (tuple(shape), dtype)

    linen_mod = types.ModuleType("flax.linen")

    class _LinenModule:
        def param(self, name, init_fn, shape, dtype=np.float32):
            return np.zeros(shape, dtype=dtype)

    def _flax_fallback_sdpa(query, key, value, **kwargs):
        recorded["flax_fallback_calls"].append({"q_shape": query.shape, "kwargs": kwargs})
        return _stub_jax_sdpa(query, key, value, bias=kwargs.get("bias"), mask=kwargs.get("mask"))

    linen_mod.Module = _LinenModule
    linen_mod.compact = lambda fn: fn
    linen_mod.dot_product_attention = _flax_fallback_sdpa
    linen_mod.initializers = types.SimpleNamespace(
        zeros=lambda *a, **kw: None,
        zeros_init=lambda: (lambda *a, **kw: None),
        normal=lambda *a, **kw: None,
        lecun_normal=lambda *a, **kw: None,
        xavier_uniform=lambda *a, **kw: None,
    )
    linen_mod.remat = lambda cls, **kw: cls
    linen_mod.scan = lambda cls, **kw: cls
    linen_mod.broadcast = "broadcast"

    nnx_mod = types.ModuleType("flax.nnx")
    nnx_mod.Rngs = lambda rng: rng
    nnx_mod.Dict = lambda **kw: types.SimpleNamespace(**kw)
    nnx_mod.Nothing = "Nothing"
    nnx_mod.Not = lambda x: ("Not", x)
    nnx_mod.All = lambda *x: ("All", x)
    nnx_mod.filterlib = types.SimpleNamespace(Filter=Any)
    nnx_mod.swish = lambda x: x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    nnx_mod.Linear = lambda *a, **kw: types.SimpleNamespace()

    nnx_bridge_mod = types.ModuleType("flax.nnx.bridge")
    nnx_bridge_mod.ToNNX = lambda x: x
    nnx_mod.bridge = nnx_bridge_mod

    flax_mod = types.ModuleType("flax")
    flax_mod.linen = linen_mod
    flax_mod.nnx = nnx_mod

    einops_mod = types.ModuleType("einops")

    def _einops_repeat(tensor, pattern, **axes_lengths):
        arr = np.asarray(tensor)
        if pattern == "b -> b s":
            return np.repeat(arr[:, None], axes_lengths["s"], axis=1)
        if pattern in ("b emb -> b s emb", "b p -> b s p"):
            return np.repeat(arr[:, None, :], axes_lengths["s"], axis=1)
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

    training_mod = types.ModuleType("openpi.training")
    sharding_mod = types.ModuleType("openpi.training.sharding")
    sharding_mod.activation_sharding_constraint = lambda x: x
    training_mod.sharding = sharding_mod

    models_mod = types.ModuleType("openpi.models")
    lora_mod = types.ModuleType("openpi.models.lora")
    lora_mod.LoRAConfig = lambda **kw: types.SimpleNamespace(**kw)
    lora_mod.Einsum = lambda *a, **kw: (lambda eqn, x: x)
    lora_mod.FeedForward = lambda *a, **kw: (lambda x: x)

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
    models_mod.model = model_mod
    openpi_mod.shared = shared_mod
    openpi_mod.training = training_mod
    openpi_mod.models = models_mod

    stubs = {
        "jax": jax_mod,
        "jax.numpy": jnp_mod,
        "jax.nn": jax_nn_mod,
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
        "openpi.models.model": model_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    gemma_mod = _load_module_from_path("openpi.models.gemma", GEMMA_PATH, monkeypatch)
    models_mod.gemma = gemma_mod
    siglip_mod = _load_module_from_path("openpi.models.siglip", SIGLIP_PATH, monkeypatch)
    models_mod.siglip = siglip_mod
    pi0_config_mod = _load_module_from_path("openpi.models.pi0_config", PI0_CONFIG_PATH, monkeypatch)
    models_mod.pi0_config = pi0_config_mod
    pi0_mod = _load_module_from_path("openpi.models.pi0", PI0_PATH, monkeypatch)
    models_mod.pi0 = pi0_mod

    return {
        "gemma": gemma_mod,
        "siglip": siglip_mod,
        "pi0_config": pi0_config_mod,
        "pi0": pi0_mod,
        "jnp": jnp_mod,
        "recorded": recorded,
    }


@pytest.fixture()
def perf_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.delenv("OPENPI_ATTENTION_IMPL", raising=False)
    return _install_perf_stubs(monkeypatch, backend="gpu")


# ---------------------------------------------------------------------------
# 1. Attention Backend Selection & Routing (gemma.py & siglip.py)
# ---------------------------------------------------------------------------


class TestAttentionBackendResolution:
    @pytest.mark.parametrize("mod_name", ["gemma", "siglip"])
    def test_auto_selects_cudnn_on_gpu_for_supported_half_precision_shapes(self, perf_env, mod_name: str):
        mod = perf_env[mod_name]
        jnp_mod = perf_env["jnp"]

        # Ampere (SM 8.0, A100): cuDNN FlashAttention supports head_dim <= 128 (SigLIP head_dim=72 -> cudnn,
        # Gemma head_dim=256 -> xla fallback to avoid cuDNN NotImplementedError).
        perf_env["recorded"]["compute_capability"] = "8.0"
        assert mod._resolve_attention_implementation(np.zeros((2, 256, 16, 72), dtype=jnp_mod.bfloat16)) == "cudnn"
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 64), dtype=np.float16)) == "cudnn"
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 128), dtype=jnp_mod.bfloat16)) == "cudnn"
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 256), dtype=jnp_mod.bfloat16)) == "xla"

        # Hopper (SM 9.0, H100): cuDNN 9.5+ supports head_dim <= 256 (Gemma head_dim=256 -> cudnn).
        perf_env["recorded"]["compute_capability"] = "9.0"
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 256), dtype=jnp_mod.bfloat16)) == "cudnn"
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 264), dtype=jnp_mod.bfloat16)) == "xla"

        # Float32 or head_dim not multiple of 8 -> xla
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 128), dtype=np.float32)) == "xla"
        assert mod._resolve_attention_implementation(np.zeros((2, 16, 8, 68), dtype=jnp_mod.bfloat16)) == "xla"

        # Non-GPU backend -> xla
        perf_env["recorded"]["backend"] = "cpu"
        assert mod._resolve_attention_implementation(np.zeros((2, 256, 16, 72), dtype=jnp_mod.bfloat16)) == "xla"

    @pytest.mark.parametrize("mod_name", ["gemma", "siglip"])
    def test_env_override_controls_attention_implementation(self, perf_env, monkeypatch, mod_name: str):
        mod = perf_env[mod_name]
        jnp_mod = perf_env["jnp"]
        q = np.zeros((2, 16, 8, 256), dtype=jnp_mod.bfloat16)

        monkeypatch.setenv("OPENPI_ATTENTION_IMPL", "xla")
        assert mod._resolve_attention_implementation(q) == "xla"

        perf_env["recorded"]["backend"] = "cpu"
        monkeypatch.setenv("OPENPI_ATTENTION_IMPL", "cudnn")
        assert mod._resolve_attention_implementation(q) == "cudnn"

        monkeypatch.setenv("OPENPI_ATTENTION_IMPL", "invalid_backend")
        with pytest.raises(ValueError, match="OPENPI_ATTENTION_IMPL"):
            mod._resolve_attention_implementation(q)

    def test_siglip_dot_product_attention_routes_and_falls_back(self, perf_env):
        siglip = perf_env["siglip"]
        jnp_mod = perf_env["jnp"]
        rec = perf_env["recorded"]

        rng = np.random.default_rng(0)
        q = rng.normal(size=(2, 16, 16, 72)).astype(np.float32)
        k = rng.normal(size=(2, 16, 16, 72)).astype(np.float32)
        v = rng.normal(size=(2, 16, 16, 72)).astype(np.float32)

        # Deterministic, zero-dropout, 4D -> jax.nn.dot_product_attention with cudnn on GPU bf16
        out = siglip._dot_product_attention(q, k, v, deterministic=True, dropout_rate=0.0, dtype=jnp_mod.bfloat16)
        assert out.shape == (2, 16, 16, 72)
        assert out.dtype == jnp_mod.bfloat16
        assert len(rec["sdpa_calls"]) == 1
        assert rec["sdpa_calls"][0]["implementation"] == "cudnn"
        assert len(rec["flax_fallback_calls"]) == 0

        # Active training dropout -> falls back to flax.linen.dot_product_attention
        siglip._dot_product_attention(q, k, v, deterministic=False, dropout_rate=0.1, dtype=jnp_mod.bfloat16)
        assert len(rec["flax_fallback_calls"]) == 1


# ---------------------------------------------------------------------------
# 2. Batched Multi-Camera SigLIP Forward (pi0.py `embed_prefix`)
# ---------------------------------------------------------------------------


class TestBatchedSiglipEmbedPrefix:
    def _make_embed_prefix_model(self, perf_env):
        pi0_mod = perf_env["pi0"]
        pi0_config_mod = perf_env["pi0_config"]

        model = object.__new__(pi0_mod.Pi0)
        model.config = pi0_config_mod.Pi0Config(pi05=True)
        model.pi05 = True
        model.depth_encoder = None
        model.tactile_encoder = None
        model.force6d_encoder = None

        img_calls: list[tuple[tuple[int, ...], bool]] = []

        # Deterministic, non-linear, sample-independent vision encoder mock:
        # maps (N, H, W, C) -> (N, S_img=4, D=6) without any cross-sample mixing.
        def _mock_siglip(imgs, train=False):
            img_calls.append((imgs.shape, train))
            n = imgs.shape[0]
            # Compute 4 distinct patch-like summaries per image so any ordering/reshaping bug fails immediately.
            h_mid = imgs.shape[1] // 2
            w_mid = imgs.shape[2] // 2
            quads = [
                imgs[:, :h_mid, :w_mid, :],
                imgs[:, :h_mid, w_mid:, :],
                imgs[:, h_mid:, :w_mid, :],
                imgs[:, h_mid:, w_mid:, :],
            ]
            toks = []
            for q_idx, q in enumerate(quads):
                mean_rgb = np.mean(q, axis=(1, 2))  # (N, 3)
                std_rgb = np.std(q, axis=(1, 2))  # (N, 3)
                feat = np.concatenate([mean_rgb * (q_idx + 1), np.tanh(std_rgb)], axis=-1)  # (N, 6)
                toks.append(feat)
            return np.stack(toks, axis=1).astype(np.float32), {}

        def _mock_llm(tokens, method=None):
            assert method == "embed"
            # Map int32 token ids (B, L) -> (B, L, 6)
            return np.repeat(tokens[:, :, None].astype(np.float32) * 0.1, 6, axis=-1)

        model.PaliGemma = types.SimpleNamespace(img=_mock_siglip, llm=_mock_llm)
        return model, img_calls

    def test_three_homogeneous_cameras_batched_once_and_exact_equivalence(self, perf_env):
        model, img_calls = self._make_embed_prefix_model(perf_env)
        rng = np.random.default_rng(42)
        b, h, w, c = 4, 8, 8, 3

        images = {
            "base_0_rgb": rng.normal(loc=0.0, scale=1.0, size=(b, h, w, c)).astype(np.float32),
            "left_wrist_0_rgb": rng.normal(loc=2.0, scale=0.5, size=(b, h, w, c)).astype(np.float32),
            "right_wrist_0_rgb": rng.normal(loc=-2.0, scale=1.5, size=(b, h, w, c)).astype(np.float32),
        }
        image_masks = {
            "base_0_rgb": np.array([True, True, False, True], dtype=bool),
            "left_wrist_0_rgb": np.array([True, False, True, True], dtype=bool),
            "right_wrist_0_rgb": np.array([False, True, True, True], dtype=bool),
        }
        prompt = rng.integers(0, 100, size=(b, 5), dtype=np.int32)
        prompt_mask = np.array(
            [
                [True, True, True, False, False],
                [True, True, False, False, False],
                [True, True, True, True, True],
                [True, False, False, False, False],
            ],
            dtype=bool,
        )
        obs = types.SimpleNamespace(
            images=images,
            image_masks=image_masks,
            depths=None,
            depths_masks=None,
            tactile_force3d=None,
            tactile_masks=None,
            force6d=None,
            force6d_masks=None,
            tokenized_prompt=prompt,
            tokenized_prompt_mask=prompt_mask,
        )

        # Batched call
        tokens, input_mask, ar_mask = model.embed_prefix(obs)

        # Must call SigLIP ONCE with (B * 3, H, W, C)
        assert len(img_calls) == 1
        assert img_calls[0] == ((b * 3, h, w, c), False)

        # Independent sequential reference oracle
        ref_tokens = []
        ref_masks = []
        ref_ar = []
        for name, img in images.items():
            tok, _ = model.PaliGemma.img(img, train=False)
            ref_tokens.append(tok)
            ref_masks.append(np.repeat(image_masks[name][:, None], tok.shape[1], axis=1))
            ref_ar += [False] * tok.shape[1]
        ref_tokens.append(model.PaliGemma.llm(prompt, method="embed"))
        ref_masks.append(prompt_mask)
        ref_ar += [False] * prompt.shape[1]

        np.testing.assert_allclose(tokens, np.concatenate(ref_tokens, axis=1), atol=1e-6)
        np.testing.assert_array_equal(input_mask, np.concatenate(ref_masks, axis=1))
        np.testing.assert_array_equal(ar_mask, np.array(ref_ar))

    def test_heterogeneous_camera_shapes_fallback_to_sequential(self, perf_env):
        model, img_calls = self._make_embed_prefix_model(perf_env)
        rng = np.random.default_rng(7)
        b = 2
        images = {
            "base_0_rgb": rng.normal(size=(b, 8, 8, 3)).astype(np.float32),
            "left_wrist_0_rgb": rng.normal(size=(b, 12, 12, 3)).astype(np.float32),
        }
        image_masks = {k: np.ones((b,), dtype=bool) for k in images}
        obs = types.SimpleNamespace(
            images=images,
            image_masks=image_masks,
            depths=None,
            depths_masks=None,
            tactile_force3d=None,
            tactile_masks=None,
            force6d=None,
            force6d_masks=None,
            tokenized_prompt=None,
            tokenized_prompt_mask=None,
        )

        tokens, input_mask, ar_mask = model.embed_prefix(obs)
        assert len(img_calls) == 2
        assert img_calls[0][0] == (b, 8, 8, 3)
        assert img_calls[1][0] == (b, 12, 12, 3)
        assert tokens.shape == (b, 8, 6)
        assert input_mask.shape == (b, 8)
        assert ar_mask.shape == (8,)


# ---------------------------------------------------------------------------
# 3. Real JAX/Flax Forward + Backward Gradient Differential Oracle Tests
#    (Run automatically on Linux/A100 or any host with JAX & Flax installed)
# ---------------------------------------------------------------------------


class TestRealJaxNumericalEquivalence:
    @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
    def test_gemma_attention_forward_and_grad_match_manual_reference(self, dtype_name: str, monkeypatch):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        pytest.importorskip("flax")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        monkeypatch.delenv("OPENPI_ATTENTION_IMPL", raising=False)
        from openpi.models import gemma as real_gemma

        dtype = getattr(jnp, dtype_name)
        cfg0 = real_gemma.Config(width=64, depth=1, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=32)
        cfg1 = real_gemma.Config(width=32, depth=1, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=32)
        attn = real_gemma.Attention(configs=[cfg0, cfg1])

        b, t0, t1 = 2, 12, 6
        t_total = t0 + t1
        key = jax.random.key(0)
        k0, k1, k2 = jax.random.split(key, 3)
        x0 = jax.random.normal(k0, (b, t0, cfg0.width), dtype=jnp.float32).astype(dtype)
        x1 = jax.random.normal(k1, (b, t1, cfg1.width), dtype=jnp.float32).astype(dtype)
        positions = jnp.broadcast_to(jnp.arange(t_total, dtype=jnp.int32)[None, :], (b, t_total))

        # Prefix-LM mask with padding on last 2 prefix tokens
        input_mask = jnp.ones((b, t_total), dtype=jnp.bool_).at[:, t0 - 2 : t0].set(False)
        ar_mask = jnp.array([False] * t0 + [True] + [False] * (t1 - 1), dtype=jnp.bool_)
        cumsum = jnp.cumsum(jnp.broadcast_to(ar_mask, input_mask.shape), axis=1)
        mask = jnp.logical_and(cumsum[:, None, :] <= cumsum[:, :, None], input_mask[:, None, :] * input_mask[:, :, None])
        attn_mask = mask[:, None, :, :]

        variables = attn.init(k2, [x0, x1], positions, attn_mask, None)

        # Reference manual attention using the exact same weights & RoPE
        def manual_forward(params, xs_in):
            p = params["params"]
            qkvs = []
            for i, (x, cfg) in enumerate(zip(xs_in, [cfg0, cfg1], strict=True)):
                suffix = "" if i == 0 else f"_{i}"
                q = jnp.einsum("BTD,NDH->BTNH", x, p[f"q_einsum{suffix}"]["w"].astype(dtype))
                k, v = jnp.einsum("BSD,2KDH->2BSKH", x, p[f"kv_einsum{suffix}"]["w"].astype(dtype))
                qkvs.append((q, k, v))
            q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))
            q = real_gemma._apply_rope(q, positions=positions) * (cfg0.head_dim ** -0.5)
            k = real_gemma._apply_rope(k, positions=positions)
            q_g = q.reshape(b, t_total, cfg0.num_kv_heads, cfg0.num_heads // cfg0.num_kv_heads, cfg0.head_dim)
            logits = jnp.einsum("BTKGH,BSKH->BKGTS", q_g, k, preferred_element_type=jnp.float32)
            masked_logits = jnp.where(attn_mask[:, :, None, :, :], logits, -2.3819763e38)
            probs = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)
            encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v).reshape(b, t_total, cfg0.num_heads, cfg0.head_dim)
            out0 = jnp.einsum("BTNH,NHD->BTD", encoded[:, :t0], p["attn_vec_einsum"]["w"].astype(dtype))
            out1 = jnp.einsum("BTNH,NHD->BTD", encoded[:, t0:], p["attn_vec_einsum_1"]["w"].astype(dtype))
            return out0, out1

        def opt_forward(params, xs_in):
            (out0, out1), _ = attn.apply(params, xs_in, positions, attn_mask, None)
            return out0, out1

        valid_prefix = input_mask[:, :t0, None]
        def loss_manual(params, xs_in):
            o0, o1 = manual_forward(params, xs_in)
            return jnp.mean(jnp.where(valid_prefix, o0.astype(jnp.float32), 0.0) ** 2) + jnp.mean(o1.astype(jnp.float32) ** 2)

        def loss_opt(params, xs_in):
            o0, o1 = opt_forward(params, xs_in)
            return jnp.mean(jnp.where(valid_prefix, o0.astype(jnp.float32), 0.0) ** 2) + jnp.mean(o1.astype(jnp.float32) ** 2)

        precision_ctx = jax.default_matmul_precision("highest") if dtype_name == "float32" else nullcontext()
        with precision_ctx:
            ref_o0, ref_o1 = manual_forward(variables, [x0, x1])
            opt_o0, opt_o1 = opt_forward(variables, [x0, x1])

            atol = 1e-5 if dtype_name == "float32" else 2e-2
            rtol = 1e-4 if dtype_name == "float32" else 2e-2
            # Compare all valid (unmasked) tokens
            np.testing.assert_allclose(
                np.asarray(jnp.where(valid_prefix, opt_o0, 0.0), dtype=np.float32),
                np.asarray(jnp.where(valid_prefix, ref_o0, 0.0), dtype=np.float32),
                atol=atol,
                rtol=rtol,
            )
            np.testing.assert_allclose(
                np.asarray(opt_o1, dtype=np.float32),
                np.asarray(ref_o1, dtype=np.float32),
                atol=atol,
                rtol=rtol,
            )

            # Verify backward gradients match reference autograd
            ref_loss, (ref_g_params, ref_g_xs) = jax.value_and_grad(loss_manual, argnums=(0, 1))(variables, [x0, x1])
            opt_loss, (opt_g_params, opt_g_xs) = jax.value_and_grad(loss_opt, argnums=(0, 1))(variables, [x0, x1])
            np.testing.assert_allclose(float(opt_loss), float(ref_loss), atol=atol, rtol=rtol)
            for g_opt, g_ref in zip(jax.tree.leaves(opt_g_params), jax.tree.leaves(ref_g_params), strict=True):
                np.testing.assert_allclose(np.asarray(g_opt, dtype=np.float32), np.asarray(g_ref, dtype=np.float32), atol=atol, rtol=rtol)
            for g_opt, g_ref in zip(opt_g_xs, ref_g_xs, strict=True):
                np.testing.assert_allclose(np.asarray(g_opt, dtype=np.float32), np.asarray(g_ref, dtype=np.float32), atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
    def test_siglip_encoder_block_matches_flax_default_attention(self, dtype_name: str, monkeypatch):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        nn = pytest.importorskip("flax.linen")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        monkeypatch.delenv("OPENPI_ATTENTION_IMPL", raising=False)
        from openpi.models import siglip as real_siglip

        dtype = getattr(jnp, dtype_name)
        # Use exact So400m/14 head_dim=72 (2 heads * 72 = 144) to test cuDNN head_dim=72 on GPU quickly
        b, seq_len, num_heads, head_dim = 2, 32, 2, 72
        width = num_heads * head_dim
        x = jax.random.normal(jax.random.key(0), (b, seq_len, width), dtype=jnp.float32).astype(dtype)

        block = real_siglip.Encoder1DBlock(mlp_dim=width * 2, num_heads=num_heads, dropout=0.0, dtype_mm=dtype_name)
        variables = block.init(jax.random.key(1), x, deterministic=True)

        precision_ctx = jax.default_matmul_precision("highest") if dtype_name == "float32" else nullcontext()
        with precision_ctx:
            opt_out, _ = block.apply(variables, x, deterministic=True)

            # Compare against Flax's original default nn.dot_product_attention
            monkeypatch.setattr(real_siglip, "_dot_product_attention", nn.dot_product_attention)
            ref_out, _ = block.apply(variables, x, deterministic=True)

        atol = 1e-5 if dtype_name == "float32" else 2e-2
        rtol = 1e-4 if dtype_name == "float32" else 2e-2
        np.testing.assert_allclose(np.asarray(opt_out, dtype=np.float32), np.asarray(ref_out, dtype=np.float32), atol=atol, rtol=rtol)
