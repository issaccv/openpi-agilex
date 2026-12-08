"""Dual-mode tests for offline LoRA weight merging at inference load time (Issue #12 Feature 2).

- Lightweight CPU/NumPy tests run on any host (including macOS without JAX) and verify:
  1. Exact mathematical equivalence for all 4 `lora.Einsum` shapes (`qkv_einsum`, `q_einsum`,
     `kv_einsum`, `attn_vec_einsum`) and `lora.FeedForward` (`gating_einsum`, `linear`),
     including leading `nn.scan` layer axis `L`, multi-head `attn_vec_einsum` contraction,
     per-expert `_1` suffix scaling, non-unit `scaling_value`, and dtype preservation.
  2. Stripping of all `lora_a`/`lora_b` keys, immutability of input params, preservation of
     non-LoRA weights, and validation of malformed LoRA param trees.
  3. `policy_config.create_trained_policy` wiring for `merge_lora=True` (default),
     `merge_lora=False`, partial LoRA, `Pi0FAST`-style single-variant configs, and non-LoRA configs.
- Real JAX/Flax differential oracle tests run automatically whenever JAX & Flax are installed,
  comparing `gemma.Module` with LoRA vs merged non-LoRA `gemma.Module` end-to-end.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LORA_PATH = REPO_ROOT / "src" / "openpi" / "models" / "lora.py"
POLICY_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "policies" / "policy_config.py"


def _load_module_from_path(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _install_lora_stubs(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Installs minimal JAX/Flax/openpi stubs and loads real `src/openpi/models/lora.py`."""
    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.einsum = np.einsum
    jnp_mod.dot = np.dot
    jnp_mod.sum = np.sum
    jnp_mod.float32 = np.float32
    jnp_mod.float16 = np.float16
    jnp_mod.bfloat16 = np.float16  # stand-in for stub tests

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = jnp_mod

    nn_init = types.SimpleNamespace(
        zeros=lambda *a, **kw: None,
        normal=lambda stddev=0.01: (lambda *a, **kw: None),
        lecun_normal=lambda **kw: (lambda *a, **kw: None),
    )

    class _DummyModule:
        pass

    nn_mod = types.ModuleType("flax.linen")
    nn_mod.Module = _DummyModule
    nn_mod.compact = lambda fn: fn
    nn_mod.initializers = types.SimpleNamespace(
        Initializer=Any,
        zeros=nn_init.zeros,
        normal=nn_init.normal,
        lecun_normal=nn_init.lecun_normal,
    )
    nn_mod.gelu = lambda x: 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))

    struct_mod = types.ModuleType("flax.struct")
    struct_mod.dataclass = dataclasses.dataclass

    flax_mod = types.ModuleType("flax")
    flax_mod.linen = nn_mod
    flax_mod.struct = struct_mod

    at_mod = types.ModuleType("openpi.shared.array_typing")
    at_mod.Array = Any

    openpi_pkg = types.ModuleType("openpi")
    openpi_pkg.__path__ = []
    models_pkg = types.ModuleType("openpi.models")
    models_pkg.__path__ = []
    shared_pkg = types.ModuleType("openpi.shared")
    shared_pkg.__path__ = []

    for mod_name, mod_obj in (
        ("jax", jax_mod),
        ("jax.numpy", jnp_mod),
        ("flax", flax_mod),
        ("flax.linen", nn_mod),
        ("flax.struct", struct_mod),
        ("openpi", openpi_pkg),
        ("openpi.models", models_pkg),
        ("openpi.shared", shared_pkg),
        ("openpi.shared.array_typing", at_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    lora_mod = _load_module_from_path("openpi.models.lora", LORA_PATH, monkeypatch)
    models_pkg.lora = lora_mod
    return lora_mod


def _np_einsum(eqn: str, *operands: np.ndarray) -> np.ndarray:
    """Runs `np.einsum`, translating JAX-only digit axis labels (e.g. '2', '3') to letters."""
    translated = eqn.replace("2", "p").replace("3", "q")
    return np.einsum(translated, *operands)


def _ref_lora_einsum_forward(
    lora_mod: types.ModuleType,
    eqn: str,
    x: np.ndarray,
    w: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """Exact NumPy replica of `lora.Einsum.__call__` using the real `_make_lora_eqns`."""
    dummy = types.SimpleNamespace(lora_config=lora_mod.LoRAConfig(rank=w_a.shape[-1], alpha=scale * w_a.shape[-1]))
    eqn_a, eqn_b = lora_mod.Einsum._make_lora_eqns(dummy, eqn)  # noqa: SLF001
    dtype = x.dtype
    base = _np_einsum(eqn, x, w.astype(dtype))
    lora_mid = _np_einsum(eqn_a, x, w_a.astype(dtype))
    lora_out = _np_einsum(eqn_b, lora_mid, w_b.astype(dtype))
    return base + lora_out * scale


def _ref_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def _ref_lora_ffn_forward(
    x: np.ndarray,
    w_gating: np.ndarray,
    w_gating_a: np.ndarray,
    w_gating_b: np.ndarray,
    w_linear: np.ndarray,
    w_linear_a: np.ndarray,
    w_linear_b: np.ndarray,
) -> np.ndarray:
    """Exact NumPy replica of `lora.FeedForward.__call__`."""
    dtype = x.dtype

    def _dot(inp: np.ndarray, w: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.dot(inp, w.astype(dtype)) + np.dot(np.dot(inp, a.astype(dtype)), b.astype(dtype))

    ff_gate = _dot(x, w_gating[0], w_gating_a[0], w_gating_b[0])
    ff1 = _dot(x, w_gating[1], w_gating_a[1], w_gating_b[1])
    activations = _ref_gelu(ff_gate) * ff1
    return _dot(activations, w_linear, w_linear_a, w_linear_b)


def _ref_merged_ffn_forward(x: np.ndarray, w_gating: np.ndarray, w_linear: np.ndarray) -> np.ndarray:
    """Exact NumPy replica of non-LoRA `gemma.FeedForward.__call__`."""
    dtype = x.dtype
    ff_gate = np.dot(x, w_gating[0].astype(dtype))
    ff1 = np.dot(x, w_gating[1].astype(dtype))
    activations = _ref_gelu(ff_gate) * ff1
    return np.dot(activations, w_linear.astype(dtype))


def _collect_keys(tree: Any, prefix: str = "") -> list[str]:
    keys: list[str] = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            full = f"{prefix}/{k}" if prefix else str(k)
            keys.append(full)
            keys.extend(_collect_keys(v, full))
    return keys


# ---------------------------------------------------------------------------
# 1. CPU / NumPy unit tests for lora.py helpers
# ---------------------------------------------------------------------------


def test_variant_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    lora_mod = _install_lora_stubs(monkeypatch)

    assert lora_mod.is_lora_variant("gemma_2b_lora") is True
    assert lora_mod.is_lora_variant("gemma_300m_lora") is True
    assert lora_mod.is_lora_variant("gemma_2b") is False
    assert lora_mod.is_lora_variant("gemma_300m") is False
    assert lora_mod.is_lora_variant("dummy") is False
    assert lora_mod.is_lora_variant(None) is False

    assert lora_mod.unlora_variant("gemma_2b_lora") == "gemma_2b"
    assert lora_mod.unlora_variant("gemma_300m_lora") == "gemma_300m"
    assert lora_mod.unlora_variant("gemma_2b") == "gemma_2b"
    assert lora_mod.unlora_variant("dummy") == "dummy"


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_merge_all_four_einsum_shapes_with_scan_axis(monkeypatch: pytest.MonkeyPatch, dtype: np.dtype) -> None:
    lora_mod = _install_lora_stubs(monkeypatch)
    rng = np.random.default_rng(42)

    layers, batch, seq, num_heads, num_kv_heads, width, head_dim, rank = 3, 2, 5, 8, 2, 16, 6, 4
    scale = 1.0

    def _rand(shape: tuple[int, ...], std: float = 0.2) -> np.ndarray:
        return rng.normal(scale=std, size=shape).astype(dtype)

    params = {
        "PaliGemma": {
            "llm": {
                "layers": {
                    "attn": {
                        "qkv_einsum": {
                            "w": _rand((layers, 3, num_heads, width, head_dim)),
                            "lora_a": _rand((layers, 3, num_heads, width, rank)),
                            "lora_b": _rand((layers, 3, num_heads, rank, head_dim)),
                        },
                        "q_einsum": {
                            "w": _rand((layers, num_heads, width, head_dim)),
                            "lora_a": _rand((layers, num_heads, width, rank)),
                            "lora_b": _rand((layers, num_heads, rank, head_dim)),
                        },
                        "kv_einsum": {
                            "w": _rand((layers, 2, num_kv_heads, width, head_dim)),
                            "lora_a": _rand((layers, 2, num_kv_heads, width, rank)),
                            "lora_b": _rand((layers, 2, num_kv_heads, rank, head_dim)),
                        },
                        "attn_vec_einsum": {
                            "w": _rand((layers, num_heads, head_dim, width)),
                            "lora_a": _rand((layers, num_heads, head_dim, rank)),
                            "lora_b": _rand((layers, num_heads, rank, width)),
                        },
                    }
                }
            }
        }
    }

    merged = lora_mod.merge_lora_params(params, paligemma_variant="gemma_2b_lora")
    merged_attn = merged["PaliGemma"]["llm"]["layers"]["attn"]
    orig_attn = params["PaliGemma"]["llm"]["layers"]["attn"]

    # Verify LoRA keys stripped and dtype/shape preserved.
    for name in ("qkv_einsum", "q_einsum", "kv_einsum", "attn_vec_einsum"):
        assert set(merged_attn[name].keys()) == {"w"}
        assert merged_attn[name]["w"].dtype == dtype
        assert merged_attn[name]["w"].shape == orig_attn[name]["w"].shape
        # Input params must not be mutated.
        assert "lora_a" in orig_attn[name]
        assert "lora_b" in orig_attn[name]

    x_seq = _rand((batch, seq, width))
    x_attn_out = _rand((batch, seq, num_heads, head_dim))
    atol = 1e-5 if dtype == np.float32 else 2e-2
    rtol = 1e-5 if dtype == np.float32 else 2e-2

    cases = [
        ("qkv_einsum", "BSD,3KDH->3BSKH", x_seq),
        ("q_einsum", "BTD,NDH->BTNH", x_seq),
        ("kv_einsum", "BSD,2KDH->2BSKH", x_seq),
        ("attn_vec_einsum", "BTNH,NHD->BTD", x_attn_out),
    ]
    for name, eqn, inp in cases:
        for layer_idx in range(layers):
            ref_out = _ref_lora_einsum_forward(
                lora_mod,
                eqn,
                inp,
                orig_attn[name]["w"][layer_idx],
                orig_attn[name]["lora_a"][layer_idx],
                orig_attn[name]["lora_b"][layer_idx],
                scale=scale,
            )
            merged_out = _np_einsum(eqn, inp, merged_attn[name]["w"][layer_idx].astype(dtype))
            np.testing.assert_allclose(merged_out, ref_out, rtol=rtol, atol=atol)


def test_merge_feedforward_with_scan_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    lora_mod = _install_lora_stubs(monkeypatch)
    rng = np.random.default_rng(7)

    layers, batch, seq, width, mlp_dim, rank = 3, 2, 4, 16, 32, 4
    params = {
        "layers": {
            "mlp": {
                "gating_einsum": rng.normal(scale=0.1, size=(layers, 2, width, mlp_dim)).astype(np.float32),
                "gating_einsum_lora_a": rng.normal(scale=0.1, size=(layers, 2, width, rank)).astype(np.float32),
                "gating_einsum_lora_b": rng.normal(scale=0.1, size=(layers, 2, rank, mlp_dim)).astype(np.float32),
                "linear": rng.normal(scale=0.1, size=(layers, mlp_dim, width)).astype(np.float32),
                "linear_lora_a": rng.normal(scale=0.1, size=(layers, mlp_dim, rank)).astype(np.float32),
                "linear_lora_b": rng.normal(scale=0.1, size=(layers, rank, width)).astype(np.float32),
            }
        }
    }

    merged = lora_mod.merge_lora_params(params, paligemma_variant="gemma_2b_lora")
    assert set(merged["layers"]["mlp"].keys()) == {"gating_einsum", "linear"}
    assert merged["layers"]["mlp"]["gating_einsum"].shape == (layers, 2, width, mlp_dim)
    assert merged["layers"]["mlp"]["linear"].shape == (layers, mlp_dim, width)

    x = rng.normal(scale=0.5, size=(batch, seq, width)).astype(np.float32)
    orig_mlp = params["layers"]["mlp"]
    merged_mlp = merged["layers"]["mlp"]
    for layer_idx in range(layers):
        ref_out = _ref_lora_ffn_forward(
            x,
            orig_mlp["gating_einsum"][layer_idx],
            orig_mlp["gating_einsum_lora_a"][layer_idx],
            orig_mlp["gating_einsum_lora_b"][layer_idx],
            orig_mlp["linear"][layer_idx],
            orig_mlp["linear_lora_a"][layer_idx],
            orig_mlp["linear_lora_b"][layer_idx],
        )
        merged_out = _ref_merged_ffn_forward(
            x,
            merged_mlp["gating_einsum"][layer_idx],
            merged_mlp["linear"][layer_idx],
        )
        np.testing.assert_allclose(merged_out, ref_out, rtol=1e-5, atol=1e-5)


def test_merge_per_expert_non_unit_scaling_and_untouched_params(monkeypatch: pytest.MonkeyPatch) -> None:
    lora_mod = _install_lora_stubs(monkeypatch)
    rng = np.random.default_rng(123)

    layers, batch, seq, num_heads, width, head_dim, rank = 2, 2, 3, 4, 12, 5, 3
    scale_expert0 = 2.5
    scale_expert1 = 0.25

    untouched_embed = rng.normal(size=(10, width)).astype(np.float32)
    untouched_norm = rng.normal(size=(layers, width)).astype(np.float32)

    params = {
        "PaliGemma": {
            "img": {"kernel": untouched_embed},
            "llm": {
                "embedder": {"input_embedding": untouched_embed},
                "layers": {
                    "pre_attention_norm": {"scale": untouched_norm},
                    "attn": {
                        "q_einsum": {
                            "w": rng.normal(scale=0.1, size=(layers, num_heads, width, head_dim)).astype(np.float32),
                            "lora_a": rng.normal(scale=0.1, size=(layers, num_heads, width, rank)).astype(np.float32),
                            "lora_b": rng.normal(scale=0.1, size=(layers, num_heads, rank, head_dim)).astype(np.float32),
                        },
                        "q_einsum_1": {
                            "w": rng.normal(scale=0.1, size=(layers, num_heads, width, head_dim)).astype(np.float32),
                            "lora_a": rng.normal(scale=0.1, size=(layers, num_heads, width, rank)).astype(np.float32),
                            "lora_b": rng.normal(scale=0.1, size=(layers, num_heads, rank, head_dim)).astype(np.float32),
                        },
                        "attn_vec_einsum": {
                            "w": rng.normal(scale=0.1, size=(layers, num_heads, head_dim, width)).astype(np.float32),
                            "lora_a": rng.normal(scale=0.1, size=(layers, num_heads, head_dim, rank)).astype(np.float32),
                            "lora_b": rng.normal(scale=0.1, size=(layers, num_heads, rank, width)).astype(np.float32),
                        },
                        "attn_vec_einsum_1": {
                            "w": rng.normal(scale=0.1, size=(layers, num_heads, head_dim, width)).astype(np.float32),
                            "lora_a": rng.normal(scale=0.1, size=(layers, num_heads, head_dim, rank)).astype(np.float32),
                            "lora_b": rng.normal(scale=0.1, size=(layers, num_heads, rank, width)).astype(np.float32),
                        },
                    },
                    "mlp_1": {
                        "gating_einsum": rng.normal(scale=0.1, size=(layers, 2, width, 16)).astype(np.float32),
                        "gating_einsum_lora_a": rng.normal(scale=0.1, size=(layers, 2, width, rank)).astype(np.float32),
                        "gating_einsum_lora_b": rng.normal(scale=0.1, size=(layers, 2, rank, 16)).astype(np.float32),
                        "linear": rng.normal(scale=0.1, size=(layers, 16, width)).astype(np.float32),
                        "linear_lora_a": rng.normal(scale=0.1, size=(layers, 16, rank)).astype(np.float32),
                        "linear_lora_b": rng.normal(scale=0.1, size=(layers, rank, width)).astype(np.float32),
                    },
                },
            },
        }
    }

    merged = lora_mod.merge_lora_params(
        params,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        attn_scales={0: scale_expert0, 1: scale_expert1},
    )

    # No LoRA keys remain anywhere in merged tree.
    all_keys = _collect_keys(merged)
    assert not any("lora" in k for k in all_keys), f"Unexpected LoRA keys left: {all_keys}"

    # Non-LoRA leaves are untouched (same object reference).
    assert merged["PaliGemma"]["img"]["kernel"] is untouched_embed
    assert merged["PaliGemma"]["llm"]["embedder"]["input_embedding"] is untouched_embed
    assert merged["PaliGemma"]["llm"]["layers"]["pre_attention_norm"]["scale"] is untouched_norm

    x_seq = rng.normal(size=(batch, seq, width)).astype(np.float32)
    x_vec = rng.normal(size=(batch, seq, num_heads, head_dim)).astype(np.float32)
    orig_attn = params["PaliGemma"]["llm"]["layers"]["attn"]
    merged_attn = merged["PaliGemma"]["llm"]["layers"]["attn"]

    for name, eqn, inp, scale in (
        ("q_einsum", "BTD,NDH->BTNH", x_seq, scale_expert0),
        ("q_einsum_1", "BTD,NDH->BTNH", x_seq, scale_expert1),
        ("attn_vec_einsum", "BTNH,NHD->BTD", x_vec, scale_expert0),
        ("attn_vec_einsum_1", "BTNH,NHD->BTD", x_vec, scale_expert1),
    ):
        for layer_idx in range(layers):
            ref = _ref_lora_einsum_forward(
                lora_mod,
                eqn,
                inp,
                orig_attn[name]["w"][layer_idx],
                orig_attn[name]["lora_a"][layer_idx],
                orig_attn[name]["lora_b"][layer_idx],
                scale=scale,
            )
            got = np.einsum(eqn, inp, merged_attn[name]["w"][layer_idx])
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_merge_malformed_lora_dict_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    lora_mod = _install_lora_stubs(monkeypatch)
    arr = np.zeros((2, 4, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Malformed Einsum LoRA"):
        lora_mod.merge_lora_params({"q_einsum": {"w": arr, "lora_a": arr}})

    with pytest.raises(ValueError, match="Malformed FeedForward LoRA"):
        lora_mod.merge_lora_params({"mlp": {"linear": arr, "linear_lora_a": arr}})


# ---------------------------------------------------------------------------
# 2. policy_config.create_trained_policy wiring tests (with stubs)
# ---------------------------------------------------------------------------


def _install_policy_config_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    restored_params: dict[str, Any],
) -> tuple[types.ModuleType, dict[str, Any]]:
    """Installs stubs for `policy_config.py` using the real `lora.py`."""
    lora_mod = _install_lora_stubs(monkeypatch)
    recorded: dict[str, Any] = {"loaded_config": None, "loaded_params": None}

    model_mod = types.ModuleType("openpi.models.model")
    model_mod.restore_params = lambda path, dtype=None: restored_params

    class _FakePolicy:
        def __init__(self, model, **kwargs):
            self.model = model
            self.kwargs = kwargs

    policy_mod = types.ModuleType("openpi.policies.policy")
    policy_mod.Policy = _FakePolicy

    download_mod = types.ModuleType("openpi.shared.download")
    download_mod.maybe_download = Path

    checkpoints_mod = types.ModuleType("openpi.training.checkpoints")
    checkpoints_mod.load_norm_stats = lambda assets_dir, asset_id: {"state": "fake_norm"}

    config_mod = types.ModuleType("openpi.training.config")
    config_mod.TrainConfig = Any

    class _Group:
        def __init__(self, inputs=(), outputs=()):
            self.inputs = list(inputs)
            self.outputs = list(outputs)

    transforms_mod = types.ModuleType("openpi.transforms")
    transforms_mod.Group = _Group
    transforms_mod.NormStats = Any
    transforms_mod.InjectDefaultPrompt = lambda prompt: ("inject_prompt", prompt)
    transforms_mod.Normalize = lambda stats, use_quantiles=False: ("norm", stats)
    transforms_mod.Unnormalize = lambda stats, use_quantiles=False, strict=False: ("unnorm", stats)

    policies_pkg = types.ModuleType("openpi.policies")
    policies_pkg.__path__ = []
    training_pkg = types.ModuleType("openpi.training")
    training_pkg.__path__ = []

    for name, mod in (
        ("openpi.models.model", model_mod),
        ("openpi.policies", policies_pkg),
        ("openpi.policies.policy", policy_mod),
        ("openpi.shared.download", download_mod),
        ("openpi.training", training_pkg),
        ("openpi.training.checkpoints", checkpoints_mod),
        ("openpi.training.config", config_mod),
        ("openpi.transforms", transforms_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    policy_config_mod = _load_module_from_path("openpi.policies.policy_config", POLICY_CONFIG_PATH, monkeypatch)
    recorded["lora_mod"] = lora_mod
    return policy_config_mod, recorded


def _make_fake_train_config(model_cfg: Any) -> Any:
    data_cfg = types.SimpleNamespace(
        asset_id="test_asset",
        use_quantile_norm=False,
        data_transforms=types.SimpleNamespace(inputs=[], outputs=[]),
        model_transforms=types.SimpleNamespace(inputs=[], outputs=[]),
    )
    return types.SimpleNamespace(
        model=model_cfg,
        assets_dirs="unused",
        data=types.SimpleNamespace(create=lambda dirs, m: data_cfg),
        policy_metadata={},
    )


def _sample_lora_params() -> dict[str, Any]:
    return {
        "PaliGemma": {
            "llm": {
                "layers": {
                    "attn": {
                        "q_einsum": {
                            "w": np.ones((2, 4, 8, 4), dtype=np.float32),
                            "lora_a": np.ones((2, 4, 8, 2), dtype=np.float32),
                            "lora_b": np.ones((2, 4, 2, 4), dtype=np.float32),
                        }
                    }
                }
            }
        }
    }


def test_create_trained_policy_merges_lora_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    restored = _sample_lora_params()
    policy_config_mod, recorded = _install_policy_config_stubs(monkeypatch, restored_params=restored)

    @dataclasses.dataclass(frozen=True)
    class _FakePi0Config:
        paligemma_variant: str = "gemma_2b_lora"
        action_expert_variant: str = "gemma_300m_lora"

        def load(self, params: dict[str, Any]):
            recorded["loaded_config"] = self
            recorded["loaded_params"] = params
            return "loaded_model"

    train_cfg = _make_fake_train_config(_FakePi0Config())
    with caplog.at_level(logging.INFO):
        policy = policy_config_mod.create_trained_policy(train_cfg, tmp_path)

    assert policy.model == "loaded_model"
    assert recorded["loaded_config"].paligemma_variant == "gemma_2b"
    assert recorded["loaded_config"].action_expert_variant == "gemma_300m"
    loaded_q = recorded["loaded_params"]["PaliGemma"]["llm"]["layers"]["attn"]["q_einsum"]
    assert set(loaded_q.keys()) == {"w"}
    # w=1, lora_a=1 (rank=2), lora_b=1 -> delta=2 -> merged=3.
    np.testing.assert_allclose(loaded_q["w"], np.full((2, 4, 8, 4), 3.0, dtype=np.float32))
    assert any("Merged LoRA weights" in rec.message for rec in caplog.records)


def test_create_trained_policy_skips_merge_when_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    restored = _sample_lora_params()
    policy_config_mod, recorded = _install_policy_config_stubs(monkeypatch, restored_params=restored)

    @dataclasses.dataclass(frozen=True)
    class _FakePi0Config:
        paligemma_variant: str = "gemma_2b_lora"
        action_expert_variant: str = "gemma_300m_lora"

        def load(self, params: dict[str, Any]):
            recorded["loaded_config"] = self
            recorded["loaded_params"] = params
            return "loaded_model"

    train_cfg = _make_fake_train_config(_FakePi0Config())
    policy_config_mod.create_trained_policy(train_cfg, tmp_path, merge_lora=False)

    assert recorded["loaded_config"].paligemma_variant == "gemma_2b_lora"
    assert recorded["loaded_config"].action_expert_variant == "gemma_300m_lora"
    loaded_q = recorded["loaded_params"]["PaliGemma"]["llm"]["layers"]["attn"]["q_einsum"]
    assert {"w", "lora_a", "lora_b"} == set(loaded_q.keys())


def test_create_trained_policy_partial_lora_and_pi0_fast_and_non_lora(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    restored = _sample_lora_params()
    policy_config_mod, recorded = _install_policy_config_stubs(monkeypatch, restored_params=restored)

    # 1. Partial LoRA (only paligemma_variant is LoRA).
    @dataclasses.dataclass(frozen=True)
    class _PartialPi0Config:
        paligemma_variant: str = "gemma_2b_lora"
        action_expert_variant: str = "gemma_300m"

        def load(self, params: dict[str, Any]):
            recorded["loaded_config"] = self
            recorded["loaded_params"] = params
            return "loaded_partial"

    policy_config_mod.create_trained_policy(_make_fake_train_config(_PartialPi0Config()), tmp_path)
    assert recorded["loaded_config"].paligemma_variant == "gemma_2b"
    assert recorded["loaded_config"].action_expert_variant == "gemma_300m"

    # 2. Pi0FAST-style config (no action_expert_variant attribute).
    @dataclasses.dataclass(frozen=True)
    class _FakePi0FastConfig:
        paligemma_variant: str = "gemma_2b_lora"

        def load(self, params: dict[str, Any]):
            recorded["loaded_config"] = self
            recorded["loaded_params"] = params
            return "loaded_fast"

    policy_config_mod.create_trained_policy(_make_fake_train_config(_FakePi0FastConfig()), tmp_path)
    assert recorded["loaded_config"].paligemma_variant == "gemma_2b"

    # 3. Non-LoRA config leaves config and params untouched.
    non_lora_params = {"PaliGemma": {"llm": {"layers": {"attn": {"q_einsum": {"w": np.ones((2, 4))}}}}}}
    policy_config_mod, recorded = _install_policy_config_stubs(monkeypatch, restored_params=non_lora_params)

    @dataclasses.dataclass(frozen=True)
    class _NonLoraConfig:
        paligemma_variant: str = "gemma_2b"
        action_expert_variant: str = "gemma_300m"

        def load(self, params: dict[str, Any]):
            recorded["loaded_config"] = self
            recorded["loaded_params"] = params
            return "loaded_base"

    base_cfg = _NonLoraConfig()
    policy_config_mod.create_trained_policy(_make_fake_train_config(base_cfg), tmp_path)
    assert recorded["loaded_config"] is base_cfg
    assert recorded["loaded_params"] is non_lora_params


# ---------------------------------------------------------------------------
# 3. Real JAX/Flax end-to-end differential oracle tests
# ---------------------------------------------------------------------------


def _has_real_jax_and_flax() -> bool:
    try:
        import flax.linen  # noqa: F401, PLC0415
        import jax  # noqa: F401, PLC0415
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _has_real_jax_and_flax(), reason="Requires real JAX and Flax")
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "embed_dtype"),
    [
        (4, 1, "float32"),  # GQA: exercises q_einsum, kv_einsum, attn_vec_einsum, mlp
        (4, 4, "float32"),  # MHA: exercises qkv_einsum, attn_vec_einsum, mlp
        (4, 1, "bfloat16"),  # bf16 inference path matching production Pi0
    ],
)
def test_real_jax_gemma_module_lora_merge_equivalence(
    num_heads: int,
    num_kv_heads: int,
    embed_dtype: str,
) -> None:
    import flax.linen as nn  # noqa: PLC0415
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    import openpi.models.gemma as gemma  # noqa: PLC0415
    import openpi.models.lora as lora  # noqa: PLC0415

    attn_lora_0 = lora.LoRAConfig(rank=4, alpha=8.0, init_fn=jax.nn.initializers.normal(stddev=0.05))
    ffn_lora_0 = lora.LoRAConfig(rank=4, alpha=4.0, init_fn=jax.nn.initializers.normal(stddev=0.05))
    attn_lora_1 = lora.LoRAConfig(rank=4, alpha=2.0, init_fn=jax.nn.initializers.normal(stddev=0.05))
    ffn_lora_1 = lora.LoRAConfig(rank=4, alpha=4.0, init_fn=jax.nn.initializers.normal(stddev=0.05))

    cfg0_lora = gemma.Config(
        width=32,
        depth=2,
        mlp_dim=64,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=8,
        lora_configs={"attn": attn_lora_0, "ffn": ffn_lora_0},
    )
    cfg1_lora = gemma.Config(
        width=16,
        depth=2,
        mlp_dim=32,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=8,
        lora_configs={"attn": attn_lora_1, "ffn": ffn_lora_1},
    )
    cfg0_base = dataclasses.replace(cfg0_lora, lora_configs={})
    cfg1_base = dataclasses.replace(cfg1_lora, lora_configs={})

    mod_lora = gemma.Module(configs=[cfg0_lora, cfg1_lora], embed_dtype=embed_dtype)
    mod_base = gemma.Module(configs=[cfg0_base, cfg1_base], embed_dtype=embed_dtype)

    key = jax.random.key(0)
    # gemma.Module defines its own `init(self, use_adarms)` method shadowing flax.linen.Module.init.
    variables_lora = nn.Module.init(mod_lora, key, method=gemma.Module.init, use_adarms=[False, False])
    params_lora = jax.tree.map(lambda x: x.astype(jnp.dtype(embed_dtype)), variables_lora["params"])

    merged_params = lora.merge_lora_params(
        params_lora,
        attn_scales={0: attn_lora_0.scaling_value, 1: attn_lora_1.scaling_value},
    )
    assert not any("lora" in k for k in _collect_keys(merged_params))

    k1, k2 = jax.random.split(jax.random.key(1))
    b, t0, t1 = 2, 4, 3
    x0 = jax.random.normal(k1, (b, t0, cfg0_lora.width), dtype=jnp.dtype(embed_dtype)) * 0.2
    x1 = jax.random.normal(k2, (b, t1, cfg1_lora.width), dtype=jnp.dtype(embed_dtype)) * 0.2
    positions = jnp.broadcast_to(jnp.arange(t0 + t1, dtype=jnp.int32)[None, :], (b, t0 + t1))
    mask = jnp.ones((b, t0 + t1, t0 + t1), dtype=jnp.bool_)

    with jax.default_matmul_precision("highest"):
        out_lora, kv_lora = mod_lora.apply({"params": params_lora}, [x0, x1], positions, mask)
        out_base, kv_base = mod_base.apply({"params": merged_params}, [x0, x1], positions, mask)

    atol = 1e-4 if embed_dtype == "float32" else 8e-2
    rtol = 1e-4 if embed_dtype == "float32" else 5e-2
    for y_lora, y_base in zip(out_lora, out_base, strict=True):
        np.testing.assert_allclose(np.asarray(y_base, dtype=np.float32), np.asarray(y_lora, dtype=np.float32), rtol=rtol, atol=atol)
    for c_lora, c_base in zip(kv_lora, kv_base, strict=True):
        np.testing.assert_allclose(np.asarray(c_base, dtype=np.float32), np.asarray(c_lora, dtype=np.float32), rtol=rtol, atol=atol)
