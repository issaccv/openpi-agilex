from collections.abc import Mapping
import math
import re
from typing import Any

import flax.linen as nn
import flax.struct as struct
import jax
import jax.numpy as jnp
import numpy as np

import openpi.shared.array_typing as at


@struct.dataclass
class LoRAConfig:
    """Configuration for LoRA."""

    # LoRA rank.
    rank: int
    # LoRA scaling factor.
    alpha: float = 1.0
    # Initialization function for LoRA parameters.
    init_fn: nn.initializers.Initializer = nn.initializers.normal(stddev=0.01)
    # Enable rank-stabilized LoRA: https://arxiv.org/pdf/2312.03732
    rslora: bool = False
    # Axes in the weight to apply LoRA to. Should typically be the last two axes.
    axes: tuple[int, int] = (-2, -1)
    # Axis label which is used by LoRA in einsum equations. Must not be present in the original equation.
    label: str = "L"

    @property
    def scaling_value(self) -> float:
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


class Einsum(nn.Module):
    """Einsum with LoRA support. Can be used as a drop-in replacement for the Gemma Einsum."""

    # Shape of the weight.
    shape: tuple[int, ...]
    # Initialization function for the weight.
    init_fn: nn.initializers.Initializer = nn.initializers.zeros
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        self.w = self.param("w", self.init_fn, self.shape)

        if config := self.lora_config:
            # Setup LoRA parameters.
            shape_a, shape_b = list(self.shape), list(self.shape)
            shape_a[config.axes[1]] = config.rank
            shape_b[config.axes[0]] = config.rank
            self.w_a = self.param("lora_a", config.init_fn, shape_a)
            self.w_b = self.param("lora_b", config.init_fn, shape_b)

    @nn.compact
    def __call__(self, eqn: str, x):
        dtype = x.dtype  # original dtype, could be half-precision
        result = jnp.einsum(eqn, x, self.w.astype(dtype))

        if config := self.lora_config:
            eqn_a, eqn_b = self._make_lora_eqns(eqn)
            lora = jnp.einsum(eqn_a, x, self.w_a.astype(dtype))
            lora = jnp.einsum(eqn_b, lora, self.w_b.astype(dtype))
            result = result + lora * config.scaling_value

        return result

    def _make_lora_eqns(self, eqn: str) -> tuple[str, str]:
        if "L" in eqn:
            raise ValueError(f"L already in eqn: {eqn}")
        if not (m := re.match("(.*),(.*)->(.*)", eqn)):
            raise ValueError(f"Unsupported einsum eqn: {eqn}")
        lhs, rhs, out = m.groups()

        assert self.lora_config is not None
        a_label, b_label = (rhs[x] for x in self.lora_config.axes)
        label = self.lora_config.label

        a_rhs = rhs.replace(b_label, label)
        a_out = out.replace(b_label, label)
        eqn_a = f"{lhs},{a_rhs}->{a_out}"

        b_rhs = rhs.replace(a_label, label)
        eqn_b = f"{a_out},{b_rhs}->{out}"

        return eqn_a, eqn_b


class FeedForward(nn.Module):
    """Feed forward module."""

    features: int
    hidden_dim: int
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        self.w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        )
        self.w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        )
        self.w_gating_lora = None
        self.w_linear_lora = None
        if self.lora_config:
            # Setup LoRA parameters.
            # TODO: follow up with a simplified init_fn api.
            self.w_gating_lora = (
                self.param("gating_einsum_lora_a", self.lora_config.init_fn, (2, self.features, self.lora_config.rank)),
                self.param(
                    "gating_einsum_lora_b", self.lora_config.init_fn, (2, self.lora_config.rank, self.hidden_dim)
                ),
            )
            self.w_linear_lora = (
                self.param("linear_lora_a", self.lora_config.init_fn, (self.hidden_dim, self.lora_config.rank)),
                self.param("linear_lora_b", self.lora_config.init_fn, (self.lora_config.rank, self.features)),
            )

    @nn.compact
    def __call__(self, x):
        dtype = x.dtype  # original dtype, could be half-precision
        ff_gate = self._dot(
            x,
            self.w_gating[0],
            None if self.w_gating_lora is None else (self.w_gating_lora[0][0], self.w_gating_lora[1][0]),
        )
        gate_value = nn.gelu(ff_gate)

        ff1 = self._dot(
            x,
            self.w_gating[1],
            None if self.w_gating_lora is None else (self.w_gating_lora[0][1], self.w_gating_lora[1][1]),
        )
        activations = gate_value * ff1

        outputs = self._dot(activations, self.w_linear, self.w_linear_lora)
        assert outputs.dtype == dtype
        return outputs

    def _dot(self, x: at.Array, w: at.Array, lora_weights: tuple[at.Array, at.Array] | None) -> at.Array:
        base = jnp.dot(x, w.astype(x.dtype))
        if lora_weights is None:
            return base
        return base + jnp.dot(jnp.dot(x, lora_weights[0].astype(x.dtype)), lora_weights[1].astype(x.dtype))


_EXPERT_SUFFIX_RE = re.compile(r"^(.*)_(\d+)$")
_KNOWN_VARIANT_ATTN_SCALES: dict[str, float] = {
    "gemma_2b_lora": 1.0,  # rank=16, alpha=16.0
    "gemma_300m_lora": 1.0,  # rank=32, alpha=32.0
}


def is_lora_variant(variant: str | None) -> bool:
    """Returns True if the given Gemma variant name uses LoRA adapters."""
    return bool(variant and "lora" in variant)


def unlora_variant(variant: str) -> str:
    """Maps a LoRA Gemma variant name to its base non-LoRA counterpart."""
    if variant.endswith("_lora"):
        return variant[: -len("_lora")]
    return variant


def _split_expert_key(key: str) -> tuple[str, int]:
    """Splits a Gemma expert-suffixed module key into (base_name, expert_index)."""
    if m := _EXPERT_SUFFIX_RE.match(key):
        return m.group(1), int(m.group(2))
    return key, 0


def _resolve_attn_scale(variant: str | None) -> float:
    """Resolves the attention LoRA scaling_value for a Gemma variant."""
    if not is_lora_variant(variant):
        return 1.0
    assert variant is not None
    try:
        import openpi.models.gemma as _gemma  # noqa: PLC0415

        cfg = _gemma.get_config(variant)
        attn_cfg = cfg.lora_configs.get("attn")
        return attn_cfg.scaling_value if attn_cfg is not None else 1.0
    except (ImportError, AttributeError):
        if variant in _KNOWN_VARIANT_ATTN_SCALES:
            return _KNOWN_VARIANT_ATTN_SCALES[variant]
        raise ValueError(f"Unable to resolve LoRA attention scaling_value for variant {variant!r}") from None


def _is_numpy_triplet(w: Any, w_a: Any, w_b: Any) -> bool:
    return isinstance(w, np.ndarray) and isinstance(w_a, np.ndarray) and isinstance(w_b, np.ndarray)


def _jnp_merge_einsum(subscripts: str, *operands: Any) -> Any:
    precision = getattr(getattr(getattr(jax, "lax", None), "Precision", None), "HIGHEST", None)
    if precision is not None:
        return jnp.einsum(subscripts, *operands, precision=precision)
    return jnp.einsum(subscripts, *operands)


def _merge_weight(w: Any, w_a: Any, w_b: Any, *, scale: float = 1.0) -> Any:
    """Merges LoRA factors (..., I, R) and (..., R, O) into base weight (..., I, O) in float32."""
    orig_dtype = w.dtype
    if _is_numpy_triplet(w, w_a, w_b):
        delta = np.einsum("...ir,...ro->...io", w_a.astype(np.float32), w_b.astype(np.float32))
        if scale != 1.0:
            delta = delta * scale
        return (w.astype(np.float32) + delta).astype(orig_dtype)
    delta = _jnp_merge_einsum("...ir,...ro->...io", w_a.astype(jnp.float32), w_b.astype(jnp.float32))
    if scale != 1.0:
        delta = delta * scale
    return (w.astype(jnp.float32) + delta).astype(orig_dtype)


def _merge_attn_vec_weight(w: Any, w_a: Any, w_b: Any, *, scale: float = 1.0) -> Any:
    """Merges LoRA factors for `attn_vec_einsum` ('BTNH,NHD->BTD') in float32.

    In `lora.Einsum._make_lora_eqns('BTNH,NHD->BTD')`:
      eqn_a = 'BTNH,NHL->BTL'  (contracts head axis N and head_dim axis H)
      eqn_b = 'BTL,NLD->BTD'   (sums head axis N over w_b)
    Therefore, the exact equivalent weight delta is:
      delta[..., n, h, d] = sum_r w_a[..., n, h, r] * (sum_{n'} w_b[..., n', r, d]) * scale.
    """
    orig_dtype = w.dtype
    if _is_numpy_triplet(w, w_a, w_b):
        w_b_sum = np.sum(w_b.astype(np.float32), axis=-3)
        delta = np.einsum("...nhr,...rd->...nhd", w_a.astype(np.float32), w_b_sum)
        if scale != 1.0:
            delta = delta * scale
        return (w.astype(np.float32) + delta).astype(orig_dtype)
    w_b_sum = jnp.sum(w_b.astype(jnp.float32), axis=-3)
    delta = _jnp_merge_einsum("...nhr,...rd->...nhd", w_a.astype(jnp.float32), w_b_sum)
    if scale != 1.0:
        delta = delta * scale
    return (w.astype(jnp.float32) + delta).astype(orig_dtype)


def merge_lora_params(
    params: Mapping[str, Any],
    paligemma_variant: str | None = None,
    action_expert_variant: str | None = None,
    *,
    attn_scales: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Offline-merges LoRA adapter weights into base weights and strips all LoRA keys.

    Computes all weight deltas in float32 and casts merged weights back to each base
    weight's original dtype. Does not mutate the input `params` mapping. Works with both
    `jax.Array` and `numpy.ndarray` leaves.

    Args:
        params: Nested parameter dict (e.g. from `restore_params` or `gemma.Module.init`).
        paligemma_variant: Variant name for expert 0 (e.g. `'gemma_2b_lora'`).
        action_expert_variant: Variant name for expert 1 (e.g. `'gemma_300m_lora'`).
        attn_scales: Optional explicit per-expert attention LoRA `scaling_value` overrides
            keyed by expert index (`0` for PaliGemma, `1` for action expert).

    Returns:
        A new nested dict with merged base weights and all `lora_a`/`lora_b` keys removed.
    """
    resolved_scales: dict[int, float] = {
        0: _resolve_attn_scale(paligemma_variant),
        1: _resolve_attn_scale(action_expert_variant),
    }
    if attn_scales is not None:
        resolved_scales.update(attn_scales)

    def _merge_tree(node: Mapping[str, Any], node_key: str) -> dict[str, Any]:
        # Case 1: lora.Einsum parameter dict ({'w', 'lora_a', 'lora_b'}).
        has_lora_a = "lora_a" in node
        has_lora_b = "lora_b" in node
        if has_lora_a or has_lora_b:
            if not (has_lora_a and has_lora_b and "w" in node):
                raise ValueError(
                    f"Malformed Einsum LoRA param dict at {node_key!r}: expected keys 'w', 'lora_a', 'lora_b', "
                    f"got {sorted(node.keys())}"
                )
            base_name, expert_idx = _split_expert_key(node_key)
            scale = resolved_scales.get(expert_idx, 1.0)
            if base_name == "attn_vec_einsum":
                merged_w = _merge_attn_vec_weight(node["w"], node["lora_a"], node["lora_b"], scale=scale)
            else:
                merged_w = _merge_weight(node["w"], node["lora_a"], node["lora_b"], scale=scale)
            out: dict[str, Any] = {"w": merged_w}
            for k, v in node.items():
                if k in ("w", "lora_a", "lora_b"):
                    continue
                out[k] = _merge_tree(v, k if isinstance(k, str) else "") if isinstance(v, Mapping) else v
            return out

        # Case 2: General dict, potentially containing lora.FeedForward pairs
        # (`<base>`, `<base>_lora_a`, `<base>_lora_b`).
        lora_bases: set[str] = set()
        for k in node:
            if isinstance(k, str) and k.endswith("_lora_a"):
                base = k[: -len("_lora_a")]
                if f"{base}_lora_b" not in node or base not in node:
                    raise ValueError(
                        f"Malformed FeedForward LoRA param dict at {node_key!r}: missing base or '_lora_b' for {k!r}"
                    )
                lora_bases.add(base)
            elif isinstance(k, str) and k.endswith("_lora_b"):
                base = k[: -len("_lora_b")]
                if f"{base}_lora_a" not in node or base not in node:
                    raise ValueError(
                        f"Malformed FeedForward LoRA param dict at {node_key!r}: missing base or '_lora_a' for {k!r}"
                    )
                lora_bases.add(base)

        out = {}
        for k, v in node.items():
            if isinstance(k, str) and k.endswith(("_lora_a", "_lora_b")):
                continue
            if isinstance(k, str) and k in lora_bases:
                # FeedForward._dot computes `base + (x @ lora_a) @ lora_b` without multiplying
                # by scaling_value; using scale=1.0 guarantees exact parity with lora.FeedForward.
                out[k] = _merge_weight(v, node[f"{k}_lora_a"], node[f"{k}_lora_b"], scale=1.0)
            elif isinstance(v, Mapping):
                out[k] = _merge_tree(v, k if isinstance(k, str) else "")
            else:
                out[k] = v
        return out

    return _merge_tree(params, "")
