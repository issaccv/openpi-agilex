"""Verification tests for Issue #11:
1. Micro-batch gradient accumulation (`grad_accum_steps`) in `src/openpi/training/config.py` and `scripts/train.py`
2. Configurable activation checkpointing (`remat_policy`) in `pi0_config.py`, `pi0.py`, `gemma.py`, and `siglip.py`
3. `pi05_aloha_a100_rtc` A100 40G config (`batch_size=16`, `grad_accum_steps=2`, `remat_policy="dots_with_no_batch_dims_saveable"`)

Follows the repo's dual-mode test pattern:
- Lightweight NumPy-backed stub tests run on any host (including macOS / CPU-only hosts without JAX).
- Full real-JAX/Flax forward + backward + `jax.lax.scan` tests run automatically whenever JAX & Flax are installed.
"""

from __future__ import annotations

import dataclasses
import functools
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
GEMMA_PATH = REPO_ROOT / "src" / "openpi" / "models" / "gemma.py"
SIGLIP_PATH = REPO_ROOT / "src" / "openpi" / "models" / "siglip.py"
TRAIN_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "training" / "config.py"
TRAIN_SCRIPT_PATH = REPO_ROOT / "scripts" / "train.py"


def _load_module_from_path(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _tree_map(fn, *trees):
    first = trees[0]
    if first is None:
        return None
    if isinstance(first, dict):
        return {k: _tree_map(fn, *(t[k] for t in trees)) for k in first}
    if isinstance(first, list):
        return [_tree_map(fn, *(t[i] for t in trees)) for i in range(len(first))]
    if isinstance(first, tuple):
        return tuple(_tree_map(fn, *(t[i] for t in trees)) for i in range(len(first)))
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        kwargs = {
            f.name: _tree_map(fn, *(getattr(t, f.name) for t in trees))
            for f in dataclasses.fields(first)
        }
        return type(first)(**kwargs)
    return fn(*trees)


def _tree_leaves(tree) -> list[Any]:
    leaves: list[Any] = []

    def _collect(x):
        leaves.append(x)
        return x

    _tree_map(_collect, tree)
    return leaves


def _make_checkpoint_policies_stub() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        nothing_saveable=lambda *a, **kw: "nothing_saveable",
        dots_with_no_batch_dims_saveable=lambda *a, **kw: "dots_with_no_batch_dims_saveable",
        everything_saveable=lambda *a, **kw: "everything_saveable",
        not_a_callable=123,
    )


# ---------------------------------------------------------------------------
# 1. Config Validation & `pi05_aloha_a100_rtc` Settings
# ---------------------------------------------------------------------------


def _install_config_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install lightweight stubs so `pi0_config.py` and `training/config.py` load cleanly."""
    etils_mod = types.ModuleType("etils")
    epath_mod = types.ModuleType("etils.epath")
    epath_mod.Path = Path
    etils_mod.epath = epath_mod

    jax_mod = types.ModuleType("jax")
    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.float32 = "float32"
    jnp_mod.int32 = "int32"
    jnp_mod.bool_ = "bool"
    jax_mod.numpy = jnp_mod
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: (tuple(shape), dtype)
    jax_mod.checkpoint_policies = _make_checkpoint_policies_stub()

    @dataclasses.dataclass(frozen=True)
    class _Nothing:
        pass

    flax_mod = types.ModuleType("flax")
    nnx_mod = types.ModuleType("flax.nnx")
    nnx_mod.filterlib = types.SimpleNamespace(Filter=Any)
    nnx_mod.Nothing = _Nothing
    nnx_mod.Not = lambda x: ("Not", x)
    nnx_mod.All = lambda *xs: ("All", xs)
    nnx_mod.Any = lambda *xs: ("Any", xs)
    nnx_mod.Rngs = lambda rng: rng
    flax_mod.nnx = nnx_mod

    class _Subscriptable:
        def __class_getitem__(cls, item):
            return item

    tyro_mod = types.ModuleType("tyro")
    tyro_mod.MISSING = object()
    tyro_mod.extras = types.SimpleNamespace(overridable_config_cli=lambda d: d)
    tyro_mod.conf = types.SimpleNamespace(Suppress=_Subscriptable)

    typing_ext_mod = types.ModuleType("typing_extensions")
    typing_ext_mod.override = lambda fn: fn

    openpi_mod = types.ModuleType("openpi")
    models_mod = types.ModuleType("openpi.models")
    policies_mod = types.ModuleType("openpi.policies")
    shared_mod = types.ModuleType("openpi.shared")
    training_mod = types.ModuleType("openpi.training")
    misc_mod = types.ModuleType("openpi.training.misc")

    model_mod = types.ModuleType("openpi.models.model")
    model_mod.IMAGE_RESOLUTION = (224, 224)
    model_mod.ModelType = types.SimpleNamespace(PI0="pi0", PI05="pi05", PI0_FAST="pi0_fast")
    model_mod.Actions = Any
    model_mod.Observation = types.SimpleNamespace

    @dataclasses.dataclass(frozen=True)
    class _BaseModelConfig:
        pass

    model_mod.BaseModelConfig = _BaseModelConfig

    gemma_mod = types.ModuleType("openpi.models.gemma")
    gemma_mod.Variant = str

    pi0_fast_mod = types.ModuleType("openpi.models.pi0_fast")

    @dataclasses.dataclass(frozen=True)
    class _Pi0FASTConfig(_BaseModelConfig):
        action_dim: int = 32
        action_horizon: int = 10
        max_token_len: int = 250
        paligemma_variant: str = "gemma_2b"
        dtype: str = "bfloat16"

        def get_freeze_filter(self):
            return ("Pi0FASTFreeze", self.paligemma_variant)

    pi0_fast_mod.Pi0FASTConfig = _Pi0FASTConfig

    tokenizer_mod = types.ModuleType("openpi.models.tokenizer")
    tokenizer_mod.PaligemmaTokenizer = lambda *a, **kw: ("PaligemmaTokenizer", a, kw)
    tokenizer_mod.FASTTokenizer = lambda *a, **kw: ("FASTTokenizer", a, kw)

    at_mod = types.ModuleType("openpi.shared.array_typing")
    at_mod.KeyArrayLike = Any

    class _DisableTypechecking:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    at_mod.disable_typechecking = _DisableTypechecking

    nnx_utils_mod = types.ModuleType("openpi.shared.nnx_utils")
    nnx_utils_mod.PathRegex = lambda pattern: ("PathRegex", pattern)

    download_mod = types.ModuleType("openpi.shared.download")
    download_mod.maybe_download = lambda x: Path(x)

    normalize_mod = types.ModuleType("openpi.shared.normalize")
    normalize_mod.NormStats = Any
    normalize_mod.load = lambda p: {}

    transforms_mod = types.ModuleType("openpi.transforms")

    @dataclasses.dataclass(frozen=True)
    class _Group:
        inputs: tuple = ()
        outputs: tuple = ()

        def push(self, *, inputs=(), outputs=()):
            return _Group(inputs=tuple(self.inputs) + tuple(inputs), outputs=tuple(outputs) + tuple(self.outputs))

    @dataclasses.dataclass(frozen=True)
    class _RepackTransform:
        structure: dict

    transforms_mod.Group = _Group
    transforms_mod.RepackTransform = _RepackTransform
    transforms_mod.DataTransformFn = Any
    transforms_mod.NormStats = Any
    transforms_mod.__getattr__ = lambda attr: (lambda *a, **kw: (attr, a, kw))

    def _make_policy_stub(mod_name: str):
        m = types.ModuleType(mod_name)
        m.__getattr__ = lambda attr: (lambda *a, **kw: (f"{mod_name}.{attr}", a, kw))
        return m

    aloha_policy_mod = _make_policy_stub("openpi.policies.aloha_policy")
    droid_policy_mod = _make_policy_stub("openpi.policies.droid_policy")
    libero_policy_mod = _make_policy_stub("openpi.policies.libero_policy")

    optimizer_mod = types.ModuleType("openpi.training.optimizer")

    @dataclasses.dataclass(frozen=True)
    class _CosineDecaySchedule:
        warmup_steps: int = 1_000
        peak_lr: float = 2.5e-5
        decay_steps: int = 30_000
        decay_lr: float = 2.5e-6

    @dataclasses.dataclass(frozen=True)
    class _AdamW:
        b1: float = 0.9
        b2: float = 0.95
        eps: float = 1e-8
        weight_decay: float = 1e-10
        clip_gradient_norm: float = 1.0

    optimizer_mod.LRScheduleConfig = Any
    optimizer_mod.OptimizerConfig = Any
    optimizer_mod.CosineDecaySchedule = _CosineDecaySchedule
    optimizer_mod.AdamW = _AdamW

    weight_loaders_mod = types.ModuleType("openpi.training.weight_loaders")
    weight_loaders_mod.WeightLoader = Any

    @dataclasses.dataclass(frozen=True)
    class _WeightLoader:
        pass

    @dataclasses.dataclass(frozen=True)
    class _NoOpWeightLoader(_WeightLoader):
        pass

    @dataclasses.dataclass(frozen=True)
    class _CheckpointWeightLoader(_WeightLoader):
        params_path: str

    @dataclasses.dataclass(frozen=True)
    class _PaliGemmaWeightLoader(_WeightLoader):
        pass

    weight_loaders_mod.WeightLoader = _WeightLoader
    weight_loaders_mod.NoOpWeightLoader = _NoOpWeightLoader
    weight_loaders_mod.CheckpointWeightLoader = _CheckpointWeightLoader
    weight_loaders_mod.PaliGemmaWeightLoader = _PaliGemmaWeightLoader

    droid_rlds_mod = types.ModuleType("openpi.training.droid_rlds_dataset")
    class _DroidActionSpace:
        JOINT_POSITION = "joint_position"
        JOINT_VELOCITY = "joint_velocity"

    droid_rlds_mod.DroidActionSpace = _DroidActionSpace
    roboarena_mod = types.ModuleType("openpi.training.misc.roboarena_config")
    roboarena_mod.get_roboarena_configs = list

    models_mod.model = model_mod
    models_mod.gemma = gemma_mod
    models_mod.pi0_fast = pi0_fast_mod
    models_mod.tokenizer = tokenizer_mod
    policies_mod.aloha_policy = aloha_policy_mod
    policies_mod.droid_policy = droid_policy_mod
    policies_mod.libero_policy = libero_policy_mod
    shared_mod.array_typing = at_mod
    shared_mod.nnx_utils = nnx_utils_mod
    shared_mod.download = download_mod
    shared_mod.normalize = normalize_mod
    misc_mod.roboarena_config = roboarena_mod
    training_mod.optimizer = optimizer_mod
    training_mod.weight_loaders = weight_loaders_mod
    training_mod.droid_rlds_dataset = droid_rlds_mod
    training_mod.misc = misc_mod
    openpi_mod.models = models_mod
    openpi_mod.policies = policies_mod
    openpi_mod.shared = shared_mod
    openpi_mod.training = training_mod
    openpi_mod.transforms = transforms_mod

    stubs = {
        "etils": etils_mod,
        "etils.epath": epath_mod,
        "jax": jax_mod,
        "jax.numpy": jnp_mod,
        "flax": flax_mod,
        "flax.nnx": nnx_mod,
        "tyro": tyro_mod,
        "typing_extensions": typing_ext_mod,
        "openpi": openpi_mod,
        "openpi.models": models_mod,
        "openpi.models.model": model_mod,
        "openpi.models.gemma": gemma_mod,
        "openpi.models.pi0_fast": pi0_fast_mod,
        "openpi.models.tokenizer": tokenizer_mod,
        "openpi.policies": policies_mod,
        "openpi.policies.aloha_policy": aloha_policy_mod,
        "openpi.policies.droid_policy": droid_policy_mod,
        "openpi.policies.libero_policy": libero_policy_mod,
        "openpi.shared": shared_mod,
        "openpi.shared.array_typing": at_mod,
        "openpi.shared.nnx_utils": nnx_utils_mod,
        "openpi.shared.download": download_mod,
        "openpi.shared.normalize": normalize_mod,
        "openpi.transforms": transforms_mod,
        "openpi.training": training_mod,
        "openpi.training.optimizer": optimizer_mod,
        "openpi.training.weight_loaders": weight_loaders_mod,
        "openpi.training.droid_rlds_dataset": droid_rlds_mod,
        "openpi.training.misc": misc_mod,
        "openpi.training.misc.roboarena_config": roboarena_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    pi0_config_mod = _load_module_from_path("openpi.models.pi0_config", PI0_CONFIG_PATH, monkeypatch)
    models_mod.pi0_config = pi0_config_mod
    train_config_mod = _load_module_from_path("openpi.training.config", TRAIN_CONFIG_PATH, monkeypatch)
    training_mod.config = train_config_mod

    return {
        "pi0_config": pi0_config_mod,
        "config": train_config_mod,
        "jax": jax_mod,
    }


class TestConfigGradAccumAndRemat:
    def test_train_config_grad_accum_defaults_and_validation(self, monkeypatch):
        env = _install_config_stubs(monkeypatch)
        cfg_mod = env["config"]

        default_cfg = cfg_mod.TrainConfig(name="test_default", exp_name="exp")
        assert default_cfg.grad_accum_steps == 1
        assert default_cfg.batch_size == 32

        valid_cfg = cfg_mod.TrainConfig(name="test_valid", exp_name="exp", batch_size=16, grad_accum_steps=2)
        assert valid_cfg.grad_accum_steps == 2

        for bad_steps in (0, -1, -4):
            with pytest.raises(ValueError, match="grad_accum_steps"):
                cfg_mod.TrainConfig(name="bad_steps", exp_name="exp", batch_size=16, grad_accum_steps=bad_steps)

        with pytest.raises(ValueError, match="divisible by grad_accum_steps"):
            cfg_mod.TrainConfig(name="bad_div", exp_name="exp", batch_size=16, grad_accum_steps=3)

    def test_pi05_aloha_a100_rtc_uses_grad_accum_2_and_dots_remat(self, monkeypatch):
        env = _install_config_stubs(monkeypatch)
        cfg = env["config"].get_config("pi05_aloha_a100_rtc")

        assert cfg.batch_size == 16
        assert cfg.grad_accum_steps == 2
        assert cfg.model.remat_policy == "dots_with_no_batch_dims_saveable"

    def test_existing_configs_preserve_backward_compatible_defaults(self, monkeypatch):
        env = _install_config_stubs(monkeypatch)
        cfg_mod = env["config"]

        for name in ("pi05_aloha_lora_16g", "pi05_aloha_lora_16g_rtc"):
            cfg = cfg_mod.get_config(name)
            assert cfg.grad_accum_steps == 1
            assert cfg.model.remat_policy == "nothing_saveable"

    def test_pi0_config_remat_policy_default_and_validation(self, monkeypatch):
        env = _install_config_stubs(monkeypatch)
        pi0_config_cls = env["pi0_config"].Pi0Config

        assert pi0_config_cls().remat_policy == "nothing_saveable"
        assert pi0_config_cls(remat_policy="dots_with_no_batch_dims_saveable").remat_policy == (
            "dots_with_no_batch_dims_saveable"
        )
        assert pi0_config_cls(remat_policy="none").remat_policy == "none"

        for bad_policy in ("typo_policy", "", "_private", "not_a_callable", 123):
            with pytest.raises(ValueError, match="Unsupported remat_policy"):
                pi0_config_cls(remat_policy=bad_policy)


# ---------------------------------------------------------------------------
# 2. `remat_policy` Plumbing to Gemma and SigLIP
# ---------------------------------------------------------------------------


def _install_model_remat_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    recorded: dict[str, Any] = {
        "remat_calls": [],
        "gemma_module_kwargs": [],
        "siglip_module_kwargs": [],
    }

    jnp_mod = types.ModuleType("jax.numpy")
    for attr in ("array", "asarray", "zeros", "ones", "arange", "float32", "float16", "int32", "bool_", "tile"):
        setattr(jnp_mod, attr, getattr(np, attr))
    jnp_mod.bfloat16 = np.float16

    jax_mod = types.ModuleType("jax")
    jax_mod.Array = np.ndarray
    jax_mod.numpy = jnp_mod
    jax_mod.nn = types.SimpleNamespace(dot_product_attention=lambda *a, **kw: None)
    jax_mod.tree = types.SimpleNamespace(map=_tree_map)
    jax_mod.checkpoint_policies = _make_checkpoint_policies_stub()
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: (tuple(shape), dtype)

    linen_mod = types.ModuleType("flax.linen")

    class _LinenModule:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    def _stub_remat(cls, **kw):
        recorded["remat_calls"].append({"cls": cls.__name__, "kwargs": kw})
        return cls

    def _stub_scan(cls, **kw):
        def _factory(*a, **kwargs):
            def _call(x, *call_args, **call_kwargs):
                return x, {}

            return _call

        return _factory

    linen_mod.Module = _LinenModule
    linen_mod.compact = lambda fn: fn
    linen_mod.remat = _stub_remat
    linen_mod.scan = _stub_scan
    linen_mod.broadcast = "broadcast"
    linen_mod.LayerNorm = lambda **kw: (lambda x: x)
    linen_mod.initializers = types.SimpleNamespace(
        zeros=lambda *a, **kw: None,
        zeros_init=lambda: (lambda *a, **kw: None),
        normal=lambda *a, **kw: None,
        lecun_normal=lambda *a, **kw: None,
        xavier_uniform=lambda *a, **kw: None,
    )

    nnx_mod = types.ModuleType("flax.nnx")
    nnx_mod.Rngs = lambda rng: rng
    nnx_mod.Dict = lambda **kw: types.SimpleNamespace(**kw)
    nnx_mod.Nothing = "Nothing"
    nnx_mod.Not = lambda x: ("Not", x)
    nnx_mod.All = lambda *x: ("All", x)
    nnx_mod.filterlib = types.SimpleNamespace(Filter=Any)
    nnx_mod.Linear = lambda *a, **kw: types.SimpleNamespace()

    class _ToNNX:
        def __init__(self, module):
            self.module = module

        def lazy_init(self, *a, **kw):
            return self

    nnx_bridge_mod = types.ModuleType("flax.nnx.bridge")
    nnx_bridge_mod.ToNNX = _ToNNX
    nnx_mod.bridge = nnx_bridge_mod

    flax_mod = types.ModuleType("flax")
    flax_mod.linen = linen_mod
    flax_mod.nnx = nnx_mod

    einops_mod = types.ModuleType("einops")
    einops_mod.repeat = lambda x, *a, **kw: x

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
        def fake_obs(self, batch_size: int = 1):
            return types.SimpleNamespace(
                images={"base_0_rgb": np.zeros((batch_size, 224, 224, 3), dtype=np.float32)}
            )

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
        "jax": jax_mod,
        "gemma": gemma_mod,
        "siglip": siglip_mod,
        "pi0_config": pi0_config_mod,
        "pi0": pi0_mod,
        "recorded": recorded,
    }


class TestRematPolicyPlumbing:
    def test_gemma_resolve_remat_policy_and_module_setup(self, monkeypatch):
        env = _install_model_remat_stubs(monkeypatch)
        gemma = env["gemma"]
        policies = env["jax"].checkpoint_policies
        rec = env["recorded"]

        assert gemma.resolve_remat_policy("nothing_saveable") is policies.nothing_saveable
        assert gemma.resolve_remat_policy("dots_with_no_batch_dims_saveable") is (
            policies.dots_with_no_batch_dims_saveable
        )
        assert gemma.resolve_remat_policy("none") is None

        for bad in ("unknown_policy", "", "_private", "not_a_callable", None):
            with pytest.raises(ValueError, match="Unsupported remat_policy"):
                gemma.resolve_remat_policy(bad)

        cfg0 = gemma.Config(width=64, depth=2, mlp_dim=128, num_heads=4, num_kv_heads=1, head_dim=16)
        mod_default = gemma.Module(configs=[cfg0], embed_dtype="bfloat16")
        mod_default.setup()
        assert rec["remat_calls"][-1]["cls"] == "Block"
        assert rec["remat_calls"][-1]["kwargs"]["policy"] is policies.nothing_saveable

        mod_dots = gemma.Module(
            configs=[cfg0],
            embed_dtype="bfloat16",
            remat_policy="dots_with_no_batch_dims_saveable",
        )
        mod_dots.setup()
        assert rec["remat_calls"][-1]["cls"] == "Block"
        assert rec["remat_calls"][-1]["kwargs"]["policy"] is policies.dots_with_no_batch_dims_saveable

    def test_siglip_resolve_remat_policy_and_encoder_call(self, monkeypatch):
        env = _install_model_remat_stubs(monkeypatch)
        siglip = env["siglip"]
        policies = env["jax"].checkpoint_policies
        rec = env["recorded"]

        assert siglip._resolve_remat_policy("nothing_saveable") is policies.nothing_saveable  # noqa: SLF001
        assert siglip._resolve_remat_policy("dots_with_no_batch_dims_saveable") is (  # noqa: SLF001
            policies.dots_with_no_batch_dims_saveable
        )
        assert siglip._resolve_remat_policy("none") is None  # noqa: SLF001

        for bad in ("typo_policy", "", "_hidden", "not_a_callable", 42):
            with pytest.raises(ValueError, match="Unsupported remat_policy"):
                siglip._resolve_remat_policy(bad)  # noqa: SLF001

        enc = siglip.Encoder(
            depth=2,
            mlp_dim=64,
            num_heads=4,
            dropout=0.0,
            scan=True,
            remat_policy="dots_with_no_batch_dims_saveable",
            dtype_mm="bfloat16",
        )
        enc(np.zeros((2, 4, 16), dtype=np.float32), deterministic=True)
        assert rec["remat_calls"][-1]["cls"] == "Encoder1DBlock"
        assert rec["remat_calls"][-1]["kwargs"]["policy"] is policies.dots_with_no_batch_dims_saveable

    @pytest.mark.parametrize("policy_name", ["nothing_saveable", "dots_with_no_batch_dims_saveable"])
    def test_pi0_init_plumbs_remat_policy_to_gemma_and_siglip(self, monkeypatch, policy_name: str):
        env = _install_model_remat_stubs(monkeypatch)
        gemma = env["gemma"]
        siglip = env["siglip"]
        pi0 = env["pi0"]
        pi0_config_cls = env["pi0_config"].Pi0Config

        gemma_calls: list[dict[str, Any]] = []
        siglip_calls: list[dict[str, Any]] = []

        monkeypatch.setattr(gemma, "Module", lambda **kw: gemma_calls.append(kw) or types.SimpleNamespace(**kw))
        monkeypatch.setattr(siglip, "Module", lambda **kw: siglip_calls.append(kw) or types.SimpleNamespace(**kw))

        cfg = pi0_config_cls(pi05=True, remat_policy=policy_name)
        pi0.Pi0(cfg, rngs=types.SimpleNamespace())

        assert len(gemma_calls) == 1
        assert gemma_calls[0]["remat_policy"] == policy_name
        assert len(siglip_calls) == 1
        assert siglip_calls[0]["remat_policy"] == policy_name


# ---------------------------------------------------------------------------
# 3. `scripts/train.py` Micro-Batch Gradient Accumulation (Stubbed CPU Tests)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _StubObservation:
    images: dict[str, np.ndarray]
    state: np.ndarray
    depths: Any = None
    tactile_force3d: Any = None


class _StubState(dict):
    """Minimal stand-in for `flax.nnx.State` supporting `.filter(...)`."""

    def filter(self, flt):
        if callable(flt):
            return _StubState({k: v for k, v in self.items() if flt(k, v)})
        return _StubState(dict(self))


def _install_train_script_stubs(monkeypatch: pytest.MonkeyPatch, *, device_count: int = 1) -> dict[str, Any]:
    """Install lightweight NumPy-backed stubs to import and execute real `scripts/train.py`."""
    recorded: dict[str, Any] = {
        "device_count": device_count,
        "scan_calls": [],
        "profiler_ports": [],
    }

    jnp_mod = types.ModuleType("jax.numpy")
    for attr in ("array", "asarray", "zeros", "zeros_like", "ones", "mean", "sum", "add", "reshape", "float32", "float16"):
        setattr(jnp_mod, attr, getattr(np, attr))
    jnp_mod.bfloat16 = np.float16

    def _stub_fold_in(key, data):
        return (int(key) * 1000003 + int(data) * 9176 + 17) & 0xFFFFFFFF

    def _stub_split(key, num=2):
        base = int(key)
        return np.array([((base + 1) * 2654435761 + i * 1013904223) & 0xFFFFFFFF for i in range(num)], dtype=np.uint32)

    def _stub_lax_scan(f, init, xs):
        leaves = _tree_leaves(xs)
        length = len(leaves[0])
        recorded["scan_calls"].append({"length": length})
        carry = init
        ys = []
        for i in range(length):
            x_i = _tree_map(lambda arr, idx=i: arr[idx], xs)
            carry, y_i = f(carry, x_i)
            ys.append(y_i)
        return carry, ys

    def _stub_value_and_grad(fn):
        def _wrapped(arg0, *rest):
            # High-precision central finite-difference gradient in float64 (exact for quadratic losses).
            val = fn(arg0, *rest)
            eps = 1e-6

            def _grad_for_tree(params_tree):
                grad_tree = _StubState()
                for k, arr in params_tree.items():
                    grad_arr = np.zeros_like(arr, dtype=arr.dtype)
                    flat_g = grad_arr.reshape(-1)
                    for idx in range(arr.size):
                        p_plus = _StubState({kk: vv.astype(np.float64, copy=True) for kk, vv in params_tree.items()})
                        p_minus = _StubState({kk: vv.astype(np.float64, copy=True) for kk, vv in params_tree.items()})
                        p_plus[k].reshape(-1)[idx] += eps
                        p_minus[k].reshape(-1)[idx] -= eps
                        flat_g[idx] = (float(fn(p_plus, *rest)) - float(fn(p_minus, *rest))) / (2.0 * eps)
                    grad_tree[k] = grad_arr
                return grad_tree

            return val, _grad_for_tree(arg0)

        return _wrapped

    jax_mod = types.ModuleType("jax")
    jax_mod.Array = np.ndarray
    jax_mod.numpy = jnp_mod
    jax_mod.tree = types.SimpleNamespace(map=_tree_map, leaves=_tree_leaves)
    jax_mod.random = types.SimpleNamespace(fold_in=_stub_fold_in, split=_stub_split, key=lambda s: np.uint32(s))
    jax_mod.lax = types.SimpleNamespace(scan=_stub_lax_scan)
    jax_mod.value_and_grad = _stub_value_and_grad
    jax_mod.device_count = lambda: recorded["device_count"]
    jax_mod.process_index = lambda: 0
    jax_mod.config = types.SimpleNamespace(update=lambda *a, **kw: None)
    jax_mod.profiler = types.SimpleNamespace(
        start_server=lambda port: recorded["profiler_ports"].append(port),
        stop_server=lambda: None,
    )
    jax_mod.sharding = types.SimpleNamespace(Mesh=Any, Sharding=Any, NamedSharding=Any, PartitionSpec=Any)

    flax_mod = types.ModuleType("flax")
    nnx_mod = types.ModuleType("flax.nnx")

    class _DiffState:
        def __init__(self, argnum, flt):
            self.argnum = argnum
            self.flt = flt

    def _nnx_merge(graphdef, *states):
        merged = _StubState()
        for st in states:
            merged.update(st)
        return graphdef(merged)

    def _nnx_split(model, flt, _rest):
        trainable = _StubState({k: v for k, v in model.params.items() if flt(k, v)})
        frozen = _StubState({k: v for k, v in model.params.items() if not flt(k, v)})
        return model.factory, trainable, frozen

    def _nnx_value_and_grad(loss_fn, argnums):
        def _wrapped(model, *rest):
            graphdef, trainable, frozen = _nnx_split(model, argnums.flt, ...)

            def _pure(tr, *inner_rest):
                m = _nnx_merge(graphdef, tr, frozen)
                return loss_fn(m, *inner_rest)

            return _stub_value_and_grad(_pure)(trainable, *rest)

        return _wrapped

    def _nnx_update(model, new_params):
        model.params.update(new_params)

    def _nnx_state(model):
        return _StubState({k: v.copy() for k, v in model.params.items()})

    nnx_mod.State = _StubState
    nnx_mod.DiffState = _DiffState
    nnx_mod.merge = _nnx_merge
    nnx_mod.split = _nnx_split
    nnx_mod.value_and_grad = _nnx_value_and_grad
    nnx_mod.update = _nnx_update
    nnx_mod.state = _nnx_state
    nnx_mod.All = lambda *a: a
    nnx_mod.Not = lambda x: x
    flax_mod.nnx = nnx_mod
    flax_training_mod = types.ModuleType("flax.training")
    flax_training_mod.common_utils = types.SimpleNamespace(stack_forest=lambda xs: xs)
    flax_traverse_mod = types.ModuleType("flax.traverse_util")
    flax_mod.training = flax_training_mod
    flax_mod.traverse_util = flax_traverse_mod
    jax_exp_mod = types.ModuleType("jax.experimental")
    jax_mod.experimental = jax_exp_mod

    optax_mod = types.ModuleType("optax")
    optax_mod.apply_updates = lambda params, updates: _StubState(
        {k: params[k] + updates[k] for k in params}
    )
    optax_mod.global_norm = lambda tree: np.float32(
        np.sqrt(sum(float(np.sum(np.asarray(x, dtype=np.float64) ** 2)) for x in _tree_leaves(tree)))
    )

    etils_mod = types.ModuleType("etils")
    epath_mod = types.ModuleType("etils.epath")
    epath_mod.Path = Path
    etils_mod.epath = epath_mod

    tqdm_loggable_mod = types.ModuleType("tqdm_loggable")
    tqdm_auto_mod = types.ModuleType("tqdm_loggable.auto")
    tqdm_auto_mod.tqdm = lambda it, **kw: it
    tqdm_loggable_mod.auto = tqdm_auto_mod
    wandb_mod = types.ModuleType("wandb")

    openpi_mod = types.ModuleType("openpi")
    models_mod = types.ModuleType("openpi.models")
    model_mod = types.ModuleType("openpi.models.model")
    model_mod.Observation = _StubObservation
    model_mod.Actions = Any
    model_mod.BaseModel = Any

    shared_mod = types.ModuleType("openpi.shared")
    at_mod = types.ModuleType("openpi.shared.array_typing")
    at_mod.typecheck = lambda fn: fn
    at_mod.Array = Any
    at_mod.KeyArrayLike = Any
    at_mod.Params = Any
    nnx_utils_mod = types.ModuleType("openpi.shared.nnx_utils")
    nnx_utils_mod.PathRegex = lambda p: p

    training_mod = types.ModuleType("openpi.training")
    config_mod = types.ModuleType("openpi.training.config")
    config_mod.TrainConfig = Any
    checkpoints_mod = types.ModuleType("openpi.training.checkpoints")
    data_loader_mod = types.ModuleType("openpi.training.data_loader")
    optimizer_mod = types.ModuleType("openpi.training.optimizer")
    sharding_mod = types.ModuleType("openpi.training.sharding")
    utils_mod = types.ModuleType("openpi.training.utils")
    utils_mod.TrainState = Any
    weight_loaders_mod = types.ModuleType("openpi.training.weight_loaders")
    weight_loaders_mod.WeightLoader = Any

    stubs = {
        "jax": jax_mod,
        "jax.experimental": jax_exp_mod,
        "jax.numpy": jnp_mod,
        "flax": flax_mod,
        "flax.nnx": nnx_mod,
        "flax.training": flax_training_mod,
        "flax.traverse_util": flax_traverse_mod,
        "optax": optax_mod,
        "etils": etils_mod,
        "etils.epath": epath_mod,
        "tqdm_loggable": tqdm_loggable_mod,
        "tqdm_loggable.auto": tqdm_auto_mod,
        "wandb": wandb_mod,
        "openpi": openpi_mod,
        "openpi.models": models_mod,
        "openpi.models.model": model_mod,
        "openpi.shared": shared_mod,
        "openpi.shared.array_typing": at_mod,
        "openpi.shared.nnx_utils": nnx_utils_mod,
        "openpi.training": training_mod,
        "openpi.training.config": config_mod,
        "openpi.training.checkpoints": checkpoints_mod,
        "openpi.training.data_loader": data_loader_mod,
        "openpi.training.optimizer": optimizer_mod,
        "openpi.training.sharding": sharding_mod,
        "openpi.training.utils": utils_mod,
        "openpi.training.weight_loaders": weight_loaders_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    train_mod = _load_module_from_path("openpi_train_script_under_test", TRAIN_SCRIPT_PATH, monkeypatch)
    return {"train": train_mod, "recorded": recorded}


@dataclasses.dataclass
class _StubTrainState:
    step: int
    params: _StubState
    model_def: Any
    tx: Any
    opt_state: Any
    ema_decay: float | None = None
    ema_params: Any = None


class TestTrainStepGradAccumStubbed:
    def test_main_validates_batch_size_divisible_by_devices_times_grad_accum(self, monkeypatch):
        env = _install_train_script_stubs(monkeypatch, device_count=2)
        train = env["train"]
        called = []
        monkeypatch.setattr(train, "_run_train", lambda cfg: called.append(cfg))
        monkeypatch.setenv("OPENPI_PROFILER_PORT", "0")

        bad_cfg = types.SimpleNamespace(batch_size=6, grad_accum_steps=2)
        with pytest.raises(ValueError, match=r"device_count.*grad_accum_steps"):
            train.main(bad_cfg)
        assert called == []

        ok_cfg = types.SimpleNamespace(batch_size=8, grad_accum_steps=2)
        train.main(ok_cfg)
        assert called == [ok_cfg]

    @pytest.mark.parametrize("grad_accum_steps", [2, 4])
    def test_train_step_grad_accum_matches_single_batch_numerically(self, monkeypatch, grad_accum_steps: int):
        env = _install_train_script_stubs(monkeypatch, device_count=1)
        train = env["train"]
        rec = env["recorded"]

        rng = np.random.default_rng(123)
        b, d_in, d_out = 8, 4, 3
        obs = _StubObservation(
            images={"base_0_rgb": rng.normal(size=(b, d_in)).astype(np.float32)},
            state=rng.normal(size=(b, d_in)).astype(np.float32),
            depths=None,
            tactile_force3d=None,
        )
        actions = rng.normal(size=(b, d_out)).astype(np.float32)

        init_w = rng.normal(size=(d_in, d_out)).astype(np.float32)
        init_b = rng.normal(size=(d_out,)).astype(np.float32)
        frozen_scale = np.array([1.5], dtype=np.float32)

        none_fields_seen: list[tuple[Any, Any]] = []

        class _ToyModel:
            def __init__(self, params: _StubState):
                self.params = params
                self.factory = _ToyModel
                self.is_train = False

            def train(self):
                self.is_train = True

            def compute_loss(self, micro_rng, observation, target_actions, *, train=True):
                assert train is True
                none_fields_seen.append((observation.depths, observation.tactile_force3d))
                x = observation.images["base_0_rgb"] + 0.5 * observation.state
                pred = (x @ self.params["w"] + self.params["b"]) * self.params["frozen_scale"]
                # Per-sample MSE loss, shape (micro_B,)
                return np.mean((pred - target_actions) ** 2, axis=-1)

        lr = 0.05
        tx = types.SimpleNamespace(
            update=lambda grads, opt_state, params: (
                _StubState({k: -lr * grads[k] for k in grads}),
                opt_state,
            )
        )

        def _make_state():
            return _StubTrainState(
                step=7,
                params=_StubState(
                    {
                        "w": init_w.copy(),
                        "b": init_b.copy(),
                        "frozen_scale": frozen_scale.copy(),
                    }
                ),
                model_def=_ToyModel,
                tx=tx,
                opt_state=None,
            )

        def trainable_filter(name, _val):
            return name != "frozen_scale"

        cfg_ref = types.SimpleNamespace(grad_accum_steps=1, trainable_filter=trainable_filter)
        state_ref, info_ref = train.train_step(cfg_ref, np.uint32(99), _make_state(), (obs, actions))

        rec["scan_calls"].clear()
        none_fields_seen.clear()
        cfg_acc = types.SimpleNamespace(grad_accum_steps=grad_accum_steps, trainable_filter=trainable_filter)
        state_acc, info_acc = train.train_step(cfg_acc, np.uint32(99), _make_state(), (obs, actions))

        # Verify scan ran over exactly grad_accum_steps micro-batches and preserved None fields.
        assert rec["scan_calls"] == [{"length": grad_accum_steps}]
        assert all(d is None and t is None for d, t in none_fields_seen)

        # Verify exact numerical equivalence of loss, grad_norm, and updated parameters.
        np.testing.assert_allclose(float(info_acc["loss"]), float(info_ref["loss"]), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(float(info_acc["grad_norm"]), float(info_ref["grad_norm"]), atol=1e-5, rtol=1e-5)
        for key in ("w", "b", "frozen_scale"):
            np.testing.assert_allclose(state_acc.params[key], state_ref.params[key], atol=1e-5, rtol=1e-5)
        # Frozen parameter must not change.
        np.testing.assert_array_equal(state_acc.params["frozen_scale"], frozen_scale)

    def test_train_step_grad_accum_splits_independent_rngs_across_micro_batches(self, monkeypatch):
        env = _install_train_script_stubs(monkeypatch, device_count=1)
        train = env["train"]

        seen_rngs: list[int] = []
        seen_batch_ids: list[list[float]] = []

        class _RngRecordingModel:
            def __init__(self, params: _StubState):
                self.params = params
                self.factory = _RngRecordingModel

            def train(self):
                pass

            def compute_loss(self, micro_rng, observation, target_actions, *, train=True):
                # Record only on the unperturbed forward pass (first call per micro-batch)
                seen_rngs.append(int(micro_rng))
                seen_batch_ids.append(observation.state[:, 0].tolist())
                return np.mean((observation.state * self.params["w"] - target_actions) ** 2, axis=-1)

        obs = _StubObservation(
            images={"base_0_rgb": np.zeros((8, 2), dtype=np.float32)},
            state=np.arange(16, dtype=np.float32).reshape(8, 2),
        )
        actions = np.zeros((8, 2), dtype=np.float32)
        tx = types.SimpleNamespace(
            update=lambda grads, opt_state, params: (_StubState({k: np.zeros_like(v) for k, v in grads.items()}), None)
        )
        state = _StubTrainState(
            step=3,
            params=_StubState({"w": np.ones((1, 2), dtype=np.float32)}),
            model_def=_RngRecordingModel,
            tx=tx,
            opt_state=None,
        )
        cfg = types.SimpleNamespace(grad_accum_steps=4, trainable_filter=lambda k, v: True)
        train.train_step(cfg, np.uint32(42), state, (obs, actions))

        # Each micro-batch has 1 forward + 2*w.size finite-diff calls = 5 calls; unique RNGs must be 4 distinct keys.
        unique_rngs = list(dict.fromkeys(seen_rngs))
        assert len(unique_rngs) == 4
        assert len(set(unique_rngs)) == 4

        # Each micro-batch must receive a distinct 2-element slice of the 8-element batch.
        unique_slices = []
        for s in seen_batch_ids:
            if s not in unique_slices:
                unique_slices.append(s)
        assert unique_slices == [[0.0, 2.0], [4.0, 6.0], [8.0, 10.0], [12.0, 14.0]]

    def test_profiler_server_helper_preserved(self, monkeypatch):
        env = _install_train_script_stubs(monkeypatch, device_count=1)
        train = env["train"]
        monkeypatch.setenv("OPENPI_PROFILER_PORT", "0")
        assert train._start_profiler_server() is False  # noqa: SLF001


# ---------------------------------------------------------------------------
# 4. Real JAX/Flax Numerical Equivalence & Remat Tests
#    (Run automatically on Linux/A100 or any host with JAX & Flax installed)
# ---------------------------------------------------------------------------


class TestRealJaxGradAccumAndRemat:
    def test_real_jax_train_step_grad_accum_numerical_equivalence(self):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        nnx = pytest.importorskip("flax.nnx")
        optax = pytest.importorskip("optax")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        # Load real scripts/train.py without stubs
        spec = importlib.util.spec_from_file_location("real_openpi_train_script", TRAIN_SCRIPT_PATH)
        assert spec is not None
        assert spec.loader is not None
        train_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_mod)

        from openpi.models import model as real_model  # noqa: PLC0415
        from openpi.shared import array_typing as at  # noqa: PLC0415
        from openpi.shared import nnx_utils  # noqa: PLC0415
        from openpi.training import utils as training_utils  # noqa: PLC0415

        class _TinyNNXModel(nnx.Module):
            def __init__(self, rngs: nnx.Rngs):
                self.w_fp32 = nnx.Param(jax.random.normal(rngs.params(), (4, 3), dtype=jnp.float32))
                self.w_bf16 = nnx.Param(jax.random.normal(rngs.params(), (4, 3), dtype=jnp.float32).astype(jnp.bfloat16))
                self.frozen_bias = nnx.Param(jnp.ones((3,), dtype=jnp.float32) * 0.25)

            def compute_loss(self, rng, observation, actions, *, train=True):
                x = observation.state
                pred = x @ self.w_fp32.value + (x.astype(jnp.bfloat16) @ self.w_bf16.value).astype(jnp.float32)
                pred = pred[:, None, :] + self.frozen_bias.value
                return jnp.mean((pred - actions) ** 2, axis=(-2, -1))

        model = _TinyNNXModel(nnx.Rngs(0))
        model_def, params = nnx.split(model)
        trainable_filter = nnx.Not(nnx_utils.PathRegex(".*frozen_bias.*"))
        tx = optax.sgd(learning_rate=0.1)

        def _make_state():
            return training_utils.TrainState(
                step=jnp.array(5, dtype=jnp.int32),
                params=params,
                model_def=model_def,
                tx=tx,
                opt_state=tx.init(params.filter(trainable_filter)),
                ema_decay=None,
                ema_params=None,
            )

        @dataclasses.dataclass(frozen=True)
        class _MiniTrainConfig:
            grad_accum_steps: int
            trainable_filter: Any

        key = jax.random.key(0)
        obs = real_model.Observation(
            images={"base_0_rgb": jax.random.normal(jax.random.key(1), (8, 4, 4, 3), dtype=jnp.float32)},
            image_masks={"base_0_rgb": jnp.ones((8,), dtype=jnp.bool_)},
            state=jax.random.normal(jax.random.key(2), (8, 4), dtype=jnp.float32),
        )
        actions = jax.random.normal(jax.random.key(3), (8, 2, 3), dtype=jnp.float32)

        cfg1 = _MiniTrainConfig(grad_accum_steps=1, trainable_filter=trainable_filter)
        cfg2 = _MiniTrainConfig(grad_accum_steps=2, trainable_filter=trainable_filter)
        cfg4 = _MiniTrainConfig(grad_accum_steps=4, trainable_filter=trainable_filter)

        with at.disable_typechecking(), jax.default_matmul_precision("highest"):
            step1 = jax.jit(functools.partial(train_mod.train_step, cfg1))
            step2 = jax.jit(functools.partial(train_mod.train_step, cfg2))
            step4 = jax.jit(functools.partial(train_mod.train_step, cfg4))
            state1, info1 = step1(key, _make_state(), (obs, actions))
            state2, info2 = step2(key, _make_state(), (obs, actions))
            state4, info4 = step4(key, _make_state(), (obs, actions))

        for st, info in ((state2, info2), (state4, info4)):
            np.testing.assert_allclose(float(info["loss"]), float(info1["loss"]), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(float(info["grad_norm"]), float(info1["grad_norm"]), atol=1e-2, rtol=1e-2)
            for leaf_acc, leaf_ref in zip(jax.tree.leaves(st.params), jax.tree.leaves(state1.params), strict=True):
                assert leaf_acc.dtype == leaf_ref.dtype
                atol = 1e-5 if leaf_ref.dtype == jnp.float32 else 2e-2
                np.testing.assert_allclose(
                    np.asarray(leaf_acc, dtype=np.float32),
                    np.asarray(leaf_ref, dtype=np.float32),
                    atol=atol,
                    rtol=atol,
                )

    def test_real_jax_gemma_and_siglip_remat_policies(self):
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        pytest.importorskip("flax")
        if not hasattr(jax, "jit"):
            pytest.skip("Real JAX is not installed in this environment")

        from openpi.models import gemma as real_gemma  # noqa: PLC0415
        from openpi.models import siglip as real_siglip  # noqa: PLC0415

        assert real_gemma.resolve_remat_policy("nothing_saveable") is jax.checkpoint_policies.nothing_saveable
        assert real_gemma.resolve_remat_policy("dots_with_no_batch_dims_saveable") is (
            jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        )
        assert real_siglip._resolve_remat_policy("dots_with_no_batch_dims_saveable") is (  # noqa: SLF001
            jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        )

        with pytest.raises(ValueError, match="Unsupported remat_policy"):
            real_gemma.resolve_remat_policy("nonexistent_policy")
        with pytest.raises(ValueError, match="Unsupported remat_policy"):
            real_siglip._resolve_remat_policy("nonexistent_policy")  # noqa: SLF001

        # Verify SigLIP Encoder forward+backward equivalence across remat policies
        x = jax.random.normal(jax.random.key(0), (2, 16, 64), dtype=jnp.float32)
        enc_nothing = real_siglip.Encoder(depth=2, mlp_dim=128, num_heads=4, scan=True, remat_policy="nothing_saveable")
        enc_dots = real_siglip.Encoder(
            depth=2, mlp_dim=128, num_heads=4, scan=True, remat_policy="dots_with_no_batch_dims_saveable"
        )
        variables = enc_nothing.init(jax.random.key(1), x, deterministic=True)

        def _loss(enc, params):
            out, _ = enc.apply(params, x, deterministic=True)
            return jnp.mean(out**2)

        with jax.default_matmul_precision("highest"):
            l1, g1 = jax.value_and_grad(lambda p: _loss(enc_nothing, p))(variables)
            l2, g2 = jax.value_and_grad(lambda p: _loss(enc_dots, p))(variables)
        np.testing.assert_allclose(float(l2), float(l1), atol=1e-5, rtol=1e-5)
        for a, b in zip(jax.tree.leaves(g2), jax.tree.leaves(g1), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)
