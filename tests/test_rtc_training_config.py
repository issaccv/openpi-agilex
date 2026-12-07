"""Unit tests for Phase 2 A100 warm-start training config `pi05_aloha_lora_16g_rtc`.

Runs both:
1. Full execution of `src/openpi/training/config.py` + `src/openpi/models/pi0_config.py`
   via lightweight stubs so tests run cleanly on CPU-only hosts without JAX/tyro/etils.
2. Direct real-import verification when full training dependencies are installed.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PI0_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "models" / "pi0_config.py"
TRAIN_CONFIG_PATH = REPO_ROOT / "src" / "openpi" / "training" / "config.py"


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_config_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install lightweight stubs so `src/openpi/training/config.py` and `pi0_config.py` load cleanly."""
    # etils.epath
    etils_mod = types.ModuleType("etils")
    epath_mod = types.ModuleType("etils.epath")
    epath_mod.Path = Path
    etils_mod.epath = epath_mod

    # jax / jax.numpy
    jax_mod = types.ModuleType("jax")
    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.float32 = "float32"
    jnp_mod.int32 = "int32"
    jnp_mod.bool_ = "bool"
    jax_mod.numpy = jnp_mod
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: (tuple(shape), dtype)

    # flax.nnx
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

    # tyro
    class _Subscriptable:
        def __class_getitem__(cls, item):
            return item

    tyro_mod = types.ModuleType("tyro")
    tyro_mod.MISSING = object()
    tyro_mod.extras = types.SimpleNamespace(overridable_config_cli=lambda d: d)
    tyro_mod.conf = types.SimpleNamespace(Suppress=_Subscriptable)

    # typing_extensions
    typing_ext_mod = types.ModuleType("typing_extensions")
    typing_ext_mod.override = lambda fn: fn

    # openpi hierarchy
    openpi_mod = types.ModuleType("openpi")
    models_mod = types.ModuleType("openpi.models")
    policies_mod = types.ModuleType("openpi.policies")
    shared_mod = types.ModuleType("openpi.shared")
    training_mod = types.ModuleType("openpi.training")
    misc_mod = types.ModuleType("openpi.training.misc")

    # openpi.models.model
    model_mod = types.ModuleType("openpi.models.model")
    model_mod.IMAGE_RESOLUTION = (224, 224)
    model_mod.ModelType = types.SimpleNamespace(PI0="pi0", PI05="pi05", PI0_FAST="pi0_fast")
    model_mod.Actions = Any
    model_mod.Observation = types.SimpleNamespace

    @dataclasses.dataclass(frozen=True)
    class _BaseModelConfig:
        pass

    model_mod.BaseModelConfig = _BaseModelConfig

    # openpi.models.gemma
    gemma_mod = types.ModuleType("openpi.models.gemma")
    gemma_mod.Variant = str

    # openpi.models.pi0_fast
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

    # openpi.models.tokenizer
    tokenizer_mod = types.ModuleType("openpi.models.tokenizer")
    tokenizer_mod.PaligemmaTokenizer = lambda *a, **kw: ("PaligemmaTokenizer", a, kw)
    tokenizer_mod.FASTTokenizer = lambda *a, **kw: ("FASTTokenizer", a, kw)

    # openpi.shared.*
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

    # openpi.transforms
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

    def _make_transform_ctor(name: str):
        return lambda *a, **kw: (name, a, kw)

    transforms_mod.Group = _Group
    transforms_mod.RepackTransform = _RepackTransform
    transforms_mod.DataTransformFn = Any
    transforms_mod.NormStats = Any
    transforms_mod.__getattr__ = lambda attr: _make_transform_ctor(attr)

    # openpi.policies.*
    def _make_policy_stub(mod_name: str):
        m = types.ModuleType(mod_name)
        m.__getattr__ = lambda attr: (lambda *a, **kw: (f"{mod_name}.{attr}", a, kw))
        return m

    aloha_policy_mod = _make_policy_stub("openpi.policies.aloha_policy")
    droid_policy_mod = _make_policy_stub("openpi.policies.droid_policy")
    libero_policy_mod = _make_policy_stub("openpi.policies.libero_policy")

    # openpi.training.optimizer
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

    # openpi.training.weight_loaders
    weight_loaders_mod = types.ModuleType("openpi.training.weight_loaders")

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

    # openpi.training.droid_rlds_dataset & roboarena_config
    droid_rlds_mod = types.ModuleType("openpi.training.droid_rlds_dataset")

    class _DroidActionSpace:
        JOINT_POSITION = "joint_position"
        JOINT_VELOCITY = "joint_velocity"

    droid_rlds_mod.DroidActionSpace = _DroidActionSpace
    roboarena_mod = types.ModuleType("openpi.training.misc.roboarena_config")
    roboarena_mod.get_roboarena_configs = lambda: []

    # Wire parent modules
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

    # Load REAL pi0_config.py and REAL training/config.py!
    pi0_config_mod = _load_module_from_path("openpi.models.pi0_config", PI0_CONFIG_PATH)
    models_mod.pi0_config = pi0_config_mod
    train_config_mod = _load_module_from_path("openpi.training.config", TRAIN_CONFIG_PATH)
    training_mod.config = train_config_mod

    return {
        "pi0_config": pi0_config_mod,
        "config": train_config_mod,
        "optimizer": optimizer_mod,
        "weight_loaders": weight_loaders_mod,
    }


@pytest.fixture()
def config_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _install_config_stubs(monkeypatch)


class TestRtcTrainingConfig:
    def test_get_config_resolves_pi05_aloha_lora_16g_rtc(self, config_env):
        cfg_mod = config_env["config"]
        cfg = cfg_mod.get_config("pi05_aloha_lora_16g_rtc")
        assert cfg.name == "pi05_aloha_lora_16g_rtc"

    def test_model_config_has_expected_rtc_settings(self, config_env):
        cfg_mod = config_env["config"]
        pi0_config_mod = config_env["pi0_config"]

        cfg = cfg_mod.get_config("pi05_aloha_lora_16g_rtc")
        assert isinstance(cfg.model, pi0_config_mod.Pi0Config)
        assert cfg.model.pi05 is True
        assert cfg.model.paligemma_variant == "gemma_2b_lora"
        assert cfg.model.action_expert_variant == "gemma_300m"
        assert cfg.model.rtc_training is True
        assert cfg.model.rtc_max_delay == 10
        assert cfg.model.rtc_zero_delay_prob == 0.25
        assert cfg.model.rtc_prefix_noise_std == 0.0

    def test_data_config_matches_pi05_aloha_lora_16g(self, config_env):
        cfg_mod = config_env["config"]
        base_cfg = cfg_mod.get_config("pi05_aloha_lora_16g")
        rtc_cfg = cfg_mod.get_config("pi05_aloha_lora_16g_rtc")

        assert isinstance(rtc_cfg.data, cfg_mod.LeRobotAlohaDataConfig)
        assert rtc_cfg.data.adapt_to_pi is False
        assert rtc_cfg.data.use_delta_joint_actions is True
        assert rtc_cfg.data.assets.asset_id == "cobot_magic_local"
        assert rtc_cfg.data.base_config.prompt_from_task is True
        assert rtc_cfg.data.repack_transforms == base_cfg.data.repack_transforms
        assert rtc_cfg.data.repo_id == base_cfg.data.repo_id

    def test_freeze_filter_and_weight_loader_warm_start(self, config_env):
        cfg_mod = config_env["config"]
        weight_loaders_mod = config_env["weight_loaders"]
        base_cfg = cfg_mod.get_config("pi05_aloha_lora_16g")
        rtc_cfg = cfg_mod.get_config("pi05_aloha_lora_16g_rtc")

        # Must reuse exact same freeze scope (ViT + PaliGemma non-LoRA frozen; PaliGemma LoRA + Action Expert trainable)
        assert rtc_cfg.freeze_filter == base_cfg.freeze_filter
        # Must use CheckpointWeightLoader so --weight-loader.params-path=... works on A100
        assert isinstance(rtc_cfg.weight_loader, weight_loaders_mod.CheckpointWeightLoader)
        assert isinstance(rtc_cfg.weight_loader.params_path, str) and len(rtc_cfg.weight_loader.params_path) > 0

    def test_a100_hyperparameters_and_lr_schedule(self, config_env):
        cfg_mod = config_env["config"]
        optimizer_mod = config_env["optimizer"]

        cfg = cfg_mod.get_config("pi05_aloha_lora_16g_rtc")
        assert isinstance(cfg.lr_schedule, optimizer_mod.CosineDecaySchedule)
        assert cfg.lr_schedule.warmup_steps == 200
        assert cfg.lr_schedule.peak_lr == pytest.approx(2e-5)
        assert cfg.lr_schedule.decay_steps == 8_000
        assert cfg.lr_schedule.decay_lr == pytest.approx(2e-6)

        assert cfg.ema_decay is None
        assert cfg.batch_size == 16
        assert cfg.num_workers == 4
        assert cfg.num_train_steps == 8_000
        assert cfg.save_interval == 2_000
        assert cfg.keep_period == 2_000

    def test_existing_pi05_aloha_lora_16g_unchanged(self, config_env):
        cfg_mod = config_env["config"]
        base_cfg = cfg_mod.get_config("pi05_aloha_lora_16g")
        assert base_cfg.model.rtc_training is False
        assert base_cfg.batch_size == 2
        assert base_cfg.num_train_steps == 30_000

    def test_real_openpi_training_config_import_if_deps_installed(self):
        pytest.importorskip("jax")
        pytest.importorskip("tyro")
        pytest.importorskip("etils.epath")
        from openpi.training import config as real_config

        cfg = real_config.get_config("pi05_aloha_lora_16g_rtc")
        assert cfg.model.rtc_training is True
        assert cfg.model.rtc_max_delay == 10
        assert cfg.batch_size == 16
        assert cfg.num_train_steps == 8_000

    def test_pi05_aloha_a100_rtc_unfreezes_vit_and_uses_single_stage_schedule(self, config_env):
        cfg_mod = config_env["config"]
        pi0_config_mod = config_env["pi0_config"]
        optimizer_mod = config_env["optimizer"]
        weight_loaders_mod = config_env["weight_loaders"]

        cfg = cfg_mod.get_config("pi05_aloha_a100_rtc")
        lora_rtc_cfg = cfg_mod.get_config("pi05_aloha_lora_16g_rtc")

        assert isinstance(cfg.model, pi0_config_mod.Pi0Config)
        assert cfg.model.pi05 is True
        assert cfg.model.paligemma_variant == "gemma_2b_lora"
        assert cfg.model.action_expert_variant == "gemma_300m"
        assert cfg.model.rtc_training is True
        assert cfg.model.rtc_max_delay == 10
        assert cfg.model.rtc_zero_delay_prob == 0.25
        assert cfg.model.rtc_prefix_noise_std == 0.0

        # Freeze filter matches Pi0Config.get_freeze_filter() directly (does NOT freeze SigLIP ViT)
        expected_freeze = pi0_config_mod.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m",
        ).get_freeze_filter()
        assert cfg.freeze_filter == expected_freeze
        assert cfg.freeze_filter != lora_rtc_cfg.freeze_filter

        assert isinstance(cfg.weight_loader, weight_loaders_mod.CheckpointWeightLoader)
        assert cfg.data.assets.asset_id == "cobot_magic_local"
        assert cfg.data.adapt_to_pi is False
        assert cfg.data.use_delta_joint_actions is True
        assert cfg.data.repack_transforms == lora_rtc_cfg.data.repack_transforms

        assert isinstance(cfg.lr_schedule, optimizer_mod.CosineDecaySchedule)
        assert cfg.lr_schedule.warmup_steps == 300
        assert cfg.lr_schedule.peak_lr == pytest.approx(5e-5)
        assert cfg.lr_schedule.decay_steps == 15_000
        assert cfg.lr_schedule.decay_lr == pytest.approx(5e-6)
        assert cfg.ema_decay is None
        assert cfg.batch_size == 16
        assert cfg.num_workers == 4
        assert cfg.num_train_steps == 15_000
        assert cfg.save_interval == 3_000
        assert cfg.keep_period == 3_000
