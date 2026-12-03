import dataclasses
import enum
import logging
import os
import socket
import time

import numpy as np
import tyro

from openpi.policies import droid_policy as _droid_policy
from openpi.policies import libero_policy as _libero_policy
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

# Import engine inference policy
import sys
from pathlib import Path
scripts_dir = Path(__file__).parent
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

# Jetson environments ship TensorRT Python bindings in /usr/lib/pythonX/dist-packages.
JETSON_DIST = Path(f"/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/dist-packages")
if JETSON_DIST.exists() and str(JETSON_DIST) not in sys.path:
    sys.path.append(str(JETSON_DIST))

# from engine_inference import TensorRTEnginePolicy
# try:
#     from onnx_inference import ONNXPolicy
# except ImportError:
#     ONNXPolicy = None  # type: ignore
# try:
#     from engine_inference_split import TensorRTSplitPolicy
# except ImportError:
#     TensorRTSplitPolicy = None  # type: ignore
# try:
#     from onnx_inference_split import ONNXSplitPolicy
# except ImportError:
#     ONNXSplitPolicy = None  # type: ignore


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Engine:
    """Load a policy from a TensorRT engine file."""
    
    # Path to TensorRT engine file
    engine_path: str
    # Model config name (e.g., "pi05_aloha")
    config_name: str = "pi05_aloha"
    # Number of denoising steps
    num_steps: int = 10


@dataclasses.dataclass
class ONNX:
    """Load a policy from an ONNX model file."""
    
    # Path to ONNX model file
    onnx_path: str
    # Model config name (e.g., "pi05_aloha")
    config_name: str = "pi05_aloha"
    # Number of denoising steps
    num_steps: int = 10
    # Device to use ("cuda" or "cpu")
    device: str = "cuda"


@dataclasses.dataclass
class EngineSplit:
    """Load a policy composed of multiple TensorRT engines."""

    engine_dir: str
    config_name: str = "pi05_aloha"
    num_steps: int = 10
    device: str = "cuda"


@dataclasses.dataclass
class ONNXSplit:
    """Load a policy composed of multiple ONNX models."""

    onnx_dir: str
    config_name: str = "pi05_aloha"
    num_steps: int = 10
    device: str = "cuda"


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8010
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    # Can be Checkpoint, Default, Engine, ONNX, EngineSplit, or ONNXSplit
    policy: Checkpoint | Default | Engine | ONNX | EngineSplit | ONNXSplit = dataclasses.field(default_factory=Default)
    
    # RTC功能支持 (not supported with Engine/ONNX/Split modes)
    rtc_mode: str = "none"  # "none" | "inference" | "training"
    use_rtc_guidance: bool = False
    rtc_inference_delay: int = 5
    rtc_execute_horizon: int = 15
    rtc_prefix_attention_schedule: str = "exp"
    rtc_max_guidance_weight: float = 5.0

    # Run startup XLA warmup before accepting websocket connections (disable with --no-warmup).
    warmup: bool = True


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi0_aloha_lora",
        dir="gs://openpi-assets/checkpoints/pi0_base",
    ),
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)
        case Engine():
            # Try to infer checkpoint_dir from engine_path
            # Engine is usually in checkpoint_dir/engine/, so go up one level
            engine_path = args.policy.engine_path
            checkpoint_dir = None
            if os.path.exists(engine_path):
                # Try to find checkpoint directory
                engine_dir = os.path.dirname(os.path.abspath(engine_path))
                # Check if we're in an engine subdirectory
                if os.path.basename(engine_dir) == 'engine':
                    checkpoint_dir = os.path.dirname(engine_dir)
                else:
                    # Try going up to find checkpoint
                    parent = os.path.dirname(engine_dir)
                    if os.path.exists(os.path.join(parent, 'model.safetensors')):
                        checkpoint_dir = parent
            
            return TensorRTEnginePolicy(
                engine_path=engine_path,
                config_name=args.policy.config_name,
                num_steps=args.policy.num_steps,
                device="cuda",
                checkpoint_dir=checkpoint_dir,
            )
        case ONNX():
            # Try to infer checkpoint_dir from onnx_path
            # ONNX is usually in checkpoint_dir/onnx/, so go up one level
            onnx_path = args.policy.onnx_path
            checkpoint_dir = None
            if os.path.exists(onnx_path):
                # Try to find checkpoint directory
                onnx_dir = os.path.dirname(os.path.abspath(onnx_path))
                # Check if we're in an onnx subdirectory
                if os.path.basename(onnx_dir) == 'onnx':
                    checkpoint_dir = os.path.dirname(onnx_dir)
                else:
                    # Try going up to find checkpoint
                    parent = os.path.dirname(onnx_dir)
                    if os.path.exists(os.path.join(parent, 'model.safetensors')):
                        checkpoint_dir = parent
            
            if ONNXPolicy is None:
                raise RuntimeError("onnx_inference.py not available in this environment")
            return ONNXPolicy(
                onnx_path=onnx_path,
                config_name=args.policy.config_name,
                num_steps=args.policy.num_steps,
                device=args.policy.device,
                checkpoint_dir=checkpoint_dir,
            )
        case EngineSplit():
            if TensorRTSplitPolicy is None:
                raise RuntimeError("engine_inference_split.py not available or TensorRT not installed")
            engine_dir = os.path.abspath(args.policy.engine_dir)
            checkpoint_dir = None
            parent = os.path.dirname(engine_dir)
            if os.path.exists(os.path.join(parent, "model.safetensors")):
                checkpoint_dir = parent
            return TensorRTSplitPolicy(
                engine_dir=engine_dir,
                config_name=args.policy.config_name,
                num_steps=args.policy.num_steps,
                device=args.policy.device,
                checkpoint_dir=checkpoint_dir,
            )
        case ONNXSplit():
            if ONNXSplitPolicy is None:
                raise RuntimeError("onnx_inference_split.py not available")
            onnx_dir = os.path.abspath(args.policy.onnx_dir)
            checkpoint_dir = None
            parent = os.path.dirname(onnx_dir)
            if os.path.exists(os.path.join(parent, "model.safetensors")):
                checkpoint_dir = parent
            return ONNXSplitPolicy(
                onnx_dir=onnx_dir,
                config_name=args.policy.config_name,
                num_steps=args.policy.num_steps,
                device=args.policy.device,
                checkpoint_dir=checkpoint_dir,
            )


def _make_warmup_obs(env: EnvMode) -> dict:
    """Construct a dummy observation whose dtypes/shapes match real client requests."""
    if env in (EnvMode.ALOHA, EnvMode.ALOHA_SIM):
        return {
            "images": {
                "base_0_rgb": np.zeros((3, 224, 224), dtype=np.uint8),
                "left_wrist_0_rgb": np.zeros((3, 224, 224), dtype=np.uint8),
                "right_wrist_0_rgb": np.zeros((3, 224, 224), dtype=np.uint8),
            },
            "state": np.zeros((14,), dtype=np.float32),
            "prompt": "warmup",
        }
    if env == EnvMode.DROID:
        return _droid_policy.make_droid_example()
    if env == EnvMode.LIBERO:
        return _libero_policy.make_libero_example()
    raise ValueError(f"Unsupported environment mode for warmup: {env}")


def _warmup_policy(policy: _policy.Policy, env: EnvMode, rtc_mode: str, rtc_config: dict) -> None:
    """Pre-compile XLA graphs for standard `infer` and the active RTC path."""
    try:
        dummy_obs = _make_warmup_obs(env)
        t0 = time.monotonic()
        warmup_out = policy.infer(dummy_obs)
        infer_ms = (time.monotonic() - t0) * 1000.0

        rtc_ms: float | None = None
        if rtc_mode == "training" and hasattr(policy, "infer_with_rtc_prefix"):
            t1 = time.monotonic()
            policy.infer_with_rtc_prefix(
                dummy_obs,
                prev_action_chunk=warmup_out["actions"],
                inference_delay=1,
                executed_steps=0,
            )
            rtc_ms = (time.monotonic() - t1) * 1000.0
        elif rtc_mode == "inference" and hasattr(policy, "infer_with_rtc_guidance"):
            action_horizon = getattr(getattr(policy, "_model", None), "action_horizon", 50)
            delay = rtc_config.get("rtc_inference_delay", 5)
            exec_horizon = rtc_config.get("rtc_execute_horizon", 15)
            prefix_horizon = max(delay, action_horizon - exec_horizon)
            t1 = time.monotonic()
            policy.infer_with_rtc_guidance(
                dummy_obs,
                prev_action_chunk=warmup_out["actions"],
                inference_delay=delay,
                prefix_attention_horizon=prefix_horizon,
                prefix_attention_schedule=rtc_config.get("rtc_prefix_attention_schedule", "exp"),
                max_guidance_weight=rtc_config.get("rtc_max_guidance_weight", 5.0),
                executed_steps=0,
            )
            rtc_ms = (time.monotonic() - t1) * 1000.0

        if rtc_ms is not None:
            logging.info(
                "Startup XLA warmup complete (env=%s, rtc_mode=%s): infer=%.1f ms, rtc=%.1f ms",
                env.value,
                rtc_mode,
                infer_ms,
                rtc_ms,
            )
        else:
            logging.info(
                "Startup XLA warmup complete (env=%s, rtc_mode=%s): infer=%.1f ms",
                env.value,
                rtc_mode,
                infer_ms,
            )
    except Exception as e:
        logging.warning("Startup XLA warmup failed (%s); continuing server startup", e)


def main(args: Args) -> None:
    base_policy = create_policy(args)
    policy_metadata = base_policy.metadata
    policy = base_policy

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(base_policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    # 准备RTC配置 (not supported with Engine or ONNX mode)
    rtc_mode = args.rtc_mode
    if args.use_rtc_guidance and rtc_mode == "none":
        rtc_mode = "inference"
    if rtc_mode not in ("none", "inference", "training"):
        raise ValueError(f"Unsupported rtc_mode: {rtc_mode!r}. Expected 'none', 'inference', or 'training'.")

    is_engine_or_onnx = isinstance(args.policy, (Engine, ONNX, EngineSplit, ONNXSplit))
    if is_engine_or_onnx:
        if rtc_mode != "none":
            logging.warning("RTC guidance is not supported with TensorRT Engine or ONNX mode. Disabling RTC.")
            rtc_mode = "none"

    if rtc_mode == "training":
        model_config = getattr(getattr(base_policy, "_model", None), "config", None)
        if model_config is not None and not getattr(model_config, "rtc_training", False):
            logging.warning(
                "rtc_mode='training' enabled, but loaded model has config.rtc_training=False. "
                "Prefix conditioning quality may be degraded unless fine-tuned with rtc_training=True."
            )

    rtc_config = {
        "rtc_mode": rtc_mode,
        "use_rtc_guidance": rtc_mode == "inference",
        "rtc_inference_delay": args.rtc_inference_delay,
        "rtc_execute_horizon": args.rtc_execute_horizon,
        "rtc_prefix_attention_schedule": args.rtc_prefix_attention_schedule,
        "rtc_max_guidance_weight": args.rtc_max_guidance_weight,
    }

    if args.warmup and not is_engine_or_onnx:
        _warmup_policy(base_policy, args.env, rtc_mode, rtc_config)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
        rtc_config=rtc_config,
    )

    if rtc_mode != "none":
        logging.info(
            "RTC enabled: mode=%s, delay=%d, execute_horizon=%d, schedule=%s, weight=%.2f",
            rtc_mode,
            args.rtc_inference_delay,
            args.rtc_execute_horizon,
            args.rtc_prefix_attention_schedule,
            args.rtc_max_guidance_weight,
        )

    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
