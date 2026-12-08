from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


def compute_rtc_prefix_weights(
    action_horizon: int,
    inference_delay: int,
    prefix_attention_horizon: int,
    remaining_steps: int,
    schedule: str = "exp",
) -> np.ndarray:
    """Compute per-timestep RTC prefix attention weights in [0, 1].

    Args:
        action_horizon: Fixed model action horizon length.
        inference_delay: Number of committed delay steps (weighted 1.0).
        prefix_attention_horizon: Total prefix horizon to attend to.
        remaining_steps: Number of unexecuted steps available from the previous chunk.
        schedule: Decay schedule for steps in [d, end): "zeros", "ones", "linear", or "exp".

    Returns:
        float32 numpy array of shape (action_horizon,) with values in [0.0, 1.0].
    """
    if schedule not in ("zeros", "ones", "linear", "exp"):
        raise ValueError(f"Invalid RTC prefix attention schedule: {schedule!r}")

    d = max(0, min(inference_delay, remaining_steps, action_horizon))
    end = max(d, min(prefix_attention_horizon, remaining_steps, action_horizon))

    weights = np.zeros((action_horizon,), dtype=np.float32)
    if d > 0:
        weights[:d] = 1.0

    if end > d:
        indices = np.arange(d, end, dtype=np.float64)
        if schedule == "zeros":
            weights[d:end] = 0.0
        elif schedule == "ones":
            weights[d:end] = 1.0
        elif schedule == "linear":
            weights[d:end] = ((end - indices) / max(end - d, 1)).astype(np.float32)
        elif schedule == "exp":
            c = (end - indices) / (end - d + 1.0)
            weights[d:end] = (c * np.expm1(c) / np.expm1(1.0)).astype(np.float32)

    return np.clip(weights, 0.0, 1.0).astype(np.float32)


def _get_norm_action_dim(transform: _transforms.DataTransformFn) -> int | None:
    """Recursively inspect input transforms for Normalize's action dimension."""
    if isinstance(transform, _transforms.CompositeTransform):
        for sub_transform in transform.transforms:
            dim = _get_norm_action_dim(sub_transform)
            if dim is not None:
                return dim
    elif isinstance(transform, _transforms.Normalize) and isinstance(transform.norm_stats, dict):
        action_stats = transform.norm_stats.get("actions")
        if action_stats is not None:
            for attr in ("mean", "q01"):
                val = getattr(action_stats, attr, None)
                if val is not None:
                    return int(np.asarray(val).shape[-1])
    return None


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._norm_action_dim = _get_norm_action_dim(self._input_transform)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
            self._has_rtc_support = False
            self._has_rtc_prefix_support = False
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._has_rtc_support = hasattr(model, "sample_actions_with_rtc_guidance")
            if self._has_rtc_support:
                self._sample_actions_with_rtc = nnx_utils.module_jit(model.sample_actions_with_rtc_guidance)
            self._has_rtc_prefix_support = hasattr(model, "sample_actions_with_rtc_prefix")
            if self._has_rtc_prefix_support:
                self._sample_actions_with_rtc_prefix = nnx_utils.module_jit(model.sample_actions_with_rtc_prefix)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state_original": inputs["state_original"] if inputs.get("state_original") is not None else inputs["state"],
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        model_time = time.monotonic() - start_time

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def _prepare_rtc_inputs(
        self,
        obs: dict,
        prev_action_chunk: np.ndarray,
        executed_steps: int,
    ) -> tuple[dict, _model.Observation, Any]:
        """Slice, tail-pad, and run `_input_transform` once for RTC prev_action_chunk."""
        executed_steps = max(0, int(executed_steps))
        prev_unexecuted = np.asarray(prev_action_chunk)[executed_steps:]
        remaining_steps = prev_unexecuted.shape[0]
        action_horizon = self._model.action_horizon

        # Pad or truncate along time axis to exact action_horizon by repeating the last valid row
        # so DeltaActions does not produce extreme outliers on the tail.
        if remaining_steps >= action_horizon:
            prev_padded = np.array(prev_unexecuted[:action_horizon], copy=True)
        else:
            pad_rows = np.repeat(prev_unexecuted[-1:], action_horizon - remaining_steps, axis=0)
            prev_padded = np.concatenate([prev_unexecuted, pad_rows], axis=0)

        if self._norm_action_dim is not None and prev_padded.shape[-1] > self._norm_action_dim:
            prev_padded = prev_padded[..., : self._norm_action_dim]

        # Copy obs, attach prev_padded as "actions", and run input transforms once.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs["actions"] = prev_padded
        inputs = self._input_transform(inputs)
        prev_chunk_jax = jnp.asarray(inputs.pop("actions"), dtype=jnp.float32)[np.newaxis, ...]
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        observation = _model.Observation.from_dict(inputs)
        return inputs, observation, prev_chunk_jax

    def infer_with_rtc_guidance(
        self,
        obs: dict,
        prev_action_chunk: np.ndarray,
        inference_delay: int,
        prefix_attention_horizon: int,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
        executed_steps: int = 0,
        delta_action_mask: np.ndarray | None = None,
    ) -> dict:
        """Infer actions with inference-time Real-Time Chunking (RTC) guidance."""
        del delta_action_mask  # Deprecated/unused; kept for backward compatibility.
        if not self._has_rtc_support:
            raise ValueError("Model does not support RTC guidance")

        executed_steps = max(0, int(executed_steps))
        prev_unexecuted = np.asarray(prev_action_chunk)[executed_steps:]
        remaining_steps = prev_unexecuted.shape[0]
        action_horizon = self._model.action_horizon

        prefix_weights = compute_rtc_prefix_weights(
            action_horizon=action_horizon,
            inference_delay=inference_delay,
            prefix_attention_horizon=prefix_attention_horizon,
            remaining_steps=remaining_steps,
            schedule=prefix_attention_schedule,
        )
        if remaining_steps <= 0 or float(prefix_weights.sum()) <= 0.0:
            return self.infer(obs)

        inputs, observation, prev_chunk_jax = self._prepare_rtc_inputs(obs, prev_action_chunk, executed_steps)
        self._rng, sample_rng = jax.random.split(self._rng)
        rtc_sample_kwargs = (
            {"num_steps": self._sample_kwargs["num_steps"]} if "num_steps" in self._sample_kwargs else {}
        )

        logging.debug(
            "RTC infer: delay=%d, horizon=%d, executed=%d, remaining=%d, schedule=%s, max_weight=%s, weight_sum=%.3f",
            inference_delay,
            prefix_attention_horizon,
            executed_steps,
            remaining_steps,
            prefix_attention_schedule,
            max_guidance_weight,
            float(prefix_weights.sum()),
        )

        start_time = time.monotonic()
        try:
            actions = self._sample_actions_with_rtc(
                sample_rng,
                observation,
                prev_chunk_jax,
                jnp.asarray(prefix_weights, dtype=jnp.float32),
                jnp.asarray(max_guidance_weight, dtype=jnp.float32),
                **rtc_sample_kwargs,
            )
            actions_np = np.asarray(actions)
            if np.isnan(actions_np).any():
                logging.warning("RTC guidance produced NaN actions; falling back to standard inference")
                actions = self._sample_actions(sample_rng, observation, **self._sample_kwargs)
                actions_np = np.asarray(actions)
        except Exception as e:
            logging.warning("RTC guidance failed (%s); falling back to standard inference", e)
            actions = self._sample_actions(sample_rng, observation, **self._sample_kwargs)
            actions_np = np.asarray(actions)

        model_time = time.monotonic() - start_time
        outputs = {
            "state_original": inputs["state_original"] if inputs.get("state_original") is not None else inputs["state"],
            "state": inputs["state"],
            "actions": actions_np,
        }
        # Unbatch and convert to np.ndarray.
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def infer_with_rtc_prefix(
        self,
        obs: dict,
        prev_action_chunk: np.ndarray,
        inference_delay: int,
        executed_steps: int = 0,
    ) -> dict:
        """Infer actions with training-time Real-Time Chunking (RTC) prefix conditioning."""
        if not self._has_rtc_prefix_support:
            raise ValueError("Model does not support training-time RTC prefix conditioning")

        executed_steps = max(0, int(executed_steps))
        prev_unexecuted = np.asarray(prev_action_chunk)[executed_steps:]
        remaining_steps = prev_unexecuted.shape[0]
        action_horizon = self._model.action_horizon

        effective_delay = max(0, min(int(inference_delay), remaining_steps, action_horizon))
        model_config = getattr(self._model, "config", None)
        if model_config is not None and getattr(model_config, "rtc_training", False):
            rtc_max_delay = getattr(model_config, "rtc_max_delay", None)
            if rtc_max_delay is not None and effective_delay > rtc_max_delay:
                logging.warning(
                    "Requested RTC inference_delay=%d exceeds model rtc_max_delay=%d; clamping to %d",
                    effective_delay,
                    rtc_max_delay,
                    rtc_max_delay,
                )
                effective_delay = int(rtc_max_delay)

        if remaining_steps <= 0 or effective_delay <= 0:
            return self.infer(obs)

        inputs, observation, prev_chunk_jax = self._prepare_rtc_inputs(obs, prev_action_chunk, executed_steps)
        self._rng, sample_rng = jax.random.split(self._rng)
        rtc_sample_kwargs = (
            {"num_steps": self._sample_kwargs["num_steps"]} if "num_steps" in self._sample_kwargs else {}
        )

        logging.debug(
            "RTC prefix infer: requested_delay=%d, effective_delay=%d, executed=%d, remaining=%d",
            inference_delay,
            effective_delay,
            executed_steps,
            remaining_steps,
        )

        start_time = time.monotonic()
        try:
            actions = self._sample_actions_with_rtc_prefix(
                sample_rng,
                observation,
                prev_chunk_jax,
                jnp.asarray(effective_delay, dtype=jnp.int32),
                **rtc_sample_kwargs,
            )
            actions_np = np.asarray(actions)
            if np.isnan(actions_np).any():
                logging.warning("RTC prefix inference produced NaN actions; falling back to standard inference")
                actions = self._sample_actions(sample_rng, observation, **self._sample_kwargs)
                actions_np = np.asarray(actions)
        except Exception as e:
            logging.warning("RTC prefix inference failed (%s); falling back to standard inference", e)
            actions = self._sample_actions(sample_rng, observation, **self._sample_kwargs)
            actions_np = np.asarray(actions)

        model_time = time.monotonic() - start_time
        outputs = {
            "state_original": inputs["state_original"] if inputs.get("state_original") is not None else inputs["state"],
            "state": inputs["state"],
            "actions": actions_np,
        }
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    def _record(self, obs: dict, results: dict) -> None:
        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))

    @property
    def _model(self) -> Any:
        return getattr(self._policy, "_model", None)

    @property
    def metadata(self) -> dict[str, Any]:
        return getattr(self._policy, "metadata", {})

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)
        self._record(obs, results)
        return results

    def infer_with_rtc_prefix(self, *args: Any, **kwargs: Any) -> dict:
        obs = args[0] if args else kwargs["obs"]
        results = self._policy.infer_with_rtc_prefix(*args, **kwargs)
        self._record(obs, results)
        return results

    def infer_with_rtc_guidance(self, *args: Any, **kwargs: Any) -> dict:
        obs = args[0] if args else kwargs["obs"]
        results = self._policy.infer_with_rtc_guidance(*args, **kwargs)
        self._record(obs, results)
        return results
