# openpi-agilex

AgileX Robotics distribution of [openpi](https://github.com/Physical-Intelligence/openpi) for dual-arm hardware (ALOHA / Cobot Magic / Pika). Data collection: https://github.com/agilexrobotics/data_tools.

## Environment & Hardware

- Tested on Ubuntu 22.04 with NVIDIA GPU: Inference > 8 GB, LoRA fine-tuning > 22.5 GB, Full fine-tuning > 70 GB (use `fsdp_devices` in `TrainConfig` for multi-GPU).
- Install (`GIT_LFS_SKIP_SMUDGE=1` is required to pull LeRobot):
  ```bash
  git submodule update --init --recursive
  GIT_LFS_SKIP_SMUDGE=1 uv sync
  GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
  ```
- Base checkpoints (`gs://openpi-assets/checkpoints/pi05_base`, etc.) cache to `~/.cache/openpi`; override via `OPENPI_DATA_HOME`.

## Workflow

1. **Configure**: Define a `TrainConfig` in `src/openpi/training/config.py`.
2. **Norm stats**: `uv run scripts/compute_norm_stats.py --config-name <config>` (or `scripts/compute_stats_polars.py` for zero-JAX ALOHA Parquet fast path).
3. **Train** (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` raises JAX GPU allocation from 75% to 90%):
   ```bash
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config> --exp-name=<exp> --overwrite
   ```
4. **Serve** (default port `8010`, see `scripts/serve_policy.py`):
   ```bash
   uv run scripts/serve_policy.py policy:checkpoint --policy.config=<config> --policy.dir=<checkpoint_dir>
   ```
5. **Hardware inference** (ROS2, start `scripts/piper_FK-ros2.py` & `scripts/piper_IK-ros2.py` for `_l`/`_r` first):
   - ALOHA joint (`pi05_aloha`, `pi05_aloha_lora`): `scripts/aloha_inference-joint-ros2.py`
   - ALOHA pose (`pi05_aloha_pose`, `pi05_aloha_pose_lora`): `scripts/aloha_inference-pose-ros2.py`
   - Pika without header (`pi05_pika_no_header*`): `scripts/pika_inference-ros2.py`
   - Pika with header (`pi05_pika_with_header*`): `scripts/pika_inference-with_header-ros2.py`
