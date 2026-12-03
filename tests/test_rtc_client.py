"""Unit tests for Phase 2 ROS 2 client low-latency & RTC adaptation fixes.

Tests `scripts/aloha_inference-joint-ros2.py` without requiring ROS 2 (`rclpy`),
OpenCV (`cv2`), or JAX, by parsing and executing the target functions/blocks via AST:
1. `get_camera_color()` has no `cv2.imencode` / `cv2.imdecode` JPEG roundtrip and
   preserves exact pixel values, dtypes, and shapes (both unpadded and padded).
2. `ema_infer_s` cold-start fix in `RosOperator.model_inference`:
   - Initialized to `0.12` (not `0.25`).
   - Updates starting at `chunk_count >= 1`: at `chunk_count == 1` with valid
     `0.01 <= infer_dur_s <= 2.0`, initializes directly to `infer_dur_s`; subsequent
     chunks apply `0.7 * ema_infer_s + 0.3 * infer_dur_s`; invalid/outlier durations
     are ignored.
3. `--pos_lookahead_step` RTC adaptation in `get_arguments()`:
   - Tracks `pos_lookahead_step_explicit`.
   - Defaults to `15` when `--use_rtc_guidance` is enabled and `--pos_lookahead_step`
     is not explicitly passed (remains `50` when RTC is disabled).
   - Respects explicit values and emits a `[WARN]` when `--use_rtc_guidance` is enabled
     with an overly large value (`>= chunk_size - 5`).
"""

from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ALOHA_ROS2_PATH = REPO_ROOT / "scripts" / "aloha_inference-joint-ros2.py"


def _parse_client_source() -> tuple[str, ast.Module]:
    src = ALOHA_ROS2_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    return src, tree


def _load_get_camera_color(cv2_stub: Any):
    """Extract `_hwc_to_chw` and `get_camera_color` from the ROS 2 client via AST."""
    src, tree = _parse_client_source()
    ns: dict[str, Any] = {"np": np, "cv2": cv2_stub}
    for fn_name in ("_hwc_to_chw", "get_camera_color"):
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        fn_src = ast.get_source_segment(src, fn_node)
        assert fn_src is not None
        exec(compile(fn_src, str(ALOHA_ROS2_PATH), "exec"), ns)
    return ns["get_camera_color"]


def _load_get_arguments():
    """Extract `get_arguments` from the ROS 2 client via AST."""
    src, tree = _parse_client_source()
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_arguments")
    fn_src = ast.get_source_segment(src, fn_node)
    assert fn_src is not None
    ns: dict[str, Any] = {"argparse": argparse}
    exec(compile(fn_src, str(ALOHA_ROS2_PATH), "exec"), ns)
    return ns["get_arguments"]


def _make_no_jpeg_cv2_stub() -> types.SimpleNamespace:
    """Fake `cv2` that fails loudly if `imencode` or `imdecode` is ever invoked."""

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("cv2.imencode / cv2.imdecode must NOT be called in get_camera_color()")

    def _copy_make_border(img, top, bottom, left, right, border_type, value=0):
        assert border_type == 0
        return np.pad(
            img,
            ((top, bottom), (left, right), (0, 0)),
            mode="constant",
            constant_values=value,
        )

    return types.SimpleNamespace(
        imencode=_forbidden,
        imdecode=_forbidden,
        IMREAD_COLOR=1,
        BORDER_CONSTANT=0,
        copyMakeBorder=_copy_make_border,
    )


def _extract_ema_init_and_updater():
    """Extract initial `ema_infer_s` constant and compiled EMA update `if` block from `RosOperator.model_inference`."""
    _, tree = _parse_client_source()
    ros_op_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RosOperator")
    infer_fn = next(n for n in ros_op_cls.body if isinstance(n, ast.FunctionDef) and n.name == "model_inference")

    # 1. Find initial constant assignment `ema_infer_s = <float>`
    init_values: list[float] = []
    for node in ast.walk(infer_fn):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "ema_infer_s"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (int, float))
        ):
            init_values.append(float(node.value.value))
    assert len(init_values) == 1, f"Expected exactly 1 constant init for ema_infer_s, found {init_values}"

    # 2. Find the outer `if` statement in `model_inference` that checks `chunk_count` and updates `ema_infer_s`
    def _mentions_name(node: ast.AST, target: str) -> bool:
        return any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(node))

    def _assigns_ema(node: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "ema_infer_s" for t in n.targets)
            for n in ast.walk(node)
        )

    ema_if_nodes = [
        node
        for node in ast.walk(infer_fn)
        if isinstance(node, ast.If)
        and _mentions_name(node.test, "chunk_count")
        and _mentions_name(node.test, "infer_dur_s")
        and _assigns_ema(node)
    ]
    assert len(ema_if_nodes) == 1, (
        f"Expected 1 EMA update `if` block in RosOperator.model_inference, found {len(ema_if_nodes)}"
    )
    ema_if_node = ema_if_nodes[0]

    # Wrap the extracted AST `if` statement into a callable function:
    #   def _run_ema_update(ema_infer_s, chunk_count, infer_dur_s):
    #       <ema_if_node>
    #       return ema_infer_s
    wrapper = ast.Module(
        body=[
            ast.FunctionDef(
                name="_run_ema_update",
                args=ast.arguments(
                    posonlyargs=[],
                    args=[
                        ast.arg(arg="ema_infer_s"),
                        ast.arg(arg="chunk_count"),
                        ast.arg(arg="infer_dur_s"),
                    ],
                    kwonlyargs=[],
                    kw_defaults=[],
                    defaults=[],
                ),
                body=[
                    ema_if_node,
                    ast.Return(value=ast.Name(id="ema_infer_s", ctx=ast.Load())),
                ],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(wrapper)
    ns: dict[str, Any] = {}
    exec(compile(wrapper, str(ALOHA_ROS2_PATH), "exec"), ns)
    return init_values[0], ns["_run_ema_update"]


# ---------------------------------------------------------------------------
# 1. Tests for get_camera_color() — No JPEG roundtrip
# ---------------------------------------------------------------------------


class TestGetCameraColorNoJpegRoundtrip:
    def test_ast_contains_no_imencode_or_imdecode(self):
        _, tree = _parse_client_source()
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_camera_color")

        forbidden_attrs = [
            node.attr
            for node in ast.walk(fn_node)
            if isinstance(node, ast.Attribute) and node.attr in ("imencode", "imdecode")
        ]
        assert forbidden_attrs == [], f"get_camera_color() must not call cv2.imencode/imdecode: {forbidden_attrs}"

        jpg_literals = [
            node.value
            for node in ast.walk(fn_node)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "jpg" in node.value.lower()
        ]
        assert jpg_literals == [], f"Unexpected JPEG literal in get_camera_color(): {jpg_literals}"

    def test_preserves_exact_pixels_shape_and_dtype_without_jpeg(self):
        get_camera_color = _load_get_camera_color(_make_no_jpeg_cv2_stub())

        rng = np.random.default_rng(123)
        camera_names = ["left", "front", "right"]
        history_num = 2
        h, w = 24, 32
        camera_color = {
            cam: [rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(history_num)]
            for cam in camera_names
        }
        # Inject sharp 1-pixel alternating pattern that lossy JPEG would blur
        camera_color["front"][0][::2, ::2, :] = 255
        camera_color["front"][0][1::2, 1::2, :] = 0

        out = get_camera_color(camera_names, history_num, camera_color, pad_to_1280x720=False)

        assert out.shape == (1, len(camera_names), history_num, 3, h, w)
        assert out.dtype == np.float32

        for c_idx, cam in enumerate(camera_names):
            for h_idx in range(history_num):
                expected = np.transpose(camera_color[cam][h_idx], (2, 0, 1)).astype(np.float32)
                np.testing.assert_array_equal(out[0, c_idx, h_idx], expected)

    def test_pad_to_1280x720_preserves_center_pixels_without_jpeg(self):
        get_camera_color = _load_get_camera_color(_make_no_jpeg_cv2_stub())

        # Smaller than 1280x720 -> padded with zeros
        small_img = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3) % 256
        small_img = small_img.astype(np.uint8)
        out_pad = get_camera_color(["front"], 1, {"front": [small_img]}, pad_to_1280x720=True)
        assert out_pad.shape == (1, 1, 1, 3, 720, 1280)
        assert out_pad.dtype == np.float32
        # Centered: top/bottom pad = (720 - 480) // 2 = 120, left/right pad = (1280 - 640) // 2 = 320
        center = out_pad[0, 0, 0, :, 120:600, 320:960]
        np.testing.assert_array_equal(center, np.transpose(small_img, (2, 0, 1)).astype(np.float32))
        assert float(out_pad[0, 0, 0, :, :120, :].max()) == 0.0
        assert float(out_pad[0, 0, 0, :, :, :320].max()) == 0.0

        # Larger than 1280x720 -> center cropped
        large_img = np.full((800, 1400, 3), 77, dtype=np.uint8)
        large_img[40:760, 60:1340, :] = 123
        out_crop = get_camera_color(["front"], 1, {"front": [large_img]}, pad_to_1280x720=True)
        assert out_crop.shape == (1, 1, 1, 3, 720, 1280)
        np.testing.assert_array_equal(out_crop[0, 0, 0], np.full((3, 720, 1280), 123.0, dtype=np.float32))


# ---------------------------------------------------------------------------
# 2. Tests for ema_infer_s cold-start fix
# ---------------------------------------------------------------------------


class TestEmaInferColdStartFix:
    def test_initial_ema_infer_s_is_0_12(self):
        init_val, _ = _extract_ema_init_and_updater()
        assert init_val == pytest.approx(0.12)

    def test_chunk_1_initializes_ema_directly_to_measured_duration(self):
        init_val, run_ema_update = _extract_ema_init_and_updater()
        measured_first = 0.085
        updated = run_ema_update(init_val, chunk_count=1, infer_dur_s=measured_first)
        assert updated == pytest.approx(measured_first)

        # Verify downstream auto rtc_delay at 30 Hz reflects ~85ms (3 steps), not cold-start 250ms (8 steps)
        rtc_delay = max(1, math.ceil(updated * 30.0))
        assert rtc_delay == 3

    def test_subsequent_chunks_apply_0_7_0_3_ema(self):
        _, run_ema_update = _extract_ema_init_and_updater()
        ema = run_ema_update(0.12, chunk_count=1, infer_dur_s=0.085)
        assert ema == pytest.approx(0.085)

        ema = run_ema_update(ema, chunk_count=2, infer_dur_s=0.105)
        assert ema == pytest.approx(0.7 * 0.085 + 0.3 * 0.105)

        ema_prev = ema
        ema = run_ema_update(ema, chunk_count=3, infer_dur_s=0.120)
        assert ema == pytest.approx(0.7 * ema_prev + 0.3 * 0.120)

    @pytest.mark.parametrize("bad_dur", [None, -0.5, 0.0, 0.009, 2.001, 5.0])
    def test_invalid_or_outlier_durations_are_ignored(self, bad_dur):
        _, run_ema_update = _extract_ema_init_and_updater()
        assert run_ema_update(0.12, chunk_count=1, infer_dur_s=bad_dur) == pytest.approx(0.12)
        assert run_ema_update(0.09, chunk_count=2, infer_dur_s=bad_dur) == pytest.approx(0.09)

    def test_chunk_count_zero_does_not_update(self):
        _, run_ema_update = _extract_ema_init_and_updater()
        assert run_ema_update(0.12, chunk_count=0, infer_dur_s=0.08) == pytest.approx(0.12)

    def test_inclusive_duration_bounds_accepted(self):
        _, run_ema_update = _extract_ema_init_and_updater()
        assert run_ema_update(0.12, chunk_count=1, infer_dur_s=0.01) == pytest.approx(0.01)
        assert run_ema_update(0.12, chunk_count=1, infer_dur_s=2.0) == pytest.approx(2.0)
        assert run_ema_update(0.10, chunk_count=2, infer_dur_s=0.01) == pytest.approx(0.7 * 0.10 + 0.3 * 0.01)
        assert run_ema_update(0.10, chunk_count=2, infer_dur_s=2.0) == pytest.approx(0.7 * 0.10 + 0.3 * 2.0)


# ---------------------------------------------------------------------------
# 3. Tests for --pos_lookahead_step RTC adaptation & warning
# ---------------------------------------------------------------------------


class TestPosLookaheadStepRtcAdaptation:
    def test_default_without_rtc_remains_50(self, capsys: pytest.CaptureFixture[str]):
        get_arguments = _load_get_arguments()
        args = get_arguments([])
        captured = capsys.readouterr()

        assert args.use_rtc_guidance is False
        assert args.pos_lookahead_step == 50
        assert args.pos_lookahead_step_explicit is False
        assert "[WARN]" not in captured.out + captured.err

    def test_default_with_rtc_is_15(self, capsys: pytest.CaptureFixture[str]):
        get_arguments = _load_get_arguments()
        args = get_arguments(["--use_rtc_guidance"])
        captured = capsys.readouterr()

        assert args.use_rtc_guidance is True
        assert args.pos_lookahead_step == 15
        assert args.pos_lookahead_step_explicit is False
        assert "[WARN]" not in captured.out + captured.err

    @pytest.mark.parametrize("safe_step", ["10", "20", "44"])
    def test_explicit_safe_value_with_rtc_respected_without_warning(
        self, capsys: pytest.CaptureFixture[str], safe_step: str
    ):
        get_arguments = _load_get_arguments()
        args = get_arguments(["--use_rtc_guidance", "--pos_lookahead_step", safe_step])
        captured = capsys.readouterr()

        assert args.pos_lookahead_step == int(safe_step)
        assert args.pos_lookahead_step_explicit is True
        assert "[WARN]" not in captured.out + captured.err

    @pytest.mark.parametrize(
        ("cli_args", "expected_step"),
        [
            (["--use_rtc_guidance", "--pos_lookahead_step", "45"], 45),
            (["--use_rtc_guidance", "--pos_lookahead_step", "50"], 50),
            (["--use_rtc_guidance", "--chunk_size", "20", "--pos_lookahead_step", "15"], 15),
        ],
    )
    def test_explicit_overly_large_value_with_rtc_emits_warning(
        self,
        capsys: pytest.CaptureFixture[str],
        cli_args: list[str],
        expected_step: int,
    ):
        get_arguments = _load_get_arguments()
        args = get_arguments(cli_args)
        captured = capsys.readouterr()
        combined = captured.out + captured.err

        assert args.pos_lookahead_step == expected_step
        assert args.pos_lookahead_step_explicit is True
        assert "[WARN]" in combined
        assert "pos_lookahead_step" in combined

    def test_explicit_50_without_rtc_does_not_warn(self, capsys: pytest.CaptureFixture[str]):
        get_arguments = _load_get_arguments()
        args = get_arguments(["--pos_lookahead_step", "50"])
        captured = capsys.readouterr()

        assert args.use_rtc_guidance is False
        assert args.pos_lookahead_step == 50
        assert args.pos_lookahead_step_explicit is True
        assert "[WARN]" not in captured.out + captured.err
