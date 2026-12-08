"""Unit tests for Issue #13: backward-compatible JPEG image compression over WebSocket.

Covers:
1. `image_codec.encode_jpeg` / `decode_jpeg` / `is_jpeg_payload`:
   - Exact RGB channel order preservation (pure red, green, blue patches) in BOTH
     CHW `(3, 224, 224)` and HWC `(224, 224, 3)` layouts, for both OpenCV (`cv2`)
     and Pillow (`PIL`) backends — including cross-backend `cv2 -> PIL` and `PIL -> cv2`.
   - Degenerate `(3, W, 3)` shape treated as `"hwc"`.
   - Bytes keys (`b"__jpeg__"`, `b"data"`, `b"layout"`) tolerated on decode.
   - Corrupt / empty JPEG bytes, invalid quality, and unknown layouts raise `ValueError`.
2. `image_codec.compress_obs_images` / `decompress_obs_images`:
   - Compression ratio < 20% on a realistic 3x(3, 224, 224) uint8 observation.
   - Backward compatibility: raw `np.ndarray` images under `"images"` and `"image"` pass
     through `decompress_obs_images` untouched with exact bit equality.
   - Safety: caller's `obs` and `obs["images"]` are never mutated; `"depths"`, float32
     arrays, single-channel arrays, and already-encoded dicts are left untouched.
   - `quality=None` and `quality=0` disable compression.
3. `WebsocketClientPolicy` configuration & end-to-end `WebsocketPolicyServer._handler`:
   - Default `jpeg_quality=95`, `OPENPI_JPEG_QUALITY` env var overrides (`"80"`, `"0"`,
     `"none"`, `"false"`, `"off"`), and explicit `jpeg_quality=None` / `0` / `90`.
   - End-to-end client -> packed transport -> server `_handler` round-trip for BOTH
     `infer` and `infer_with_rtc_guidance`, plus legacy raw-ndarray client compatibility.
4. Real-codec tests (executed automatically when real `cv2`, `PIL`, and/or `msgpack`
   are installed in the environment).
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import pickle
import struct
import sys
import types
from typing import Any
import zlib

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_PKG_ROOT = REPO_ROOT / "packages" / "openpi-client" / "src" / "openpi_client"
CODEC_PATH = CLIENT_PKG_ROOT / "image_codec.py"
CLIENT_PATH = CLIENT_PKG_ROOT / "websocket_client_policy.py"
MSGPACK_PATH = CLIENT_PKG_ROOT / "msgpack_numpy.py"
SERVER_PATH = REPO_ROOT / "src" / "openpi" / "serving" / "websocket_policy_server.py"

try:
    import cv2 as _real_cv2
except ImportError:
    _real_cv2 = None

try:
    from PIL import Image as _RealPilImage
except ImportError:
    _RealPilImage = None

try:
    import msgpack as _real_msgpack
except ImportError:
    _real_msgpack = None

_FAKE_MAGIC = b"FJPG\x01"


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_rgb_patch_image_hwc(h: int = 224, w: int = 224) -> np.ndarray:
    """Create a synthetic (H, W, 3) uint8 RGB image with distinct R, G, B, and gradient regions."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    third = w // 3
    img[:, :third, :] = (255, 0, 0)  # pure Red
    img[:, third : 2 * third, :] = (0, 255, 0)  # pure Green
    img[:, 2 * third :, :] = (0, 0, 255)  # pure Blue
    return img


def _make_realistic_obs(h: int = 224, w: int = 224) -> dict[str, Any]:
    """Create an ALOHA-like 3-camera CHW observation with smooth gradients + patches."""
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    cam_high_hwc = np.stack(
        [
            np.broadcast_to(y, (h, w)),
            np.broadcast_to(x, (h, w)),
            ((y.astype(np.uint16) + x.astype(np.uint16)) // 2).astype(np.uint8),
        ],
        axis=-1,
    )
    cam_left_hwc = _make_rgb_patch_image_hwc(h, w)
    cam_right_hwc = np.roll(cam_high_hwc, shift=40, axis=1)
    return {
        "images": {
            "cam_high": np.ascontiguousarray(np.transpose(cam_high_hwc, (2, 0, 1))),
            "cam_left_wrist": np.ascontiguousarray(np.transpose(cam_left_hwc, (2, 0, 1))),
            "cam_right_wrist": np.ascontiguousarray(np.transpose(cam_right_hwc, (2, 0, 1))),
        },
        "depths": {
            "cam_high": np.ones((h, w), dtype=np.float32) * 1.25,
        },
        "state": np.linspace(-0.5, 0.5, 14, dtype=np.float32),
        "prompt": "fold the shirt",
    }


def _fake_jpeg_encode_rgb(img_rgb: np.ndarray, quality: int) -> bytes:
    """Faithful test codec: stores canonical RGB image compressed with zlib."""
    assert img_rgb.ndim == 3
    assert img_rgb.shape[2] == 3
    assert img_rgb.dtype == np.uint8
    h, w, _ = img_rgb.shape
    payload = zlib.compress(np.ascontiguousarray(img_rgb).tobytes(), level=6)
    return _FAKE_MAGIC + struct.pack(">HHB", h, w, quality) + payload


def _fake_jpeg_decode_rgb(data: bytes) -> np.ndarray | None:
    header_len = len(_FAKE_MAGIC) + 5
    if len(data) < header_len or not data.startswith(_FAKE_MAGIC):
        return None
    h, w, _ = struct.unpack(">HHB", data[len(_FAKE_MAGIC) : header_len])
    try:
        raw = zlib.decompress(data[header_len:])
    except zlib.error:
        return None
    if len(raw) != h * w * 3:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()


def _make_fake_cv2() -> types.SimpleNamespace:
    """Stub mimicking OpenCV's BGR convention and `imencode`/`imdecode` contracts."""
    calls: list[dict[str, Any]] = []

    def imencode(ext: str, img_bgr: np.ndarray, params: list[int]):
        assert ext == ".jpg"
        assert len(params) == 2
        assert params[0] == 1
        quality = int(params[1])
        # OpenCV expects BGR; convert BGR -> canonical RGB for wire storage.
        img_rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
        encoded = _fake_jpeg_encode_rgb(img_rgb, quality)
        calls.append({"op": "encode", "quality": quality, "shape": img_bgr.shape})
        return True, np.frombuffer(encoded, dtype=np.uint8)

    def imdecode(arr: np.ndarray, flag: int):
        assert flag == 1
        img_rgb = _fake_jpeg_decode_rgb(bytes(arr))
        calls.append({"op": "decode", "ok": img_rgb is not None})
        if img_rgb is None:
            return None
        # OpenCV returns BGR.
        return np.ascontiguousarray(img_rgb[:, :, ::-1])

    return types.SimpleNamespace(
        IMWRITE_JPEG_QUALITY=1,
        IMREAD_COLOR=1,
        imencode=imencode,
        imdecode=imdecode,
        calls=calls,
    )


def _make_fake_pil_image() -> types.SimpleNamespace:
    """Stub mimicking Pillow's RGB convention and `Image.fromarray`/`Image.open` contracts."""
    calls: list[dict[str, Any]] = []

    class _FakeImg:
        def __init__(self, arr_rgb: np.ndarray):
            self._arr = arr_rgb

        def save(self, buf, format: str = "JPEG", quality: int = 95):
            assert format == "JPEG"
            calls.append({"op": "encode", "quality": quality, "shape": self._arr.shape})
            buf.write(_fake_jpeg_encode_rgb(self._arr, int(quality)))

        def convert(self, mode: str):
            assert mode == "RGB"
            return self

        def __array__(self, dtype=None, copy=None):
            return self._arr.astype(dtype) if dtype is not None else self._arr

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def fromarray(arr: np.ndarray, mode: str = "RGB"):
        assert mode == "RGB"
        return _FakeImg(np.asarray(arr, dtype=np.uint8).copy())

    def open_img(bio):
        data = bio.read()
        img_rgb = _fake_jpeg_decode_rgb(data)
        calls.append({"op": "decode", "ok": img_rgb is not None})
        if img_rgb is None:
            raise OSError("cannot identify image file")
        return _FakeImg(img_rgb)

    return types.SimpleNamespace(fromarray=fromarray, open=open_img, calls=calls)


def _load_codec_with_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_cv2: bool = True,
    use_pil: bool = True,
):
    codec = _load_module_from_path("_test_openpi_image_codec", CODEC_PATH)
    fake_cv2 = _make_fake_cv2() if use_cv2 else None
    fake_pil = _make_fake_pil_image() if use_pil else None
    monkeypatch.setattr(codec, "cv2", fake_cv2)
    monkeypatch.setattr(codec, "Image", fake_pil)
    return codec, fake_cv2, fake_pil


def _install_transport_stubs(monkeypatch: pytest.MonkeyPatch, codec_mod: types.ModuleType):
    """Install in-memory websockets & msgpack_numpy stubs wired to *codec_mod*."""
    if _real_msgpack is not None:
        msgpack_mod = _load_module_from_path("_test_openpi_msgpack_numpy", MSGPACK_PATH)
    else:
        msgpack_mod = types.ModuleType("openpi_client.msgpack_numpy")

        class _Packer:
            def pack(self, obj):
                return pickle.dumps(obj)

        msgpack_mod.Packer = _Packer
        msgpack_mod.packb = pickle.dumps
        msgpack_mod.unpackb = pickle.loads

    base_policy_mod = types.ModuleType("openpi_client.base_policy")

    class _BasePolicy:
        def infer(self, obs: dict) -> dict:
            raise NotImplementedError

        def reset(self) -> None:
            pass

    base_policy_mod.BasePolicy = _BasePolicy

    openpi_client_mod = types.ModuleType("openpi_client")
    openpi_client_mod.base_policy = base_policy_mod
    openpi_client_mod.msgpack_numpy = msgpack_mod
    openpi_client_mod.image_codec = codec_mod

    class _ConnectionClosedError(Exception):
        pass

    ws_mod = types.ModuleType("websockets")
    ws_mod.__path__ = []
    ws_mod.ConnectionClosed = _ConnectionClosedError
    ws_frames = types.ModuleType("websockets.frames")
    ws_frames.CloseCode = types.SimpleNamespace(INTERNAL_ERROR=1011)
    ws_mod.frames = ws_frames

    ws_async = types.ModuleType("websockets.asyncio")
    ws_async.__path__ = []
    ws_server = types.ModuleType("websockets.asyncio.server")
    ws_server.ServerConnection = object
    ws_server.Request = object
    ws_server.Response = object
    ws_async.server = ws_server
    ws_mod.asyncio = ws_async

    ws_sync = types.ModuleType("websockets.sync")
    ws_sync.__path__ = []
    ws_sync_client = types.ModuleType("websockets.sync.client")
    ws_sync_client.ClientConnection = object
    ws_sync_client.connect = None
    ws_sync.client = ws_sync_client
    ws_mod.sync = ws_sync

    for name, mod in {
        "openpi_client": openpi_client_mod,
        "openpi_client.base_policy": base_policy_mod,
        "openpi_client.msgpack_numpy": msgpack_mod,
        "openpi_client.image_codec": codec_mod,
        "websockets": ws_mod,
        "websockets.frames": ws_frames,
        "websockets.asyncio": ws_async,
        "websockets.asyncio.server": ws_server,
        "websockets.sync": ws_sync,
        "websockets.sync.client": ws_sync_client,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    client_mod = _load_module_from_path("_test_ws_client_jpeg", CLIENT_PATH)
    server_mod = _load_module_from_path("_test_ws_server_jpeg", SERVER_PATH)
    assert server_mod.image_codec is codec_mod
    return client_mod, server_mod, msgpack_mod, ws_sync_client, _ConnectionClosedError


# ---------------------------------------------------------------------------
# 1. Codec unit tests (OpenCV path, Pillow fallback, cross-backend RGB order)
# ---------------------------------------------------------------------------


class TestImageCodecUnit:
    @pytest.mark.parametrize("backend", ["cv2", "pil"])
    @pytest.mark.parametrize("layout", ["hwc", "chw"])
    def test_rgb_channel_order_preserved_without_bgr_swap(
        self, monkeypatch: pytest.MonkeyPatch, backend: str, layout: str
    ):
        codec, fake_cv2, fake_pil = _load_codec_with_stubs(
            monkeypatch, use_cv2=(backend == "cv2"), use_pil=(backend == "pil")
        )
        img_hwc = _make_rgb_patch_image_hwc(224, 224)
        img_in = np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1))) if layout == "chw" else img_hwc

        payload = codec.encode_jpeg(img_in, quality=95)
        assert codec.is_jpeg_payload(payload) is True
        assert payload["__jpeg__"] is True
        assert payload["layout"] == layout
        assert isinstance(payload["data"], bytes)
        assert len(payload["data"]) > 0

        decoded = codec.decode_jpeg(payload)
        assert decoded.shape == img_in.shape
        assert decoded.dtype == np.uint8

        decoded_hwc = np.transpose(decoded, (1, 2, 0)) if layout == "chw" else decoded
        third = 224 // 3
        # Pure Red patch: R high, G & B near zero (would fail immediately on RGB/BGR swap).
        assert decoded_hwc[112, third // 2, 0] > 240
        assert decoded_hwc[112, third // 2, 1] < 15
        assert decoded_hwc[112, third // 2, 2] < 15
        # Pure Green patch
        assert decoded_hwc[112, third + third // 2, 0] < 15
        assert decoded_hwc[112, third + third // 2, 1] > 240
        assert decoded_hwc[112, third + third // 2, 2] < 15
        # Pure Blue patch
        assert decoded_hwc[112, 2 * third + third // 2, 0] < 15
        assert decoded_hwc[112, 2 * third + third // 2, 1] < 15
        assert decoded_hwc[112, 2 * third + third // 2, 2] > 240

        if backend == "cv2":
            assert fake_cv2 is not None
            assert len(fake_cv2.calls) == 2
        else:
            assert fake_pil is not None
            assert len(fake_pil.calls) == 2

    def test_cross_backend_cv2_and_pil_agree_on_rgb_order(self, monkeypatch: pytest.MonkeyPatch):
        codec, fake_cv2, fake_pil = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=True)
        img_chw = np.ascontiguousarray(np.transpose(_make_rgb_patch_image_hwc(64, 96), (2, 0, 1)))

        # Encode with cv2, decode with PIL
        monkeypatch.setattr(codec, "cv2", fake_cv2)
        monkeypatch.setattr(codec, "Image", None)
        payload_from_cv2 = codec.encode_jpeg(img_chw, quality=92)

        monkeypatch.setattr(codec, "cv2", None)
        monkeypatch.setattr(codec, "Image", fake_pil)
        decoded_by_pil = codec.decode_jpeg(payload_from_cv2)
        np.testing.assert_array_equal(decoded_by_pil, img_chw)

        # Encode with PIL, decode with cv2
        payload_from_pil = codec.encode_jpeg(img_chw, quality=92)
        monkeypatch.setattr(codec, "cv2", fake_cv2)
        monkeypatch.setattr(codec, "Image", None)
        decoded_by_cv2 = codec.decode_jpeg(payload_from_pil)
        np.testing.assert_array_equal(decoded_by_cv2, img_chw)

    def test_ambiguous_3xwx3_shape_treated_as_hwc(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        img = np.arange(3 * 8 * 3, dtype=np.uint8).reshape(3, 8, 3)
        payload = codec.encode_jpeg(img, quality=95)
        assert payload["layout"] == "hwc"
        decoded = codec.decode_jpeg(payload)
        assert decoded.shape == (3, 8, 3)
        np.testing.assert_array_equal(decoded, img)

    def test_bytes_keys_payload_supported_on_decode(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        img_chw = np.ascontiguousarray(np.transpose(_make_rgb_patch_image_hwc(32, 48), (2, 0, 1)))
        payload = codec.encode_jpeg(img_chw, quality=95)
        bytes_payload = {
            b"__jpeg__": True,
            b"data": payload["data"],
            b"layout": b"chw",
        }
        assert codec.is_jpeg_payload(bytes_payload) is True
        decoded = codec.decode_jpeg(bytes_payload)
        assert decoded.shape == img_chw.shape
        np.testing.assert_array_equal(decoded, img_chw)

    @pytest.mark.parametrize("bad_quality", [0, -1, 101, 150, True, False, 95.5, "95"])
    def test_invalid_quality_raises_value_error(self, monkeypatch: pytest.MonkeyPatch, bad_quality: Any):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        img = _make_rgb_patch_image_hwc(16, 16)
        with pytest.raises(ValueError, match="quality"):
            codec.encode_jpeg(img, quality=bad_quality)

    @pytest.mark.parametrize("backend", ["cv2", "pil"])
    @pytest.mark.parametrize("bad_bytes", [b"", b"not-a-valid-jpeg-stream"])
    def test_corrupt_or_empty_jpeg_bytes_raise_value_error(
        self, monkeypatch: pytest.MonkeyPatch, backend: str, bad_bytes: bytes
    ):
        codec, _, _ = _load_codec_with_stubs(
            monkeypatch, use_cv2=(backend == "cv2"), use_pil=(backend == "pil")
        )
        with pytest.raises(ValueError, match="JPEG"):
            codec.decode_jpeg({"__jpeg__": True, "data": bad_bytes, "layout": "hwc"})

    def test_unknown_layout_or_non_jpeg_payload_raises_value_error(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        valid = codec.encode_jpeg(_make_rgb_patch_image_hwc(16, 16), quality=95)
        with pytest.raises(ValueError, match="layout"):
            codec.decode_jpeg({"__jpeg__": True, "data": valid["data"], "layout": "nchw"})
        with pytest.raises(ValueError, match="JPEG"):
            codec.decode_jpeg({"data": valid["data"], "layout": "hwc"})


# ---------------------------------------------------------------------------
# 2. Observation dict compression, backward compatibility, and safety tests
# ---------------------------------------------------------------------------


class TestObsImageCompressionSafety:
    def test_compression_ratio_under_20_percent_for_3_cameras(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        _, _, msgpack_mod, _, _ = _install_transport_stubs(monkeypatch, codec)

        # Standard 3-camera ALOHA RGB observation (3 x (3, 224, 224) uint8)
        patch_chw = np.ascontiguousarray(np.transpose(_make_rgb_patch_image_hwc(224, 224), (2, 0, 1)))
        obs = {
            "images": {
                "cam_high": patch_chw.copy(),
                "cam_left_wrist": np.roll(patch_chw, shift=30, axis=2),
                "cam_right_wrist": np.roll(patch_chw, shift=60, axis=1),
            },
            "state": np.linspace(-0.5, 0.5, 14, dtype=np.float32),
            "prompt": "fold the shirt",
        }
        compressed = codec.compress_obs_images(obs, quality=95)

        raw_bytes = msgpack_mod.packb(obs)
        compressed_bytes = msgpack_mod.packb(compressed)
        ratio = len(compressed_bytes) / len(raw_bytes)
        assert ratio < 0.20, f"Expected <20% packed size, got {ratio:.3f} ({len(compressed_bytes)}/{len(raw_bytes)})"

    def test_backward_compatibility_raw_ndarrays_pass_through_untouched(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        raw_chw = np.arange(3 * 16 * 16, dtype=np.uint8).reshape(3, 16, 16)
        raw_hwc = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
        obs = {
            "images": {"cam_high": raw_chw},
            "image": {"front": raw_hwc},
            "state": np.zeros(14, dtype=np.float32),
        }

        out = codec.decompress_obs_images(obs)
        assert out is obs
        np.testing.assert_array_equal(out["images"]["cam_high"], raw_chw)
        np.testing.assert_array_equal(out["image"]["front"], raw_hwc)

    def test_does_not_mutate_caller_obs_and_leaves_non_rgb_fields_untouched(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        rgb_chw = np.ascontiguousarray(np.transpose(_make_rgb_patch_image_hwc(32, 32), (2, 0, 1)))
        rgb_hwc = _make_rgb_patch_image_hwc(32, 32)
        float_img = np.ones((3, 32, 32), dtype=np.float32)
        gray_img = np.ones((32, 32, 1), dtype=np.uint8)
        depth_arr = np.ones((32, 32), dtype=np.float32) * 2.5
        pre_encoded = codec.encode_jpeg(rgb_hwc, quality=90)

        obs = {
            "images": {
                "cam_high": rgb_chw,
                "float_cam": float_img,
                "gray_cam": gray_img,
                "already_jpeg": pre_encoded,
            },
            "image": {"single": rgb_hwc},
            "depths": {"cam_high": depth_arr},
            "state": np.zeros(14, dtype=np.float32),
        }
        orig_images_dict = obs["images"]
        orig_image_dict = obs["image"]

        compressed = codec.compress_obs_images(obs, quality=95)

        # Caller's dicts are completely unmutated
        assert compressed is not obs
        assert obs["images"] is orig_images_dict
        assert obs["image"] is orig_image_dict
        assert isinstance(obs["images"]["cam_high"], np.ndarray)
        assert isinstance(obs["image"]["single"], np.ndarray)

        # Eligible RGB uint8 arrays are encoded; others are untouched
        assert codec.is_jpeg_payload(compressed["images"]["cam_high"])
        assert codec.is_jpeg_payload(compressed["image"]["single"])
        assert compressed["images"]["float_cam"] is float_img
        assert compressed["images"]["gray_cam"] is gray_img
        assert compressed["images"]["already_jpeg"] is pre_encoded
        assert compressed["depths"]["cam_high"] is depth_arr

        # Round-trip decode restores shapes and leaves non-JPEG entries intact
        decompressed = codec.decompress_obs_images(compressed)
        assert decompressed["images"]["cam_high"].shape == rgb_chw.shape
        assert decompressed["image"]["single"].shape == rgb_hwc.shape
        assert decompressed["images"]["float_cam"] is float_img
        assert decompressed["images"]["gray_cam"] is gray_img
        assert decompressed["depths"]["cam_high"] is depth_arr

    @pytest.mark.parametrize("disabled_quality", [None, 0, -5])
    def test_compress_disabled_when_quality_none_or_non_positive(
        self, monkeypatch: pytest.MonkeyPatch, disabled_quality: int | None
    ):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        obs = _make_realistic_obs(32, 32)
        out = codec.compress_obs_images(obs, quality=disabled_quality)
        assert out is obs
        assert isinstance(out["images"]["cam_high"], np.ndarray)


# ---------------------------------------------------------------------------
# 3. WebsocketClientPolicy config + end-to-end client -> server round-trip
# ---------------------------------------------------------------------------


class TestWebsocketClientServerJpegRoundtrip:
    def test_client_jpeg_quality_defaults_and_env_overrides(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        client_mod, _, _, _, _ = _install_transport_stubs(monkeypatch, codec)

        monkeypatch.delenv("OPENPI_JPEG_QUALITY", raising=False)
        assert client_mod._resolve_jpeg_quality(client_mod._UNSET) == 95  # noqa: SLF001

        for off_val in ("0", "none", "None", "false", "FALSE", "off", "OFF", "-1"):
            monkeypatch.setenv("OPENPI_JPEG_QUALITY", off_val)
            assert client_mod._resolve_jpeg_quality(client_mod._UNSET) is None  # noqa: SLF001

        monkeypatch.setenv("OPENPI_JPEG_QUALITY", "82")
        assert client_mod._resolve_jpeg_quality(client_mod._UNSET) == 82  # noqa: SLF001

        # Explicit constructor args take precedence over env var
        assert client_mod._resolve_jpeg_quality(None) is None  # noqa: SLF001
        assert client_mod._resolve_jpeg_quality(0) is None  # noqa: SLF001
        assert client_mod._resolve_jpeg_quality(90) == 90  # noqa: SLF001

        monkeypatch.setenv("OPENPI_JPEG_QUALITY", "105")
        with pytest.raises(ValueError, match="OPENPI_JPEG_QUALITY"):
            client_mod._resolve_jpeg_quality(client_mod._UNSET)  # noqa: SLF001

    def test_end_to_end_infer_and_rtc_guidance_plus_legacy_client(self, monkeypatch: pytest.MonkeyPatch):
        codec, _, _ = _load_codec_with_stubs(monkeypatch, use_cv2=True, use_pil=False)
        client_mod, server_mod, msgpack_mod, ws_sync_client, conn_closed_exc = _install_transport_stubs(
            monkeypatch, codec
        )
        monkeypatch.delenv("OPENPI_JPEG_QUALITY", raising=False)

        received_calls: list[tuple[str, dict[str, Any]]] = []

        class _RecordingPolicy:
            def __init__(self):
                self._model = types.SimpleNamespace(action_horizon=50)

            def infer(self, obs):
                received_calls.append(("infer", obs))
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

            def infer_with_rtc_guidance(self, obs, prev_action_chunk, **kwargs):
                received_calls.append(("rtc_guidance", obs))
                return {"actions": np.ones((50, 14), dtype=np.float32)}

        srv = server_mod.WebsocketPolicyServer(
            policy=_RecordingPolicy(),
            metadata={"server": "test"},
            rtc_config={"rtc_mode": "inference", "rtc_inference_delay": 5},
        )

        # Capture wire frames sent by WebsocketClientPolicy (JPEG enabled)
        wire_frames: list[bytes] = []
        packer = msgpack_mod.Packer()
        metadata_frame = packer.pack({"server": "test"})
        dummy_resp = packer.pack({"actions": np.zeros((50, 14), dtype=np.float32)})

        class _CaptureSyncWs:
            def __init__(self):
                self._first = True

            def send(self, data: bytes):
                wire_frames.append(data)

            def recv(self) -> bytes:
                if self._first:
                    self._first = False
                    return metadata_frame
                return dummy_resp

        monkeypatch.setattr(ws_sync_client, "connect", lambda *args, **kwargs: _CaptureSyncWs())

        obs_infer = _make_realistic_obs(224, 224)
        obs_rtc = _make_realistic_obs(224, 224)
        obs_legacy = _make_realistic_obs(224, 224)

        client_jpeg = client_mod.WebsocketClientPolicy(host="127.0.0.1", port=8000)
        assert client_jpeg._jpeg_quality == 95  # noqa: SLF001
        client_jpeg.infer(obs_infer)
        client_jpeg.infer_with_rtc_guidance(
            obs_rtc,
            prev_action_chunk=np.zeros((50, 14), dtype=np.float32),
            executed_steps=10,
            inference_delay=4,
            execute_horizon=15,
        )

        # Also send a legacy uncompressed request (jpeg_quality=None)
        client_raw = client_mod.WebsocketClientPolicy(host="127.0.0.1", port=8000, jpeg_quality=None)
        assert client_raw._jpeg_quality is None  # noqa: SLF001
        client_raw.infer(obs_legacy)

        assert len(wire_frames) == 3

        # Inspect wire frames directly: frames 0 & 1 must carry JPEG dicts; frame 2 must carry raw ndarrays
        unpacked_0 = msgpack_mod.unpackb(wire_frames[0])
        assert codec.is_jpeg_payload(unpacked_0["images"]["cam_high"])
        unpacked_1 = msgpack_mod.unpackb(wire_frames[1])
        assert codec.is_jpeg_payload(unpacked_1["obs"]["images"]["cam_high"])
        unpacked_2 = msgpack_mod.unpackb(wire_frames[2])
        assert isinstance(unpacked_2["images"]["cam_high"], np.ndarray)

        # Feed all 3 wire frames into WebsocketPolicyServer._handler
        server_sent: list[dict[str, Any]] = []
        incoming = list(wire_frames)

        class _FakeServerConn:
            remote_address = ("127.0.0.1", 12345)

            async def send(self, data: bytes):
                server_sent.append(msgpack_mod.unpackb(data))

            async def recv(self) -> bytes:
                if not incoming:
                    raise conn_closed_exc()
                return incoming.pop(0)

            async def close(self, **kwargs):
                pass

        asyncio.run(srv._handler(_FakeServerConn()))  # noqa: SLF001

        assert [mode for mode, _ in received_calls] == ["infer", "rtc_guidance", "infer"]
        # Metadata + 3 action responses
        assert len(server_sent) == 4

        # Verify every call received decoded uint8 (3, 224, 224) RGB arrays matching inputs
        for (_, rec_obs), expected_obs in zip(received_calls, (obs_infer, obs_rtc, obs_legacy), strict=True):
            for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
                arr = rec_obs["images"][cam]
                assert isinstance(arr, np.ndarray)
                assert arr.dtype == np.uint8
                assert arr.shape == (3, 224, 224)
                np.testing.assert_allclose(arr, expected_obs["images"][cam], atol=5)
            # Depths untouched
            np.testing.assert_array_equal(rec_obs["depths"]["cam_high"], expected_obs["depths"]["cam_high"])

        # Legacy client image must be bit-exact
        np.testing.assert_array_equal(received_calls[2][1]["images"]["cam_high"], obs_legacy["images"]["cam_high"])


# ---------------------------------------------------------------------------
# 4. Real-backend tests (run automatically when cv2 / PIL / msgpack installed)
# ---------------------------------------------------------------------------


class TestRealJpegBackends:
    @pytest.mark.skipif(_real_cv2 is None, reason="OpenCV (cv2) not installed")
    @pytest.mark.parametrize("layout", ["chw", "hwc"])
    def test_real_cv2_rgb_order_and_corrupt_bytes(self, monkeypatch: pytest.MonkeyPatch, layout: str):
        codec = _load_module_from_path("_test_real_cv2_codec", CODEC_PATH)
        monkeypatch.setattr(codec, "Image", None)
        assert codec.cv2 is not None

        img_hwc = _make_rgb_patch_image_hwc(224, 224)
        img_in = np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1))) if layout == "chw" else img_hwc
        payload = codec.encode_jpeg(img_in, quality=95)
        decoded = codec.decode_jpeg(payload)

        assert decoded.shape == img_in.shape
        assert decoded.dtype == np.uint8
        decoded_hwc = np.transpose(decoded, (1, 2, 0)) if layout == "chw" else decoded
        third = 224 // 3
        assert decoded_hwc[112, third // 2, 0] > 240
        assert decoded_hwc[112, third // 2, 2] < 15
        assert decoded_hwc[112, third + third // 2, 1] > 240
        assert decoded_hwc[112, 2 * third + third // 2, 2] > 240
        assert decoded_hwc[112, 2 * third + third // 2, 0] < 15

        with pytest.raises(ValueError, match="JPEG"):
            codec.decode_jpeg({"__jpeg__": True, "data": b"corrupt-jpeg", "layout": layout})

    @pytest.mark.skipif(_RealPilImage is None, reason="Pillow (PIL) not installed")
    @pytest.mark.parametrize("layout", ["chw", "hwc"])
    def test_real_pil_rgb_order_and_corrupt_bytes(self, monkeypatch: pytest.MonkeyPatch, layout: str):
        codec = _load_module_from_path("_test_real_pil_codec", CODEC_PATH)
        monkeypatch.setattr(codec, "cv2", None)
        assert codec.Image is not None

        img_hwc = _make_rgb_patch_image_hwc(224, 224)
        img_in = np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1))) if layout == "chw" else img_hwc
        payload = codec.encode_jpeg(img_in, quality=95)
        decoded = codec.decode_jpeg(payload)

        assert decoded.shape == img_in.shape
        assert decoded.dtype == np.uint8
        decoded_hwc = np.transpose(decoded, (1, 2, 0)) if layout == "chw" else decoded
        third = 224 // 3
        assert decoded_hwc[112, third // 2, 0] > 240
        assert decoded_hwc[112, third // 2, 2] < 15
        assert decoded_hwc[112, third + third // 2, 1] > 240
        assert decoded_hwc[112, 2 * third + third // 2, 2] > 240
        assert decoded_hwc[112, 2 * third + third // 2, 0] < 15

        with pytest.raises(ValueError, match="JPEG"):
            codec.decode_jpeg({"__jpeg__": True, "data": b"corrupt-jpeg", "layout": layout})

    @pytest.mark.skipif(
        _real_cv2 is None or _RealPilImage is None,
        reason="Both OpenCV (cv2) and Pillow (PIL) required for real cross-backend test",
    )
    def test_real_cross_backend_cv2_and_pil_rgb_equivalence(self, monkeypatch: pytest.MonkeyPatch):
        codec = _load_module_from_path("_test_real_cross_codec", CODEC_PATH)
        img_chw = np.ascontiguousarray(np.transpose(_make_rgb_patch_image_hwc(224, 224), (2, 0, 1)))

        monkeypatch.setattr(codec, "cv2", _real_cv2)
        monkeypatch.setattr(codec, "Image", None)
        from_cv2 = codec.encode_jpeg(img_chw, quality=95)

        monkeypatch.setattr(codec, "cv2", None)
        monkeypatch.setattr(codec, "Image", _RealPilImage)
        dec_pil = codec.decode_jpeg(from_cv2)
        from_pil = codec.encode_jpeg(img_chw, quality=95)

        monkeypatch.setattr(codec, "cv2", _real_cv2)
        monkeypatch.setattr(codec, "Image", None)
        dec_cv2 = codec.decode_jpeg(from_pil)

        assert dec_pil.shape == img_chw.shape
        assert dec_cv2.shape == img_chw.shape
        # Pure Red patch (channel 0 high, channel 2 low) in both cross-decoded images
        third = 224 // 3
        assert dec_pil[0, 112, third // 2] > 240
        assert dec_pil[2, 112, third // 2] < 15
        assert dec_cv2[0, 112, third // 2] > 240
        assert dec_cv2[2, 112, third // 2] < 15

    @pytest.mark.skipif(
        (_real_cv2 is None and _RealPilImage is None) or _real_msgpack is None,
        reason="Real JPEG backend (cv2/PIL) and msgpack required",
    )
    def test_real_msgpack_compression_ratio_under_20_percent(self):
        codec = _load_module_from_path("_test_real_ratio_codec", CODEC_PATH)
        msgpack_mod = _load_module_from_path("_test_real_ratio_msgpack", MSGPACK_PATH)

        obs = _make_realistic_obs(224, 224)
        obs.pop("depths", None)
        compressed = codec.compress_obs_images(obs, quality=95)

        raw_bytes = msgpack_mod.packb(obs)
        compressed_bytes = msgpack_mod.packb(compressed)
        ratio = len(compressed_bytes) / len(raw_bytes)
        assert ratio < 0.20, f"Expected <20% real JPEG msgpack size, got {ratio:.3f}"
