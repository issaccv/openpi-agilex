"""Backward-compatible JPEG image encoding/decoding helpers for WebSocket transport.

Encodes 3-channel uint8 RGB images inside observation dicts (under ``obs["images"]`` or
``obs["image"]``) into compact JPEG payloads::

    {"__jpeg__": True, "data": <bytes>, "layout": "chw" | "hwc"}

Uses OpenCV (``cv2``) when available for fast libjpeg-turbo encoding/decoding, falling back
to Pillow (``PIL.Image``) otherwise. Preserves exact RGB channel order and original CHW/HWC
layout across both backends.
"""

from collections.abc import Mapping
import io
from typing import Any, Dict, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional fast backend
    cv2 = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional fallback backend
    Image = None

JPEG_MARKER = "__jpeg__"
JPEG_MARKER_BYTES = b"__jpeg__"
_IMAGE_DICT_KEYS = ("images", "image")


def _validate_quality(quality: int) -> int:
    if isinstance(quality, bool) or not isinstance(quality, int) or not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must be an integer in [1, 100], got {quality!r}")
    return quality


def _encode_with_cv2(img_hwc: np.ndarray, quality: int) -> bytes:
    # OpenCV expects BGR channel order; convert RGB -> BGR before encoding.
    img_bgr = np.ascontiguousarray(img_hwc[:, :, ::-1])
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok or buf is None or buf.size == 0:
        raise ValueError("cv2.imencode failed to encode RGB image to JPEG")
    return buf.tobytes()


def _decode_with_cv2(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("cv2.imdecode failed to decode JPEG bytes")
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError(f"Unexpected decoded JPEG array shape={img_bgr.shape}, dtype={img_bgr.dtype}")
    # OpenCV returns BGR channel order; convert BGR -> RGB.
    return np.ascontiguousarray(img_bgr[:, :, ::-1])


def _encode_with_pil(img_hwc: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img_hwc), mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _decode_with_pil(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            img_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Failed to decode JPEG bytes with Pillow: {exc}") from exc
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Unexpected decoded JPEG array shape={img_rgb.shape}")
    return np.ascontiguousarray(img_rgb)


def _encode_jpeg_hwc(img_hwc: np.ndarray, quality: int) -> bytes:
    if cv2 is not None:
        return _encode_with_cv2(img_hwc, quality)
    if Image is not None:
        return _encode_with_pil(img_hwc, quality)
    raise RuntimeError("Neither OpenCV (cv2) nor Pillow (PIL) is available for JPEG encoding")


def _decode_jpeg_hwc(data: bytes) -> np.ndarray:
    if cv2 is not None:
        return _decode_with_cv2(data)
    if Image is not None:
        return _decode_with_pil(data)
    raise RuntimeError("Neither OpenCV (cv2) nor Pillow (PIL) is available for JPEG decoding")


def _is_compressible_rgb_image(obj: Any) -> bool:
    return (
        isinstance(obj, np.ndarray)
        and obj.dtype == np.uint8
        and obj.ndim == 3
        and (obj.shape[2] == 3 or obj.shape[0] == 3)
    )


def encode_jpeg(img: np.ndarray, quality: int = 95) -> Dict[str, Any]:  # noqa: UP006
    """Encode a 3-channel uint8 RGB image (HWC or CHW) into a JPEG transport payload."""
    q = _validate_quality(quality)
    if not isinstance(img, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray, got {type(img).__name__}")
    if img.dtype != np.uint8 or img.ndim != 3:
        raise ValueError(f"Expected 3D uint8 RGB image, got shape={img.shape}, dtype={img.dtype}")

    if img.shape[2] == 3:
        layout = "hwc"
        img_hwc = img
    elif img.shape[0] == 3:
        layout = "chw"
        img_hwc = np.transpose(img, (1, 2, 0))
    else:
        raise ValueError(f"Expected 3-channel HWC or CHW uint8 image, got shape={img.shape}")

    jpeg_bytes = _encode_jpeg_hwc(img_hwc, q)
    return {
        JPEG_MARKER: True,
        "data": jpeg_bytes,
        "layout": layout,
    }


def is_jpeg_payload(obj: Any) -> bool:
    """Return True if *obj* is a JPEG-encoded image payload mapping."""
    if not isinstance(obj, Mapping):
        return False
    return bool(obj.get(JPEG_MARKER) or obj.get(JPEG_MARKER_BYTES))


def decode_jpeg(payload: Mapping) -> np.ndarray:
    """Decode a JPEG transport payload back into a uint8 RGB ndarray in its original layout."""
    if not is_jpeg_payload(payload):
        raise ValueError("Payload is not a valid JPEG image payload")

    data = payload["data"] if "data" in payload else payload.get(b"data")
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes) or len(data) == 0:
        raise ValueError("JPEG payload must contain non-empty 'data' bytes")

    layout = payload["layout"] if "layout" in payload else payload.get(b"layout")
    if isinstance(layout, bytes):
        layout = layout.decode("utf-8")
    if layout not in ("hwc", "chw"):
        raise ValueError(f"Unknown JPEG image layout: {layout!r}")

    img_hwc = _decode_jpeg_hwc(data)
    if layout == "chw":
        return np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1)))
    return img_hwc


def compress_obs_images(obs: Any, quality: Optional[int] = 95) -> Any:
    """Return a shallow-copied obs dict with RGB uint8 images under 'images'/'image' JPEG-encoded.

    Never mutates the caller's ``obs`` or nested image dicts, and leaves non-RGB, non-uint8,
    ``depths``, and already-encoded entries untouched.
    """
    if quality is None:
        return obs
    if isinstance(quality, bool) or not isinstance(quality, int):
        raise ValueError(f"JPEG quality must be None or an integer, got {quality!r}")
    if quality <= 0:
        return obs
    q = _validate_quality(quality)
    if not isinstance(obs, dict):
        return obs

    out: Optional[Dict[str, Any]] = None  # noqa: UP006
    for dict_key in _IMAGE_DICT_KEYS:
        sub = obs.get(dict_key)
        if not isinstance(sub, dict):
            continue
        new_sub: Optional[Dict[str, Any]] = None  # noqa: UP006
        for img_key, img_val in sub.items():
            if _is_compressible_rgb_image(img_val):
                if new_sub is None:
                    new_sub = dict(sub)
                new_sub[img_key] = encode_jpeg(img_val, quality=q)
        if new_sub is not None:
            if out is None:
                out = dict(obs)
            out[dict_key] = new_sub
    return obs if out is None else out


def decompress_obs_images(obs: Any) -> Any:
    """Decode any JPEG-encoded payloads under 'images'/'image' back to uint8 RGB ndarrays.

    Raw ``np.ndarray`` images from older clients pass through untouched for full backward
    compatibility, and the caller's dict is never mutated.
    """
    if not isinstance(obs, dict):
        return obs

    out: Optional[Dict[str, Any]] = None  # noqa: UP006
    for dict_key in _IMAGE_DICT_KEYS:
        sub = obs.get(dict_key)
        if not isinstance(sub, dict):
            continue
        new_sub: Optional[Dict[str, Any]] = None  # noqa: UP006
        for img_key, img_val in sub.items():
            if is_jpeg_payload(img_val):
                if new_sub is None:
                    new_sub = dict(sub)
                new_sub[img_key] = decode_jpeg(img_val)
        if new_sub is not None:
            if out is None:
                out = dict(obs)
            out[dict_key] = new_sub
    return obs if out is None else out
