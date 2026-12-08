import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import image_codec
from openpi_client import msgpack_numpy

_DEFAULT_JPEG_QUALITY = 95
_UNSET: Any = object()


def _resolve_jpeg_quality(jpeg_quality: Any) -> Optional[int]:
    if jpeg_quality is _UNSET:
        env_val = os.environ.get("OPENPI_JPEG_QUALITY")
        if env_val is None or env_val.strip() == "":
            return _DEFAULT_JPEG_QUALITY
        normalized = env_val.strip().lower()
        if normalized in ("0", "none", "false", "off"):
            return None
        try:
            parsed = int(normalized)
        except ValueError as exc:
            raise ValueError(f"Invalid OPENPI_JPEG_QUALITY value: {env_val!r}") from exc
        if parsed <= 0:
            return None
        if not (1 <= parsed <= 100):
            raise ValueError(f"OPENPI_JPEG_QUALITY must be 0 or in [1, 100], got {env_val!r}")
        return parsed

    if jpeg_quality is None:
        return None
    if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int):
        raise ValueError(f"jpeg_quality must be None or an integer, got {jpeg_quality!r}")
    if jpeg_quality <= 0:
        return None
    if not (1 <= jpeg_quality <= 100):
        raise ValueError(f"jpeg_quality must be None, 0, or in [1, 100], got {jpeg_quality!r}")
    return jpeg_quality


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        jpeg_quality: Optional[int] = _UNSET,
    ) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._jpeg_quality = _resolve_jpeg_quality(jpeg_quality)
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    ping_interval=None,
                    ping_timeout=None,
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(5)

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        data = self._packer.pack(image_codec.compress_obs_images(obs, self._jpeg_quality))
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)
    
    def infer_with_rtc_guidance(
        self,
        obs: Dict,
        prev_action_chunk,
        executed_steps: int = 0,
        inference_delay: Optional[int] = None,
        execute_horizon: Optional[int] = None,
    ) -> Dict:  # noqa: UP006
        """Infer with previous action chunk for RTC support."""
        request_data = {
            "obs": image_codec.compress_obs_images(obs, self._jpeg_quality),
            "prev_action_chunk": prev_action_chunk,
            "executed_steps": executed_steps,
        }
        if inference_delay is not None:
            request_data["inference_delay"] = inference_delay
        if execute_horizon is not None:
            request_data["execute_horizon"] = execute_horizon
        data = self._packer.pack(request_data)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass
