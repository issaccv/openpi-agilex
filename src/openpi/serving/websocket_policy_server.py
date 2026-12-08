import asyncio
import http
import logging
import time
import traceback

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

try:
    from openpi_client import image_codec
except ImportError:  # pragma: no cover - lightweight unit test stubs without image_codec
    image_codec = None

logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol. See websocket_client_policy.py for a client implementation.

    Currently only implements the `load` and `infer` methods.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
        rtc_config: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._rtc_config = rtc_config or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            ping_interval=None,
            ping_timeout=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None

        while True:
            try:
                start_time = time.monotonic()
                request_data = msgpack_numpy.unpackb(await websocket.recv())

                # 处理请求数据: 可能包含obs、prev_action_chunk、executed_steps以及可选的inference_delay和execute_horizon
                if isinstance(request_data, dict) and "obs" in request_data:
                    obs = request_data["obs"]
                    prev_action_chunk = request_data.get("prev_action_chunk", None)
                    executed_steps = request_data.get("executed_steps", 0)
                    req_inference_delay = request_data.get("inference_delay", None)
                    req_execute_horizon = request_data.get("execute_horizon", None)
                else:
                    # 向后兼容: 直接是observation
                    obs = request_data
                    prev_action_chunk = None
                    executed_steps = 0
                    req_inference_delay = None
                    req_execute_horizon = None

                if image_codec is not None:
                    obs = image_codec.decompress_obs_images(obs)

                infer_time = time.monotonic()

                rtc_mode = self._rtc_config.get(
                    "rtc_mode",
                    "inference" if self._rtc_config.get("use_rtc_guidance", False) else "none",
                )

                # RTC推理或标准推理
                if rtc_mode == "inference" and prev_action_chunk is not None:
                    # 使用RTC引导推理
                    if hasattr(self._policy, "infer_with_rtc_guidance"):
                        inference_delay = (
                            req_inference_delay
                            if req_inference_delay is not None
                            else self._rtc_config.get("rtc_inference_delay", 5)
                        )
                        execute_horizon = (
                            req_execute_horizon
                            if req_execute_horizon is not None
                            else self._rtc_config.get("rtc_execute_horizon", 15)
                        )
                        action_horizon = getattr(getattr(self._policy, "_model", None), "action_horizon", 50)
                        prefix_attention_horizon = max(inference_delay, action_horizon - execute_horizon)
                        prefix_attention_schedule = self._rtc_config.get("rtc_prefix_attention_schedule", "exp")
                        max_guidance_weight = self._rtc_config.get("rtc_max_guidance_weight", 5.0)

                        action = self._policy.infer_with_rtc_guidance(
                            obs=obs,
                            prev_action_chunk=prev_action_chunk,
                            inference_delay=inference_delay,
                            prefix_attention_horizon=prefix_attention_horizon,
                            prefix_attention_schedule=prefix_attention_schedule,
                            max_guidance_weight=max_guidance_weight,
                            executed_steps=executed_steps,
                        )
                        logger.info(
                            "RTC Guided Inference: delay=%s, exec_horizon=%s, prefix_horizon=%s, executed_steps=%s",
                            inference_delay,
                            execute_horizon,
                            prefix_attention_horizon,
                            executed_steps,
                        )
                    else:
                        action = self._policy.infer(obs)
                        logger.warning("Policy does not support RTC guidance, falling back to standard inference")
                elif rtc_mode == "training" and prev_action_chunk is not None:
                    # 使用 Training-Time RTC 纯前向条件生成
                    if hasattr(self._policy, "infer_with_rtc_prefix"):
                        inference_delay = (
                            req_inference_delay
                            if req_inference_delay is not None
                            else self._rtc_config.get("rtc_inference_delay", 5)
                        )
                        action = self._policy.infer_with_rtc_prefix(
                            obs=obs,
                            prev_action_chunk=prev_action_chunk,
                            inference_delay=inference_delay,
                            executed_steps=executed_steps,
                        )
                        logger.info(
                            "RTC Training-Time Prefix Inference: delay=%s, executed_steps=%s",
                            inference_delay,
                            executed_steps,
                        )
                    else:
                        action = self._policy.infer(obs)
                        logger.warning(
                            "Policy does not support training-time RTC prefix, falling back to standard inference"
                        )
                else:
                    # 标准推理
                    action = self._policy.infer(obs)
                    if rtc_mode in ("inference", "training") and prev_action_chunk is None:
                        logger.info("RTC First Inference (mode=%s, no prefix)", rtc_mode)

                infer_time = time.monotonic() - infer_time
                infer_ms = infer_time * 1000

                action["server_timing"] = {
                    "infer_ms": infer_ms,
                }
                if prev_total_time is not None:
                    # We can only record the last total time since we also want to include the send time.
                    prev_total_ms = prev_total_time * 1000
                    action["server_timing"]["prev_total_ms"] = prev_total_ms
                    logger.info("Server timing: infer_ms=%.1f, prev_total_ms=%.1f", infer_ms, prev_total_ms)
                else:
                    logger.info("Server timing: infer_ms=%.1f", infer_ms)

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
    return None
