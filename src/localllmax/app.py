"""The proxy's HTTP surface."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from localllmax.config import Config, Profile
from localllmax.usage import UsageWatcher

log = logging.getLogger("localllmax.proxy")


def openai_error(
    status: int,
    code: str,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": error_type, "param": param, "code": code}},
        status_code=status,
    )


def upstream_unavailable(url: str, exc: httpx.TransportError) -> JSONResponse:
    log.warning("upstream %s unavailable: %s", url, exc)
    return openai_error(
        502, "upstream_unavailable", f"The inference engine at {url} is unavailable.", error_type="server_error"
    )


def forwarded_body(profile: Profile, body: dict[str, Any]) -> dict[str, Any]:
    """The harness's request as the engine should see it: sampler defaults fill gaps, the
    model name maps to the engine's, and nothing else changes. A harness value of null
    counts as unset, so it can't erase a default such as `min_p: 0`."""
    harness = {k: v for k, v in body.items() if not (k in profile.sampling and v is None)}
    return {**profile.sampling, **harness, "model": profile.upstream_model}


class _SlotHold:
    """One acquisition of the generation slot, released exactly once however the request ends."""

    def __init__(self, slot: asyncio.Lock) -> None:
        self._slot = slot
        self._held = False

    async def acquire(self) -> None:
        await self._slot.acquire()
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slot.release()


def create_app(config: Config, upstream_transport: httpx.AsyncBaseTransport | None = None) -> Starlette:
    client = httpx.AsyncClient(transport=upstream_transport, timeout=None)
    # One generation at a time: the main server has a single slot shared by every harness.
    generation_slot = asyncio.Lock()

    async def list_models(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "owned_by": "localllmax"}
                    for name in config.profiles
                ],
            }
        )

    async def chat_completions(request: Request) -> Response:
        try:
            body = json.loads(await request.body())
        except ValueError:
            return openai_error(400, "invalid_json", "The request body is not valid JSON.")
        if not isinstance(body, dict):
            return openai_error(400, "invalid_request", "The request body must be a JSON object.")
        model = body.get("model")
        if not isinstance(model, str):
            return openai_error(400, "invalid_model", "`model` must be a string.", param="model")
        profile = config.profiles.get(model)
        if profile is None:
            valid = ", ".join(config.profiles)
            return openai_error(
                404, "model_not_found", f"Unknown model {model!r}. Valid models: {valid}.", param="model"
            )

        upstream_url = profile.upstream.url
        upstream_request = client.build_request(
            "POST", f"{upstream_url}/v1/chat/completions", json=forwarded_body(profile, body)
        )
        usage = UsageWatcher(profile.name)
        hold = _SlotHold(generation_slot)
        await hold.acquire()

        if not body.get("stream"):
            try:
                reply = await client.send(upstream_request)
            except httpx.TransportError as exc:
                return upstream_unavailable(upstream_url, exc)
            finally:
                hold.release()
            if reply.status_code == 200:
                usage.observe_json(reply.json())
                usage.log()
            return Response(reply.content, status_code=reply.status_code, media_type="application/json")

        try:
            reply = await client.send(upstream_request, stream=True)
        except httpx.TransportError as exc:
            hold.release()
            return upstream_unavailable(upstream_url, exc)
        except BaseException:
            hold.release()
            raise
        if reply.status_code != 200:
            content = await reply.aread()
            await reply.aclose()
            hold.release()
            return Response(content, status_code=reply.status_code, media_type="application/json")

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for data in reply.aiter_bytes():
                    usage.observe_sse(data)
                    yield data
                usage.log()
            finally:
                await reply.aclose()
                hold.release()

        # The background release covers a client that disconnects before the relay starts.
        return StreamingResponse(
            relay(), media_type="text/event-stream", background=BackgroundTask(hold.release)
        )

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        yield
        await client.aclose()

    return Starlette(
        routes=[
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
