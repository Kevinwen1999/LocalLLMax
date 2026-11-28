"""The proxy's HTTP surface."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from localllmax.config import Config
from localllmax.usage import UsageWatcher

log = logging.getLogger("localllmax.proxy")


def openai_error(
    status: int, code: str, message: str, *, type: str = "invalid_request_error", param: str | None = None
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": type, "param": param, "code": code}},
        status_code=status,
    )


def upstream_unavailable(url: str, exc: httpx.TransportError) -> JSONResponse:
    log.warning("upstream %s unavailable: %s", url, exc)
    return openai_error(
        502, "upstream_unavailable", f"The inference engine at {url} is unavailable.", type="server_error"
    )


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
        body: dict[str, Any] = await request.json()
        profile = config.profiles.get(body.get("model", ""))
        if profile is None:
            valid = ", ".join(config.profiles)
            return openai_error(
                404,
                "model_not_found",
                f"Unknown model {body.get('model')!r}. Valid models: {valid}.",
                param="model",
            )
        upstream = config.upstreams[profile.upstream]
        forwarded = {**profile.sampling, **body, "model": profile.upstream_model}
        upstream_request = client.build_request(
            "POST", f"{upstream.url}/v1/chat/completions", json=forwarded
        )
        usage = UsageWatcher(profile.name)
        if not body.get("stream"):
            try:
                async with generation_slot:
                    reply = await client.send(upstream_request)
            except httpx.TransportError as exc:
                return upstream_unavailable(upstream.url, exc)
            if reply.status_code == 200:
                usage.observe_json(reply.json())
                usage.log()
            return Response(reply.content, status_code=reply.status_code, media_type="application/json")

        await generation_slot.acquire()
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                generation_slot.release()

        try:
            reply = await client.send(upstream_request, stream=True)
        except httpx.TransportError as exc:
            release()
            return upstream_unavailable(upstream.url, exc)
        except BaseException:
            release()
            raise
        if reply.status_code != 200:
            content = await reply.aread()
            await reply.aclose()
            release()
            return Response(content, status_code=reply.status_code, media_type="application/json")

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for raw in reply.aiter_raw():
                    usage.observe_sse(raw)
                    yield raw
                usage.log()
            finally:
                await reply.aclose()
                release()

        return StreamingResponse(
            relay(), media_type="text/event-stream", background=BackgroundTask(release)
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
