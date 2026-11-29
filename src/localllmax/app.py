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

from localllmax.apis import CHAT_COMPLETIONS, MESSAGES, Api
from localllmax.config import Config
from localllmax.governor import InvalidRequest, ThinkingWatcher
from localllmax.sse import SseDecoder
from localllmax.usage import UsageWatcher

log = logging.getLogger("localllmax.proxy")


def upstream_unavailable(api: Api, url: str, exc: httpx.TransportError) -> JSONResponse:
    log.warning("upstream %s unavailable: %s", url, exc)
    return api.error(
        502, "upstream_unavailable", f"The inference engine at {url} is unavailable.", error_type="server_error"
    )


def context_overflow(content: bytes) -> tuple[int, int] | None:
    """The (prompt tokens, context size) of llama-server's overflow error, or None for any other error."""
    try:
        error = json.loads(content).get("error")
    except (ValueError, AttributeError):
        return None
    if not isinstance(error, dict) or error.get("type") != "exceed_context_size_error":
        return None
    prompt_tokens, n_ctx = error.get("n_prompt_tokens"), error.get("n_ctx")
    if not isinstance(prompt_tokens, int) or not isinstance(n_ctx, int):
        return None
    return prompt_tokens, n_ctx


def relay_engine_error(api: Api, status: int, content: bytes) -> Response:
    """Pass an engine error on to the harness unchanged, except a context overflow, which
    becomes the API's standard error so harnesses know to trim their own history."""
    overflow = context_overflow(content)
    if overflow is None:
        return Response(content, status_code=status, media_type="application/json")
    return api.error(400, "context_length_exceeded", api.overflow_message(*overflow), param="messages")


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

    async def generate(api: Api, request: Request) -> Response:
        """Relay one generation request to the engine endpoint of the same API."""
        try:
            body: Any = json.loads(await request.body())
        except ValueError:
            return api.error(400, "invalid_json", "The request body is not valid JSON.")
        if not isinstance(body, dict):
            return api.error(400, "invalid_request", "The request body must be a JSON object.")
        model = body.get("model")
        if not isinstance(model, str):
            return api.error(400, "invalid_model", "`model` must be a string.", param="model")
        profile = config.profiles.get(model)
        offered = [name for name, p in config.profiles.items() if p.kind == "passthrough" or not api.passthrough_only]
        if profile is None:
            return api.error(
                404, "model_not_found", f"Unknown model {model!r}. Valid models: {', '.join(offered)}.", param="model"
            )
        if model not in offered:
            return api.error(
                400,
                "model_not_supported",
                f"{model!r} is a {profile.kind} profile, which the {api.name} API does not offer; use "
                f"{CHAT_COMPLETIONS.path} for it. Models offered here: {', '.join(offered) or 'none'}.",
                param="model",
            )

        try:
            prepared = api.prepare(profile, config.thinking, body)
        except InvalidRequest as exc:
            return api.error(400, "invalid_value", str(exc), param=exc.param)

        upstream_url = profile.upstream.url
        upstream_request = client.build_request("POST", f"{upstream_url}{api.path}", json=prepared.body)
        usage = UsageWatcher(profile.name)
        hold = _SlotHold(generation_slot)
        await hold.acquire()

        if not body.get("stream"):
            try:
                reply = await client.send(upstream_request)
            except httpx.TransportError as exc:
                return upstream_unavailable(api, upstream_url, exc)
            finally:
                hold.release()
            if reply.status_code != 200:
                return relay_engine_error(api, reply.status_code, reply.content)
            payload = reply.json()
            usage.observe(payload)
            usage.log()
            if prepared.thinking_on:
                ThinkingWatcher(config.thinking, profile.name, prepared).observe_completion(payload)
            return Response(reply.content, media_type="application/json")

        try:
            reply = await client.send(upstream_request, stream=True)
        except httpx.TransportError as exc:
            hold.release()
            return upstream_unavailable(api, upstream_url, exc)
        except BaseException:
            hold.release()
            raise
        if reply.status_code != 200:
            content = await reply.aread()
            await reply.aclose()
            hold.release()
            return relay_engine_error(api, reply.status_code, content)

        decoder = SseDecoder()
        watcher = ThinkingWatcher(config.thinking, profile.name, prepared)

        async def end_thinking() -> None:
            # One control endpoint serves both APIs: it finds the generation by completion id.
            try:
                control = await client.post(
                    f"{upstream_url}/v1/chat/completions/control",
                    json={"id": watcher.completion_id, "action": "reasoning_end"},
                )
            except httpx.TransportError as exc:
                log.warning("could not end thinking for completion %s: %s", watcher.completion_id, exc)
                return
            if control.status_code != 200:
                log.warning(
                    "engine refused to end thinking for completion %s: HTTP %d %s",
                    watcher.completion_id,
                    control.status_code,
                    control.text[:200],
                )

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for data in reply.aiter_bytes():
                    for event in decoder.feed(data):
                        usage.observe(event)
                        if prepared.thinking_on and watcher.observe(event):
                            await end_thinking()
                    yield data
                usage.log()
            finally:
                await reply.aclose()
                hold.release()

        # The background release covers a client that disconnects before the relay starts.
        return StreamingResponse(
            relay(), media_type="text/event-stream", background=BackgroundTask(hold.release)
        )

    async def chat_completions(request: Request) -> Response:
        return await generate(CHAT_COMPLETIONS, request)

    async def messages(request: Request) -> Response:
        return await generate(MESSAGES, request)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        yield
        await client.aclose()

    return Starlette(
        routes=[
            Route("/v1/models", list_models, methods=["GET"]),
            Route(CHAT_COMPLETIONS.path, chat_completions, methods=["POST"]),
            Route(MESSAGES.path, messages, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
