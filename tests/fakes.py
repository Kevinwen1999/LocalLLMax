"""Scripted stand-in for a llama-server instance, used behind the proxy in tests.

Each test scripts the replies the fake engine will give and then inspects the
requests it received. Nothing here knows about the proxy's internals.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

# The `reasoning_effort` values Qwen3.8's chat template takes; it raises on any other.
QWEN38_TEMPLATE_EFFORTS = frozenset({"low", "medium", "xhigh"})


@dataclass
class HeldStream:
    """A streamed reply that sends its first `held_after` events, then waits until `release` is
    set before sending the rest; `holding` is set once it waits. Sent through RoutingTransport as
    it goes, so a test can see what the proxy relays while the engine is still generating."""

    events: list[dict[str, Any]]
    held_after: int
    holding: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def body(self) -> AsyncIterator[bytes]:
        for i, event in enumerate(self.events):
            if i == self.held_after:
                self.holding.set()
                await self.release.wait()
            yield sse(event)
        yield b"data: [DONE]\n\n"


@dataclass
class _Reply:
    status: int = 200
    body: dict[str, Any] | None = None
    stream_events: list[dict[str, Any]] | None = None
    delay: float = 0.0
    held: HeldStream | None = None
    connection_fails: bool = False


@dataclass
class FakeLlamaServer:
    """A fake llama-server that plays back scripted replies in order."""

    requests: list[dict[str, Any]] = field(default_factory=list)
    # The endpoint each request went to, in the same order.
    paths: list[str] = field(default_factory=list)
    control_calls: list[dict[str, Any]] = field(default_factory=list)
    control_status: int = 200
    # False: a control call finds no generation running under its id, as when it came too late.
    control_live: bool = True
    # Each /apply-template request, in order: how the proxy had a prompt rendered to count it.
    template_requests: list[dict[str, Any]] = field(default_factory=list)
    # 503 is what llama-server answers on /health while it loads the model.
    health_status: int = 200
    max_in_flight: int = 0
    # Each input /v1/embeddings received, in order, and that endpoint's status (503: loading).
    embedded_inputs: list[str] = field(default_factory=list)
    embeddings_status: int = 200
    # How many /v1/embeddings requests arrived, and how long each takes to answer.
    embedding_requests: int = 0
    embeddings_delay: float = 0.0
    # A request with an input containing this text fails with a 500, as llama-server fails a
    # request whose input is too large for it.
    refused_text: str | None = None
    # A /tokenize request whose content contains this text fails with a 500.
    untokenizable_text: str | None = None
    # nomic-embed-text v1.5 gives 768 dimensions.
    embedding_dimensions: int = 768
    # Words standing for a meaning, by the axis that meaning points along: an input with any
    # of them points along their axes, so texts sharing no words can still be close. An input
    # with none of them points along an axis of its own (from its bytes), unrelated to the rest.
    meanings: dict[str, int] = field(default_factory=dict)
    _in_flight: int = 0
    _replies: list[_Reply] = field(default_factory=list)

    def reply_json(self, body: dict[str, Any], *, status: int = 200, delay: float = 0.0) -> None:
        self._replies.append(_Reply(status=status, body=body, delay=delay))

    def reply_stream(self, events: list[dict[str, Any]], *, delay: float = 0.0) -> None:
        self._replies.append(_Reply(stream_events=events, delay=delay))

    def reply_held_stream(self, events: list[dict[str, Any]], *, held_after: int) -> HeldStream:
        """Script a streamed reply that holds after `held_after` events (see HeldStream); it
        needs RoutingTransport, which sends it as it goes."""
        held = HeldStream(events, held_after)
        self._replies.append(_Reply(stream_events=events, held=held))
        return held

    def fail_connection(self) -> None:
        """Script the next request to fail as if the server went away (needs RoutingTransport)."""
        self._replies.append(_Reply(connection_fails=True))

    def connection_fails(self, request: httpx.Request) -> bool:
        """Whether the next generation request fails to connect (recording it), as
        fail_connection scripted."""
        if not _generates(request) or not self._replies or not self._replies[0].connection_fails:
            return False
        self._replies.pop(0)
        self.requests.append(json.loads(request.content))
        self.paths.append(request.url.path)
        return True

    def take_held_stream(self, request: httpx.Request) -> HeldStream | None:
        """The held stream scripted next, recording its request, if the next reply is one."""
        if not _generates(request) or not self._replies or self._replies[0].held is None:
            return None
        self.requests.append(json.loads(request.content))
        self.paths.append(request.url.path)
        return self._replies.pop(0).held

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/v1/chat/completions", self._generate, methods=["POST"]),
                Route("/v1/messages", self._generate, methods=["POST"]),
                Route("/v1/chat/completions/control", self._control, methods=["POST"]),
                Route("/v1/embeddings", self._embeddings, methods=["POST"]),
                Route("/apply-template", self._apply_template, methods=["POST"]),
                Route("/tokenize", self._tokenize, methods=["POST"]),
                Route("/health", self._health, methods=["GET"]),
            ]
        )

    async def _health(self, request: Request) -> Response:
        if self.health_status == 200:
            return JSONResponse({"status": "ok"})
        return JSONResponse({"error": {"code": self.health_status, "message": "Loading model"}},
                            status_code=self.health_status)

    async def _apply_template(self, request: Request) -> Response:
        """A stand-in chat template: the tools on one line, then each message as its role, text and
        reasoning on one line."""
        body = await request.json()
        self.template_requests.append(body)
        if (refusal := _template_refusal(body)) is not None:
            return refusal
        last = body["messages"][-1] if body["messages"] else {}
        if last.get("role") == "assistant" and last.get("tool_calls"):
            # llama-server takes a final assistant message as a prefill to continue, and refuses
            # one with tool calls.
            message = "Cannot continue an assistant message that contains tool calls."
            return JSONResponse({"error": {"code": 400, "message": message, "type": "invalid_request_error"}},
                                status_code=400)
        lines = [f"<tools> {json.dumps(body['tools'])}"] if body.get("tools") else []
        for message in body["messages"]:
            content = message.get("content")
            text = content if isinstance(content, str) else json.dumps(content) if content else ""
            lines.append(f"<{message['role']}> {text} {message.get('reasoning_content', '')}")
        return JSONResponse({"prompt": "\n".join(lines)})

    async def _tokenize(self, request: Request) -> Response:
        """One token per whitespace-separated word, so tests can size prompts by word count."""
        content = (await request.json())["content"]
        if self.untokenizable_text is not None and self.untokenizable_text in content:
            return JSONResponse({"error": {"code": 500, "message": "fake: tokenize failed"}}, status_code=500)
        return JSONResponse({"tokens": list(range(len(content.split())))})

    async def _embeddings(self, request: Request) -> Response:
        """One unit vector per input, in the OpenAI format llama-server answers with."""
        if self.embeddings_status != 200:
            return JSONResponse({"error": {"code": self.embeddings_status, "message": "Loading model"}},
                                status_code=self.embeddings_status)
        inputs = (await request.json())["input"]
        inputs = [inputs] if isinstance(inputs, str) else inputs
        self.embedding_requests += 1
        await asyncio.sleep(self.embeddings_delay)
        if self.refused_text is not None and any(self.refused_text in text for text in inputs):
            message = "input is too large to process. increase the physical batch size"
            return JSONResponse({"error": {"code": 500, "message": message, "type": "server_error"}}, status_code=500)
        self.embedded_inputs.extend(inputs)
        data = []
        for index, text in enumerate(inputs):
            data.append({"object": "embedding", "index": index, "embedding": self._vector(text)})
        return JSONResponse({"object": "list", "data": data, "model": "nomic-embed-text-v1.5"})

    def _vector(self, text: str) -> list[float]:
        """A unit vector along the axes of the text's meanings, or along one of its own."""
        axes = {self.meanings[word] for word in re.findall(r"\w+", text.lower()) if word in self.meanings}
        axes = axes or {sum(text.encode()) % self.embedding_dimensions}
        vector = [0.0] * self.embedding_dimensions
        for axis in axes:
            vector[axis] = 1.0 / math.sqrt(len(axes))
        return vector

    async def _control(self, request: Request) -> Response:
        """llama-server b12835's control endpoint (tools/server/server-context.cpp): a call it can't
        act on is answered HTTP 200 with `success: false`, as for a generation sent without
        `reasoning_control` or one no longer running (`control_live = False`)."""
        self.control_calls.append(await request.json())
        if self.control_status != 200:
            return JSONResponse({"success": False}, status_code=self.control_status)
        latest = self.requests[-1] if self.requests else {}
        armed = latest.get("reasoning_control") or (latest.get("extra_params") or {}).get("reasoning_control")
        if not armed:
            return JSONResponse({"success": False, "message": "reasoning control not enabled for this completion"})
        if not self.control_live:
            return JSONResponse({"success": False, "message": "no active completion for this id"})
        return JSONResponse({"success": True})

    async def _generate(self, request: Request) -> Response:
        self.requests.append(await request.json())
        self.paths.append(request.url.path)
        if (refusal := _template_refusal(self.requests[-1]) or _continuation_refusal(self.requests[-1])) is not None:
            return refusal
        if not self._replies:
            return JSONResponse({"error": {"message": "fake: no reply scripted"}}, status_code=500)
        reply = self._replies.pop(0)
        if reply.stream_events is not None:
            return StreamingResponse(
                self._stream(reply.stream_events, reply.delay, done=request.url.path == "/v1/chat/completions"),
                media_type="text/event-stream",
            )
        with self._generating():
            await asyncio.sleep(reply.delay)
        return JSONResponse(reply.body, status_code=reply.status)

    @contextlib.contextmanager
    def _generating(self) -> Iterator[None]:
        """Track how many generations overlap, so tests can check the proxy serialises them."""
        self._in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            yield
        finally:
            self._in_flight -= 1

    async def _stream(self, events: list[dict[str, Any]], delay: float, *, done: bool) -> AsyncIterator[bytes]:
        # Chat Completions streams end with a literal [DONE]; Anthropic Messages streams don't.
        with self._generating():
            for event in events:
                await asyncio.sleep(delay)
                yield sse(event)
            if done:
                yield b"data: [DONE]\n\n"


def _template_refusal(body: dict[str, Any]) -> Response | None:
    """How llama-server b12835 with Qwen3.8's chat template treats a `reasoning_effort` in
    `chat_template_kwargs` (docs/research/llama-cpp-qwen35-runtime-facts.md): the template raises on
    any value but low, medium and xhigh, and the server answers 500. None for any other request."""
    effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if effort is None or effort in QWEN38_TEMPLATE_EFFORTS:
        return None
    message = f"Jinja Exception: Unexpected reasoning effort {effort!r}"
    return JSONResponse({"error": {"code": 500, "message": message, "type": "server_error"}}, status_code=500)


def _continuation_refusal(body: dict[str, Any]) -> Response | None:
    """How llama-server b12835 treats a request that continues the final assistant message
    (tools/server/server-common.cpp, common/chat.cpp), where a scripted reply can't stand in: a
    400 for a request it refuses, and a 500 for one that would resume the message's thinking,
    which no scripted reply models. None for any other request."""
    messages = body.get("messages") or []
    if not messages or messages[-1].get("role") != "assistant":
        return None
    mode = body.get("continue_final_message", True)
    if "continue_final_message" in body and body.get("add_generation_prompt", True):
        message = "Cannot set both add_generation_prompt and continue_final_message to true."
        return JSONResponse({"error": {"code": 400, "message": message, "type": "invalid_request_error"}},
                            status_code=400)
    if len(messages) >= 2 and messages[-2].get("role") == "assistant":
        message = "Cannot have 2 or more assistant messages at the end of the list."
        return JSONResponse({"error": {"code": 400, "message": message, "type": "invalid_request_error"}},
                            status_code=400)
    last = messages[-1]
    # Mode auto (`true`, or a trailing assistant message alone) picks the thinking for a message
    # with thinking and no text.
    resumes_thinking = mode == "reasoning_content" or (
        mode is True and bool(last.get("reasoning_content")) and not last.get("content")
    )
    if resumes_thinking:
        message = "fake: this request resumes the final message's thinking, which no scripted reply models"
        return JSONResponse({"error": {"code": 500, "message": message}}, status_code=500)
    return None


def sse(event: dict[str, Any]) -> bytes:
    # Anthropic-format events name themselves in an `event:` line, as llama-server sends them.
    name = f"event: {event['type']}\n" if "type" in event else ""
    return f"{name}data: {json.dumps(event)}\n\n".encode()


def parse_sse(raw: bytes) -> list[dict[str, Any] | str]:
    """Split an SSE body into decoded JSON events, keeping the literal `[DONE]`."""
    out: list[dict[str, Any] | str] = []
    for block in raw.decode().split("\n\n"):
        data_lines = [line for line in block.strip().splitlines() if line.startswith("data: ")]
        if not data_lines:
            continue
        data = data_lines[0][len("data: "):]
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


class RoutingTransport(httpx.AsyncBaseTransport):
    """Sends each upstream request to the fake server for its host, so the main and worker
    fakes each record only their own requests."""

    def __init__(self, servers: dict[str, FakeLlamaServer]) -> None:
        self._servers = servers
        self._transports = {host: httpx.ASGITransport(app=server.app()) for host, server in servers.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        server = self._servers.get(request.url.host)
        if server is not None and server.connection_fails(request):
            raise httpx.ConnectError("connection refused", request=request)
        # httpx's ASGI transport hands back a whole response; a held stream goes as it's made.
        if server is not None and (held := server.take_held_stream(request)) is not None:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Body(held.body()))
        transport = self._transports.get(request.url.host)
        if transport is None:
            # A host with no fake behaves like a llama-server that isn't running.
            raise httpx.ConnectError("connection refused", request=request)
        return await transport.handle_async_request(request)


# The replies a HeldEngine gives: a streamed one naming its completion in its first event, and a
# whole one.
HELD_COMPLETION_ID = "chatcmpl-held"
HELD_STREAM: list[dict[str, Any]] = [
    {"id": HELD_COMPLETION_ID, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}
    for delta, end in [({"role": "assistant", "content": "Hel"}, None), ({"content": "lo."}, None), ({}, "stop")]
]
HELD_REPLY: dict[str, Any] = {
    "id": HELD_COMPLETION_ID,
    "object": "chat.completion",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello."}}],
}


class HeldEngine:
    """A main server whose first generation is held open until `release` is set: a stream after
    its first event, a whole reply before it's sent. `holding` is set once the proxy is waiting
    on it. Later generations answer at once. Unlike FakeLlamaServer, whose transport hands the
    proxy a stream all at once, this lets a test act while a reply is still generating."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.holding = asyncio.Event()
        self.generations = 0
        self.transport = httpx.MockTransport(self._generate)

    async def _generate(self, request: httpx.Request) -> httpx.Response:
        self.generations += 1
        held = self.generations == 1
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_HeldStream(self, held))
        if held:
            self.holding.set()
            await self.release.wait()
        return httpx.Response(200, json=HELD_REPLY)


class _Body(httpx.AsyncByteStream):
    """An httpx response body made from an async generator of bytes."""

    def __init__(self, chunks: AsyncIterator[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._chunks:
            yield chunk


class _HeldStream(httpx.AsyncByteStream):
    def __init__(self, engine: HeldEngine, held: bool) -> None:
        self._engine = engine
        self._held = held

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i, event in enumerate(HELD_STREAM):
            yield sse(event)
            # Runs once the proxy has relayed the first event and asks for the next.
            if i == 0 and self._held:
                self._engine.holding.set()
                await self._engine.release.wait()
        yield b"data: [DONE]\n\n"


def _generates(request: httpx.Request) -> bool:
    """A request for a generation, which takes the next scripted reply (not a tokenize call)."""
    return request.url.path in ("/v1/chat/completions", "/v1/messages")
