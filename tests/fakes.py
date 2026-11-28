"""Scripted stand-in for a llama-server instance, used behind the proxy in tests.

Each test scripts the replies the fake engine will give and then inspects the
requests it received. Nothing here knows about the proxy's internals.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route


@dataclass
class _Reply:
    status: int = 200
    body: dict[str, Any] | None = None
    stream_events: list[dict[str, Any]] | None = None
    delay: float = 0.0


@dataclass
class FakeLlamaServer:
    """A fake llama-server that plays back scripted replies in order."""

    requests: list[dict[str, Any]] = field(default_factory=list)
    control_calls: list[dict[str, Any]] = field(default_factory=list)
    control_status: int = 200
    max_in_flight: int = 0
    _in_flight: int = 0
    _replies: list[_Reply] = field(default_factory=list)

    def reply_json(self, body: dict[str, Any], *, status: int = 200, delay: float = 0.0) -> None:
        self._replies.append(_Reply(status=status, body=body, delay=delay))

    def reply_stream(self, events: list[dict[str, Any]], *, delay: float = 0.0) -> None:
        self._replies.append(_Reply(stream_events=events, delay=delay))

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/v1/chat/completions", self._chat, methods=["POST"]),
                Route("/v1/chat/completions/control", self._control, methods=["POST"]),
            ]
        )

    async def _control(self, request: Request) -> Response:
        self.control_calls.append(await request.json())
        return JSONResponse({"success": self.control_status == 200}, status_code=self.control_status)

    async def _chat(self, request: Request) -> Response:
        self.requests.append(await request.json())
        if not self._replies:
            return JSONResponse({"error": {"message": "fake: no reply scripted"}}, status_code=500)
        reply = self._replies.pop(0)
        if reply.stream_events is not None:
            return StreamingResponse(
                self._stream(reply.stream_events, reply.delay), media_type="text/event-stream"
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

    async def _stream(self, events: list[dict[str, Any]], delay: float) -> AsyncIterator[bytes]:
        with self._generating():
            for event in events:
                await asyncio.sleep(delay)
                yield sse(event)
            yield b"data: [DONE]\n\n"


def sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def parse_sse(raw: bytes) -> list[dict[str, Any] | str]:
    """Split an SSE body into decoded JSON events, keeping the literal `[DONE]`."""
    out: list[dict[str, Any] | str] = []
    for block in raw.decode().split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        data = block[len("data: "):]
        out.append(data if data == "[DONE]" else json.loads(data))
    return out
