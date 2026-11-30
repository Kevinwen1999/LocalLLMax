"""A fake harness that talks to the proxy's ASGI app directly, the way an ASGI server such as
uvicorn connects a real harness to it.

httpx's ASGI transport runs the app inside the calling task, so a request given up there
cancels the proxy's handler outright. A real server never does that: it reports the harness
leaving as an `http.disconnect` message on `receive()`, and the handler carries on until it
notices. Tests of what the proxy does when a harness leaves use this instead.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from starlette.types import ASGIApp, Message


class LeavingHarness:
    """A harness sending one POST request, which can leave while the request is in progress
    (`leave()`). The proxy sees the body, then, once it has left, `http.disconnect`."""

    def __init__(self, app: ASGIApp, path: str, body: dict[str, Any]) -> None:
        self._app = app
        self._path = path
        self._body = json.dumps(body).encode()
        self._left = asyncio.Event()
        self._body_sent = False
        # Everything the proxy sent back.
        self.sent: list[Message] = []

    def leave(self) -> None:
        self._left.set()

    @property
    def status(self) -> int | None:
        """The status the proxy answered with, if it answered."""
        starts = [m["status"] for m in self.sent if m["type"] == "http.response.start"]
        return starts[0] if starts else None

    async def send_request(self) -> None:
        """Run the request until the proxy has finished with it."""
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": self._path,
            "raw_path": self._path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"proxy.test"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 4000),
        }
        await self._app(scope, self._receive, self._send)

    async def _receive(self) -> Message:
        if not self._body_sent:
            self._body_sent = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self._left.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: Message) -> None:
        self.sent.append(message)
