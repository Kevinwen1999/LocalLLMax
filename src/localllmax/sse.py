"""Decoding the JSON events in a server-sent-events stream as its bytes pass through, and
encoding the events the proxy sends itself."""

from __future__ import annotations

import json
from typing import Any


class SseDecoder:
    """Feed it stream bytes in whatever pieces they arrive; it returns each complete JSON event."""

    def __init__(self) -> None:
        self._buffer = b""

    def feed(self, data: bytes) -> list[dict[str, Any]]:
        self._buffer += data
        *blocks, self._buffer = self._buffer.split(b"\n\n")
        events: list[dict[str, Any]] = []
        for block in blocks:
            for line in block.splitlines():
                if not line.startswith(b"data:"):
                    continue
                payload = line[len(b"data:"):].strip()
                if payload == b"[DONE]":
                    continue
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
        return events


def encode_event(event: dict[str, Any] | str) -> bytes:
    """One event of a Chat Completions stream: a JSON object, or the literal [DONE] that ends it."""
    data = event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)
    return f"data: {data}\n\n".encode()
