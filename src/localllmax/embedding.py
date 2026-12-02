"""Embedding transcript messages for retrieval, in the background after each reply, and
retrieval's queries as they come.

Every transcript message gets one embedding from the embeddings upstream (nomic-embed-text
v1.5 on the RTX 3070), of what it says: its text and tool calls, not its thinking (the
full-text index has that). The text is embedded as a document, with the model's
`search_document: ` task prefix, so retrieval only has to embed its queries (with
`search_query: `). A message longer than the model's context is embedded in chunks, and its
embedding is their average (ADR 0005). Messages the upstream couldn't embed, because it was
down or isn't configured or failed that one message, stay unembedded, and the next run (after
the next turn) tries them again.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import httpx

from localllmax.store import EMBEDDING_DIMENSIONS, Store, StoredMessage
from localllmax.text import searchable_text

log = logging.getLogger("localllmax.embedding")

# nomic-embed-text v1.5's task prefixes for stored text, and for what retrieval searches with.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
# The most characters embedded as one input. nomic's WordPiece tokenizer never gives more
# tokens than characters, so a chunk this long, with its prefix, always fits the embeddings
# server's 2048-token context and ubatch (localllmax.toml sets both; llama-server's default
# ubatch of 512 would fail longer chunks, and with them those messages).
CHUNK_CHARS = 2000
# Messages taken per pass, and chunks sent per request.
MESSAGES_PER_PASS = 32
CHUNKS_PER_REQUEST = 32
# A request that takes longer than this has failed; the next run tries again.
EMBEDDINGS_TIMEOUT_SECONDS = 120.0


class Embedder:
    def __init__(self, store: Store, client: httpx.AsyncClient, url: str | None) -> None:
        self._store = store
        self._client = client
        self._url = url

    async def embed_unembedded(self) -> None:
        """Embed every transcript message that has no embedding yet, until none is left or the
        embeddings upstream is unavailable. A message the upstream fails is left for the next
        run, and the run moves on past it."""
        if self._url is None:
            return
        after = None
        try:
            while batch := self._store.unembedded(limit=MESSAGES_PER_PASS, after=after):
                after = batch[-1].ref
                try:
                    await self._embed_messages(batch)
                except _Refused:
                    # Find the message the upstream can't take, so the others still get theirs.
                    for stored in batch:
                        try:
                            await self._embed_messages([stored])
                        except _Refused as exc:
                            log.warning(
                                "the embeddings upstream failed message %d of conversation %s; tried again after"
                                " the next turn: %s",
                                stored.ref.seq,
                                stored.ref.conversation_id,
                                exc,
                            )
        except _Unavailable as exc:
            log.warning("transcript messages are embedded after the next turn: %s", exc)

    async def _embed_messages(self, batch: list[StoredMessage]) -> None:
        """Embed these messages and store their embeddings."""
        chunked = [document_chunks(searchable_text(stored.message).content) for stored in batch]
        vectors = iter(await self._embed([chunk for chunks in chunked for chunk in chunks]))
        embeddings = {}
        for stored, chunks in zip(batch, chunked):
            own = [next(vectors) for _ in chunks]
            embeddings[stored.ref] = _weighted_average(own, [len(chunk) for chunk in chunks])
        self._store.set_embeddings(embeddings)

    async def embed_query(self, query: str, *, timeout: float) -> list[float]:
        """The query's vector, embedded as a search query: its first CHUNK_CHARS characters,
        with the model's `search_query: ` prefix. Raises QueryNotEmbedded, saying why, if the
        upstream isn't configured, is unavailable, fails it, or takes longer than `timeout` seconds."""
        if self._url is None:
            raise QueryNotEmbedded("no embeddings upstream is configured")
        try:
            # httpx's own timeout is per read or connect; this one bounds the whole request.
            async with asyncio.timeout(timeout):
                [vector] = await self._post([QUERY_PREFIX + query[:CHUNK_CHARS]], timeout=EMBEDDINGS_TIMEOUT_SECONDS)
        except TimeoutError as exc:
            raise QueryNotEmbedded(f"the embeddings upstream took longer than {timeout * 1000:.0f} ms") from exc
        except (_Unavailable, _Refused) as exc:
            raise QueryNotEmbedded(str(exc)) from exc
        return vector

    async def _embed(self, chunks: list[str]) -> list[list[float]]:
        """One vector per chunk, embedded as a document."""
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), CHUNKS_PER_REQUEST):
            inputs = [DOCUMENT_PREFIX + chunk for chunk in chunks[start : start + CHUNKS_PER_REQUEST]]
            vectors += await self._post(inputs, timeout=EMBEDDINGS_TIMEOUT_SECONDS)
        return vectors

    async def _post(self, inputs: list[str], *, timeout: float) -> list[list[float]]:
        """One vector per input, from one request to the upstream."""
        try:
            reply = await self._client.post(f"{self._url}/v1/embeddings", json={"input": inputs}, timeout=timeout)
        except httpx.TransportError as exc:
            raise _Unavailable(f"the embeddings upstream at {self._url} is unavailable: {exc!r}") from exc
        if reply.status_code == 503:
            raise _Unavailable(f"the embeddings upstream at {self._url} is still loading its model")
        try:
            reply.raise_for_status()
            data: list[dict[str, Any]] = sorted(reply.json()["data"], key=lambda item: item["index"])
            embedded = [[float(x) for x in item["embedding"]] for item in data]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise _Refused(repr(exc)) from exc
        if len(embedded) != len(inputs):
            raise _Refused(f"{len(embedded)} vectors for {len(inputs)} inputs")
        if any(len(vector) != EMBEDDING_DIMENSIONS for vector in embedded):
            # A different model: every message would fail the same way.
            raise _Unavailable(
                f"the embeddings upstream gives {sorted({len(v) for v in embedded})}-dimensional vectors, not"
                f" {EMBEDDING_DIMENSIONS} (nomic-embed-text v1.5)"
            )
        return embedded


class QueryNotEmbedded(Exception):
    """A query couldn't be embedded in time; the message says why."""


class _Unavailable(Exception):
    """The embeddings upstream can't embed anything now: it isn't running, is still loading,
    or serves a different model. The run stops; the next one tries again."""


class _Refused(Exception):
    """The embeddings upstream failed one request, perhaps because of one message in it."""


def document_chunks(text: str) -> list[str]:
    """The text in pieces of at most CHUNK_CHARS, broken at whitespace where there is some in
    a piece's second half; an empty text is one empty piece, so every message gets an embedding."""
    chunks: list[str] = []
    while len(text) > CHUNK_CHARS:
        cut = max(text.rfind(" ", CHUNK_CHARS // 2, CHUNK_CHARS), text.rfind("\n", CHUNK_CHARS // 2, CHUNK_CHARS))
        cut = cut if cut > 0 else CHUNK_CHARS
        chunks.append(text[:cut])
        text = text[cut:].lstrip()
    return [*chunks, text] if text or not chunks else chunks


def _weighted_average(vectors: list[list[float]], weights: list[int]) -> list[float]:
    """The chunks' vectors averaged by chunk length, scaled back to unit length."""
    if len(vectors) == 1:
        return vectors[0]
    total = [sum(max(w, 1) * v[i] for v, w in zip(vectors, weights)) for i in range(len(vectors[0]))]
    norm = math.sqrt(sum(x * x for x in total)) or 1.0
    return [x / norm for x in total]
