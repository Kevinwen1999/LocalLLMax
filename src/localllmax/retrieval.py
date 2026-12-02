"""Retrieval (GLOSSARY.md): once compaction has taken part of a managed conversation out of the
model's view, each new user message brings back the out-of-view transcript messages that match
it. They reach the model as retrieved snippets, in one delimited block after the user's own
text (ADR 0002), and stay there on every later turn until compaction folds that message away
(ADR 0006).

The search is hybrid, with two rankings. By words: any of the query's words in the full-text
index, ranked by BM25. By meaning: the query's embedding, made as a search query, compared with
the out-of-view messages' embeddings. Reciprocal rank fusion merges the two. A hit whose
embedding is less similar to the query's than the relevance floor is dropped from both, so a
query about nothing earlier adds nothing; a hit not yet embedded can't be judged, and keeps its
place by words. Without the query's embedding (the embeddings upstream is down, slow or not
configured), the search is by words alone. A handful of the best hits, each cut to a fixed
length, make the block.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from localllmax.config import ManagedSettings
from localllmax.embedding import Embedder, QueryNotEmbedded
from localllmax.managed import ManagedTurn
from localllmax.store import Addition, Corpus, Store
from localllmax.text import searchable_text

log = logging.getLogger("localllmax.retrieval")

# The most snippets one turn gets, and the most characters of each (about 300 tokens).
MAX_SNIPPETS = 3
MAX_SNIPPET_CHARS = 1200
# How many of each ranking's best hits are fused.
RANKED_HITS = 10
# Reciprocal rank fusion's constant: a hit's score is the sum over rankings of 1 / (RRF_K + rank).
RRF_K = 60
# A long message (a pasted file) is searched for its first this many distinct words.
MAX_QUERY_WORDS = 64
# The block's delimiters and the line that tells the model what it holds.
BLOCK_TAG = "from_earlier_in_this_conversation"
BLOCK_INTRO = "Passages from earlier in this conversation, no longer in view, found by searching for the message above."
# Characters per token, to size the log line without asking the engine.
CHARS_PER_TOKEN = 4
# The log line shows a query up to this long.
LOGGED_QUERY_CHARS = 200


@dataclass(frozen=True)
class Query:
    """What a turn searches with: its new user message, and that message's embedding as a
    search query, unless it couldn't be made in time (`no_embedding_because` says why), with how
    long embedding it took."""

    text: str
    embedding: tuple[float, ...] | None
    no_embedding_because: str
    seconds: float


@dataclass(frozen=True)
class Retrieval:
    """One search for a turn: what was searched, with what, how many hits each ranking had
    above the relevance floor, the snippets made from the best of them and how many of those
    each ranking found, and how long it all took."""

    corpus: Corpus
    query: Query
    hits_by_words: int
    hits_by_meaning: int
    snippets: tuple[str, ...]
    snippets_by_words: int
    snippets_by_meaning: int
    seconds: float

    @property
    def addition(self) -> Addition | None:
        """The block to add after the user's text, if anything was found."""
        if not self.snippets:
            return None
        passages = "\n\n".join(f"<passage>\n{snippet}\n</passage>" for snippet in self.snippets)
        return Addition(f"<{BLOCK_TAG}>\n{BLOCK_INTRO}\n\n{passages}\n</{BLOCK_TAG}>", self.query.text)


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, settings: ManagedSettings) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings

    async def retrieve(self, turn: ManagedTurn, earlier: Retrieval | None = None) -> Retrieval | None:
        """The search for the turn, if it gets one (it ends in a new user message and part of its
        conversation is out of view). An earlier search for the same message, made before the
        turn was planned again, is used as far as it still holds: all of it if nothing was
        recorded or compacted since, its query's embedding otherwise."""
        if turn.corpus is None:
            return None
        if earlier is not None and earlier.corpus == turn.corpus and earlier.query.text == turn.query:
            return earlier
        if earlier is not None and earlier.query.text == turn.query:
            query = earlier.query
        else:
            query = await self._query(turn.query)
        return self._search(turn.corpus, query)

    async def _query(self, text: str) -> Query:
        started = time.perf_counter()
        try:
            embedding = await self._embedder.embed_query(
                text, timeout=self._settings.query_embedding_timeout_seconds
            )
        except QueryNotEmbedded as exc:
            return Query(text, None, str(exc), time.perf_counter() - started)
        return Query(text, tuple(embedding), "", time.perf_counter() - started)

    def _search(self, corpus: Corpus, query: Query) -> Retrieval:
        started = time.perf_counter()
        floor = self._settings.retrieval_relevance_floor
        similarity = self._store.similarities(corpus, query.embedding) if query.embedding is not None else {}
        keywords = keyword_query(query.text)
        by_words = [
            seq
            for seq in (self._store.search_corpus(corpus, keywords, limit=RANKED_HITS) if keywords else [])
            # A message without an embedding can't be judged against the floor, so it keeps its place.
            if similarity.get(seq, floor) >= floor
        ]
        by_meaning = sorted((seq for seq, s in similarity.items() if s >= floor), key=similarity.__getitem__, reverse=True)
        by_meaning = by_meaning[:RANKED_HITS]
        fused = fuse([by_words, by_meaning])
        messages = self._store.messages_at(corpus.conversation_id, fused)
        # A hit that matched only its thinking has nothing said to show.
        chosen = [(seq, text) for seq in fused if (text := _clipped(searchable_text(messages[seq]).content))]
        chosen = chosen[:MAX_SNIPPETS]
        return Retrieval(
            corpus,
            query,
            hits_by_words=len(by_words),
            hits_by_meaning=len(by_meaning),
            snippets=tuple(text for _, text in chosen),
            snippets_by_words=sum(seq in by_words for seq, _ in chosen),
            snippets_by_meaning=sum(seq in by_meaning for seq, _ in chosen),
            seconds=query.seconds + time.perf_counter() - started,
        )


def fuse(rankings: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal rank fusion: the positions in any of the rankings, best first by the sum of
    1 / (RRF_K + rank) over the rankings each is in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, seq in enumerate(ranking, start=1):
            scores[seq] = scores.get(seq, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def keyword_query(text: str) -> str:
    """An FTS5 query matching any of the text's words; empty if it has none."""
    words = list(dict.fromkeys(word.lower() for word in re.findall(r"\w+", text)))[:MAX_QUERY_WORDS]
    return " OR ".join(f'"{word}"' for word in words)


def log_retrieval(conversation_id: str, retrieval: Retrieval) -> None:
    added = retrieval.addition
    by_meaning = (
        f"by meaning {retrieval.hits_by_meaning} hits"
        if retrieval.query.embedding is not None
        else f"none by meaning ({retrieval.query.no_embedding_because})"
    )
    log.info(
        "retrieval for conversation %s: query %r, rankings: by words %d hits, %s; %d snippets (%d found by words,"
        " %d by meaning), about %d tokens added, %.0f ms",
        conversation_id,
        _shortened(retrieval.query.text),
        retrieval.hits_by_words,
        by_meaning,
        len(retrieval.snippets),
        retrieval.snippets_by_words,
        retrieval.snippets_by_meaning,
        len(added.text) // CHARS_PER_TOKEN if added else 0,
        retrieval.seconds * 1000,
    )


def _clipped(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_SNIPPET_CHARS else f"{text[:MAX_SNIPPET_CHARS].rstrip()}…"


def _shortened(query: str) -> str:
    query = " ".join(query.split())
    return query if len(query) <= LOGGED_QUERY_CHARS else f"{query[:LOGGED_QUERY_CHARS]}…"
