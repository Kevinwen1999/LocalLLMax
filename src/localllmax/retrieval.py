"""Retrieval (GLOSSARY.md): once compaction has taken part of a managed conversation out of the
model's view, each new user message brings back the out-of-view transcript messages that match
it. They reach the model as retrieved snippets, in one delimited block after the user's own
text (ADR 0002), and stay there on every later turn until compaction folds that message away
(ADR 0006).

The query is the user message, followed by the text of the model's reply before it when the
message is short ("yes, do that"). A message that a snippet still in view brought back is not searched
again. The search is hybrid, with two rankings. By words: any of the query's words in the full-text
index, ranked by BM25. By meaning: the query's embedding, made as a search query, compared with
the out-of-view messages' embeddings. Reciprocal rank fusion merges the two. A hit whose
embedding is less similar to the query's than the relevance floor is dropped from both, so a
query about nothing earlier adds nothing; a hit not yet embedded can't be judged, and keeps its
place by words. Without the query's embedding (the embeddings upstream is down, slow or not
configured), the search is by words alone.

Each hit becomes a snippet: what its message said, or its thinking if only that matched the
query's words, clipped to a window around where the query's words fall, and labelled with its
role and how many turns ago it was. The snippets go into the block best first, until the next
won't fit the token allowance.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from localllmax.config import ManagedSettings
from localllmax.embedding import Embedder, QueryNotEmbedded
from localllmax.managed import ManagedTurn, OutOfView
from localllmax.store import Addition, Corpus, Lookup, MessageRef, RetrievedSnippet, SnippetScores, Store
from localllmax.text import estimated_tokens, searchable_text

log = logging.getLogger("localllmax.retrieval")

# How many of each ranking's best hits are fused.
RANKED_HITS = 10
# Reciprocal rank fusion's constant: a hit's score is the sum over rankings of 1 / (RRF_K + rank).
RRF_K = 60
# A long message (a pasted file) is searched for its first this many distinct words.
MAX_QUERY_WORDS = 64
# The block's delimiters and the line that tells the model what it holds.
BLOCK_TAG = "from_earlier_in_this_conversation"
# In a lookup's result, the line goes on with the query instead of "the message above".
LOOKUP_INTRO = "Passages from earlier in this conversation, no longer in view, found by searching for"
BLOCK_INTRO = f"{LOOKUP_INTRO} the message above."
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
    snippets: tuple[Snippet, ...]
    snippets_by_words: int
    snippets_by_meaning: int
    seconds: float

    @property
    def addition(self) -> Addition | None:
        """The block to add after the user's text, if anything was found."""
        if not self.snippets:
            return None
        return Addition(
            self._block(BLOCK_INTRO), self.query.text, self.sources, self._recorded_snippets()
        )

    def lookup(self) -> Lookup:
        """This search as the lookup tool's answer: its result as the model sees it (the block,
        or a plain line saying nothing was found), with its snippets."""
        if not self.snippets:
            result = f"Nothing earlier in this conversation matches {self.query.text!r}."
        else:
            result = self._block(f"{LOOKUP_INTRO} {self.query.text!r}.")
        return Lookup(self.query.text, result, self._recorded_snippets())

    @property
    def sources(self) -> tuple[int, ...]:
        return tuple(snippet.seq for snippet in self.snippets)

    def _block(self, intro: str) -> str:
        passages = "\n\n".join(snippet.passage() for snippet in self.snippets)
        return f"<{BLOCK_TAG}>\n{intro}\n\n{passages}\n</{BLOCK_TAG}>"

    def _recorded_snippets(self) -> tuple[RetrievedSnippet, ...]:
        return tuple(
            RetrievedSnippet(MessageRef(self.corpus.conversation_id, snippet.seq), snippet.passage(), snippet.scores)
            for snippet in self.snippets
        )


class Snippet(NamedTuple):
    """One retrieved snippet: from the message at position `seq`, whose role it was, how many
    turns before this one, whether it is that message's thinking rather than what it said
    (labelled as reasoning for the model), its text, and how retrieval scored the message."""

    seq: int
    role: str
    turns_ago: int
    thinking: bool
    text: str
    scores: SnippetScores

    def passage(self) -> str:
        """The snippet as the model sees it, labelled."""
        kind = ' kind="reasoning"' if self.thinking else ""
        return f'<passage role="{self.role}"{kind} turns_ago="{self.turns_ago}">\n{self.text}\n</passage>'

    @property
    def tokens(self) -> int:
        return estimated_tokens(self.passage())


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
        request = turn.retrieval_request
        if request is None:
            return None
        text = request.query(self._settings.short_query_chars)
        if earlier is not None and earlier.corpus == request.out_of_view.corpus and earlier.query.text == text:
            return earlier
        if earlier is not None and earlier.query.text == text:
            query = earlier.query
        else:
            query = await self._query(text)
        return self._search(request.out_of_view, query)

    async def look_up(self, out_of_view: OutOfView, text: str) -> Retrieval:
        """The search for one call of the lookup tool: the same search, over the same messages,
        as retrieval's, for the model's own query."""
        return self._search(out_of_view, await self._query(text))

    async def _query(self, text: str) -> Query:
        started = time.perf_counter()
        try:
            embedding = await self._embedder.embed_query(
                text, timeout=self._settings.query_embedding_timeout_seconds
            )
        except QueryNotEmbedded as exc:
            return Query(text, None, str(exc), time.perf_counter() - started)
        return Query(text, tuple(embedding), "", time.perf_counter() - started)

    def _search(self, out_of_view: OutOfView, query: Query) -> Retrieval:
        started = time.perf_counter()
        corpus = out_of_view.corpus
        floor = self._settings.retrieval_relevance_floor
        similarity = self._store.similarities(corpus, query.embedding) if query.embedding is not None else {}
        words = query_words(query.text)
        keywords = " OR ".join(f'"{word}"' for word in words)
        bm25_by_position = self._store.search_corpus(corpus, keywords, limit=RANKED_HITS) if keywords else {}
        # A message without an embedding can't be judged against the floor, so it keeps its place.
        by_words = [seq for seq in bm25_by_position if similarity.get(seq, floor) >= floor]
        by_meaning = sorted((seq for seq, s in similarity.items() if s >= floor), key=similarity.__getitem__, reverse=True)
        by_meaning = by_meaning[:RANKED_HITS]
        fused = fuse([by_words, by_meaning])
        messages = self._store.messages_at(corpus.conversation_id, fused)
        # Best first, until the next one won't fit the allowance.
        chosen: list[Snippet] = []
        room = self._settings.retrieval_allowance_tokens
        for seq, fused_score in fused.items():
            scores = SnippetScores(
                fused_score, _rank(by_words, seq), bm25_by_position.get(seq), _rank(by_meaning, seq), similarity.get(seq)
            )
            snippet = _snippet(
                seq, messages[seq], set(words), out_of_view.turns_ago(seq), self._settings.snippet_clip_chars, scores
            )
            if snippet is None:
                continue
            if snippet.tokens > room:
                break
            chosen.append(snippet)
            room -= snippet.tokens
        return Retrieval(
            corpus,
            query,
            hits_by_words=len(by_words),
            hits_by_meaning=len(by_meaning),
            snippets=tuple(chosen),
            snippets_by_words=sum(snippet.seq in by_words for snippet in chosen),
            snippets_by_meaning=sum(snippet.seq in by_meaning for snippet in chosen),
            seconds=query.seconds + time.perf_counter() - started,
        )


def fuse(rankings: Sequence[Sequence[int]]) -> dict[int, float]:
    """Reciprocal rank fusion: the positions in any of the rankings, best first, each with its
    score, the sum of 1 / (RRF_K + rank) over the rankings it is in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, seq in enumerate(ranking, start=1):
            scores[seq] = scores.get(seq, 0.0) + 1.0 / (RRF_K + rank)
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def _rank(ranking: list[int], seq: int) -> int | None:
    """Where the position is in the ranking, from 1; None if it isn't there."""
    return ranking.index(seq) + 1 if seq in ranking else None


def query_words(text: str) -> list[str]:
    """The distinct words a query is searched for, lowercased, in order."""
    return list(dict.fromkeys(_words(text)))[:MAX_QUERY_WORDS]


def _words_at(text: str) -> list[tuple[int, str]]:
    """Each word of the text, lowercased, with where it starts."""
    return [(match.start(), match.group().lower()) for match in re.finditer(r"\w+", text)]


def _words(text: str) -> list[str]:
    return [word for _, word in _words_at(text)]


def _snippet(
    seq: int, message: dict[str, Any], words: set[str], turns_ago: int, window: int, scores: SnippetScores
) -> Snippet | None:
    """The snippet for a hit: what the message said, or its thinking when only that matched
    the query's words, clipped to `window` characters; None if there is nothing to show."""
    said, thinking = searchable_text(message)
    from_thinking = not words.intersection(_words(said)) and bool(words.intersection(_words(thinking)))
    text = clip(thinking if from_thinking else said, words, window)
    return Snippet(seq, message.get("role", ""), turns_ago, from_thinking, text, scores) if text else None


def clip(text: str, words: set[str], window: int) -> str:
    """At most `window` characters of the text (plus an ellipsis at each cut end): where the
    most distinct query words fall, or the start if none do. Cuts fall between words where
    there is a space near them."""
    text = text.strip()
    if len(text) <= window:
        return text
    matches = [(at, word) for at, word in _words_at(text) if word in words]
    start, best = 0, 0
    for anchor, _ in matches:
        # A little of what led up to the match comes along.
        candidate = min(max(0, anchor - window // 5), len(text) - window)
        found = len({word for at, word in matches if candidate <= at < candidate + window})
        if found > best:
            start, best = candidate, found
    end = start + window
    slack = window // 4
    if start > 0 and (space := re.search(r"\s", text[start : start + slack])):
        start += space.end()
    if end < len(text) and (spaces := list(re.finditer(r"\s", text[end - slack : end]))):
        end = end - slack + spaces[-1].start()
    return f"{'…' if start > 0 else ''}{text[start:end].strip()}{'…' if end < len(text) else ''}"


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
        estimated_tokens(added.text) if added else 0,
        retrieval.seconds * 1000,
    )


def _shortened(query: str) -> str:
    query = " ".join(query.split())
    return query if len(query) <= LOGGED_QUERY_CHARS else f"{query[:LOGGED_QUERY_CHARS]}…"
