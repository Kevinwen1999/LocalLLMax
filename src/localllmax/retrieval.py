"""Retrieval (GLOSSARY.md): once compaction has taken part of a managed conversation out of the
model's view, each new user message brings back the out-of-view transcript messages that match
it. They reach the model as retrieved snippets, in one delimited block after the user's own
text (ADR 0002), and stay there on every later turn until compaction folds that message away
(ADR 0006).

The search is keyword search over the full-text index: any of the message's words, ranked by
BM25. A handful of the best hits, each cut to a fixed length, make the block.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from localllmax.managed import Corpus, ManagedTurn
from localllmax.store import Addition, Store
from localllmax.text import searchable_text

log = logging.getLogger("localllmax.retrieval")

# The most snippets one turn gets, and the most characters of each (about 300 tokens).
MAX_SNIPPETS = 3
MAX_SNIPPET_CHARS = 1200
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
class Retrieval:
    """One search for a turn: what was searched, for what, how many hits it had, the snippets
    made from them, and how long it took."""

    corpus: Corpus
    query: str
    hits: int
    snippets: tuple[str, ...]
    seconds: float

    def answers(self, turn: ManagedTurn) -> bool:
        """This search is still the one the turn needs (nothing was recorded or compacted since)."""
        return self.corpus == turn.corpus and self.query == turn.query

    @property
    def addition(self) -> Addition | None:
        """The block to add after the user's text, if anything was found."""
        if not self.snippets:
            return None
        passages = "\n\n".join(f"<passage>\n{snippet}\n</passage>" for snippet in self.snippets)
        return Addition(f"<{BLOCK_TAG}>\n{BLOCK_INTRO}\n\n{passages}\n</{BLOCK_TAG}>", self.query)


def retrieve(store: Store, corpus: Corpus, query: str) -> Retrieval:
    started = time.perf_counter()
    keywords = keyword_query(query)
    hits = (
        store.search_conversation(
            corpus.conversation_id, keywords, among=corpus.among, excluding=corpus.excluding, limit=2 * MAX_SNIPPETS
        )
        if keywords
        else []
    )
    # A hit that matched only its thinking has nothing said to show.
    snippets = [_clipped(searchable_text(hit.message).content) for hit in hits]
    found = tuple(snippet for snippet in snippets if snippet)[:MAX_SNIPPETS]
    return Retrieval(corpus, query, len(hits), found, time.perf_counter() - started)


def keyword_query(text: str) -> str:
    """An FTS5 query matching any of the text's words; empty if it has none."""
    words = list(dict.fromkeys(word.lower() for word in re.findall(r"\w+", text)))[:MAX_QUERY_WORDS]
    return " OR ".join(f'"{word}"' for word in words)


def log_retrieval(conversation_id: str, retrieval: Retrieval) -> None:
    added = retrieval.addition
    log.info(
        "retrieval for conversation %s: query %r, %d hits, %d snippets, about %d tokens added, %.0f ms",
        conversation_id,
        _shortened(retrieval.query),
        retrieval.hits,
        len(retrieval.snippets),
        len(added.text) // CHARS_PER_TOKEN if added else 0,
        retrieval.seconds * 1000,
    )


def _clipped(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_SNIPPET_CHARS else f"{text[:MAX_SNIPPET_CHARS].rstrip()}…"


def _shortened(query: str) -> str:
    query = " ".join(query.split())
    return query if len(query) <= LOGGED_QUERY_CHARS else f"{query[:LOGGED_QUERY_CHARS]}…"
