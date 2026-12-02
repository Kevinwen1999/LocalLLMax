"""Managed conversations: the proxy, not the harness, decides what reaches the model.

The harness resends its whole history each turn. The proxy works out which conversation it
continues: the one an X-Conversation-Id header names, or else the stored conversation whose
messages are the longest prefix of the history. A history that matches a conversation up to
some message and then differs (an edited or regenerated message) starts a branch there.

The prompt is then built from the transcript, in the append-only layout of ADR 0002: the
system prompt, then the global memory, the conversation's core memory and its summary, then
every turn still in view with its thinking exactly as generated, then the new messages. A
message the proxy added to (retrieved snippets, see retrieval.py) carries its addition on every
prompt, as it was first sent (ADR 0006). Compaction (see compaction.py) is the only thing that
changes the core memory and summary or moves where the turns in view start.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from localllmax.replies import first_choice
from localllmax.store import Addition, BranchPoint, CompactedView, Corpus, PrefixMatch, Store, TranscriptRow
from localllmax.text import message_text

log = logging.getLogger("localllmax.managed")


class ConversationMismatch(ValueError):
    """The harness's history doesn't continue the conversation its header names, or adds
    nothing to the conversation it matches."""


# Instructions before the first turn. Sharing only these doesn't make a branch.
SYSTEM_ROLES = frozenset({"system", "developer"})


class OutOfView(NamedTuple):
    """What a turn of a compacted conversation may search (retrieval and the lookup tool), and
    the positions of the conversation's user messages up to this turn's, so a snippet can say
    how many turns ago it was."""

    corpus: Corpus
    user_positions: tuple[int, ...]

    def turns_ago(self, seq: int) -> int:
        """How many turns before this one the message at `seq` was."""
        return sum(position > seq for position in self.user_positions)


class RetrievalRequest(NamedTuple):
    """What retrieval needs for a turn that ends in a new user message: what it may search; the
    message's text, and the text of the model's reply just before it (without its thinking)."""

    out_of_view: OutOfView
    user_text: str
    reply_before: str

    def query(self, short_query_chars: int) -> str:
        """The query (GLOSSARY.md): the user's text, then the reply before it when the text is
        shorter than `short_query_chars`. The user's own words come first, so a long reply can't
        crowd them out of the words searched for."""
        if len(self.user_text) < short_query_chars and self.reply_before:
            return f"{self.user_text}\n\n{self.reply_before}"
        return self.user_text


class ManagedTurn:
    """One request in a managed conversation: the prompt the engine sees, and the recording of
    the harness's new messages with the reply, once that reply is complete."""

    def __init__(
        self,
        store: Store,
        conversation_id: str,
        prompt: list[dict[str, Any]],
        new: list[TranscriptRow],
        history_hash: str,
        *,
        branch_of: BranchPoint | None = None,
        extends: str | None = None,
    ) -> None:
        self._store = store
        self.conversation_id = conversation_id
        self.prompt = prompt
        # The harness's new messages, each with its prefix hash (none when regenerating a reply).
        self._new = new
        # The prefix hash of the whole history the reply follows.
        self._history_hash = history_hash
        self._branch_of = branch_of
        # The stored conversation the turn builds on (the one it continues, or a branch's
        # parent); None for a new conversation.
        self._extends = extends
        self._streamed = StreamedMessage()
        # Set once compaction has taken messages out of view: what retrieval and the lookup tool
        # may search; and, when the turn ends in a new user message, what retrieval needs to
        # answer it.
        self.out_of_view: OutOfView | None = None
        self.retrieval_request: RetrievalRequest | None = None

    def add(self, addition: Addition) -> None:
        """Add this after the new user message's text, in the model's view of this turn and,
        once the turn is recorded, of every later one."""
        self._new[-1] = self._new[-1]._replace(addition=addition)
        self.prompt[-1] = with_addition(self.prompt[-1], addition.text)

    def observe(self, event: dict[str, Any]) -> None:
        """Take one streamed event of the reply."""
        self._streamed.observe(event)

    def record_streamed(self) -> bool:
        """Record the streamed reply, if it finished; True if the turn was recorded."""
        # A stream that broke off (an engine error event, no finish reason) isn't recorded: the
        # harness never got a whole reply, so it resends the turn.
        if not self._streamed.finished:
            return False
        return self.record_reply(self._streamed.message())

    def record_whole(self, payload: dict[str, Any], *, addition: Addition | None = None) -> bool:
        """Record a non-streamed reply, with what the proxy added before it (hidden lookup
        rounds); True if the turn was recorded."""
        message = first_choice(payload).get("message")
        if not isinstance(message, dict):
            return False
        return self.record_reply(message, addition=addition)

    def record_reply(self, reply: dict[str, Any], *, addition: Addition | None = None) -> bool:
        """Record the turn with its reply, and what the proxy added before the reply (lookup
        rounds); True if the turn was recorded."""
        # The conversation the turn builds on was deleted while it generated. Recording would
        # bring it back holding only this turn (or, for a branch, fail on its missing parent);
        # the harness's next turn starts a new conversation from its whole history instead.
        if self._extends is not None and self._store.conversation(self._extends) is None:
            log.warning(
                "conversation %s was deleted during this turn; its reply is not recorded", self._extends
            )
            return False
        # A new conversation or branch is only created now, so a failed turn leaves nothing behind.
        rows = [*self._new, TranscriptRow(reply, _chain(self._history_hash, reply), addition)]
        self._store.append(self.conversation_id, rows, branch_of=self._branch_of)
        return True


def plan_turn(store: Store, messages: list[dict[str, Any]], conversation_id: str | None) -> ManagedTurn:
    """The turn this history makes: in the conversation the header names, or else in the one
    it continues, a branch of the one it diverges from, or a new conversation."""
    hashes = _prefix_hashes(messages)
    if conversation_id is not None:
        stored = store.transcript(conversation_id) or []
        if len(messages) <= len(stored) or _shared_length(stored, messages) < len(stored):
            raise ConversationMismatch(
                f"The messages don't continue conversation {conversation_id!r}: its {len(stored)} stored "
                "messages must be a prefix of them, followed by at least one new message."
            )
        return _turn(store, conversation_id, stored, messages, hashes, view=_view_of(store, conversation_id))

    matches = store.prefix_matches(hashes)
    if repeated := next((m for m in matches if m.shared == m.length == len(messages)), None):
        raise ConversationMismatch(
            f"The messages are conversation {repeated.conversation_id!r} exactly, ending on its last reply: "
            "add a new message to continue it."
        )
    continued = _longest([m for m in matches if m.continued_by(len(messages))])
    if continued is not None:
        stored = store.transcript(continued.conversation_id) or []
        view = _view_of(store, continued.conversation_id)
        return _turn(store, continued.conversation_id, stored, messages, hashes, view=view)
    # Sharing only a system prompt doesn't make a branch: unrelated conversations often share one.
    diverged = _longest([m for m in matches if m.branches_after(system_prompt_length(messages))])
    new_id = f"c-{uuid.uuid4().hex[:16]}"
    if diverged is None:
        return _turn(store, new_id, [], messages, hashes)
    shared = (store.transcript(diverged.conversation_id) or [])[: diverged.shared]
    # The branch starts from the parent's latest snapshot at or before the branch point, so its
    # summary and core memory hold only messages it shares. The view must also start at one of
    # the branch's own messages: regenerating a reply adds none after the branch point.
    start = store.latest_snapshot_view(diverged.conversation_id, starting_by=min(diverged.shared, len(messages) - 1))
    branch_of = BranchPoint(diverged.conversation_id, diverged.shared, start)
    return _turn(store, new_id, shared, messages, hashes, view=start, branch_of=branch_of)


def _view_of(store: Store, conversation_id: str) -> CompactedView:
    info = store.conversation(conversation_id)
    return info.view if info else CompactedView()


def _turn(
    store: Store,
    conversation_id: str,
    stored: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    hashes: list[str],
    *,
    view: CompactedView = CompactedView(),
    branch_of: BranchPoint | None = None,
) -> ManagedTurn:
    new = [TranscriptRow(m, h) for m, h in zip(messages[len(stored):], hashes[len(stored):])]
    # The stored copies, not the harness's: they keep each reply's thinking word for word.
    with_new = [*stored, *(row.message for row in new)]
    # A new branch's messages are its parent's, and so are what the proxy added to them: the
    # branch's prompt is then its parent's, byte for byte, up to the branch point (ADR 0006).
    if branch_of is not None:
        additions = store.shared_additions(branch_of)
    else:
        additions = store.additions(conversation_id) if stored else {}
    prompt = model_view(with_new, global_memory=store.global_memory(), view=view, additions=additions)
    extends = branch_of.parent_id if branch_of else (conversation_id if stored else None)
    turn = ManagedTurn(
        store, conversation_id, prompt, new, hashes[-1] if hashes else "", branch_of=branch_of, extends=extends
    )
    # Retrieval and the lookup tool search the messages compaction has taken out of view. A new
    # branch searches its parent, whose messages it is about to copy.
    layout = _layout(with_new, view)
    if layout.start > layout.head:
        searched = branch_of.parent_id if branch_of else conversation_id
        pinned = () if layout.pinned is None else (layout.pinned,)
        # A message a snippet still in view (on a turn in view, or on the request pinned there)
        # brought back is in view already, as that snippet.
        shown = {
            seq
            for at, addition in additions.items()
            if at >= layout.start or at == layout.pinned
            for seq in addition.sources
        }
        turn.out_of_view = OutOfView(
            Corpus(searched, range(layout.head, layout.start), (*pinned, *sorted(shown))),
            user_positions=tuple(i for i, message in enumerate(with_new) if message.get("role") == "user"),
        )
        # Retrieval answers a new user message.
        if new and new[-1].message.get("role") == "user":
            before = with_new[-2] if len(with_new) > 1 else {}
            turn.retrieval_request = RetrievalRequest(
                turn.out_of_view,
                user_text=message_text(new[-1].message.get("content")),
                reply_before=message_text(before.get("content")) if before.get("role") == "assistant" else "",
            )
    return turn


def _longest(matches: list[PrefixMatch]) -> PrefixMatch | None:
    """The match sharing the most messages; among equals, the oldest conversation (matches
    come oldest first), where a prefix copied into its branches began."""
    best = None
    for match in matches:
        if best is None or match.shared > best.shared:
            best = match
    return best


def _shared_length(stored: list[dict[str, Any]], messages: list[dict[str, Any]]) -> int:
    for i, (kept, sent) in enumerate(zip(stored, messages)):
        if _as_harness_sees_it(kept) != _as_harness_sees_it(sent):
            return i
    return min(len(stored), len(messages))


def _prefix_hashes(messages: list[dict[str, Any]]) -> list[str]:
    """Hash i fingerprints messages 0..i as a harness would echo them."""
    hashes: list[str] = []
    for message in messages:
        hashes.append(_chain(hashes[-1] if hashes else "", message))
    return hashes


def _chain(previous: str, message: dict[str, Any]) -> str:
    canonical = json.dumps(_as_harness_sees_it(message), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(f"{previous}|{canonical}".encode()).hexdigest()


GLOBAL_MEMORY_HEADER = "## About the user"
# The model reads core memory as plain facts; "core memory" is our name for it, not the model's.
CORE_MEMORY_HEADER = "## Facts from this conversation"
SUMMARY_HEADER = "## Earlier in this conversation"


def model_view(
    stored: list[dict[str, Any]],
    *,
    global_memory: str,
    view: CompactedView = CompactedView(),
    additions: Mapping[int, Addition] = MappingProxyType({}),
) -> list[dict[str, Any]]:
    """What the model sees of a stored conversation: its system prompt, then the global memory,
    the core memory and the summary, then the messages from `view.through` on (the ones before
    it are in the summary), each with what the proxy added to it (`additions`, by position):
    snippets after its text, hidden lookup rounds before it.
    Everything up to the turns changes only when the global memory is edited or the
    conversation is compacted.

    Compaction can cut inside a long agent turn (one user request, many tool steps). The
    request that opened that turn then stays in view, pinned before the steps that remain:
    the model still needs it, and the chat template needs a user message to anchor them."""
    head, start, pinned = _layout(stored, view)
    positions = [*range(head), *([] if pinned is None else [pinned]), *range(start, len(stored))]
    in_view: list[dict[str, Any]] = []
    for i in positions:
        addition = additions.get(i)
        if addition is None:
            in_view.append(stored[i])
            continue
        # Hidden lookup rounds came before the reply they led to, which the model saw as it gave
        # it (`seen`, when that isn't the transcript's); snippets follow a message's text.
        in_view += addition.rounds
        message = addition.seen if addition.seen is not None else stored[i]
        in_view.append(with_addition(message, addition.text) if addition.text else message)
    core_memory = "\n".join(f"- {fact}" for fact in view.core_memory)
    blocks = [
        f"{header}\n\n{text.strip()}"
        for header, text in (
            (GLOBAL_MEMORY_HEADER, global_memory),
            (CORE_MEMORY_HEADER, core_memory),
            (SUMMARY_HEADER, view.summary),
        )
        if text.strip()
    ]
    return _with_system_blocks(in_view, "\n\n".join(blocks))


class ViewLayout(NamedTuple):
    """Where the model's view of a conversation's messages splits."""

    # How many messages at the start are the system prompt.
    head: int
    # Where the turns in view start; the messages from `head` up to here are out of view...
    start: int
    # ...except the request pinned in view (see model_view), if any.
    pinned: int | None


def _layout(stored: list[dict[str, Any]], view: CompactedView) -> ViewLayout:
    head = system_prompt_length(stored)
    start = max(head, view.through)
    pinned = None
    if start < len(stored) and stored[start].get("role") != "user":
        pinned = next((i for i in range(start - 1, head - 1, -1) if stored[i].get("role") == "user"), None)
    return ViewLayout(head, start, pinned)


def with_addition(message: dict[str, Any], text: str) -> dict[str, Any]:
    """The message as the model sees it with what the proxy added after its own text."""
    content = message.get("content")
    if isinstance(content, list):
        return {**message, "content": [*content, {"type": "text", "text": f"\n\n{text}"}]}
    return {**message, "content": f"{content or ''}\n\n{text}"}


def system_prompt_length(messages: list[dict[str, Any]]) -> int:
    """How many messages at the start are instructions rather than turns."""
    return next((i for i, m in enumerate(messages) if m.get("role") not in SYSTEM_ROLES), len(messages))


def _with_system_blocks(messages: list[dict[str, Any]], block: str) -> list[dict[str, Any]]:
    """The messages with this block at the end of the system prompt (one system message, which
    is all the Qwen3.8 template accepts)."""
    if not block:
        return messages
    if messages and messages[0].get("role") == "system":
        system, rest = messages[0], messages[1:]
        content = system.get("content")
        if isinstance(content, list):
            merged: Any = [*content, {"type": "text", "text": f"\n\n{block}"}]
        else:
            merged = f"{content}\n\n{block}" if content else block
        return [{**system, "content": merged}, *rest]
    return [{"role": "system", "content": block}, *messages]


def _as_harness_sees_it(message: dict[str, Any]) -> tuple[Any, ...]:
    """What identifies a message when a harness echoes it back. Harnesses drop the reasoning,
    send null content as "", split text into parts, trim whitespace, re-serialise tool-call
    arguments and rewrite tool-call ids, none of which makes it a different message."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        calls.append((function.get("name"), _parsed(function.get("arguments"))))
    return (message.get("role"), _text(message.get("content")).strip(), calls)


def _parsed(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except ValueError:
            return arguments.strip()
    return arguments


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) and part.get("type") == "text" else json.dumps(part)
            for part in content
        )
    return json.dumps(content)


class StreamedMessage:
    """Rebuilds the assistant message from a Chat Completions stream: content, reasoning and
    tool calls, each concatenated from its deltas."""

    def __init__(self) -> None:
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self.finished = False

    def observe(self, event: dict[str, Any]) -> None:
        choice = first_choice(event)
        if choice.get("finish_reason"):
            self.finished = True
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return
        if isinstance(delta.get("content"), str):
            self._content.append(delta["content"])
        if isinstance(delta.get("reasoning_content"), str):
            self._reasoning.append(delta["reasoning_content"])
        for call in delta.get("tool_calls") or []:
            if isinstance(call, dict):
                self._add_tool_call(call)

    def _add_tool_call(self, delta: dict[str, Any]) -> None:
        index = int(delta.get("index", len(self._tool_calls)))
        call = self._tool_calls.setdefault(index, {"type": "function", "function": {"name": "", "arguments": ""}})
        if delta.get("id"):
            call["id"] = delta["id"]
        function = delta.get("function") or {}
        call["function"]["name"] += function.get("name") or ""
        call["function"]["arguments"] += function.get("arguments") or ""

    def message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self._content)}
        if self._reasoning:
            message["reasoning_content"] = "".join(self._reasoning)
        if self._tool_calls:
            message["tool_calls"] = [
                {"id": call.get("id"), **{k: v for k, v in call.items() if k != "id"}}
                for _, call in sorted(self._tool_calls.items())
            ]
        return message
