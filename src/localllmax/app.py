"""The proxy's HTTP surface."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from localllmax.admin import admin_routes
from localllmax.apis import ANTHROPIC_MESSAGES, CHAT_COMPLETIONS, Api
from localllmax.background import BackgroundJobs
from localllmax.compaction import Compactor
from localllmax.config import Config, Upstream
from localllmax.embedding import Embedder
from localllmax.governor import InvalidRequest, RoundLimits, ThinkingWatcher
from localllmax.lookup import Lookups, LookupStream, RoundFailed, with_lookup_tool
from localllmax.managed import ConversationMismatch, ManagedTurn, plan_turn
from localllmax.retrieval import Retrieval, Retriever, log_retrieval
from localllmax.slot import GenerationSlot
from localllmax.sse import SseDecoder, encode_event
from localllmax.store import Store
from localllmax.tokens import RENDERING_FIELDS, count_text_tokens
from localllmax.usage import UsageWatcher

log = logging.getLogger("localllmax.proxy")

# How a harness names the managed conversation a request belongs to.
CONVERSATION_HEADER = "X-Conversation-Id"
# The answer to a request whose harness left while it waited for the generation slot (nginx's
# "client closed request"); nothing reads it.
HARNESS_LEFT_STATUS = 499
# How long a shutdown waits for compaction and embedding in progress before cancelling them.
SHUTDOWN_GRACE_SECONDS = 30.0
# How long /health waits on each llama-server (one busy generating still answers at once).
HEALTH_TIMEOUT_SECONDS = 2.0
# Tokenizing a capped reply's thinking for its warning; past this the count is logged as unknown.
TOKENIZE_TIMEOUT_SECONDS = 5.0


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


def create_app(config: Config, upstream_transport: httpx.AsyncBaseTransport | None = None) -> Starlette:
    client = httpx.AsyncClient(transport=upstream_transport, timeout=None)
    store = Store(config.store_path)
    jobs = BackgroundJobs()
    worker = config.upstreams.get(config.managed.compaction_upstream)
    compactor = Compactor(store, client, config.managed, worker.url if worker else None)
    embeddings = config.upstreams.get(config.managed.embedding_upstream)
    if embeddings is None:
        log.info(
            "no embeddings upstream %r: transcript messages are full-text indexed but not embedded",
            config.managed.embedding_upstream,
        )
    embedder = Embedder(store, client, embeddings.url if embeddings else None)
    retriever = Retriever(store, embedder, config.managed)
    # One generation at a time: the main server has a single slot shared by every harness.
    generation_slot = GenerationSlot()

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

    async def early_retrieval(messages: list[dict[str, Any]], conversation_id: str | None) -> Retrieval | None:
        """Retrieval for the turn these messages would make now, if it gets any."""
        try:
            turn = plan_turn(store, messages, conversation_id)
        except ConversationMismatch:
            return None  # answered once the turn is planned in the slot
        return await retriever.retrieve(turn)

    def schedule_embedding() -> None:
        jobs.schedule("embed", embedder.embed_unembedded)

    def after_recording(turn: ManagedTurn, upstream_url: str, body: dict[str, Any]) -> None:
        """After a turn is recorded, in the background so the harness never waits on it:
        compact its conversation if it has grown past the trigger, and embed the transcript
        messages that have no embedding yet (this turn's, and any an earlier run missed). The
        request's tools and template settings come along, since they count towards the prompt
        too."""
        rendering = {k: body[k] for k in RENDERING_FIELDS if k in body}
        jobs.schedule(
            f"compact:{turn.conversation_id}",
            lambda: compactor.compact_if_needed(turn.conversation_id, upstream_url, rendering),
        )
        schedule_embedding()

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
        offered = [name for name, p in config.profiles.items() if api.offers(p)]
        if profile is None:
            return api.error(
                404, "model_not_found", f"Unknown model {model!r}. Valid models: {', '.join(offered)}.", param="model"
            )
        if not api.offers(profile):
            return api.error(
                400,
                "model_not_supported",
                f"{model!r} is a {profile.kind} profile, which the {api.name} API does not offer; use "
                f"{CHAT_COMPLETIONS.path} for it. Models offered here: {', '.join(offered) or 'none'}.",
                param="model",
            )

        managed = profile.kind == "managed"
        # Names the conversation outright; without it, the history itself is matched.
        conversation_id = request.headers.get(CONVERSATION_HEADER, "").strip() or None
        if managed:
            if not isinstance(body.get("messages"), list) or not all(isinstance(m, dict) for m in body["messages"]):
                return api.error(400, "invalid_messages", "`messages` must be a list of message objects.", param="messages")

        try:
            prepared = api.prepare(profile, config.thinking, body)
        except InvalidRequest as exc:
            return api.error(400, "invalid_value", str(exc), param=exc.param)

        # Searched before queueing for the slot, so a request waiting there doesn't search on
        # the slot's time. The turn is planned again in the slot; if anything was recorded or
        # compacted meanwhile, it searches again there.
        searched_early = (
            await early_retrieval(body["messages"], conversation_id) if managed and profile.retrieval else None
        )

        upstream_url = profile.upstream.url
        hold = generation_slot.hold(profile.name)

        async def count_tokens(text: str) -> int | None:
            # Sizes a warning or a lookup round's thinking, so it may never break the reply.
            try:
                return await count_text_tokens(client, upstream_url, text, timeout=TOKENIZE_TIMEOUT_SECONDS)
            except (httpx.HTTPError, ValueError, KeyError):
                return None

        async def harness_left() -> None:
            # The body is read, so the server's next message is the harness leaving. An ASGI
            # server reports that as a message; it doesn't cancel this handler.
            while (await request.receive())["type"] != "http.disconnect":
                pass

        if not await hold.acquire(harness_left):
            # Nobody is left to read this.
            return Response(status_code=HARNESS_LEFT_STATUS)
        upstream_body = prepared.body
        turn = None
        lookups: Lookups | None = None
        reply_headers: dict[str, str] = {}
        if managed:
            # Planned while holding the slot, so two requests can't both extend the same transcript.
            try:
                turn = plan_turn(store, body["messages"], conversation_id)
            except ConversationMismatch as exc:
                hold.release()
                return api.error(409, "conversation_mismatch", str(exc), param="messages")
            try:
                retrieval = await retriever.retrieve(turn, searched_early) if profile.retrieval else None
            except BaseException:
                hold.release()  # an error here must not keep the slot from everyone else
                raise
            if retrieval is not None:
                log_retrieval(turn.conversation_id, retrieval)
                if retrieval.addition is not None:
                    turn.add(retrieval.addition)
            upstream_body = {**prepared.body, "messages": turn.prompt}
            # From the first compaction on, the prompt's start has changed anyway: the lookup tool
            # joins the tools there, and stays (ADR 0007).
            searched = turn.out_of_view if profile.lookup_tool else None
            if searched is not None:
                upstream_body = with_lookup_tool(upstream_body)
            # Every managed reply has rounds: its lookups, if offered, and its answer retry (ADR 0008).
            lookups = Lookups(
                retriever,
                searched,
                # The reply's output cap and reasoning budget, which its rounds share.
                RoundLimits(config.thinking, prepared, count_tokens),
                limit=config.managed.max_lookups_per_reply,
                conversation_id=turn.conversation_id,
                shown=retrieval.sources if retrieval is not None else (),
            )
            # So a harness that sent no header can name the conversation from now on.
            reply_headers[CONVERSATION_HEADER] = turn.conversation_id

        upstream_request = client.build_request("POST", f"{upstream_url}{api.path}", json=upstream_body)
        usage = UsageWatcher(profile.name, prepared)
        # One watcher for the whole reply: the loop detector and the budget log span its rounds.
        watcher = ThinkingWatcher(config.thinking, profile.name, prepared, count_tokens)

        def observe_whole(payload: dict[str, Any]) -> None:
            if prepared.thinking_on:
                watcher.observe_completion(payload)

        async def send_round(round_body: dict[str, Any]) -> httpx.Response:
            """One more round of a whole reply."""
            return await client.post(f"{upstream_url}{api.path}", json=round_body)

        if not body.get("stream"):
            try:
                reply = await client.send(upstream_request)
                payload = reply.json() if reply.status_code == 200 else {}
                if lookups is not None and reply.status_code == 200:
                    try:
                        payload = await lookups.run(payload, upstream_body, send_round, observe=observe_whole)
                    except RoundFailed as failed:
                        reply = failed.response
                    # The cap counted the earlier rounds' thinking, which the harness doesn't see.
                    usage.observe_reasoning(lookups.earlier_thinking)
                elif reply.status_code == 200:
                    observe_whole(payload)
                addition = lookups.addition() if lookups is not None else None
                if reply.status_code == 200 and turn is not None and turn.record_whole(payload, addition=addition):
                    after_recording(turn, upstream_url, upstream_body)
            except httpx.TransportError as exc:
                return upstream_unavailable(api, upstream_url, exc)
            finally:
                hold.release()
            if reply.status_code != 200:
                return relay_engine_error(api, reply.status_code, reply.content)
            usage.observe_completion(payload)
            await usage.log(count_tokens)
            # A reply its rounds left as it was (no lookup, no answer retry) reaches the harness as
            # the engine sent it, byte for byte.
            content = reply.content if json.loads(reply.content) == payload else json.dumps(payload).encode()
            return Response(content, media_type="application/json", headers=reply_headers)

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

        async def end_thinking(completion_id: str | None) -> None:
            """Ask the engine to end the thinking now; tell the thinking governor if it won't."""
            # One control endpoint serves both APIs: it finds the generation by completion id.
            sent_at = time.perf_counter()
            try:
                control = await client.post(
                    f"{upstream_url}/v1/chat/completions/control",
                    json={"id": completion_id, "action": "reasoning_end"},
                )
            except httpx.TransportError as exc:
                log.warning("could not end thinking for completion %s: %s", completion_id, exc)
                watcher.end_refused()
                return
            # b12835 refuses with HTTP 200 and `success: false` (no such generation, or one sent
            # without `reasoning_control`), and with an error status for a malformed call.
            try:
                taken = control.status_code == 200 and control.json().get("success") is True
            except ValueError:
                taken = False
            if not taken:
                log.warning(
                    "engine refused to end thinking for completion %s: HTTP %d %s",
                    completion_id,
                    control.status_code,
                    control.text[:200],
                )
                watcher.end_refused()
            else:
                watcher.end_taken(round((time.perf_counter() - sent_at) * 1000))

        async def relay() -> AsyncIterator[bytes]:
            """A passthrough reply, as the engine streams it."""
            try:
                async for data in reply.aiter_bytes():
                    for event in decoder.feed(data):
                        usage.observe(event)
                        hold.completion_id = usage.completion_id
                        if prepared.thinking_on and await watcher.observe(event):
                            await end_thinking(watcher.completion_id)
                    yield data
            finally:
                await reply.aclose()
                hold.release()
            # Only once the reply is whole, and after the turn is recorded and the slot is free.
            await usage.log(count_tokens)

        async def observe_round_event(event: dict[str, Any]) -> None:
            """See one event from the engine, in any round of the reply: the slot names the
            generation now running for requests waiting behind it, and the thinking governor
            watches the reasoning across rounds, ending thinking in whichever round loops."""
            hold.completion_id = event.get("id") or hold.completion_id
            if prepared.thinking_on and await watcher.observe(event):
                await end_thinking(watcher.completion_id)

        async def open_round(round_body: dict[str, Any]) -> httpx.Response:
            """Stream one more round of a streamed reply."""
            return await client.send(client.build_request("POST", f"{upstream_url}{api.path}", json=round_body), stream=True)

        async def relay_managed(lookups: Lookups, turn: ManagedTurn) -> AsyncIterator[bytes]:
            """A managed reply, relayed event by event across its rounds (its lookups, if
            offered, and its answer retry)."""
            stream = LookupStream(lookups, reply, upstream_body, open_round, observe_round_event)
            try:
                async for event in stream.events():
                    if isinstance(event, dict):
                        usage.observe(event)
                    yield encode_event(event)
                recorded = stream.message is not None and turn.record_reply(
                    stream.message, addition=lookups.addition(seen=stream.seen)
                )
                if recorded:
                    after_recording(turn, upstream_url, upstream_body)
            finally:
                await stream.aclose()
                hold.release()
            await usage.log(count_tokens)

        # The background release covers a client that disconnects before the relay starts.
        return StreamingResponse(
            relay() if lookups is None or turn is None else relay_managed(lookups, turn),
            media_type="text/event-stream",
            headers=reply_headers,
            background=BackgroundTask(hold.release),
        )

    async def chat_completions(request: Request) -> Response:
        return await generate(CHAT_COMPLETIONS, request)

    async def messages(request: Request) -> Response:
        return await generate(ANTHROPIC_MESSAGES, request)

    async def upstream_health(upstream: Upstream) -> str:
        try:
            r = await client.get(f"{upstream.url}/health", timeout=HEALTH_TIMEOUT_SECONDS)
        except httpx.HTTPError:
            return "unreachable"
        return "ok" if r.status_code == 200 else "loading" if r.status_code == 503 else f"HTTP {r.status_code}"

    async def health(request: Request) -> JSONResponse:
        """Ready when every upstream is: what to poll after `up` before sending work."""
        upstreams = list(config.upstreams.values())
        states = await asyncio.gather(*(upstream_health(u) for u in upstreams))
        ready = all(state == "ok" for state in states)
        return JSONResponse(
            {"status": "ok" if ready else "unavailable", "upstreams": {u.name: s for u, s in zip(upstreams, states)}},
            status_code=200 if ready else 503,
        )

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        # Messages stored before embedding existed, or while the upstream was down, are embedded
        # now (the embeddings server may still be loading; the next turn tries again).
        schedule_embedding()
        yield
        await jobs.close(timeout=SHUTDOWN_GRACE_SECONDS)
        await client.aclose()
        store.close()

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route(CHAT_COMPLETIONS.path, chat_completions, methods=["POST"]),
            Route(ANTHROPIC_MESSAGES.path, messages, methods=["POST"]),
            *admin_routes(store, jobs),
        ],
        lifespan=lifespan,
    )
