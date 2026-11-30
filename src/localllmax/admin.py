"""The operator's admin API, on the proxy's own localhost listener: edit the global memory,
inspect managed conversations (their branches, summaries, core memory, snapshots, transcripts,
and how many of their messages are indexed and embedded) or delete one, and search the
full-text index."""

from __future__ import annotations

import json
from dataclasses import asdict

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from localllmax.background import BackgroundJobs
from localllmax.slot import GenerationSlot
from localllmax.store import HasBranches, InvalidSearch, Store

# The most matches one search returns.
SEARCH_LIMIT = 50
# How the admin API appears in the generation slot's log lines when it has to wait.
ADMIN = "admin"


def _no_conversation(conversation_id: str) -> JSONResponse:
    return JSONResponse({"error": f"No conversation {conversation_id!r}."}, status_code=404)


def admin_routes(store: Store, jobs: BackgroundJobs, generation_slot: GenerationSlot) -> list[Route]:
    async def get_global_memory(request: Request) -> JSONResponse:
        return JSONResponse({"text": store.global_memory()})

    async def put_global_memory(request: Request) -> Response:
        try:
            body = json.loads(await request.body())
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            return JSONResponse({"error": 'Send {"text": "..."} with the new global memory.'}, status_code=400)
        store.set_global_memory(body["text"])
        return JSONResponse({"text": store.global_memory()})

    async def list_conversations(request: Request) -> JSONResponse:
        return JSONResponse({"conversations": [asdict(info) for info in store.conversations()]})

    async def get_conversation(request: Request) -> JSONResponse:
        conversation_id = request.path_params["conversation_id"]
        info = store.conversation(conversation_id)
        if info is None:
            return _no_conversation(conversation_id)
        return JSONResponse(asdict(info))

    async def get_snapshots(request: Request) -> JSONResponse:
        conversation_id = request.path_params["conversation_id"]
        if store.conversation(conversation_id) is None:
            return _no_conversation(conversation_id)
        return JSONResponse({"snapshots": [asdict(s) for s in store.snapshots(conversation_id)]})

    async def wait_for_background(request: Request) -> JSONResponse:
        """Returns once background work (compaction and embedding) has finished, so tests and
        evals can wait on it instead of sleeping."""
        await jobs.wait()
        return JSONResponse({"idle": True})

    async def search(request: Request) -> JSONResponse:
        """Transcript messages matching a full-text query, so the operator can check what the
        index holds (v2 retrieval will read it into prompts)."""
        query = request.query_params.get("q", "").strip()
        if not query:
            return JSONResponse({"error": "Send ?q=<FTS5 query>."}, status_code=400)
        try:
            matches = store.search(query, limit=SEARCH_LIMIT)
        except InvalidSearch as exc:
            return JSONResponse({"error": f"Invalid full-text query: {exc}"}, status_code=400)
        return JSONResponse({"matches": [m._asdict() for m in matches]})

    async def delete_conversation(request: Request) -> JSONResponse:
        conversation_id = request.path_params["conversation_id"]
        # A managed turn plans and records while it holds the generation slot, so holding it
        # here means a turn in progress finishes (and is deleted too) rather than recording
        # into a conversation that no longer exists, which would bring it back holding only
        # that turn. Compaction and embedding still running write nothing for a deleted one.
        hold = generation_slot.hold(ADMIN)
        await hold.acquire()
        try:
            if store.conversation(conversation_id) is None:
                return _no_conversation(conversation_id)
            messages = store.delete(conversation_id)
        except HasBranches as exc:
            return JSONResponse(
                {
                    "error": f"Conversation {conversation_id!r} has branches, which share its history:"
                    f" {', '.join(exc.branches)}. Delete them first."
                },
                status_code=409,
            )
        finally:
            hold.release()
        return JSONResponse({"deleted": conversation_id, "messages": messages})

    async def get_transcript(request: Request) -> JSONResponse:
        conversation_id = request.path_params["conversation_id"]
        messages = store.transcript(conversation_id)
        if messages is None:
            return _no_conversation(conversation_id)
        return JSONResponse({"conversation_id": conversation_id, "messages": messages})

    return [
        Route("/admin/global-memory", get_global_memory, methods=["GET"]),
        Route("/admin/global-memory", put_global_memory, methods=["PUT"]),
        Route("/admin/background/wait", wait_for_background, methods=["POST"]),
        Route("/admin/search", search, methods=["GET"]),
        Route("/admin/conversations", list_conversations, methods=["GET"]),
        # Before the bare id route, whose path parameter would otherwise swallow "/transcript".
        Route("/admin/conversations/{conversation_id:path}/transcript", get_transcript, methods=["GET"]),
        Route("/admin/conversations/{conversation_id:path}/snapshots", get_snapshots, methods=["GET"]),
        Route("/admin/conversations/{conversation_id:path}", get_conversation, methods=["GET"]),
        Route("/admin/conversations/{conversation_id:path}", delete_conversation, methods=["DELETE"]),
    ]
