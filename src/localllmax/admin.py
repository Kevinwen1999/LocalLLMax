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
from localllmax.store import HasBranches, InvalidSearch, Store

# The most matches one search returns.
SEARCH_LIMIT = 50


def _no_conversation(conversation_id: str) -> JSONResponse:
    return JSONResponse({"error": f"No conversation {conversation_id!r}."}, status_code=404)


def admin_routes(store: Store, jobs: BackgroundJobs) -> list[Route]:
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
        index holds (the index retrieval searches)."""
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
        # Compaction or embedding finishing after the delete could write into a new conversation
        # given the same id, so the delete waits for background work to finish. Nothing awaits
        # between that and the delete, so none can start in between. A turn generating
        # meanwhile doesn't record into a conversation that is gone (see ManagedTurn).
        await jobs.wait()
        if store.conversation(conversation_id) is None:
            return _no_conversation(conversation_id)
        try:
            messages = store.delete(conversation_id)
        except HasBranches as exc:
            return JSONResponse(
                {
                    "error": f"Conversation {conversation_id!r} has branches, which share its history:"
                    f" {', '.join(exc.branches)}. Delete them first."
                },
                status_code=409,
            )
        return JSONResponse({"deleted": conversation_id, "messages": messages})

    async def get_transcript(request: Request) -> JSONResponse:
        conversation_id = request.path_params["conversation_id"]
        messages = store.transcript(conversation_id)
        if messages is None:
            return _no_conversation(conversation_id)
        # Beside the transcript, never in it: what the proxy added to its messages in the
        # model's view, so an operator can see why the model knew what it knew.
        additions = [
            {
                "seq": seq,
                "kind": "retrieved_snippets",
                "query": addition.query,
                "text": addition.text,
                "snippets": [snippet.as_json() for snippet in addition.snippets],
            }
            for seq, addition in sorted(store.additions(conversation_id).items())
        ]
        return JSONResponse({"conversation_id": conversation_id, "messages": messages, "additions": additions})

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
