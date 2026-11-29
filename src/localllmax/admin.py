"""The operator's admin API, on the proxy's own localhost listener: edit the global memory and
read a managed conversation's transcript."""

from __future__ import annotations

import json

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from localllmax.store import Store


def admin_routes(store: Store) -> list[Route]:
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

    async def get_transcript(request: Request) -> JSONResponse:
        conversation_id = request.path_params["conversation_id"]
        messages = store.transcript(conversation_id)
        if messages is None:
            return JSONResponse({"error": f"No conversation {conversation_id!r}."}, status_code=404)
        return JSONResponse({"conversation_id": conversation_id, "messages": messages})

    return [
        Route("/admin/global-memory", get_global_memory, methods=["GET"]),
        Route("/admin/global-memory", put_global_memory, methods=["PUT"]),
        Route("/admin/conversations/{conversation_id:path}/transcript", get_transcript, methods=["GET"]),
    ]
