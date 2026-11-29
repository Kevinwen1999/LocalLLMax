"""The two APIs harnesses speak to the proxy: OpenAI Chat Completions and Anthropic Messages.

Both are relayed the same way. What differs is the engine endpoint they go to, how the
thinking governor writes a request for the engine, and the shape of the errors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from starlette.responses import JSONResponse

from localllmax.config import Profile, ThinkingSettings
from localllmax.governor import PreparedRequest, prepare_messages_request, prepare_request


class ErrorResponse(Protocol):
    def __call__(
        self, status: int, code: str, message: str, *, error_type: str = ..., param: str | None = ...
    ) -> JSONResponse: ...


def openai_error(
    status: int,
    code: str,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": error_type, "param": param, "code": code}},
        status_code=status,
    )


# Anthropic's error types, by HTTP status.
ANTHROPIC_ERROR_TYPES = {400: "invalid_request_error", 404: "not_found_error"}


def anthropic_error(
    status: int,
    code: str,
    message: str,
    *,
    error_type: str = "",
    param: str | None = None,
) -> JSONResponse:
    """Anthropic's error shape. It has only a type, chosen by status, and a message; the
    OpenAI-style code and param have no place in it."""
    kind = ANTHROPIC_ERROR_TYPES.get(status, "api_error")
    return JSONResponse({"type": "error", "error": {"type": kind, "message": message}}, status_code=status)


@dataclass(frozen=True)
class Api:
    name: str
    # The engine endpoint with the same API, so requests are forwarded untranslated.
    path: str
    prepare: Callable[[Profile, ThinkingSettings, dict[str, Any]], PreparedRequest]
    error: ErrorResponse
    # The API's own wording for a prompt over the context limit: (prompt tokens, limit) -> message.
    overflow_message: Callable[[int, int], str]
    # Managed profiles build their own prompts and are served on Chat Completions only.
    passthrough_only: bool

    def offers(self, profile: Profile) -> bool:
        return profile.kind == "passthrough" or not self.passthrough_only


CHAT_COMPLETIONS = Api(
    name="Chat Completions",
    path="/v1/chat/completions",
    prepare=prepare_request,
    error=openai_error,
    overflow_message=lambda prompt_tokens, n_ctx: (
        f"This model's maximum context length is {n_ctx} tokens. However, your messages "
        f"resulted in {prompt_tokens} tokens. Please reduce the length of the messages."
    ),
    passthrough_only=False,
)

ANTHROPIC_MESSAGES = Api(
    name="Messages",
    path="/v1/messages",
    prepare=prepare_messages_request,
    error=anthropic_error,
    # Anthropic's wording, which Claude-Code-style harnesses recognise and compact on.
    overflow_message=lambda prompt_tokens, n_ctx: f"prompt is too long: {prompt_tokens} tokens > {n_ctx} maximum",
    passthrough_only=True,
)
