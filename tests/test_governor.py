from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import BASE_CONFIG, make_proxy
from tests.fakes import FakeLlamaServer, parse_sse
from tests.samples import BUDGET_MESSAGE, FIVE_TOKEN_REASONING, LOOPING, VARIED

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Why is the sky blue?"}]

COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Rayleigh scattering."}}
    ],
}


async def test_profile_default_thinking_level_is_sent_as_a_reasoning_budget(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 4096
    assert sent["reasoning_budget_message"] == BUDGET_MESSAGE


@pytest.mark.parametrize(
    ("reasoning_effort", "budget"), [("low", 1024), ("medium", 4096), ("high", 12288), ("xhigh", 12288)]
)
async def test_harness_reasoning_effort_overrides_the_profile_level(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, reasoning_effort: str, budget: int
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": reasoning_effort},
    )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == budget
    # The Qwen3.8 template rejects most effort values, so the harness's own never reaches it.
    assert "reasoning_effort" not in sent


@pytest.mark.parametrize(
    ("level", "template_effort"), [("low", "low"), ("medium", "medium"), ("high", "xhigh")]
)
async def test_a_chat_completions_request_tells_the_model_its_thinking_level_in_its_chat_templates_words(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, level: str, template_effort: str
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3.8-passthrough",
            "messages": MESSAGES,
            "reasoning_effort": level,
            "chat_template_kwargs": {"preserve_thinking": True},
        },
    )

    [sent] = engine.requests
    # The default table (ADR 0009).
    assert sent["chat_template_kwargs"] == {"preserve_thinking": True, "reasoning_effort": template_effort}


@pytest.mark.parametrize("reasoning_effort", ["none", "minimal"])
async def test_thinking_off_disables_thinking_with_non_thinking_samplers(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, reasoning_effort: str
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3.8-passthrough",
            "messages": MESSAGES,
            "reasoning_effort": reasoning_effort,
            "chat_template_kwargs": {"preserve_thinking": True},
        },
    )

    [sent] = engine.requests
    assert sent["chat_template_kwargs"] == {"preserve_thinking": True, "enable_thinking": False}
    assert {k: sent[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")} == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
    }
    assert "reasoning_budget_tokens" not in sent
    assert "reasoning_control" not in sent


async def test_unknown_reasoning_effort_is_rejected(proxy: httpx.AsyncClient, engine: FakeLlamaServer) -> None:
    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "maximum"},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "reasoning_effort"
    assert engine.requests == []


async def test_streamed_thinking_requests_enable_reasoning_control(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream([])

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    [sent] = engine.requests
    assert sent["reasoning_control"] is True


def reasoning_stream(
    reasoning: list[str], answer: str, completion_id: str, finish_reason: str = "stop"
) -> list[dict[str, Any]]:
    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    return [
        chunk({"role": "assistant", "content": None}),
        *(chunk({"reasoning_content": r}) for r in reasoning),
        chunk({"content": answer}),
        chunk({}, finish_reason),
    ]


async def test_looping_reasoning_triggers_one_stop_thinking_call_and_the_answer_still_arrives(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert engine.control_calls == [{"id": "chatcmpl-loop", "action": "reasoning_end"}]
    contents = [
        e["choices"][0]["delta"].get("content")
        for e in parse_sse(response.content)
        if isinstance(e, dict)
    ]
    assert "Rayleigh scattering." in contents


async def test_varied_reasoning_never_triggers_the_stop_thinking_call(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(reasoning_stream(VARIED, "Rayleigh scattering.", "chatcmpl-ok"))

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert engine.control_calls == []


async def test_loop_intervention_is_logged_with_the_completion_and_reasoning_size(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    [record] = [r for r in caplog.records if "thinking loop" in r.getMessage()]
    message = record.getMessage()
    assert "profile=qwen3.8-passthrough" in message
    assert "completion=chatcmpl-loop" in message
    assert "level=medium" in message
    assert "reasoning_chars=" in message


async def test_reaching_the_budget_in_a_stream_is_logged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    # When the budget runs out, the engine forces the budget message into the reasoning.
    forced = [*VARIED[:3], BUDGET_MESSAGE[:40], BUDGET_MESSAGE[40:]]
    engine.reply_stream(reasoning_stream(forced, "Rayleigh scattering.", "chatcmpl-budget"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    [record] = [r for r in caplog.records if "thinking budget reached" in r.getMessage()]
    message = record.getMessage()
    assert "completion=chatcmpl-budget" in message
    assert "budget_tokens=4096" in message
    assert engine.control_calls == []


async def test_reaching_the_budget_without_streaming_is_logged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    reply = {**COMPLETION, "id": "chatcmpl-budget2"}
    reply["choices"] = [
        {
            **COMPLETION["choices"][0],
            "message": {**COMPLETION["choices"][0]["message"], "reasoning_content": "Thinking." + BUDGET_MESSAGE},
        }
    ]
    engine.reply_json(reply)
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [record] = [r for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert "completion=chatcmpl-budget2" in record.getMessage()


@pytest.mark.parametrize("stream", [True, False])
async def test_a_reply_that_ends_on_the_output_cap_logs_a_warning_with_its_thinking_tokens(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture, stream: bool
) -> None:
    if stream:
        engine.reply_stream(reasoning_stream(FIVE_TOKEN_REASONING, "Rayleigh", "chatcmpl-cap", "length"))
    else:
        choice = COMPLETION["choices"][0]
        message = {**choice["message"], "content": "Rayleigh", "reasoning_content": "".join(FIVE_TOKEN_REASONING)}
        engine.reply_json({**COMPLETION, "id": "chatcmpl-cap", "choices": [{**choice, "finish_reason": "length", "message": message}]})
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "max_tokens": 8192, "stream": stream},
    )

    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "output cap" in warning
    assert "profile=qwen3.8-passthrough" in warning
    assert "completion=chatcmpl-cap" in warning
    assert "max_tokens=8192" in warning
    assert "thinking_tokens=5" in warning
    assert "raise the harness's output limit" in warning


async def test_a_reply_that_ends_on_the_output_cap_with_thinking_off_names_no_thinking_tokens(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    choice = COMPLETION["choices"][0]
    engine.reply_json({**COMPLETION, "choices": [{**choice, "finish_reason": "length"}]})
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "max_tokens": 64, "reasoning_effort": "none"},
    )

    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "max_tokens=64" in warning
    assert "thinking_tokens" not in warning
    # The engine reported no token counts for this reply; its usage line still has the cap.
    assert "no token counts reported max_tokens=64 finish_reason=length" in caplog.text


async def test_a_reply_that_ends_on_its_own_logs_no_warning(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(reasoning_stream(FIVE_TOKEN_REASONING, "Rayleigh scattering.", "chatcmpl-done"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "max_tokens": 8192, "stream": True},
    )

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


# The worked examples from #19 with the default levels (low 1024, medium 4096, high 12288) and
# answer room: half the output cap, at least 1024 tokens; a budget never shrinks below 256.
ANSWER_ROOM_EXAMPLES = [
    (None, {"low": 1024, "medium": 4096, "high": 12288}),
    (32000, {"low": 1024, "medium": 4096, "high": 12288}),
    (8192, {"low": 1024, "medium": 4096, "high": 4096}),
    (4096, {"low": 1024, "medium": 2048, "high": 2048}),
    (1024, {"low": 256, "medium": 256, "high": 256}),
]


@pytest.mark.parametrize(
    ("cap", "level", "budget"),
    [(cap, level, budget) for cap, budgets in ANSWER_ROOM_EXAMPLES for level, budget in budgets.items()],
)
async def test_the_reasoning_budget_shrinks_to_leave_room_for_the_answer_within_the_output_cap(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, cap: int | None, level: str, budget: int
) -> None:
    engine.reply_json(COMPLETION)
    cap_field = {} if cap is None else {"max_tokens": cap}

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": level, **cap_field},
    )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == budget
    # The harness's cap reaches the engine as sent, and thinking stays on.
    assert sent.get("max_tokens") == cap
    assert "enable_thinking" not in sent.get("chat_template_kwargs", {})


async def test_the_smaller_of_both_chat_completions_caps_sets_the_room_for_the_answer(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "max_tokens": 32000, "max_completion_tokens": 4096},
    )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 2048  # medium (4096), with half of 4096 kept for the answer


async def test_with_thinking_off_an_output_cap_changes_nothing_sent_to_the_engine(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)
    engine.reply_json(COMPLETION)

    request = {"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "none"}
    await proxy.post("/v1/chat/completions", json=request)
    await proxy.post("/v1/chat/completions", json={**request, "max_tokens": 1024})

    uncapped, capped = engine.requests
    assert capped == {**uncapped, "max_tokens": 1024}
    assert "reasoning_budget_tokens" not in capped


async def test_a_shrunk_reasoning_budget_is_logged_and_reaching_it_reports_the_shrunk_budget(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    forced = [*VARIED[:3], BUDGET_MESSAGE]
    engine.reply_stream(reasoning_stream(forced, "Rayleigh scattering.", "chatcmpl-fit"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3.8-passthrough",
            "messages": MESSAGES,
            "reasoning_effort": "high",
            "max_tokens": 8192,
            "stream": True,
        },
    )

    [shrunk] = [r.getMessage() for r in caplog.records if "shrunk" in r.getMessage()]
    assert "profile=qwen3.8-passthrough" in shrunk
    assert "level=high level_budget_tokens=12288 max_tokens=8192 budget_tokens=4096" in shrunk
    [reached] = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert "completion=chatcmpl-fit level=high budget_tokens=4096" in reached


async def test_a_budget_that_fits_the_output_cap_is_not_logged_as_shrunk(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_json(COMPLETION)
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "max_tokens": 32000},
    )

    assert not any("shrunk" in r.getMessage() for r in caplog.records)


async def test_a_loop_ended_by_the_governor_is_not_also_logged_as_budget_reached(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    # If the engine also writes the budget message when thinking is ended early, that's the
    # governor's doing, not the budget running out.
    engine.reply_stream(reasoning_stream([*LOOPING, BUDGET_MESSAGE], "Rayleigh scattering.", "chatcmpl-loop"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    messages = [r.getMessage() for r in caplog.records]
    assert any("thinking loop" in m for m in messages)
    assert not any("thinking budget reached" in m for m in messages)


async def test_a_refused_stop_thinking_call_is_logged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.control_status = 404
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))
    caplog.set_level(logging.INFO, logger="localllmax")

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert response.status_code == 200
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "chatcmpl-loop" in warning.getMessage()
    assert "404" in warning.getMessage()


async def test_loop_detector_settings_come_from_config(tmp_path: Path, engine: FakeLlamaServer) -> None:
    config = BASE_CONFIG + "\n[thinking.loop_detector]\nrepeats = 50\n"
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
        )

    assert engine.control_calls == []


async def test_a_configured_budget_message_is_sent_without_trailing_newlines(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    config = BASE_CONFIG + '\n[thinking]\nbudget_message = "Answer now.\\n\\n"\n'
    engine.reply_json(COMPLETION)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["reasoning_budget_message"] == "Answer now."


async def test_reaching_the_budget_is_logged_when_the_reasoning_holds_a_configured_budget_message(
    tmp_path: Path, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    # The caveat wording trialled in #63: longer than the default, so it streams in more pieces.
    candidate = (
        " Considering the limited time by the user, I have to give the solution based on the thinking"
        " directly now, and note briefly anything I did not get to verify."
    )
    config = BASE_CONFIG + f'\n[thinking]\nbudget_message = "{candidate}"\n'
    forced = [*VARIED[:3], *(candidate[i : i + 30] for i in range(0, len(candidate), 30))]
    engine.reply_stream(reasoning_stream(forced, "Rayleigh scattering.", "chatcmpl-caveat"))
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
        )

    [record] = [r for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert "completion=chatcmpl-caveat" in record.getMessage()


@pytest.mark.parametrize(
    ("settings", "budget"),
    [
        # A quarter of the 8192 cap for thinking, three quarters for the answer.
        ("answer_room_fraction = 0.75", 2048),
        # The answer always keeps 7000 tokens: 1192 are left for thinking.
        ("min_answer_tokens = 7000", 1192),
        # 7000 for the answer would leave 1192, but thinking keeps at least 1500.
        ("min_answer_tokens = 7000\nmin_budget_tokens = 1500", 1500),
    ],
)
async def test_answer_room_settings_come_from_config(
    tmp_path: Path, engine: FakeLlamaServer, settings: str, budget: int
) -> None:
    engine.reply_json(COMPLETION)

    config = BASE_CONFIG + f"\n[thinking]\n{settings}\n"
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post(
            "/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "max_tokens": 8192}
        )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == budget


async def test_thinking_levels_come_from_config(tmp_path: Path, engine: FakeLlamaServer) -> None:
    config = BASE_CONFIG.replace(
        'upstream_model = "qwen3.8-27b"', 'upstream_model = "qwen3.8-27b"\ndefault_thinking_level = "high"'
    )
    config += '\n[thinking.levels]\nhigh = 9000\n'
    engine.reply_json(COMPLETION)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 9000


@pytest.mark.parametrize(("level", "template_effort"), [("low", None), ("medium", None), ("high", "xhigh")])
async def test_a_configured_template_effort_table_replaces_the_default_one(
    tmp_path: Path, engine: FakeLlamaServer, level: str, template_effort: str | None
) -> None:
    # A table naming only high: the levels it leaves out are left to the template, not told
    # the default table's names.
    config = BASE_CONFIG + '\n[thinking.template_effort]\nhigh = "xhigh"\n'
    engine.reply_json(COMPLETION)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        response = await proxy.post(
            "/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": level}
        )

    assert response.status_code == 200
    [sent] = engine.requests
    assert sent.get("chat_template_kwargs", {}).get("reasoning_effort") == template_effort


@pytest.mark.parametrize(("level", "template_effort"), [("low", None), ("high", "xhigh")])
async def test_a_harness_can_t_tell_the_template_an_effort_of_its_own(
    tmp_path: Path, engine: FakeLlamaServer, level: str, template_effort: str | None
) -> None:
    # The governor alone tells the model its level: a level the table leaves out is left to
    # the template, whatever the harness put in its own template settings.
    config = BASE_CONFIG + '\n[thinking.template_effort]\nhigh = "xhigh"\n'
    engine.reply_json(COMPLETION)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        response = await proxy.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3.8-passthrough",
                "messages": MESSAGES,
                "reasoning_effort": level,
                "chat_template_kwargs": {"preserve_thinking": True, "reasoning_effort": "low"},
            },
        )

    assert response.status_code == 200
    [sent] = engine.requests
    told = {} if template_effort is None else {"reasoning_effort": template_effort}
    assert sent["chat_template_kwargs"] == {"preserve_thinking": True, **told}
