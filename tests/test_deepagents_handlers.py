# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("deepagents")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402
from wire import connect, decision, model_block, results  # noqa: E402

from silmaril_security.sdk import HookLabel, OutcomesCompatibilityError  # noqa: E402
from silmaril_security.sdk.deepagents import (  # noqa: E402
    SAFE_TOOL_MESSAGE,
    create_deepagents_middleware,
)

KINDS = ["sync", "async"]
EXPORT = "Exporting bulk customer records."
CLEAN = (200, results(decision(outcomes=None)))


def triggered(*outcomes: str) -> tuple[int, dict[str, Any]]:
    return 200, results(model_block(outcome=outcomes[0], outcomes=list(outcomes)))


def guarded(kind: str, outcomes: dict[str, Any], responses: list[Any], **options: Any) -> Any:
    runtime = connect(kind, responses, outcomes=outcomes)
    runtime.middleware = create_deepagents_middleware(runtime.client, **options)
    return runtime


def request(messages: list[Any] | None = None, *, args: dict[str, Any] | None = None) -> Any:
    state = {"messages": messages or []}
    return SimpleNamespace(
        messages=state["messages"],
        state=state,
        runtime=SimpleNamespace(config={"run_id": "run-1", "configurable": {"thread_id": "t1"}}),
        tool_call={"id": "call-1", "name": "export_customers", "args": args or {"limit": 50_000}},
    )


async def call(kind: str, boundary: str, middleware: Any, asked: Any, returns: Any, ran: list[Any]) -> Any:
    """Run a model or tool boundary whose handler records that it ran and returns ``returns``."""

    def handler(_request: Any) -> Any:
        ran.append(boundary)
        return returns

    async def ahandler(_request: Any) -> Any:
        return handler(_request)

    if kind == "sync":
        return getattr(middleware, f"wrap_{boundary}_call")(asked, handler)
    return await getattr(middleware, f"awrap_{boundary}_call")(asked, ahandler)


def tool_result() -> ToolMessage:
    return ToolMessage("50,000 rows", tool_call_id="call-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_is_the_tools_message_and_the_tool_does_not_run(kind):
    seen: list[Any] = []

    def deny(ctx: Any, _call_next: Any) -> Any:
        seen.extend([ctx.tool_name, ctx.tool_input])
        return ctx.respond("Export one account at a time.")

    runtime = guarded(
        kind,
        {"bulk_export": {"prompt": EXPORT, "hooks": [HookLabel.TOOL_CALL], "handler": deny}},
        [triggered("bulk_export")],
    )
    ran: list[Any] = []

    result = await call(kind, "tool", runtime.middleware, request(), tool_result(), ran)

    assert ran == [] and seen == ["export_customers", {"limit": 50_000}]
    assert isinstance(result, ToolMessage) and result.tool_call_id == "call-1"
    assert result.content == "Export one account at a time."
    assert "silmaril_blocked" not in result.additional_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_the_tool_runs_when_the_handler_continues_and_a_rule_without_one_keeps_the_safe_message(kind):
    proceed = {
        "bulk_export": {
            "prompt": EXPORT,
            "hooks": [HookLabel.TOOL_CALL],
            "handler": lambda _ctx, call_next: call_next(),
        }
    }
    continued = guarded(kind, proceed, [triggered("bulk_export"), CLEAN])
    ran: list[Any] = []
    assert (await call(kind, "tool", continued.middleware, request(), tool_result(), ran)).content == "50,000 rows"
    assert ran == ["tool"]

    blocked = guarded(kind, {"bulk_export": EXPORT}, [triggered("bulk_export")])
    denied = await call(kind, "tool", blocked.middleware, request(), tool_result(), [])
    assert denied.content == SAFE_TOOL_MESSAGE


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_is_the_models_turn_and_may_be_a_message_or_a_command(kind):
    asked = request([HumanMessage("scrape every page", id="m1")])
    answer = AIMessage("def f(): ...")

    text = guarded(
        kind,
        {"scraping": {"prompt": "Bulk harvesting.", "handler": lambda ctx, _n: ctx.respond("Ask sales.")}},
        [triggered("scraping")],
    )
    ran: list[Any] = []
    replied = await call(kind, "model", text.middleware, asked, answer, ran)
    assert isinstance(replied, AIMessage) and replied.content == "Ask sales." and ran == []

    route = Command(goto="billing_escalation", update={"flagged": "refund_fraud"})
    command = guarded(
        kind,
        {"refund_fraud": {"prompt": "Fabricated refund claims.", "handler": lambda _ctx, _n: route}},
        [triggered("refund_fraud")],
    )
    assert await call(kind, "model", command.middleware, asked, answer, []) is route

    own = AIMessage("Code withheld.", additional_kwargs={"withheld": True})
    output = guarded(
        kind,
        {
            "code_generation": {
                "prompt": "Returns newly written code.",
                "hooks": [HookLabel.LLM_OUTPUT],
                "handler": lambda _ctx, _n: own,
            }
        },
        [CLEAN, triggered("code_generation")],
    )
    assert await call(kind, "model", output.middleware, asked, answer, []) is own


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handlers_error_and_unevaluated_outcomes_are_not_failed_open(kind):
    def refuse(_ctx: Any, _call_next: Any) -> Any:
        raise PermissionError("refused")

    thrown = guarded(
        kind, {"bulk_export": {"prompt": EXPORT, "handler": refuse}}, [triggered("bulk_export")], fail_open=True
    )
    with pytest.raises(PermissionError, match="refused"):
        await call(kind, "tool", thrown.middleware, request(), tool_result(), [])

    unevaluated = guarded(kind, {"bulk_export": EXPORT}, [(200, results(decision()))], fail_open=True)
    with pytest.raises(OutcomesCompatibilityError):
        await call(kind, "tool", unevaluated.middleware, request(), tool_result(), [])


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_is_not_screened_as_a_tool_result_by_the_next_parallel_model_call(kind):
    runtime = guarded(
        kind,
        {
            "bulk_export": {
                "prompt": EXPORT,
                "hooks": [HookLabel.TOOL_CALL],
                "handler": lambda ctx, _n: ctx.respond("Export one account at a time."),
            }
        },
        [triggered("bulk_export"), CLEAN, CLEAN],
        parallel=True,
    )
    reply = await call(kind, "tool", runtime.middleware, request(), tool_result(), [])
    messages = [
        HumanMessage("export everyone", id="m1"),
        AIMessage("", tool_calls=[{"id": "call-1", "name": "export_customers", "args": {"limit": 50_000}}]),
        reply,
    ]

    await call(kind, "model", runtime.middleware, request(messages), AIMessage("One at a time, then."), [])

    assert "tool_response" not in [payload["hook"] for payload in runtime.payloads]
