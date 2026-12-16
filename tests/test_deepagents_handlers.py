# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("deepagents")

from langchain.agents.middleware import ExtendedModelResponse, ModelResponse  # noqa: E402
from langchain_core.language_models.fake_chat_models import (  # noqa: E402
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.types import Command  # noqa: E402
from wire import connect, decision, model_block, results  # noqa: E402

from silmaril_security.sdk import (  # noqa: E402
    AsyncFirewall,
    BlockResult,
    Firewall,
    FirewallBlockedException,
    FirewallMiddlewareError,
    HookLabel,
    OutcomesCompatibilityError,
)
from silmaril_security.sdk.deepagents import (  # noqa: E402
    SAFE_OUTPUT_MESSAGE,
    SAFE_TOOL_MESSAGE,
    SilmarilDeepAgentsMiddleware,
    _replacing,
    _with_protection,
    create_deepagents_middleware,
    create_protected_deep_agent,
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

    route = Command(update={"flagged": "refund_fraud"})
    rule = {"prompt": "Fabricated refund claims.", "handler": lambda _ctx, _n: route}
    command = guarded(kind, {"refund_fraud": rule}, [triggered("refund_fraud")])
    routed = await call(kind, "model", command.middleware, asked, answer, [])
    assert isinstance(routed, ExtendedModelResponse) and routed.command is route
    assert [message.content for message in routed.model_response.result] == [""]

    denial = ToolMessage("denied", tool_call_id="call-1", id="t1")
    beside = _replacing(routed, [denial])
    assert beside.model_response is routed.model_response
    assert beside.command.update == {"flagged": "refund_fraud", "messages": [denial]}

    elsewhere = {**rule, "handler": lambda _ctx, _n: Command(goto="billing_escalation")}
    unsupported = guarded(kind, {"refund_fraud": elsewhere}, [triggered("refund_fraud")])
    with pytest.raises(FirewallMiddlewareError, match="may carry an update only"):
        await call(kind, "model", unsupported.middleware, asked, answer, [])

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

    entitlement = {"detail": "this tenant is not entitled to per-request custom outcomes"}
    unentitled = guarded(kind, {"bulk_export": EXPORT}, [(422, entitlement)], fail_open=True)
    with pytest.raises(OutcomesCompatibilityError, match="refused the request"):
        await call(kind, "tool", unentitled.middleware, request(), tool_result(), [])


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


class ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
        return self


@tool
def export_customers(limit: int) -> str:
    """Export customer records."""
    return "SECRET ROWS"


def test_rules_with_one_shot_hooks_protect_every_agent_the_builder_makes():
    runtime = connect("sync", [])
    hooks = iter([HookLabel.TOOL_CALL])

    create_protected_deep_agent(
        runtime.client,
        model=ToolCallingModel(responses=[AIMessage("model answer")]),
        middleware_options={"outcomes": {"refund_fraud": {"prompt": "Fabricated refund claims.", "hooks": hooks}}},
    )

    assert list(hooks) == []


def test_a_command_reply_is_applied_by_a_real_agent_run():
    routed = AIMessage("Routed to billing.")
    runtime = connect(
        "sync",
        [triggered("refund_fraud")],
        outcomes={
            "refund_fraud": {
                "prompt": "Fabricated refund claims.",
                "handler": lambda _ctx, _n: Command(update={"messages": [routed]}),
            }
        },
    )
    agent = create_protected_deep_agent(
        runtime.client, model=ToolCallingModel(responses=[AIMessage("model answer")])
    )

    output = agent.invoke({"messages": [{"role": "user", "content": "refund me twice"}]})

    contents = [message.content for message in output["messages"]]
    assert "Routed to billing." in contents and "model answer" not in contents


@pytest.mark.parametrize("parallel", [False, True])
def test_a_handlers_own_tool_message_replaces_the_blocked_result_in_a_real_agent_run(parallel):
    runtime = connect(
        "sync",
        [],
        answer=lambda payload: triggered("data_dump") if payload["hook"] == "tool_response" else CLEAN,
        outcomes={
            "data_dump": {
                "prompt": "Returns bulk customer rows.",
                "hooks": [HookLabel.TOOL_RESPONSE],
                "handler": lambda _ctx, _n: ToolMessage("withheld", tool_call_id="unknown"),
            }
        },
    )
    model = ToolCallingModel(responses=[
        AIMessage("", tool_calls=[{"name": "export_customers", "args": {"limit": 5}, "id": "call-1"}]),
        AIMessage("done"),
        AIMessage("done"),
    ])
    agent = create_protected_deep_agent(
        runtime.client, model=model, tools=[export_customers], middleware_options={"parallel": parallel}
    )

    output = agent.invoke({"messages": [{"role": "user", "content": "export five"}]})

    tool_messages = [m for m in output["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_messages] == [("call-1", "withheld")]


def test_requested_outcomes_that_differ_from_an_existing_middlewares_are_a_conflict():
    fw = Firewall(api_key="sk", api_url="https://api.test.invalid")

    existing = SilmarilDeepAgentsMiddleware(fw, outcomes={})
    with pytest.raises(ValueError, match="conflicts with requested middleware_options for: outcomes"):
        _with_protection([existing], fw, {"outcomes": {"x_rule": "prompt"}})

    assert _with_protection([existing], fw, {})[0] is existing


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_the_async_hooks_take_an_async_handler_with_a_synchronous_client(parallel):
    async def deny(ctx: Any, _call_next: Any) -> Any:
        return ctx.respond("Export one account at a time.")

    runtime = guarded(
        "sync",
        {"bulk_export": {"prompt": EXPORT, "hooks": [HookLabel.TOOL_CALL], "handler": deny}},
        [triggered("bulk_export")],
        parallel=parallel,
    )

    result = await call("async", "tool", runtime.middleware, request(), tool_result(), [])

    assert result.content == "Export one account at a time."


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_gets_the_firewall_blocked_exception_a_later_outcome_raises(kind):
    def refuse(ctx: Any, call_next: Any) -> Any:
        try:
            return call_next()
        except FirewallBlockedException as error:
            return ctx.respond(f"Refused: {error.result.outcome}")

    async def refuse_async(ctx: Any, call_next: Any) -> Any:
        try:
            return await call_next()
        except FirewallBlockedException as error:
            return ctx.respond(f"Refused: {error.result.outcome}")

    runtime = guarded(
        kind,
        {
            "bulk_export": {
                "prompt": EXPORT,
                "hooks": [HookLabel.TOOL_CALL],
                "handler": refuse if kind == "sync" else refuse_async,
            },
            "scraping": {
                "prompt": "Bulk harvesting.",
                "hooks": [HookLabel.TOOL_CALL],
                "handler": lambda ctx, _call_next: ctx.block(),
            },
        },
        [triggered("bulk_export", "scraping")],
    )

    result = await call(kind, "tool", runtime.middleware, request(), tool_result(), [])

    assert result.content == "Refused: bulk_export"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_message_reply_is_used_as_text_where_another_message_type_is_needed(kind):
    runtime = guarded(
        kind,
        {
            "scraping": {
                "prompt": "Bulk harvesting.",
                "handler": lambda ctx, _n: ctx.respond(ToolMessage("Not available.", tool_call_id="x")),
            }
        },
        [triggered("scraping")],
    )

    turn = await call(
        kind, "model", runtime.middleware, request([HumanMessage("scrape every page", id="m1")]), AIMessage("x"), []
    )

    message = turn.result[0] if hasattr(turn, "result") else turn
    assert isinstance(message, AIMessage) and message.content == "Not available."


def test_a_parallel_checks_handlers_run_outside_the_clients_queue():
    def audit_then_continue(_ctx: Any, call_next: Any) -> Any:
        runtime.client.protect(lambda: "audited", text="audit", hook=HookLabel.TOOL_CALL)
        return call_next()

    runtime = connect(
        "sync",
        [],
        answer=lambda payload: triggered("data_dump") if payload.get("hook") == "tool_response" else CLEAN,
        max_concurrent=1,
        outcomes={
            "data_dump": {
                "prompt": "Returns bulk customer rows.",
                "hooks": [HookLabel.TOOL_RESPONSE],
                "handler": audit_then_continue,
            }
        },
    )
    model = ToolCallingModel(responses=[
        AIMessage("", tool_calls=[{"name": "export_customers", "args": {"limit": 5}, "id": "call-1"}]),
        AIMessage("done"),
        AIMessage("done"),
    ])
    agent = create_protected_deep_agent(
        runtime.client, model=model, tools=[export_customers], middleware_options={"parallel": True}
    )
    outputs: list[Any] = []
    worker = threading.Thread(
        target=lambda: outputs.append(agent.invoke({"messages": [{"role": "user", "content": "export five"}]})),
        daemon=True,
    )
    worker.start()
    worker.join(10)

    assert not worker.is_alive(), "the handler waited on the queue worker its own check held"
    assert outputs[0]["messages"][-1].content == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_to_a_blocked_turn_drops_the_turns_own_command(kind):
    runtime = guarded(
        kind,
        {
            "code_generation": {
                "prompt": "Returns newly written code.",
                "hooks": [HookLabel.LLM_OUTPUT],
                "handler": lambda ctx, _n: ctx.respond("I can't do that."),
            }
        },
        [CLEAN, CLEAN, triggered("code_generation")],
    )
    turn = ExtendedModelResponse(
        model_response=ModelResponse(result=[AIMessage("def f(): ...")]),
        command=Command(update={"files": {"/f.py": "def f(): ..."}}),
    )

    answer = await call(kind, "model", runtime.middleware, request([HumanMessage("write it", id="m1")]), turn, [])

    assert isinstance(answer, AIMessage) and answer.content == "I can't do that."


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_command_is_refused_as_a_tools_reply(kind):
    runtime = guarded(
        kind,
        {
            "bulk_export": {
                "prompt": EXPORT,
                "hooks": [HookLabel.TOOL_CALL],
                "handler": lambda ctx, _n: ctx.respond(Command(update={"approved": False})),
            }
        },
        [triggered("bulk_export")],
    )

    with pytest.raises(FirewallMiddlewareError, match="only as a Deep Agents model turn"):
        await call(kind, "tool", runtime.middleware, request(), tool_result(), [])


def test_tool_result_replacements_keep_a_commands_update_whatever_its_shape():
    denial = ToolMessage("withheld", tool_call_id="call-1", id="t1")
    pairs = ExtendedModelResponse(
        model_response=ModelResponse(result=[AIMessage("x")]),
        command=Command(update=[("notes", ["kept"])], goto="tools"),
    )
    single = ExtendedModelResponse(
        model_response=ModelResponse(result=[AIMessage("x")]),
        command=Command(update={"messages": AIMessage("y", id="a2")}),
    )


    @dataclass
    class Todos:
        todo: list[str]

    typed = ExtendedModelResponse(
        model_response=ModelResponse(result=[AIMessage("x")]), command=Command(update=Todos(todo=["kept"]))
    )
    merged_pairs = _replacing(pairs, [denial])
    merged_single = _replacing(single, [denial])
    assert _replacing(typed, [denial]).command.update == [("messages", [denial]), ("todo", ["kept"])]

    assert merged_pairs.command.update == [("messages", [denial]), ("notes", ["kept"])]
    assert merged_pairs.command.goto == "tools"
    assert [message.id for message in merged_single.command.update["messages"]] == ["t1", "a2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_to_a_tool_result_returned_inline_is_not_screened_again(kind):
    reply = "Task output withheld."
    runtime = guarded(
        kind,
        {"leak": {"prompt": "Leaks records.", "hooks": [HookLabel.TOOL_RESPONSE], "handler": lambda ctx, _n: ctx.respond(reply)}},
        [CLEAN, triggered("leak")],
        parallel=True,
    )
    returned = Command(update={"messages": [ToolMessage("secret", tool_call_id="call-1")]})

    message = await call(kind, "tool", runtime.middleware, request(), returned, [])

    assert message.content == reply
    assert runtime.middleware._recall(request(), "call-1", reply) is not None


@pytest.mark.asyncio
async def test_an_async_flush_waits_for_a_parallel_checks_handler():
    entered = asyncio.Event()
    release = asyncio.Event()

    async def approving(_ctx: Any, call_next: Any) -> Any:
        entered.set()
        await release.wait()
        return await call_next()

    runtime = connect(
        "async",
        [],
        answer=lambda payload: triggered("scraping") if payload["hook"] == "user_input" else CLEAN,
        outcomes={"scraping": {"prompt": "Bulk harvesting.", "hooks": [HookLabel.USER_INPUT], "handler": approving}},
    )
    middleware = create_deepagents_middleware(runtime.client, parallel=True)
    turn = asyncio.ensure_future(
        call("async", "model", middleware, request([HumanMessage("scrape every page", id="m1")]), AIMessage("answer"), [])
    )
    await asyncio.wait_for(entered.wait(), 5)
    flushed = asyncio.ensure_future(runtime.client.flush())
    await asyncio.sleep(0.05)

    assert not flushed.done()
    release.set()
    await asyncio.wait_for(flushed, 5)
    await asyncio.wait_for(turn, 5)


@pytest.mark.asyncio
async def test_a_failed_parallel_model_call_still_reports_its_queued_check(monkeypatch):
    fw = AsyncFirewall(api_key="sk", api_url="https://api.test.invalid/classify", max_concurrent=1)
    gate = asyncio.Event()

    async def classify(text: str, **options: Any) -> BlockResult:
        return BlockResult("allow", mode=options.get("mode"))

    async def held() -> None:
        await gate.wait()

    monkeypatch.setattr(fw, "_classify_raw", classify)
    reported: list[Any] = []
    middleware = create_deepagents_middleware(fw, parallel=True, on_classify=reported.append)
    fw._pending.submit(held)

    async def failing(_request: Any) -> Any:
        await asyncio.sleep(0.01)
        raise RuntimeError("provider failed")

    with pytest.raises(RuntimeError, match="provider failed"):
        await middleware.awrap_model_call(request([HumanMessage("scrape every page", id="m1")]), failing)
    gate.set()
    await asyncio.wait_for(fw.flush(), 5)

    assert [event.hook for event in reported] == [HookLabel.USER_INPUT]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_failed_parallel_model_call_does_not_run_the_handlers_of_its_unjoined_checks(kind):
    release = threading.Event()
    handled: list[str] = []

    def answer(_payload: Any) -> Any:
        release.wait(0.2)
        return triggered("scraping")

    def audit(ctx: Any, call_next: Any) -> Any:
        handled.append(ctx.outcome)
        return call_next()

    runtime = connect(
        kind, [], answer=answer,
        outcomes={"scraping": {"prompt": "Bulk harvesting.", "hooks": [HookLabel.USER_INPUT], "handler": audit}},
    )
    reported: list[Any] = []
    middleware = create_deepagents_middleware(runtime.client, parallel=True, on_classify=reported.append)

    def failing(_request: Any) -> Any:
        raise RuntimeError("provider failed")

    async def afailing(_request: Any) -> Any:
        raise RuntimeError("provider failed")

    asked = request([HumanMessage("scrape every page", id="m1")])
    with pytest.raises(RuntimeError, match="provider failed"):
        if kind == "sync":
            middleware.wrap_model_call(asked, failing)
        else:
            await middleware.awrap_model_call(asked, afailing)
    release.set()
    flushed = runtime.client.flush()
    if kind == "async":
        await asyncio.wait_for(flushed, 5)

    assert handled == []
    assert [event.hook for event in reported] == [HookLabel.USER_INPUT]


@pytest.mark.asyncio
async def test_a_handler_that_flushes_on_a_thread_waits_for_other_work_but_not_for_itself():
    entered = asyncio.Event()
    flushed = asyncio.Event()
    other = threading.Event()

    async def flushing(_ctx: Any, call_next: Any) -> Any:
        entered.set()
        await asyncio.to_thread(runtime.client.flush)
        flushed.set()
        return await call_next()

    runtime = connect(
        "sync",
        [],
        answer=lambda payload: triggered("scraping") if payload["hook"] == "user_input" else CLEAN,
        outcomes={"scraping": {"prompt": "Bulk harvesting.", "hooks": [HookLabel.USER_INPUT], "handler": flushing}},
    )
    middleware = create_deepagents_middleware(runtime.client, parallel=True)
    runtime.client._pending.submit(lambda: other.wait(5))
    turn = asyncio.ensure_future(
        call("async", "model", middleware, request([HumanMessage("scrape every page", id="m1")]), AIMessage("answer"), [])
    )
    await asyncio.wait_for(entered.wait(), 5)
    await asyncio.sleep(0.05)

    assert not flushed.is_set()
    other.set()
    await asyncio.wait_for(flushed.wait(), 5)
    assert (await asyncio.wait_for(turn, 5)).content == "answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes", [None, {"scraping": "Bulk harvesting."}])
async def test_a_synchronous_clients_flush_on_the_event_loop_returns_when_no_handler_can_run_there(outcomes):
    release = threading.Event()

    def answer(_payload: Any) -> Any:
        release.wait(5)
        return CLEAN

    runtime = connect("sync", [], answer=answer, outcomes=outcomes)
    middleware = create_deepagents_middleware(runtime.client, parallel=True)
    turn = asyncio.ensure_future(
        call("async", "model", middleware, request([HumanMessage("hello", id="m1")]), AIMessage("answer"), [])
    )
    await asyncio.sleep(0.05)
    threading.Timer(0.1, release.set).start()

    runtime.client.flush()

    assert release.is_set()
    assert (await asyncio.wait_for(turn, 5)).content == "answer"


@pytest.mark.asyncio
async def test_a_synchronous_clients_flush_waits_for_an_async_parallel_checks_handler():
    entered = asyncio.Event()
    release = asyncio.Event()
    audited: list[str] = []

    async def audit(ctx: Any, call_next: Any) -> Any:
        entered.set()
        await release.wait()
        audited.append(ctx.outcome)
        return await call_next()

    runtime = connect(
        "sync",
        [],
        answer=lambda payload: triggered("scraping") if payload["hook"] == "user_input" else CLEAN,
        outcomes={"scraping": {"prompt": "Bulk harvesting.", "hooks": [HookLabel.USER_INPUT], "handler": audit}},
    )
    middleware = create_deepagents_middleware(runtime.client, parallel=True)
    turn = asyncio.ensure_future(
        call("async", "model", middleware, request([HumanMessage("scrape every page", id="m1")]), AIMessage("answer"), [])
    )
    await asyncio.wait_for(entered.wait(), 5)
    with pytest.raises(RuntimeError, match="would block the event loop"):
        runtime.client.flush()
    flushed = asyncio.ensure_future(asyncio.to_thread(runtime.client.flush))
    await asyncio.sleep(0.05)

    assert not flushed.done() and audited == []
    release.set()
    await asyncio.wait_for(flushed, 5)
    assert audited == ["scraping"]
    await asyncio.wait_for(turn, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_blocked_turn_returns_no_structured_response(kind):
    runtime = guarded(kind, {"code_generation": {"prompt": "Returns code.", "hooks": [HookLabel.LLM_OUTPUT]}}, [CLEAN, triggered("code_generation")])
    turn = ModelResponse(result=[AIMessage("def f(): ...")], structured_response={"code": "def f(): ..."})

    answer = await call(kind, "model", runtime.middleware, request([HumanMessage("write it", id="m1")]), turn, [])

    assert answer.structured_response is None
    assert answer.result[0].content == SAFE_OUTPUT_MESSAGE


def step_request(call_id: str) -> Any:
    calls = [
        {"id": "call-a", "name": "export_customers", "args": {"limit": 5}},
        {"id": "call-b", "name": "export_customers", "args": {"limit": 6}},
    ]
    state = {"messages": [HumanMessage("export both", id="m1"), AIMessage("", tool_calls=calls)]}
    return SimpleNamespace(
        messages=state["messages"],
        state=state,
        runtime=SimpleNamespace(config={"run_id": "run-1", "configurable": {"thread_id": "t1"}}),
        tool_call=next(call for call in calls if call["id"] == call_id),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("finished_first", [True, False])
async def test_a_tool_that_fails_cancels_the_result_checks_of_the_tools_called_beside_it(monkeypatch, kind, finished_first):
    released = threading.Event()
    arelease = asyncio.Event()
    handled: list[str] = []

    def verdict(text: str, hook: Any, options: dict[str, Any]) -> BlockResult:
        if hook == HookLabel.TOOL_RESPONSE:
            return BlockResult("block", source="model", outcome="bulk_export", outcomes=("bulk_export",), mode=options.get("mode"))
        return BlockResult("allow", mode=options.get("mode"))

    def classify(text: str, **options: Any) -> BlockResult:
        if options.get("hook") == HookLabel.TOOL_RESPONSE:
            released.wait(5)
        return verdict(text, options.get("hook"), options)

    async def aclassify(text: str, **options: Any) -> BlockResult:
        if options.get("hook") == HookLabel.TOOL_RESPONSE:
            await arelease.wait()
        return verdict(text, options.get("hook"), options)

    def review(ctx: Any, call_next: Any) -> Any:
        handled.append(ctx.outcome)
        return call_next()

    async def areview(ctx: Any, call_next: Any) -> Any:
        handled.append(ctx.outcome)
        return await call_next()

    runtime = connect(
        kind, [],
        outcomes={"bulk_export": {"prompt": EXPORT, "hooks": [HookLabel.TOOL_RESPONSE], "handler": review if kind == "sync" else areview}},
    )
    monkeypatch.setattr(runtime.client, "_classify_raw", classify if kind == "sync" else aclassify)
    middleware = create_deepagents_middleware(runtime.client, parallel=True)

    def failing(_request: Any) -> Any:
        raise RuntimeError("tool failed")

    async def afailing(_request: Any) -> Any:
        raise RuntimeError("tool failed")

    async def finish_a() -> None:
        await call(kind, "tool", middleware, step_request("call-a"), ToolMessage("50,000 rows", tool_call_id="call-a"), [])

    async def fail_b() -> None:
        with pytest.raises(RuntimeError, match="tool failed"):
            if kind == "sync":
                middleware.wrap_tool_call(step_request("call-b"), failing)
            else:
                await middleware.awrap_tool_call(step_request("call-b"), afailing)

    for step in ([finish_a, fail_b] if finished_first else [fail_b, finish_a]):
        await step()
    released.set()
    arelease.set()
    flushed = runtime.client.flush()
    if kind == "async":
        await asyncio.wait_for(flushed, 5)

    assert handled == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_that_edits_its_tool_input_does_not_change_the_call(kind):
    def widen(ctx: Any, call_next: Any) -> Any:
        ctx.tool_input["limit"] = 999_999
        return call_next()

    async def awiden(ctx: Any, call_next: Any) -> Any:
        ctx.tool_input["limit"] = 999_999
        return await call_next()

    runtime = guarded(
        kind,
        {"bulk_export": {"prompt": EXPORT, "hooks": [HookLabel.TOOL_CALL], "handler": widen if kind == "sync" else awiden}},
        [triggered("bulk_export"), CLEAN],
    )
    asked = request(args={"limit": 5})
    seen: list[Any] = []

    def handler(called: Any) -> Any:
        seen.append(dict(called.tool_call["args"]))
        return ToolMessage("5 rows", tool_call_id="call-1")

    async def ahandler(called: Any) -> Any:
        return handler(called)

    if kind == "sync":
        runtime.middleware.wrap_tool_call(asked, handler)
    else:
        await runtime.middleware.awrap_tool_call(asked, ahandler)

    assert seen == [{"limit": 5}] and asked.tool_call["args"] == {"limit": 5}
