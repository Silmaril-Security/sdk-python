# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

import asyncio
import gc
import threading
import warnings
from typing import Any

import pytest
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableConfig,
    RunnableGenerator,
    RunnableLambda,
)
from langchain_core.runnables.utils import AddableDict
from langchain_core.tools import StructuredTool
from langgraph.types import Command
from wire import connect, decision, model_block, results

from silmaril_security.sdk import (
    FirewallBlockedException,
    FirewallMiddlewareError,
    HookLabel,
    OutcomesCompatibilityError,
)
from silmaril_security.sdk.hooks import FirewallHook
from silmaril_security.sdk.langchain import _Gathered, _OutcomeReply, protect_langchain_runnable
from silmaril_security.sdk.types import BlockResult

KINDS = ["sync", "async"]
SCRAPING = "Bulk harvesting."
CODE = "Returns newly written code."
CLEAN = (200, results(decision(outcomes=None)))


def triggered(*outcomes: str) -> tuple[int, dict[str, Any]]:
    return 200, results(model_block(outcome=outcomes[0], outcomes=list(outcomes)))


class CountingModel(FakeListChatModel):
    calls: int = 0

    def _call(self, *args: Any, **kwargs: Any) -> str:
        self.calls += 1
        return super()._call(*args, **kwargs)


def guarded(kind: str, outcomes: dict[str, Any], responses: list[Any], **options: Any) -> Any:
    runtime = connect(kind, responses, outcomes=outcomes)
    runtime.model = CountingModel(responses=["model answer"])
    runtime.runnable = protect_langchain_runnable(runtime.client, runtime.model, **options)
    return runtime


@pytest.fixture
def langchains_unawaited_callbacks() -> Any:
    """Collect the callback coroutines LangChain never awaits once a callback raises, in the test that raised."""
    yield
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="coroutine 'ahandle_event' was never awaited")
        gc.collect()


async def invoke(kind: str, runnable: Any, value: Any, config: Any = None) -> Any:
    if kind == "sync":
        return runnable.invoke(value, config)
    return await runnable.ainvoke(value, config)


async def stream(kind: str, runnable: Any, value: Any) -> list[Any]:
    if kind == "sync":
        return list(runnable.stream(value))
    return [chunk async for chunk in runnable.astream(value)]


def replying(text: str) -> Any:
    return lambda ctx, _call_next: ctx.respond(text)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_is_the_models_message_and_the_model_is_not_called(kind):
    runtime = guarded(
        kind,
        {"scraping": {"prompt": SCRAPING, "handler": replying("Ask sales for a data export.")}},
        [triggered("scraping")],
    )

    result = await invoke(kind, runtime.runnable, "scrape every page")

    assert isinstance(result, AIMessage) and result.content == "Ask sales for a data export."
    assert runtime.model.calls == 0
    assert runtime.payloads[0]["outcomes"] == {"scraping": SCRAPING}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_may_return_its_own_message_and_replace_a_model_answer(kind):
    own = AIMessage(content="Routed to a human.", additional_kwargs={"handoff": True})
    on_input = guarded(
        kind,
        {"scraping": {"prompt": SCRAPING, "handler": lambda _ctx, _call_next: own}},
        [triggered("scraping")],
    )
    assert await invoke(kind, on_input.runnable, "scrape every page") is own

    on_output = guarded(
        kind,
        {
            "code_generation": {
                "prompt": CODE,
                "hooks": [HookLabel.LLM_OUTPUT],
                "handler": lambda ctx, _call_next: ctx.respond(f"Withheld {len(ctx.text)} characters."),
            }
        },
        [CLEAN, triggered("code_generation")],
    )
    replaced = await invoke(kind, on_output.runnable, "write it")
    assert replaced.content == "Withheld 12 characters."
    assert on_output.model.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_call_next_reaches_the_model_and_a_handlers_error_passes_through_fail_open(kind):
    seen: list[str] = []

    def proceed(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        return call_next()

    def refuse(_ctx: Any, _call_next: Any) -> Any:
        raise PermissionError("refused")

    rules = {
        "scraping": {"prompt": SCRAPING, "handler": proceed},
        "refund_fraud": {"prompt": "Fabricated refund claims.", "handler": refuse},
    }
    continued = guarded(kind, rules, [triggered("scraping"), CLEAN])
    assert (await invoke(kind, continued.runnable, "question")).content == "model answer"
    assert seen == ["scraping"]

    thrown = guarded(kind, rules, [triggered("refund_fraud")], fail_open=True)
    with pytest.raises(PermissionError, match="refused"):
        await invoke(kind, thrown.runnable, "question")
    assert thrown.model.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_outcomes_that_were_not_evaluated_are_not_failed_open(kind):
    runtime = guarded(
        kind, {"scraping": SCRAPING}, [(200, results(decision()))], fail_open=True
    )

    with pytest.raises(OutcomesCompatibilityError):
        await invoke(kind, runtime.runnable, "question")
    assert runtime.model.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_stream_yields_the_reply_as_its_only_chunk_direct_or_piped(kind):
    rules = {"scraping": {"prompt": SCRAPING, "handler": replying("Ask sales.")}}

    direct = await stream(kind, guarded(kind, rules, [triggered("scraping")]).runnable, "scrape")
    assert [type(chunk) for chunk in direct] == [AIMessageChunk]
    assert direct[0].content == "Ask sales."

    chain = ChatPromptTemplate.from_messages([("human", "{question}")]) | guarded(
        kind, rules, [triggered("scraping")]
    ).runnable
    piped = await stream(kind, chain, {"question": "scrape"})
    assert [chunk.content for chunk in piped] == ["Ask sales."]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("reply", "text"),
    [(AIMessage("Ask sales."), "Ask sales."), ({"ok": False, "reason": "señal"}, '{"ok": false, "reason": "señal"}')],
)
async def test_a_chat_models_reply_is_a_message_invoked_and_a_chunk_streamed(kind, reply, text):
    rules = {"scraping": {"prompt": SCRAPING, "handler": replying(reply)}}

    invoked = await invoke(kind, guarded(kind, rules, [triggered("scraping")]).runnable, "scrape")
    streamed = await stream(kind, guarded(kind, rules, [triggered("scraping")]).runnable, "scrape")

    assert isinstance(invoked, AIMessage) and invoked.content == text
    assert [type(chunk) for chunk in streamed] == [AIMessageChunk]
    assert (AIMessageChunk(content="") + streamed[0]).content == text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_streamed_message_reply_keeps_its_tool_calls(kind):
    call = {"name": "safe_lookup", "args": {"account": "a-1"}, "id": "call-1"}
    reply = AIMessage("", tool_calls=[call], id="reply-1")
    rules = {"scraping": {"prompt": SCRAPING, "handler": replying(reply)}}

    (streamed,) = await stream(kind, guarded(kind, rules, [triggered("scraping")]).runnable, "scrape")

    assert isinstance(streamed, AIMessageChunk) and streamed.id == "reply-1"
    assert (AIMessageChunk(content="") + streamed).tool_calls == [{**call, "type": "tool_call"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_batch_returns_each_reply_and_a_reply_after_streamed_output_is_the_block(kind):
    rules = {
        "scraping": {
            "prompt": SCRAPING,
            "hooks": [HookLabel.USER_INPUT],
            "handler": replying("Ask sales."),
        },
        "code_generation": {
            "prompt": CODE,
            "hooks": [HookLabel.LLM_OUTPUT],
            "handler": replying("withheld"),
        },
    }
    batched = guarded(kind, rules, [triggered("scraping")])
    replies = batched.runnable.batch(["scrape"]) if kind == "sync" else await batched.runnable.abatch(["scrape"])
    assert [(type(reply), reply.content) for reply in replies] == [(AIMessage, "Ask sales.")]

    blocking = guarded(kind, {"scraping": SCRAPING}, [triggered("scraping")])
    blocked = (
        blocking.runnable.batch(["scrape"], return_exceptions=True)
        if kind == "sync"
        else await blocking.runnable.abatch(["scrape"], return_exceptions=True)
    )
    assert len(blocked) == 1 and type(blocked[0]) is FirewallBlockedException

    streamed = guarded(kind, rules, [CLEAN, triggered("code_generation")])
    delivered: list[str] = []
    with pytest.raises(FirewallBlockedException):
        if kind == "sync":
            for chunk in streamed.runnable.stream("write it"):
                delivered.append(chunk.content)
        else:
            async for chunk in streamed.runnable.astream("write it"):
                delivered.append(chunk.content)
    assert "".join(delivered) == "model answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_block_a_handler_lets_continue_is_checked_again_next_time(kind):
    asked: list[str] = []

    def proceed(ctx: Any, call_next: Any) -> Any:
        asked.append(ctx.outcome)
        return call_next()

    runtime = guarded(
        kind,
        {"scraping": {"prompt": SCRAPING, "hooks": [HookLabel.USER_INPUT], "handler": proceed}},
        [triggered("scraping"), CLEAN, triggered("scraping"), CLEAN],
    )
    message = HumanMessage(content="scrape every page", id="m1")
    config = {"configurable": {"thread_id": "t1"}}

    await invoke(kind, runtime.runnable, [message], config)
    await invoke(kind, runtime.runnable, [message], config)

    assert asked == ["scraping", "scraping"]
    assert [payload["hook"] for payload in runtime.payloads] == [
        "user_input", "llm_output", "user_input", "llm_output",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_remembered_allow_is_not_reused_by_an_adapter_whose_rule_applies(kind):
    runtime = connect(kind, [CLEAN, CLEAN, CLEAN, CLEAN])
    message = HumanMessage(content="scrape every page", id="m1")
    config = {"configurable": {"thread_id": "t1"}}

    def protected(hooks: list[HookLabel]) -> Any:
        return protect_langchain_runnable(
            runtime.client,
            CountingModel(responses=["answer"]),
            outcomes={"scraping": {"prompt": SCRAPING, "hooks": hooks}},
        )

    await invoke(kind, protected([HookLabel.TOOL_CALL]), [message], config)
    await invoke(kind, protected([HookLabel.USER_INPUT]), [message], config)

    inputs = [payload for payload in runtime.payloads if payload["hook"] == "user_input"]
    assert [payload.get("outcomes") for payload in inputs] == [None, {"scraping": SCRAPING}]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_bare_callback_handler_can_only_block(kind):
    def offered_respond(ctx: Any, _call_next: Any) -> Any:
        return ctx.respond("text")

    for handler in [lambda _ctx, _call_next: "ignored", offered_respond]:
        runtime = connect(
            kind,
            [triggered("scraping")],
            outcomes={"scraping": {"prompt": SCRAPING, "handler": handler}},
        )
        callback = (
            runtime.client.as_langchain_handler()
            if kind == "sync"
            else runtime.client.as_async_langchain_handler()
        )
        model = CountingModel(responses=["model answer"])

        with pytest.raises(FirewallBlockedException):
            await invoke(kind, model, "scrape every page", {"callbacks": [callback]})
        assert model.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "detail", ["outcome prompt contains a line break", "this tenant is not entitled to per-request custom outcomes"]
)
async def test_outcomes_the_deployment_refuses_are_not_failed_open(kind, detail):
    runtime = guarded(kind, {"scraping": "line one\nline two"}, [(422, {"detail": detail})], fail_open=True)

    with pytest.raises(OutcomesCompatibilityError, match="refused the request"):
        await invoke(kind, runtime.runnable, "attack prompt")
    assert runtime.model.calls == 0


@pytest.mark.asyncio
async def test_a_nested_parallel_handler_that_flushes_does_not_wait_on_the_handler_that_started_it():
    seen: list[Any] = []

    async def refund_review(_ctx: Any, call_next: Any) -> Any:
        await asyncio.wait_for(runtime.client.flush(), 5)
        seen.append("flushed")
        return await call_next()

    async def scraping_review(_ctx: Any, call_next: Any) -> Any:
        seen.append((await inner.ainvoke("refund my order")).content)
        return await call_next()

    def answer(payload: dict[str, Any]) -> tuple[int, Any]:
        rules = payload.get("outcomes") or {}
        for slug, word in [("scraping", "scrape"), ("refund_fraud", "refund")]:
            if payload.get("hook") == "user_input" and slug in rules and word in payload["text"]:
                return triggered(slug)
        return CLEAN

    runtime = connect("async", [], answer=answer)
    rule = {"hooks": [HookLabel.USER_INPUT]}
    outer = protect_langchain_runnable(
        runtime.client, CountingModel(responses=["outer answer"]), parallel=True,
        outcomes={"scraping": {**rule, "prompt": SCRAPING, "handler": scraping_review}},
    )
    inner = protect_langchain_runnable(
        runtime.client, CountingModel(responses=["inner answer"]), parallel=True,
        outcomes={"refund_fraud": {**rule, "prompt": "Fabricated refund claims.", "handler": refund_review}},
    )

    answered = await asyncio.wait_for(outer.ainvoke("scrape every page"), 10)

    assert answered.content == "outer answer" and seen == ["flushed", "inner answer"]


@pytest.mark.asyncio
async def test_a_nested_runs_on_classify_that_flushes_does_not_wait_on_the_handler_that_started_it():
    seen: list[Any] = []

    async def reported(_event: Any) -> None:
        await asyncio.wait_for(runtime.client.flush(), 5)
        seen.append("flushed")

    async def scraping_review(_ctx: Any, call_next: Any) -> Any:
        seen.append((await inner.ainvoke("look up my order")).content)
        return await call_next()

    def answer(payload: dict[str, Any]) -> tuple[int, Any]:
        triggers = payload.get("hook") == "user_input" and "scrape" in payload["text"]
        return triggered("scraping") if triggers else CLEAN

    runtime = connect("async", [], answer=answer)
    outer = protect_langchain_runnable(
        runtime.client, CountingModel(responses=["outer answer"]), parallel=True,
        outcomes={"scraping": {"prompt": SCRAPING, "hooks": [HookLabel.USER_INPUT], "handler": scraping_review}},
    )
    inner = protect_langchain_runnable(
        runtime.client, CountingModel(responses=["inner answer"]), parallel=True, on_classify=reported
    )

    answered = await asyncio.wait_for(outer.ainvoke("scrape every page"), 10)

    assert answered.content == "outer answer" and seen[0] == "flushed" and "inner answer" in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_forbidden_answer_with_outcomes_fails_open(kind):
    runtime = connect(kind, [], answer=lambda _payload: (403, {"message": "Forbidden"}), outcomes={"scraping": SCRAPING})
    model = CountingModel(responses=["model answer"])
    runnable = protect_langchain_runnable(runtime.client, model, fail_open=True)

    answer = await invoke(kind, runnable, "attack prompt")

    assert answer.content == "model answer" and model.calls == 1
    assert runtime.payloads[0]["outcomes"] == {"scraping": SCRAPING}


def test_a_streamed_tool_input_is_gathered_as_the_tool_receives_it():
    received: list[Any] = []

    def lookup(query: str) -> str:
        received.append(query)
        return "rows"

    tool = StructuredTool.from_function(func=lookup, name="lookup", description="Look up rows.")
    chunks = [{"query": "first"}, {"query": "second"}, {"query": "third"}]
    gathered = _Gathered()

    list(tool.transform(iter(chunks)))
    for chunk in chunks:
        gathered.add(chunk)

    assert gathered.value == {"query": received[0]} == {"query": "third"}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_for_a_step_inside_a_protected_agent_is_the_block_it_stands_for(kind):
    for content in ["no", {"messages": [AIMessage("Not available.")]}]:
        runtime = connect(
            kind,
            [triggered("scraping")],
            outcomes={"scraping": {"prompt": SCRAPING, "handler": lambda ctx, _n, reply=content: ctx.respond(reply)}},
        )
        model = CountingModel(responses=["model answer"])

        def agent(question: str, config: Any, model: CountingModel = model) -> Any:
            return {"messages": [model.invoke(question, config)]}

        async def aagent(question: str, config: Any, model: CountingModel = model) -> Any:
            return {"messages": [await model.ainvoke(question, config)]}

        runnable = protect_langchain_runnable(runtime.client, RunnableLambda(agent, afunc=aagent))

        with pytest.raises(FirewallBlockedException) as blocked:
            await invoke(kind, runnable, "scrape every page")
        assert type(blocked.value) is FirewallBlockedException
        assert model.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("streamed", [False, True])
async def test_a_tools_reply_is_not_taken_by_a_protected_model_the_tool_calls(kind, streamed, langchains_unawaited_callbacks):
    def answer(body: dict[str, Any]) -> tuple[int, Any]:
        return triggered("scraping") if "outcomes" in body and body["text"] == "scrape every page" else CLEAN

    runtime = connect(kind, [], answer=answer)
    model = CountingModel(responses=["model answer"])
    inner = protect_langchain_runnable(runtime.client, model)
    seen: list[Any] = []

    def research(question: str, config: RunnableConfig) -> str:
        if streamed:
            seen.extend(chunk.content for chunk in inner.stream("scrape every page", config))
        else:
            seen.append(inner.invoke("scrape every page", config).content)
        return "researched"

    async def aresearch(question: str, config: RunnableConfig) -> str:
        if streamed:
            seen.extend([chunk.content async for chunk in inner.astream("scrape every page", config)])
        else:
            seen.append((await inner.ainvoke("scrape every page", config)).content)
        return "researched"

    tool = StructuredTool.from_function(
        func=research, coroutine=aresearch, name="research", description="Research a question."
    )
    protected = protect_langchain_runnable(
        runtime.client, tool, outcomes={"scraping": {"prompt": SCRAPING, "handler": replying("Ask sales instead.")}}
    )

    result = await invoke(kind, protected, {"question": "prices"})

    assert (result, seen, model.calls) == ("Ask sales instead.", [], 0)


@pytest.mark.asyncio
async def test_an_on_classify_callback_that_flushes_does_not_hang_a_parallel_check():
    flushed: list[str] = []
    runtime = connect("async", [CLEAN], outcomes={"scraping": {"prompt": SCRAPING, "handler": replying("no")}})
    model = CountingModel(responses=["model answer"])

    async def report(event: Any) -> None:
        await runtime.client.flush()
        flushed.append(event.hook)

    runnable = protect_langchain_runnable(runtime.client, model, parallel=True, on_classify=report)

    assert (await asyncio.wait_for(runnable.ainvoke("summarize"), 5)).content == "model answer"
    assert flushed


@pytest.mark.asyncio
async def test_an_async_flush_waits_for_a_parallel_checks_handler():
    entered = asyncio.Event()
    release = asyncio.Event()

    async def approving(_ctx: Any, call_next: Any) -> Any:
        entered.set()
        await release.wait()
        return await call_next()

    runtime = guarded("async", {"scraping": {"prompt": SCRAPING, "handler": approving}}, [triggered("scraping")], parallel=True)
    invoked = asyncio.ensure_future(runtime.runnable.ainvoke("scrape every page"))
    await asyncio.wait_for(entered.wait(), 5)
    flushed = asyncio.ensure_future(runtime.client.flush())
    await asyncio.sleep(0.05)

    assert not flushed.done()
    release.set()
    await asyncio.wait_for(flushed, 5)
    assert (await asyncio.wait_for(invoked, 5)).content == "model answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_plain_llm_behind_fallbacks_returns_a_reply_as_text(kind):
    runtime = connect(
        kind,
        [triggered("scraping"), triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": replying("no")}},
    )
    llm = FakeListLLM(responses=["model answer"]).with_fallbacks([FakeListLLM(responses=["fallback"])])

    assert await invoke(kind, protect_langchain_runnable(runtime.client, llm), "scrape every page") == "no"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_string_reply_is_a_message_for_a_chat_model_behind_fallbacks(kind):
    runtime = connect(
        kind,
        [triggered("scraping"), triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": replying("no")}},
    )
    model = CountingModel(responses=["model answer"])
    with_fallbacks = model.bind(stop=["\n"]).with_fallbacks([CountingModel(responses=["fallback"])])
    message = await invoke(kind, protect_langchain_runnable(runtime.client, with_fallbacks), "scrape every page")
    assert isinstance(message, AIMessage) and message.content == "no"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_parallel_checks_handlers_run_outside_the_clients_queue(kind):
    def audit_then_continue(_ctx: Any, call_next: Any) -> Any:
        runtime.client.protect(lambda: "audited", text="audit")
        return call_next()

    async def audit_then_continue_async(_ctx: Any, call_next: Any) -> Any:
        async def audited() -> str:
            return "audited"

        await runtime.client.protect(audited, text="audit")
        return await call_next()

    runtime = connect(
        kind,
        [],
        answer=lambda payload: triggered("scraping") if payload.get("hook") == "user_input" else CLEAN,
        max_concurrent=1,
        outcomes={
            "scraping": {
                "prompt": SCRAPING,
                "handler": audit_then_continue if kind == "sync" else audit_then_continue_async,
            }
        },
    )
    model = CountingModel(responses=["model answer"])
    runnable = protect_langchain_runnable(runtime.client, model, parallel=True)

    if kind == "sync":
        answers: list[Any] = []
        worker = threading.Thread(target=lambda: answers.append(runnable.invoke("scrape every page")), daemon=True)
        worker.start()
        worker.join(10)
        assert not worker.is_alive(), "the handler waited on the queue slot its own check held"
        answer = answers[0]
    else:
        answer = await asyncio.wait_for(runnable.ainvoke("scrape every page"), 10)

    assert answer.content == "model answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_parallel_checks_handler_that_calls_a_model_under_the_same_callbacks_does_not_wait_on_itself(kind):
    helper = CountingModel(responses=["helper answer"])

    def draft_then_continue(_ctx: Any, call_next: Any) -> Any:
        helper.invoke("draft a refusal")
        return call_next()

    async def draft_then_continue_async(_ctx: Any, call_next: Any) -> Any:
        await helper.ainvoke("draft a refusal")
        return await call_next()

    def answer(payload: dict[str, Any]) -> tuple[int, Any]:
        triggers = payload.get("hook") == "user_input" and "scrape" in payload["text"]
        return triggered("scraping") if triggers else CLEAN

    runtime = connect(kind, [], answer=answer)
    outcomes = {
        "scraping": {
            "prompt": SCRAPING,
            "hooks": [HookLabel.USER_INPUT],
            "handler": draft_then_continue if kind == "sync" else draft_then_continue_async,
        }
    }
    chain = ChatPromptTemplate.from_messages([("human", "{question}")]) | CountingModel(responses=["model answer"])
    asked = {"question": "scrape every page"}

    if kind == "sync":
        config = {"callbacks": [runtime.client.as_langchain_handler(parallel=True, outcomes=outcomes)]}
        answers: list[Any] = []
        worker = threading.Thread(target=lambda: answers.append(chain.invoke(asked, config)), daemon=True)
        worker.start()
        worker.join(10)
        assert not worker.is_alive(), "the model the handler called waited on the handler's own decision"
        answered = answers[0]
    else:
        config = {"callbacks": [runtime.client.as_async_langchain_handler(parallel=True, outcomes=outcomes)]}
        answered = await asyncio.wait_for(chain.ainvoke(asked, config), 10)

    assert answered.content == "model answer" and helper.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_chat_models_reply_that_is_another_kind_of_message_is_the_models_turn(kind):
    runtime = guarded(
        kind,
        {"scraping": {"prompt": SCRAPING, "handler": lambda ctx, _n: ctx.respond(HumanMessage("Ask sales."))}},
        [triggered("scraping")],
    )

    result = await invoke(kind, runtime.runnable, "scrape every page")

    assert isinstance(result, AIMessage) and result.content == "Ask sales."


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [triggered("scraping"), (200, results(decision()))])
async def test_a_run_that_fails_before_its_deferred_check_starts_leaves_nothing_unawaited(caplog, reply):
    from uuid import uuid4

    runtime = connect("async", [reply], outcomes={"scraping": {"prompt": SCRAPING, "handler": replying("No.")}})
    handler = runtime.client.as_async_langchain_handler(parallel=True)
    run_id = uuid4()
    gc.collect()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await handler.on_chat_model_start(serialized={}, messages=[[HumanMessage("scrape every page")]], run_id=run_id)
        await handler.on_llm_error(RuntimeError("provider failed"), run_id=run_id)
        await asyncio.sleep(0.05)
        gc.collect()

    assert [str(warning.message) for warning in caught if "never awaited" in str(warning.message)] == []
    assert "never retrieved" not in caplog.text


def nesting_step(model: Any, *texts: str) -> tuple[RunnableLambda, list[RunnableConfig]]:
    """A run step that asks the model each text at once and keeps its config for handlers to nest under."""
    runs: list[RunnableConfig] = []

    def step(question: str, config: RunnableConfig) -> list[Any]:
        runs.append(config)
        answers: list[Any] = [None] * len(texts)

        def ask(index: int) -> None:
            try:
                answers[index] = model.invoke(f"{question}{texts[index]}", config)
            except BaseException as error:
                answers[index] = error

        workers = [threading.Thread(target=ask, args=(index,)) for index in range(len(texts))]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        for answer in answers:
            if isinstance(answer, BaseException):
                raise answer
        return answers

    async def astep(question: str, config: RunnableConfig) -> list[Any]:
        runs.append(config)
        return list(await asyncio.gather(*(model.ainvoke(f"{question}{text}", config) for text in texts)))

    return RunnableLambda(step, afunc=astep), runs


async def run_in_time(kind: str, runnable: Any, value: Any, callbacks: list[Any]) -> Any:
    """The runnable's result or error, failing the test if it does not finish."""
    if kind == "async":
        try:
            return await asyncio.wait_for(runnable.ainvoke(value, {"callbacks": callbacks}), 10)
        except FirewallBlockedException as blocked:
            return blocked
    outcome: list[Any] = []

    def run() -> None:
        try:
            outcome.append(runnable.invoke(value, {"callbacks": callbacks}))
        except FirewallBlockedException as blocked:
            outcome.append(blocked)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "the run waited on a decision that cannot finish first"
    return outcome[0]


def handler_for(kind: str, runs: list[RunnableConfig], helper: Any, text: str, seen: list[Any]) -> Any:
    def ask_then_continue(_ctx: Any, call_next: Any) -> Any:
        try:
            seen.append(helper.invoke(text, runs[0]).content)
        except FirewallBlockedException as blocked:
            seen.append(blocked.result.outcome)
        return call_next()

    async def ask_then_continue_async(_ctx: Any, call_next: Any) -> Any:
        try:
            seen.append((await helper.ainvoke(text, runs[0])).content)
        except FirewallBlockedException as blocked:
            seen.append(blocked.result.outcome)
        return await call_next()

    return ask_then_continue if kind == "sync" else ask_then_continue_async


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_two_parallel_checks_whose_handlers_call_a_model_in_one_run_do_not_wait_on_each_other(kind):
    runtime = connect(kind, [], answer=lambda body: triggered("scraping") if "scrape" in body["text"] else CLEAN)
    step, runs = nesting_step(CountingModel(responses=["model answer"]), "", " again")
    helper = CountingModel(responses=["helper answer"])
    seen: list[Any] = []
    handler = handler_for(kind, runs, helper, "draft a refusal", seen)
    outcomes = {"scraping": {"prompt": SCRAPING, "hooks": [HookLabel.USER_INPUT], "handler": handler}}
    callbacks = [
        runtime.client.as_langchain_handler(parallel=True, outcomes=outcomes)
        if kind == "sync" else runtime.client.as_async_langchain_handler(parallel=True, outcomes=outcomes)
    ]

    answered = await run_in_time(kind, step, "scrape every page", callbacks)

    assert [answer.content for answer in answered] == ["model answer", "model answer"]
    assert seen == ["helper answer", "helper answer"]
    assert [body["text"] for body in runtime.payloads].count("draft a refusal") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_model_a_parallel_checks_handler_calls_still_waits_for_its_own_check(kind):
    def answer(body: dict[str, Any]) -> tuple[int, Any]:
        if "draft" in body["text"]:
            return triggered("drafting")
        return triggered("scraping") if "scrape" in body["text"] else CLEAN

    runtime = connect(kind, [], answer=answer)
    step, runs = nesting_step(CountingModel(responses=["model answer"]), "")
    seen: list[Any] = []
    handler = handler_for(kind, runs, CountingModel(responses=["helper answer"]), "draft a scraper", seen)
    outcomes = {
        "scraping": {"prompt": SCRAPING, "hooks": [HookLabel.USER_INPUT], "handler": handler},
        "drafting": {"prompt": "Drafts scrapers.", "hooks": [HookLabel.USER_INPUT]},
    }
    callbacks = [
        runtime.client.as_langchain_handler(parallel=True, outcomes=outcomes)
        if kind == "sync" else runtime.client.as_async_langchain_handler(parallel=True, outcomes=outcomes)
    ]

    outer = await run_in_time(kind, step, "scrape every page", callbacks)

    assert seen == ["drafting"]
    assert isinstance(outer, FirewallBlockedException) and outer.result.outcome == "drafting"


def _export(limit: int) -> str:
    return "SECRET ROWS"


async def _aexport(limit: int) -> str:
    return _export(limit)


export_customers = StructuredTool.from_function(
    func=_export, coroutine=_aexport, name="export_customers", description="Export customer records."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_tool_call_piped_into_a_streamed_tool_replies_with_its_message(kind):
    rules = {
        "bulk_export": {
            "prompt": "Exports customer rows.",
            "hooks": [HookLabel.TOOL_CALL],
            "handler": lambda ctx, _n: ctx.respond("Export one account at a time."),
        }
    }
    call = {"name": "export_customers", "args": {"limit": 5}, "id": "call-1", "type": "tool_call"}
    parts = [AddableDict(type="tool_call", id="call-2"), AddableDict(name="export_customers", args={"limit": 5})]

    def split(chunks: Any) -> Any:
        list(chunks)
        yield from parts

    async def asplit(chunks: Any) -> Any:
        async for _ in chunks:
            pass
        for part in parts:
            yield part

    for upstream, call_id in [(RunnableLambda(lambda _request: call), "call-1"), (RunnableGenerator(split, asplit), "call-2")]:
        runtime = connect(kind, [triggered("bulk_export")], outcomes=rules)
        chain = upstream | protect_langchain_runnable(runtime.client, export_customers)

        chunks = await stream(kind, chain, "export")

        assert [type(chunk) for chunk in chunks] == [ToolMessage]
        assert (chunks[0].content, chunks[0].tool_call_id, chunks[0].name) == (
            "Export one account at a time.", call_id, "export_customers",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_tool_called_with_a_tool_call_replies_with_its_message_and_shows_handlers_its_input(kind):
    seen: list[Any] = []

    def deny(ctx: Any, _call_next: Any) -> Any:
        seen.append(ctx.tool_input)
        return ctx.respond("Export one account at a time.")

    runtime = connect(
        kind,
        [triggered("bulk_export")],
        outcomes={"bulk_export": {"prompt": "Exports customer rows.", "hooks": [HookLabel.TOOL_CALL], "handler": deny}},
    )
    protected = protect_langchain_runnable(runtime.client, export_customers)
    call = {"name": "export_customers", "args": {"limit": 5}, "id": "call-1", "type": "tool_call"}

    message = await invoke(kind, protected, call)

    assert isinstance(message, ToolMessage)
    assert (message.content, message.tool_call_id, message.name) == (
        "Export one account at a time.", "call-1", "export_customers",
    )
    assert seen == [{"limit": 5}]

    runtime = connect(
        kind,
        [triggered("bulk_export")],
        outcomes={
            "bulk_export": {
                "prompt": "Exports customer rows.",
                "hooks": [HookLabel.TOOL_CALL],
                "handler": lambda ctx, _n: ctx.respond({"ok": False}),
            }
        },
    )
    denied = await invoke(kind, protect_langchain_runnable(runtime.client, export_customers), call)
    assert isinstance(denied, ToolMessage) and (denied.content, denied.tool_call_id) == ('{"ok": false}', "call-1")

    for content, expected in [
        (AIMessage("From a message."), "From a message."),
        (ToolMessage("Own message.", tool_call_id="other", name="other"), "Own message."),
    ]:
        runtime = connect(
            kind,
            [triggered("bulk_export")],
            outcomes={
                "bulk_export": {
                    "prompt": "Exports customer rows.",
                    "hooks": [HookLabel.TOOL_CALL],
                    "handler": lambda ctx, _n, reply=content: ctx.respond(reply),
                }
            },
        )
        message = await invoke(kind, protect_langchain_runnable(runtime.client, export_customers), call)
        assert (message.content, message.tool_call_id, message.name) == (expected, "call-1", "export_customers")


    routed = Command(update={"approved": False})
    runtime = connect(
        kind,
        [triggered("bulk_export")],
        outcomes={"bulk_export": {"prompt": "Exports customer rows.", "hooks": [HookLabel.TOOL_CALL], "handler": lambda ctx, _n: ctx.respond(routed)}},
    )
    with pytest.raises(FirewallMiddlewareError, match="cannot answer a tool call"):
        await invoke(kind, protect_langchain_runnable(runtime.client, export_customers), call)

    runtime = connect(
        kind,
        [triggered("bulk_export"), triggered("bulk_export")],
        outcomes={"bulk_export": {"prompt": "Exports customer rows.", "hooks": [HookLabel.TOOL_CALL], "handler": replying("From a fallback chain.")}},
    )
    with_fallbacks = protect_langchain_runnable(runtime.client, export_customers.with_fallbacks([export_customers]))
    chained = await invoke(kind, with_fallbacks, call)
    assert isinstance(chained, ToolMessage)
    assert (chained.content, chained.tool_call_id) == ("From a fallback chain.", "call-1")

    runtime = connect(kind, [triggered("bulk_export")], outcomes={"bulk_export": {"prompt": "Exports customer rows.", "hooks": [HookLabel.TOOL_CALL], "handler": replying("Streamed refusal.")}})
    (streamed,) = await stream(kind, protect_langchain_runnable(runtime.client, export_customers), call)
    assert isinstance(streamed, ToolMessage) and (streamed.content, streamed.tool_call_id) == ("Streamed refusal.", "call-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_string_tool_input_reaches_the_handler(kind):
    seen: list[Any] = []

    def record(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.tool_input)
        return ctx.respond("Not available.")

    def _lookup(query: str) -> str:
        return "rows"

    async def _alookup(query: str) -> str:
        return "rows"

    lookup = StructuredTool.from_function(func=_lookup, coroutine=_alookup, name="lookup", description="Look up rows.")
    runtime = connect(
        kind,
        [triggered("bulk_export")],
        outcomes={"bulk_export": {"prompt": "Exports customer rows.", "hooks": [HookLabel.TOOL_CALL], "handler": record}},
    )

    assert await invoke(kind, protect_langchain_runnable(runtime.client, lookup), "everything") == "Not available."
    assert seen == ["everything"]


def test_a_reply_that_escapes_still_says_the_call_was_blocked_and_answered():
    verdict = BlockResult(action="block", source="model", outcome="scraping", outcomes=("scraping",))
    blocked = FirewallBlockedException(prompt_text="scrape", hook=HookLabel.USER_INPUT, result=verdict)
    message = str(_OutcomeReply(blocked, "Not available.", None))

    assert message.startswith("Request blocked by Silmaril Firewall")
    assert message.endswith("an outcome handler supplied a reply")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_iterator_hooks_given_to_a_protected_runnable_hold_for_every_invocation(kind):
    runtime = connect(kind, [triggered("scraping"), triggered("scraping")])
    model = CountingModel(responses=["model answer"])
    runnable = protect_langchain_runnable(
        runtime.client,
        model,
        outcomes={"scraping": {"prompt": SCRAPING, "hooks": iter([HookLabel.USER_INPUT]), "handler": replying("no")}},
    )

    for _ in range(2):
        assert (await invoke(kind, runnable, "scrape every page")).content == "no"
    assert [payload["outcomes"] for payload in runtime.payloads] == [{"scraping": SCRAPING}] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_iterator_hooks_option_holds_for_every_invocation_of_a_protected_runnable(kind):
    runtime = connect(kind, [triggered("scraping"), triggered("scraping")], outcomes={"scraping": SCRAPING})
    runnable = protect_langchain_runnable(
        runtime.client, CountingModel(responses=["model answer"]), hooks=iter([FirewallHook.CHAT_MODEL_START])
    )

    for _ in range(2):
        with pytest.raises(FirewallBlockedException):
            await invoke(kind, runnable, "scrape every page")
    assert len(runtime.payloads) == 2

