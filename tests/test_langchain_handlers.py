# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from wire import connect, decision, model_block, results

from silmaril_security.sdk import (
    FirewallBlockedException,
    FirewallMiddlewareError,
    HookLabel,
    OutcomesCompatibilityError,
)
from silmaril_security.sdk.langchain import protect_langchain_runnable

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
async def test_a_reply_that_cannot_be_returned_is_the_block_it_stands_for(kind):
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
    with pytest.raises(FirewallBlockedException):
        if kind == "sync":
            batched.runnable.batch(["scrape"])
        else:
            await batched.runnable.abatch(["scrape"])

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

    for handler, error in [
        (lambda _ctx, _call_next: "ignored", FirewallBlockedException),
        (offered_respond, FirewallMiddlewareError),
    ]:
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

        with pytest.raises(error):
            await invoke(kind, model, "scrape every page", {"callbacks": [callback]})
        assert model.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_outcomes_the_deployment_refuses_are_not_failed_open(kind):
    runtime = guarded(
        kind,
        {"scraping": "line one\nline two"},
        [(422, '{"detail": "outcome prompt contains a line break"}')],
        fail_open=True,
    )

    with pytest.raises(OutcomesCompatibilityError, match="refused the request"):
        await invoke(kind, runtime.runnable, "attack prompt")
    assert runtime.model.calls == 0
