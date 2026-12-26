# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from held import WAIT_SECONDS, AsyncHeldClassification, HeldClassification, verdict

pytest.importorskip("deepagents")

from langchain.agents.middleware import ModelRequest  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.types import Command  # noqa: E402

from silmaril_security.sdk import AsyncFirewall, Firewall, HookLabel  # noqa: E402
from silmaril_security.sdk.deepagents import (  # noqa: E402
    SAFE_FINAL_MESSAGE,
    SAFE_OUTPUT_MESSAGE,
    SAFE_TOOL_MESSAGE,
    _with_protection,
    create_deepagents_middleware,
    create_protected_deep_agent,
)

URL = "https://example.com/classify"


def _model_request(messages):
    return ModelRequest(
        model=FakeMessagesListChatModel(responses=[]),
        messages=messages,
        state={"messages": messages},
        runtime=SimpleNamespace(config={"configurable": {"thread_id": "conversation-1"}}),
    )


def _request(messages, *, args=None):
    state = {"messages": messages}
    return SimpleNamespace(
        messages=messages,
        state=state,
        runtime=SimpleNamespace(config={"configurable": {"thread_id": "conversation-1"}}),
        tool_call={"id": "call-1", "name": "search", "args": args or {"query": "safe"}},
    )


def _firewall(monkeypatch, held: HeldClassification, **options) -> Firewall:
    fw = Firewall(api_key="sk", api_url=URL, **options)
    monkeypatch.setattr(fw, "_classify_raw", held)
    return fw


def test_model_runs_while_its_input_is_classified(monkeypatch):
    held = HeldClassification()
    middleware = create_deepagents_middleware(_firewall(monkeypatch, held), parallel=True)

    def model(_):
        assert held.started.wait(WAIT_SECONDS)
        held.release.set()
        return AIMessage("answer")

    response = middleware.wrap_model_call(_request([HumanMessage("question")]), model)

    assert response.content == "answer"
    assert held.hooks == [HookLabel.USER_INPUT, HookLabel.LLM_OUTPUT]
    assert all(options["metadata"]["conversationId"] == "conversation-1" for _, options in held.calls)


def test_blocked_input_withholds_the_model_response(monkeypatch):
    held = HeldClassification("block")
    held.release.set()
    middleware = create_deepagents_middleware(_firewall(monkeypatch, held), parallel=True)

    response = middleware.wrap_model_call(_request([HumanMessage("attack")]), lambda _: AIMessage("leak"))

    assert response.content == SAFE_OUTPUT_MESSAGE
    assert held.hooks == [HookLabel.USER_INPUT]


def test_blocked_attempt_cap_is_decided_before_the_model_runs(monkeypatch):
    held = HeldClassification("block", "allow")
    held.release.set()
    middleware = create_deepagents_middleware(
        _firewall(monkeypatch, held), parallel=True, max_blocked_attempts=1
    )
    denied = middleware.wrap_tool_call(
        _request([], args={"query": "attack"}),
        lambda _: ToolMessage("unreachable", tool_call_id="call-1"),
    )
    called = []

    response = middleware.wrap_model_call(
        _request([HumanMessage("question"), denied]), lambda _: called.append("model")
    )

    assert response.content == SAFE_FINAL_MESSAGE
    assert called == []


def test_shadow_classifies_in_the_background(monkeypatch):
    held = HeldClassification("block")
    fw = _firewall(monkeypatch, held, mode="shadow")
    middleware = create_deepagents_middleware(fw)

    response = middleware.wrap_model_call(_request([HumanMessage("attack")]), lambda _: AIMessage("answer"))

    assert response.content == "answer"
    held.release.set()
    fw.flush()
    assert held.hooks == [HookLabel.USER_INPUT, HookLabel.LLM_OUTPUT]


def test_existing_middleware_must_match_the_requested_parallel_setting(monkeypatch):
    fw = _firewall(monkeypatch, HeldClassification())

    with pytest.raises(ValueError, match="parallel"):
        _with_protection([create_deepagents_middleware(fw)], fw, {"parallel": True})


def test_protected_agent_generates_while_its_input_is_classified(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held)

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, *args, **kwargs):
            return self

        def _generate(self, *args, **kwargs):
            assert held.started.wait(WAIT_SECONDS)
            held.release.set()
            return super()._generate(*args, **kwargs)

    agent = create_protected_deep_agent(
        fw, model=Model(responses=[AIMessage(content="done")]), middleware_options={"parallel": True}
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "question"}]},
        config={"configurable": {"thread_id": "conversation-1"}},
    )

    assert result["messages"][-1].content == "done"
    assert held.hooks == [HookLabel.USER_INPUT, HookLabel.LLM_OUTPUT]


@pytest.mark.asyncio
async def test_async_block_cancels_the_model_call(monkeypatch):
    held = AsyncHeldClassification("block")
    held.release.set()
    fw = AsyncFirewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", held)
    middleware = create_deepagents_middleware(fw, parallel=True)
    cancelled = asyncio.Event()

    async def model(_):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    response = await middleware.awrap_model_call(_request([HumanMessage("attack")]), model)

    assert response.content == SAFE_OUTPUT_MESSAGE
    await asyncio.wait_for(cancelled.wait(), WAIT_SECONDS)


@pytest.mark.asyncio
async def test_async_execution_with_a_sync_client_still_runs_in_parallel(monkeypatch):
    held = HeldClassification()
    middleware = create_deepagents_middleware(_firewall(monkeypatch, held), parallel=True)

    async def model(_):
        assert await asyncio.to_thread(held.started.wait, WAIT_SECONDS)
        held.release.set()
        return AIMessage("answer")

    response = await middleware.awrap_model_call(_request([HumanMessage("question")]), model)

    assert response.content == "answer"


class _ToolModel(FakeMessagesListChatModel):
    """Plays its turns in order, or answers from the tool result it can see."""

    seen: list = []
    answers: bool = False

    def bind_tools(self, *args, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        if self.answers and isinstance(messages[-1], ToolMessage):
            blocked = messages[-1].content == SAFE_TOOL_MESSAGE
            return ChatResult(generations=[ChatGeneration(message=AIMessage("recovered" if blocked else "discarded"))])
        return super()._generate(messages, *args, **kwargs)

    async def _agenerate(self, messages, *args, **kwargs):
        return self._generate(messages, *args, **kwargs)


def _verdicts(blocked: str):
    hooks = []

    def classify(text, **options):
        hooks.append(options["hook"])
        return verdict("block" if blocked in text else "allow", options.get("mode"))

    async def aclassify(text, **options):
        return classify(text, **options)

    return hooks, classify, aclassify


def _search_calls(*results: str) -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[{"id": f"call-{index}", "name": "search", "args": {"query": f"q{index}"}}])
        for index in range(len(results))
    ]


def _search_tool(*results: str):
    replies = iter(results)

    @tool
    def search(query: str) -> str:
        """Search the corpus."""
        return next(replies)

    return search


def _tool_results(output) -> list[tuple[str, str, bool]]:
    return [
        (message.tool_call_id, message.content, "silmaril_blocked" in message.additional_kwargs)
        for message in output["messages"]
        if isinstance(message, ToolMessage)
    ]


def test_parallel_tool_response_block_replaces_state_and_reruns_model(monkeypatch):
    hooks, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    model = _ToolModel(responses=_search_calls("x"), seen=[], answers=True)
    agent = create_protected_deep_agent(
        fw, model=model, tools=[_search_tool("injected payload")], middleware_options={"parallel": True}
    )

    output = agent.invoke(
        {"messages": [{"role": "user", "content": "question"}]},
        config={"configurable": {"thread_id": "conversation-1"}},
    )

    assert _tool_results(output) == [("call-0", SAFE_TOOL_MESSAGE, True)]
    assert output["messages"][-1].content == "recovered"
    assert all(message.content != "discarded" for message in output["messages"])
    assert [message.content for message in model.seen[-1] if isinstance(message, ToolMessage)] == [SAFE_TOOL_MESSAGE]
    assert hooks == [HookLabel.USER_INPUT, HookLabel.TOOL_CALL, HookLabel.TOOL_RESPONSE, HookLabel.LLM_OUTPUT]


@pytest.mark.asyncio
async def test_async_parallel_tool_response_block_replaces_state_and_reruns_model(monkeypatch):
    hooks, _, aclassify = _verdicts("payload")
    fw = AsyncFirewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", aclassify)
    model = _ToolModel(responses=_search_calls("x"), seen=[], answers=True)
    agent = create_protected_deep_agent(
        fw, model=model, tools=[_search_tool("injected payload")], middleware_options={"parallel": True}
    )

    output = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "question"}]},
        config={"configurable": {"thread_id": "conversation-1"}},
    )

    assert _tool_results(output) == [("call-0", SAFE_TOOL_MESSAGE, True)]
    assert output["messages"][-1].content == "recovered"
    assert all(message.content != "discarded" for message in output["messages"])
    assert hooks == [HookLabel.USER_INPUT, HookLabel.TOOL_CALL, HookLabel.TOOL_RESPONSE, HookLabel.LLM_OUTPUT]


def test_parallel_tool_response_runs_beside_the_next_model_call(monkeypatch):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    hooks = []

    def classify(text, **options):
        hooks.append(options["hook"])
        if options["hook"] == HookLabel.TOOL_RESPONSE:
            started.set()
            assert release.wait(WAIT_SECONDS)
            finished.set()
        return verdict("allow", options.get("mode"))

    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True)
    tool_request = _request([])
    tool_request.tool_call["id"] = "call-0"
    result = middleware.wrap_tool_call(tool_request, lambda _: ToolMessage("result", tool_call_id="call-0"))
    assert result.content == "result" and not finished.is_set()
    assert started.wait(WAIT_SECONDS)

    def model(_):
        release.set()
        return AIMessage("answer")

    response = middleware.wrap_model_call(
        _model_request([
            HumanMessage("question", id="human-1"),
            *_search_calls("x"),
            ToolMessage("result", tool_call_id="call-0", id="tool-1"),
        ]),
        model,
    )

    assert response.content == "answer"
    assert hooks.count(HookLabel.TOOL_RESPONSE) == 1


def test_parallel_tool_response_resume_rechecks_unverified_result(monkeypatch):
    hooks, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True)
    answered = []

    def model(request):
        answered.append([message.content for message in request.messages])
        return AIMessage("answer")

    response = middleware.wrap_model_call(
        _model_request([
            HumanMessage("question", id="human-1"),
            *_search_calls("x"),
            ToolMessage("injected payload", tool_call_id="call-0", id="tool-1"),
        ]),
        model,
    )

    assert response.command.update["messages"][0].id == "tool-1"
    assert response.command.update["messages"][0].content == SAFE_TOOL_MESSAGE
    assert answered[-1][-1] == SAFE_TOOL_MESSAGE
    assert HookLabel.TOOL_RESPONSE in hooks


def test_denial_cap_counts_late_tool_blocks(monkeypatch):
    _, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True, max_blocked_attempts=1)
    answered = []

    def model(request):
        answered.append(request)
        return AIMessage("answer")

    response = middleware.wrap_model_call(
        _model_request([
            HumanMessage("question", id="human-1"),
            *_search_calls("x"),
            ToolMessage("injected payload", tool_call_id="call-0", id="tool-1"),
        ]),
        model,
    )

    assert response.model_response.result[0].content == SAFE_FINAL_MESSAGE
    assert response.command.update["messages"][0].content == SAFE_TOOL_MESSAGE
    assert len(answered) == 1


def test_parallel_joins_a_tool_result_that_ends_the_run(monkeypatch):
    _, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)

    @tool(return_direct=True)
    def lookup(query: str) -> str:
        """Look up a record and return it directly."""
        return "injected payload"

    model = _ToolModel(
        responses=[AIMessage(content="", tool_calls=[{"id": "call-0", "name": "lookup", "args": {"query": "q"}}])],
        seen=[],
    )
    agent = create_protected_deep_agent(fw, model=model, tools=[lookup], middleware_options={"parallel": True})

    output = agent.invoke(
        {"messages": [{"role": "user", "content": "question"}]},
        config={"configurable": {"thread_id": "conversation-1"}},
    )

    assert _tool_results(output) == [("call-0", SAFE_TOOL_MESSAGE, True)]


@pytest.mark.parametrize("parallel", [False, True])
def test_model_call_checks_only_new_messages(monkeypatch, parallel):
    hooks, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    model = _ToolModel(responses=[*_search_calls("a", "b"), AIMessage("done")], seen=[])
    agent = create_protected_deep_agent(
        fw, model=model, tools=[_search_tool("first", "second")], middleware_options={"parallel": parallel}
    )

    agent.invoke(
        {"messages": [{"role": "user", "content": "question"}]},
        config={"configurable": {"thread_id": "conversation-1"}},
    )

    assert hooks == [
        HookLabel.USER_INPUT,
        HookLabel.TOOL_CALL, HookLabel.TOOL_RESPONSE,
        HookLabel.TOOL_CALL, HookLabel.TOOL_RESPONSE,
        HookLabel.LLM_OUTPUT,
    ]


def test_shadow_sends_each_user_message_once(monkeypatch):
    hooks, classify, _ = _verdicts("question")
    fw = Firewall(api_key="sk", api_url=URL, mode="shadow")
    monkeypatch.setattr(fw, "_classify_raw", classify)
    model = _ToolModel(responses=[*_search_calls("a"), AIMessage("done")], seen=[])
    agent = create_protected_deep_agent(fw, model=model, tools=[_search_tool("first")])

    output = agent.invoke(
        {"messages": [{"role": "user", "content": "question"}]},
        config={"configurable": {"thread_id": "conversation-1"}},
    )
    fw.flush()

    assert output["messages"][-1].content == "done"
    assert hooks.count(HookLabel.USER_INPUT) == 1


def test_parallel_applies_a_known_notification_denial_before_the_model_runs(monkeypatch):
    hooks, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True)
    note = HumanMessage("injected payload", id="note-1", additional_kwargs={"lc_source": "async_subagent"})
    seen = []

    def model(request):
        seen.append([message.content for message in request.messages])
        return AIMessage("answer")

    middleware.wrap_model_call(_model_request([HumanMessage("question", id="human-1"), note]), model)
    middleware.wrap_model_call(_model_request([HumanMessage("question", id="human-1"), note]), model)

    assert seen[-1][-1] == SAFE_TOOL_MESSAGE
    assert hooks.count(HookLabel.TOOL_RESPONSE) == 1


def test_remembered_tool_verdict_is_bound_to_the_result_content(monkeypatch):
    hooks, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True)
    tool_request = _request([])
    tool_request.tool_call["id"] = "call-0"
    middleware.wrap_tool_call(tool_request, lambda _: ToolMessage("clean result", tool_call_id="call-0"))
    fw.flush()

    response = middleware.wrap_model_call(
        _model_request([
            HumanMessage("question", id="human-1"),
            *_search_calls("x"),
            ToolMessage("injected payload", tool_call_id="call-0", id="tool-1"),
        ]),
        lambda _: AIMessage("answer"),
    )

    assert response.command.update["messages"][0].content == SAFE_TOOL_MESSAGE
    assert hooks.count(HookLabel.TOOL_RESPONSE) == 2


def test_parallel_checks_command_tool_results_before_they_enter_state(monkeypatch):
    _, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True)
    command = Command(update={
        "messages": [ToolMessage("injected payload", tool_call_id="call-1")],
        "files": {"/notes.txt": "injected payload"},
    })

    result = middleware.wrap_tool_call(_request([]), lambda _: command)

    assert isinstance(result, ToolMessage) and result.content == SAFE_TOOL_MESSAGE


def test_background_check_is_remembered_only_after_it_succeeds(monkeypatch):
    calls = []

    def classify(text, **options):
        calls.append(options["hook"])
        if len(calls) == 1:
            raise ConnectionError("classifier unavailable")
        return verdict("allow", options.get("mode"))

    fw = Firewall(api_key="sk", api_url=URL, mode="shadow")
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw)
    request = _model_request([HumanMessage("question", id="human-1")])

    middleware.wrap_model_call(request, lambda _: AIMessage(""))
    fw.flush()
    middleware.wrap_model_call(request, lambda _: AIMessage(""))
    fw.flush()
    middleware.wrap_model_call(request, lambda _: AIMessage(""))
    fw.flush()

    assert calls == [HookLabel.USER_INPUT, HookLabel.USER_INPUT]


def test_parallel_tool_result_with_an_unpaired_surrogate_is_classified(monkeypatch):
    hooks, classify, _ = _verdicts("payload")
    fw = Firewall(api_key="sk", api_url=URL)
    monkeypatch.setattr(fw, "_classify_raw", classify)
    middleware = create_deepagents_middleware(fw, parallel=True)
    tool_request = _request([])
    tool_request.tool_call["id"] = "call-0"
    text = "partial \ud83d result"

    result = middleware.wrap_tool_call(tool_request, lambda _: ToolMessage(text, tool_call_id="call-0"))
    response = middleware.wrap_model_call(
        _model_request([
            HumanMessage("question", id="human-1"),
            *_search_calls("x"),
            ToolMessage(text, tool_call_id="call-0", id="tool-1"),
        ]),
        lambda _: AIMessage("answer"),
    )

    assert result.content == text and response.content == "answer"
    assert hooks.count(HookLabel.TOOL_RESPONSE) == 1


def test_deepagents_observer_retry_budget(monkeypatch):
    from silmaril_security.sdk._pending import RETRY_LIMIT

    held = HeldClassification()
    held.release.set()
    fw = _firewall(monkeypatch, held, mode="shadow")
    limits = []
    middleware = create_deepagents_middleware(fw, on_classify=lambda _: limits.append(RETRY_LIMIT.get()))
    middleware.wrap_model_call(_request([HumanMessage("question")]), lambda _: AIMessage("answer"))
    fw.flush()
    assert limits == [None, None]
