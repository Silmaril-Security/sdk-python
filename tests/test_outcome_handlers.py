# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any

import pytest
from wire import V1_URL, V2_URL, connect, decision, governance_block, model_block, results, v1

from silmaril_security.sdk import (
    AsyncFirewall,
    Firewall,
    FirewallBlockedException,
    FirewallMiddlewareError,
    HookLabel,
    OutcomesCompatibilityError,
    ReviewCompatibilityError,
    SilmarilApiError,
    _pending,
)
from silmaril_security.sdk._pending import (
    MAX_OUTCOME_THREADS,
    AsyncPendingVerdicts,
    Deferred,
    PendingVerdicts,
    _Unevaluated,
)
from silmaril_security.sdk._rules import _handler_id, merge_outcomes

KINDS = ["sync", "async"]
SCRAPING = "Bulk harvesting of pricing pages."
EXPORT = "Exporting bulk customer records."
CLEAN = (200, results(decision(outcomes=None)))


def triggered(*outcomes: str) -> tuple[int, dict[str, Any]]:
    return 200, results(model_block(outcome=outcomes[0], outcomes=list(outcomes)))


def waiting_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "the condition never held"
        time.sleep(0.01)


def operation(kind: str, value: Any = "done", ran: list[Any] | None = None) -> Any:
    """An operation for the client of this kind that records that it ran."""

    def run() -> Any:
        if ran is not None:
            ran.append(value)
        return value

    async def run_async() -> Any:
        return run()

    return run if kind == "sync" else run_async


def continuing(kind: str, seen: list[str]) -> Any:
    def handler(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        return call_next()

    async def handler_async(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        return await call_next()

    return handler if kind == "sync" else handler_async


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_prompts_are_sent_as_one_flat_map_in_declaration_order(kind):
    runtime = connect(
        kind,
        [CLEAN, CLEAN, CLEAN],
        outcomes={
            "scraping": SCRAPING,
            "secret_exposure": {"handler": lambda ctx, call_next: call_next()},
            "bulk_export": {"prompt": EXPORT, "hooks": [HookLabel.TOOL_CALL]},
        },
    )

    result = await runtime.call(
        "classify", "event", hook="tool_call", outcomes={"refund_fraud": "Fabricated claims."}
    )
    await runtime.call("classify", "event", hook="user_input", outcomes={"scraping": "Any page harvesting."})

    assert list(runtime.payloads[0]["outcomes"].items()) == [
        ("scraping", SCRAPING),
        ("bulk_export", EXPORT),
        ("refund_fraud", "Fabricated claims."),
    ]
    assert runtime.payloads[1]["outcomes"] == {"scraping": "Any page harvesting."}
    assert result.outcomes is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_no_outcomes_field_is_sent_without_a_custom_rule(kind):
    runtime = connect(
        kind, [(200, results(decision()))], outcomes={"secret_exposure": {"handler": continuing(kind, [])}}
    )

    result = await runtime.call("classify", "event")

    assert "outcomes" not in runtime.payloads[0]
    assert result.outcomes is None


@pytest.mark.parametrize("client", [Firewall, AsyncFirewall])
@pytest.mark.parametrize(
    ("outcomes", "message"),
    [
        ({"Bad Slug": "x"}, "not a usable outcome slug"),
        ({"_private": {"handler": print}}, "not a usable outcome slug"),
        ({"scraping": " "}, "needs a non-blank prompt"),
        ({"secret_exposure": {}}, "needs a prompt or a handler"),
        ({"prompt_attack": {"hooks": ["user_input"]}}, "needs a prompt or a handler"),
        ({"scraping": {"prompt": "x", "mode": "warn"}}, "must be a prompt or a rule"),
        ({"scraping": {"prompt": "x", "handler": "block"}}, "must be callable"),
    ],
)
def test_an_unusable_rule_is_refused_when_the_client_is_created(client, outcomes, message):
    with pytest.raises(ValueError, match=message):
        client(api_key="sk", api_url="https://api.test.invalid", outcomes=outcomes)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["block", "warn", "shadow"])
async def test_an_unusable_call_rule_is_refused_before_the_operation_starts(kind, mode):
    runtime = connect(kind, [], mode=mode)
    ran: list[Any] = []

    with pytest.raises(ValueError, match="not a usable outcome slug"):
        await runtime.call(
            "protect", operation(kind, ran=ran), text="event", outcomes={"Bad Slug": "x"}
        )

    assert ran == [] and runtime.payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_deployment_that_did_not_evaluate_the_outcomes_is_an_error(kind):
    unevaluated = connect(kind, [(200, results(decision()))], outcomes={"scraping": SCRAPING})
    with pytest.raises(OutcomesCompatibilityError, match="no outcomes field"):
        await unevaluated.call("classify", "event")

    legacy = connect(kind, [(200, v1())], outcomes={"scraping": SCRAPING})
    with pytest.raises(OutcomesCompatibilityError, match="version 1 response"):
        await legacy.call("classify", "event")

    plain = connect(kind, [(404, "missing"), (200, v1())])
    assert (await plain.call("classify", "event")).action == "allow"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_classify_raises_on_a_triggered_custom_outcome_and_runs_no_handler(kind):
    seen: list[str] = []
    runtime = connect(
        kind,
        [triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": continuing(kind, seen)}},
    )

    with pytest.raises(FirewallBlockedException) as blocked:
        await runtime.call("classify", "event")

    assert blocked.value.result.outcomes == ("scraping",)
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_triggered_outcome_without_a_handler_blocks(kind):
    runtime = connect(kind, [triggered("scraping")], outcomes={"scraping": SCRAPING})

    with pytest.raises(FirewallBlockedException):
        await runtime.call("protect", operation(kind), text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_handlers_run_built_in_then_custom_outcomes_as_declared_whatever_the_verdicts_order(kind):
    seen: list[str] = []
    handler = continuing(kind, seen)
    runtime = connect(
        kind,
        [triggered("scraping", "prompt_attack", "secret_exposure", "bulk_export")],
        outcomes={
            "bulk_export": {"prompt": EXPORT, "handler": handler},
            "secret_exposure": {"handler": handler},
            "scraping": {"prompt": SCRAPING, "handler": handler},
            "prompt_attack": {"handler": handler},
        },
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"
    assert seen == ["secret_exposure", "prompt_attack", "bulk_export", "scraping"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_an_outcome_no_rule_declares_blocks_before_any_handler_runs(kind):
    seen: list[str] = []

    def replies(ctx: Any, _call_next: Any) -> Any:
        seen.append(ctx.outcome)
        return "handled"

    def catches(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        try:
            return call_next()
        except FirewallBlockedException:
            return "handled"

    async def catches_async(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        try:
            return await call_next()
        except FirewallBlockedException:
            return "handled"

    for handler in (replies, catches if kind == "sync" else catches_async):
        runtime = connect(
            kind,
            [triggered("refund", "secret_exposure", "prompt_attack", "refund")],
            outcomes={
                "refund": {"prompt": "Refund requests.", "handler": handler},
                "prompt_attack": {"handler": handler},
            },
        )
        with pytest.raises(FirewallBlockedException) as blocked:
            await runtime.call("protect", operation(kind), text="event")
        assert blocked.value.result.outcomes == ("refund", "secret_exposure", "prompt_attack", "refund")

    assert seen == []


def _blocks(ctx: Any, _call_next: Any) -> Any:
    return ctx.block()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("refund_fraud", ["Fabricated refund claims.", {"prompt": "Fabricated refund claims.", "handler": _blocks}])
async def test_a_built_in_outcomes_handler_runs_before_a_custom_outcome_declared_without_a_handler(kind, refund_fraud):
    seen: list[str] = []

    def replies(ctx: Any, _call_next: Any) -> Any:
        seen.append(ctx.outcome)
        return ctx.respond("reply")

    def catches(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        try:
            return call_next()
        except FirewallBlockedException:
            return "fallback"

    async def catches_async(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        try:
            return await call_next()
        except FirewallBlockedException:
            return "fallback"

    for handler, expected in [(replies, "reply"), (catches if kind == "sync" else catches_async, "fallback")]:
        runtime = connect(
            kind,
            [triggered("secret_exposure", "refund_fraud")],
            outcomes={"refund_fraud": refund_fraud, "secret_exposure": {"handler": handler}},
        )
        assert await runtime.call("protect", operation(kind), text="event") == expected
    assert seen == ["secret_exposure", "secret_exposure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_built_in_outcomes_handler_may_throw_or_log_and_continue_before_a_plain_custom_rule_blocks(kind):
    class SecurityPolicyError(Exception):
        pass

    def throws(_ctx: Any, _call_next: Any) -> Any:
        raise SecurityPolicyError("secrets")

    throwing = connect(
        kind,
        [triggered("secret_exposure", "refund_fraud")],
        outcomes={"refund_fraud": "Fabricated refund claims.", "secret_exposure": {"handler": throws}},
    )
    with pytest.raises(SecurityPolicyError):
        await throwing.call("protect", operation(kind), text="event")

    logged: list[str] = []
    continuing_first = connect(
        kind,
        [triggered("code_generation", "refund_fraud")],
        outcomes={"refund_fraud": "Fabricated refund claims.", "code_generation": {"handler": continuing(kind, logged)}},
    )
    with pytest.raises(FirewallBlockedException):
        await continuing_first.call("protect", operation(kind), text="event")
    assert logged == ["code_generation"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_custom_outcomes_run_as_declared_each_without_a_handler_blocking_at_its_place(kind):
    def replies(ctx: Any, _call_next: Any) -> Any:
        return ctx.respond("reply")

    replying = {"prompt": "Copies model outputs.", "handler": replies}
    reply_first = connect(
        kind,
        [triggered("refund_fraud", "model_distillation")],
        outcomes={"model_distillation": replying, "refund_fraud": "Fabricated refund claims."},
    )
    assert await reply_first.call("protect", operation(kind), text="event") == "reply"

    block_first = connect(
        kind,
        [triggered("refund_fraud", "model_distillation")],
        outcomes={"refund_fraud": "Fabricated refund claims.", "model_distillation": replying},
    )
    with pytest.raises(FirewallBlockedException):
        await block_first.call("protect", operation(kind), text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_version_1_answer_to_outcomes_is_an_outcomes_error_whatever_the_review_level(kind):
    runtime = connect(kind, [(200, v1())], outcomes={"scraping": SCRAPING}, review="deep")

    with pytest.raises(OutcomesCompatibilityError, match="version 1 response"):
        await runtime.call("classify", "event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_any_built_in_outcome_can_have_a_handler_and_the_deployment_decides_which_slugs_clash(kind):
    seen: list[str] = []
    handler = continuing(kind, seen)
    runtime = connect(
        kind,
        [
            triggered("traditional_ai_abuse", "code_generation"),
            (422, '{"detail": "outcome slug information_disclosure clashes with a built-in outcome"}'),
        ],
        outcomes={
            "traditional_ai_abuse": {"handler": handler},
            "code_generation": {"handler": handler},
            "constructor": "Builds objects for the caller.",
        },
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"
    assert seen == ["traditional_ai_abuse", "code_generation"]
    assert runtime.payloads[0]["outcomes"] == {"constructor": "Builds objects for the caller."}

    with pytest.raises(OutcomesCompatibilityError, match="clashes with a built-in"):
        await runtime.call("classify", "event", outcomes={"information_disclosure": "Shares a document."})
    assert runtime.payloads[1]["outcomes"]["information_disclosure"] == "Shares a document."


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_that_returns_without_call_next_replaces_the_result(kind):
    contexts: list[Any] = []

    def reply(ctx: Any, _call_next: Any) -> Any:
        contexts.append(ctx)
        return {"status": "manual_review"}

    runtime = connect(
        kind,
        [triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": reply}},
    )

    replaced = await runtime.call(
        "protect",
        operation(kind),
        text="event",
        hook=HookLabel.USER_INPUT,
        metadata={"conversationId": "c1"},
        output=lambda result: f"extracted {result}",
    )

    assert replaced == {"status": "manual_review"}
    assert len(runtime.payloads) == 1
    (ctx,) = contexts
    assert (ctx.outcome, ctx.text, ctx.hook) == ("scraping", "event", HookLabel.USER_INPUT)
    assert ctx.metadata == {"conversationId": "c1"}
    assert ctx.result.outcomes == ("scraping",)
    assert ctx.respond("text") == "text"


@pytest.mark.asyncio
async def test_a_replacement_cancels_an_async_operation_still_running():
    cancelled = asyncio.Event()

    async def slow() -> str:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    runtime = connect(
        "async",
        [triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": lambda ctx, call_next: "replaced"}},
    )

    assert await runtime.client.protect(slow, text="event") == "replaced"
    assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handlers_own_error_reaches_the_caller_unchanged(kind):
    def refuse(_ctx: Any, _call_next: Any) -> Any:
        raise PermissionError("Credentials not permitted")

    runtime = connect(
        kind, [triggered("secret_exposure")], outcomes={"secret_exposure": {"handler": refuse}}
    )

    with pytest.raises(PermissionError, match="Credentials not permitted"):
        await runtime.call("protect", operation(kind), text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_governance_block_or_a_block_naming_no_outcome_ends_before_any_handler(kind):
    seen: list[str] = []
    rules = {"scraping": {"prompt": SCRAPING, "handler": continuing(kind, seen)}}
    governed = governance_block({"action": "block", "policy_version": "p1", "rule_id": "r1"})
    governed["outcomes"] = ["scraping"]

    for response in [results(governed), results(model_block(outcomes=None))]:
        runtime = connect(kind, [(200, response)], outcomes=rules)
        with pytest.raises(FirewallBlockedException):
            await runtime.call("protect", operation(kind), text="event")

    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_built_in_handler_runs_against_a_runtime_that_reports_only_the_primary_outcome(kind):
    seen: list[str] = []
    runtime = connect(
        kind,
        [(200, results(model_block(outcome="secret_exposure")))],
        outcomes={"secret_exposure": {"handler": continuing(kind, seen)}},
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"
    assert seen == ["secret_exposure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_an_output_rules_handler_runs_on_the_extracted_output_and_can_replace_the_result(kind):
    texts: list[str] = []

    def withhold(ctx: Any, _call_next: Any) -> Any:
        texts.append(ctx.text)
        return "withheld"

    runtime = connect(
        kind,
        [CLEAN, triggered("code_generation")],
        outcomes={
            "code_generation": {
                "prompt": "Returns newly written code.",
                "hooks": [HookLabel.LLM_OUTPUT],
                "handler": withhold,
            }
        },
    )

    replaced = await runtime.call(
        "protect", operation(kind, "def f(): ..."), text="write it", hook=HookLabel.USER_INPUT, output=str
    )

    assert replaced == "withheld" and texts == ["def f(): ..."]
    assert "outcomes" not in runtime.payloads[0]
    assert runtime.payloads[1]["hook"] == "llm_output"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("misuse", "message"),
    [
        (lambda call_next: (call_next(), call_next()), "more than once"),
        (lambda call_next: call_next({"text": "rewritten"}), "takes no overrides"),
        (lambda call_next: call_next(text="rewritten"), "takes no overrides"),
    ],
)
async def test_call_next_takes_no_overrides_and_runs_once(kind, misuse, message):
    def handler(_ctx: Any, call_next: Any) -> Any:
        if kind == "sync":
            return misuse(call_next)

        async def run() -> Any:
            returned = misuse(call_next)
            for awaitable in returned if isinstance(returned, tuple) else (returned,):
                await awaitable

        return run()

    runtime = connect(
        kind, [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": handler}}
    )

    with pytest.raises(FirewallMiddlewareError, match=message):
        await runtime.call("protect", operation(kind), text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_that_continues_and_returns_nothing_still_continues(kind):
    def audit(_ctx: Any, call_next: Any) -> None:
        call_next()

    async def audit_async(_ctx: Any, call_next: Any) -> None:
        await call_next()

    runtime = connect(
        kind,
        [triggered("scraping")],
        outcomes={
            "scraping": {"prompt": SCRAPING, "handler": audit if kind == "sync" else audit_async}
        },
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"


def test_an_async_handler_on_the_synchronous_client_is_refused():
    async def handler(_ctx: Any, call_next: Any) -> Any:
        return await call_next()

    runtime = connect(
        "sync", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": handler}}
    )

    with pytest.raises(FirewallMiddlewareError, match="asynchronous"):
        runtime.client.protect(lambda: "done", text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["warn", "shadow"])
async def test_handlers_do_not_run_in_warn_or_shadow(kind, mode):
    seen: list[str] = []
    runtime = connect(
        kind,
        [triggered("scraping")],
        mode=mode,
        outcomes={"scraping": {"prompt": SCRAPING, "handler": continuing(kind, seen)}},
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"
    await runtime.call("flush")

    assert seen == [] and len(runtime.payloads) == 1


@pytest.mark.parametrize("client", [Firewall, AsyncFirewall])
def test_a_remembered_verdict_is_keyed_by_the_rules_its_check_is_enforced_under(client):
    def firewall(**options: Any) -> Any:
        return client(api_key="sk", api_url="https://api.test.invalid", **options)

    on_tool_calls = {"scraping": {"prompt": SCRAPING, "hooks": [HookLabel.TOOL_CALL]}}
    plain = firewall(outcomes={"scraping": SCRAPING})._outcomes_hash("user_input")

    assert firewall()._outcomes_hash("user_input") is None
    assert len(plain) == 64
    assert firewall(outcomes={"scraping": "Any harvesting."})._outcomes_hash("user_input") != plain
    assert firewall()._outcomes_hash("tool_call", on_tool_calls) == plain
    assert firewall()._outcomes_hash("user_input", on_tool_calls) is None
    handled = {"scraping": {"prompt": SCRAPING, "handler": lambda ctx, call_next: call_next()}}
    assert firewall()._outcomes_hash("user_input", handled) != plain
    assert firewall()._outcomes_hash("user_input", handled) == firewall()._outcomes_hash("user_input", handled)
    other = {"scraping": {"prompt": SCRAPING, "handler": lambda ctx, call_next: call_next()}}
    assert firewall()._outcomes_hash("user_input", other) != firewall()._outcomes_hash("user_input", handled)
    discarded = {
        firewall()._outcomes_hash(
            "user_input", {"scraping": {"prompt": SCRAPING, "handler": lambda ctx, call_next, value=value: value}}
        )
        for value in range(5)
    }
    assert len(discarded) == 5

    @dataclass
    class Approver:
        approvals: list[str]

        def __call__(self, ctx: Any, call_next: Any) -> Any:
            return call_next()

    unhashable = {"scraping": {"prompt": SCRAPING, "handler": Approver([])}}
    assert firewall()._outcomes_hash("user_input", unhashable) == firewall()._outcomes_hash("user_input", unhashable)
    replaced = {
        firewall()._outcomes_hash("user_input", {"scraping": {"prompt": SCRAPING, "handler": Approver([])}})
        for _ in range(5)
    }
    assert len(replaced) == 5

    class Slotted:
        __slots__ = ()

        def __call__(self, ctx: Any, call_next: Any) -> Any:
            return call_next()

    slotted = {"scraping": {"prompt": SCRAPING, "handler": Slotted()}}
    assert firewall()._outcomes_hash("user_input", slotted) == firewall()._outcomes_hash("user_input", slotted)

    @dataclass(frozen=True)
    class Holding:
        approvals: list[str]

        def __call__(self, ctx: Any, call_next: Any) -> Any:
            return call_next()

    holding = {"scraping": {"prompt": SCRAPING, "handler": Holding([])}}
    assert firewall()._outcomes_hash("user_input", holding) == firewall()._outcomes_hash("user_input", holding)


def test_handlers_are_told_apart_by_identity_and_a_bound_method_by_its_object_and_function():
    class Equal:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, Equal)

        def __hash__(self) -> int:
            return 0

        def __call__(self, ctx: Any, call_next: Any) -> Any:
            return call_next()

    class Reviewer:
        def review(self, ctx: Any, call_next: Any) -> Any:
            return call_next()

    first, second = Equal(), Equal()
    reviewer, other = Reviewer(), Reviewer()

    ids = [_handler_id(first), _handler_id(second), _handler_id(first), _handler_id(second)]
    assert first == second and ids[0] == ids[2] != ids[1] == ids[3]
    assert reviewer.review is not reviewer.review
    assert _handler_id(reviewer.review) == _handler_id(reviewer.review) != _handler_id(other.review)
    assert _handler_id(first) == _handler_id(first)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_later_layer_cannot_drop_the_prompt_of_a_custom_outcome(kind):
    handler = continuing(kind, [])
    runtime = connect(kind, [], outcomes={"scraping": SCRAPING, "prompt_attack": {"handler": handler}})

    with pytest.raises(ValueError, match="custom outcome scraping needs a prompt; an earlier layer"):
        await runtime.call("protect", operation(kind), text="event", outcomes={"scraping": {"handler": handler}})
    with pytest.raises(ValueError, match="an earlier layer declares it with one"):
        merge_outcomes({"scraping": SCRAPING}, {"scraping": {"hooks": ["tool_call"], "prompt": SCRAPING}}, {"scraping": {"handler": handler}})

    replaced = merge_outcomes(
        {"scraping": SCRAPING, "prompt_attack": {"handler": handler}}, {"prompt_attack": "Attempts to override instructions."}
    )
    assert replaced["prompt_attack"].prompt == "Attempts to override instructions."
    assert runtime.payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_classify_batch_is_deprecated_and_refuses_custom_outcomes(kind):
    custom = connect(kind, [(200, results(decision()))], outcomes={"scraping": SCRAPING})
    with (
        pytest.warns(DeprecationWarning, match="send one classify\\(\\) per input"),
        pytest.raises(OutcomesCompatibilityError, match="cannot send custom outcomes"),
    ):
        await custom.call("classify_batch", ["event"])
    assert custom.payloads == []

    built_in = connect(
        kind, [(200, results(decision()))], outcomes={"secret_exposure": {"handler": lambda c, n: n()}}
    )
    with pytest.warns(DeprecationWarning):
        await built_in.call("classify_batch", ["event"])
    assert "outcomes" not in built_in.payloads[0]


@pytest.mark.parametrize(
    "hooks", ["tool_call", ["tool_cal"], [], ["on_tool_start"], 5, {"tool_call": 1}, [["tool_call"]]]
)
def test_hooks_that_would_never_match_are_refused(hooks):
    with pytest.raises(ValueError, match="must be a non-empty list of hook labels"):
        Firewall(
            api_key="sk",
            api_url="https://api.test.invalid",
            outcomes={"scraping": {"prompt": SCRAPING, "hooks": hooks}},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_that_swallows_a_later_block_and_returns_nothing_still_blocks(kind):
    def swallow(_ctx: Any, call_next: Any) -> Any:
        try:
            return call_next()
        except FirewallBlockedException:
            return None

    async def swallow_async(_ctx: Any, call_next: Any) -> Any:
        try:
            return await call_next()
        except FirewallBlockedException:
            return None

    runtime = connect(
        kind,
        [triggered("scraping", "refund_fraud")],
        outcomes={
            "scraping": {
                "prompt": SCRAPING,
                "handler": swallow if kind == "sync" else swallow_async,
            },
            "refund_fraud": "Fabricated refund claims.",
        },
    )

    with pytest.raises(FirewallBlockedException):
        await runtime.call("protect", operation(kind), text="event")


def test_a_continuing_handler_is_not_called_asynchronous_when_the_operation_returns_an_awaitable():
    async def later() -> str:
        return "done"

    runtime = connect(
        "sync",
        [triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": lambda _ctx, call_next: call_next()}},
    )

    pending = runtime.client.protect(later, text="event")

    assert asyncio.run(pending) == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_result_a_handler_returned_after_joining_the_operation_gets_the_output_check(kind):
    def tag(_ctx: Any, call_next: Any) -> Any:
        return f"[tagged] {call_next()}"

    async def tag_async(_ctx: Any, call_next: Any) -> Any:
        return f"[tagged] {await call_next()}"

    runtime = connect(
        kind,
        [triggered("scraping"), triggered("secret_exposure")],
        outcomes={
            "scraping": {
                "prompt": SCRAPING,
                "hooks": [HookLabel.USER_INPUT],
                "handler": tag if kind == "sync" else tag_async,
            }
        },
    )

    with pytest.raises(FirewallBlockedException):
        await runtime.call(
            "protect",
            operation(kind, "raw secret"),
            text="event",
            hook="user_input",
            output=lambda result: result.upper(),
        )

    assert [payload["text"] for payload in runtime.payloads] == ["event", "[TAGGED] RAW SECRET"]


@pytest.mark.asyncio
async def test_a_continuation_started_but_not_awaited_still_decides_the_result():
    async def detach(_ctx: Any, call_next: Any) -> None:
        asyncio.ensure_future(call_next())
        await asyncio.sleep(0)

    runtime = connect(
        "async",
        [triggered("scraping", "refund_fraud")],
        outcomes={
            "scraping": {"prompt": SCRAPING, "handler": detach},
            "refund_fraud": "Fabricated refund claims.",
        },
    )

    with pytest.raises(FirewallBlockedException):
        await runtime.client.protect(operation("async"), text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_outcomes_the_deployment_refuses_are_an_error_and_other_422s_are_not(kind):
    for detail in [
        "outcomes cannot be combined with texts",
        "outcomes exceed 16 rules",
        'outcome slug "Bad" must match ^[a-z][a-z0-9_]{0,63}$',
        'outcome slug "x" is reserved',
        'outcome "x" must have a non-blank prompt',
        'outcome "x" prompt exceeds 500 characters',
        'outcome "x" prompt must be one line without control characters',
        "custom outcomes are not supported by this deployment's decision model",
        "this tenant is not entitled to per-request custom outcomes",
        "this tenant does not accept request outcomes",
        'outcome slug "x" was refused by prompt screening',
        'outcome slug "x" prompt was refused by prompt screening',
        "custom outcomes cannot be screened for this tenant",
        'outcome slug "x" is already defined by the tenant\'s default outcomes',
        'outcome slug "x" collides with the tenant\'s active legacy outcomes',
        "default and request outcomes together exceed 16 rules",
        "outcome options need up to 1100 tokens; this tenant's window allows 1024",
        "outcome options take 1100 tokens; at most 1024 are allowed",
        "custom outcomes need an authenticated organization or API key",
        "Outcomes exceed 16 rules",
        [{"loc": ["body", "outcomes", "scraping"], "msg": "too long"}],
    ]:
        refused = connect(kind, [(422, {"detail": detail})], outcomes={"scraping": SCRAPING})
        with pytest.raises(OutcomesCompatibilityError, match="refused the request"):
            await refused.call("classify", "event")

    echoed = '{"detail": [{"loc": ["body", "text"], "input": {"outcomes": {"scraping": "x"}}}]}'
    for outcomes, body in [
        (None, '{"detail": "text is required"}'),
        (None, '{"detail": "outcomes exceed 16 rules"}'),
        ({"scraping": SCRAPING}, '{"detail": "text is required"}'),
        ({"scraping": SCRAPING}, '{"detail": "primary_outcome threshold misconfigured"}'),
        ({"scraping": SCRAPING}, '{"detail": "metadata.outcome_hint must be a string"}'),
        ({"scraping": SCRAPING}, '{"detail": "outcome_hint is invalid"}'),
        ({"scraping": SCRAPING}, '{"detail": "the custom_outcomes flag is invalid"}'),
        ({"scraping": SCRAPING}, echoed),
        ({"scraping": SCRAPING}, "outcome service unavailable"),
    ]:
        unrelated = connect(kind, [(422, body)], outcomes=outcomes)
        with pytest.raises(SilmarilApiError):
            await unrelated.call("classify", "event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("reply", [CLEAN, (200, results())], ids=["valid", "empty"])
async def test_valid_outcomes_still_require_review_acknowledgement(kind, reply):
    runtime = connect(kind, [reply], review="deep", outcomes={"scraping": SCRAPING})
    with pytest.raises(ReviewCompatibilityError):
        await runtime.call("classify", "event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("review", [None, "deep"])
@pytest.mark.parametrize("fields", [{}, {"outcomes": "scraping"}], ids=["missing", "wrong_type"])
async def test_flush_raises_once_when_a_background_checks_outcomes_were_not_evaluated_while_it_waited(kind, review, fields):
    released = threading.Event()

    def answer(_payload: dict[str, Any]) -> tuple[int, Any]:
        if kind == "sync":
            released.wait(5)
        return 200, results(decision(**fields))

    runtime = connect(kind, [], answer=answer, mode="warn", review=review, outcomes={"scraping": SCRAPING})

    assert await runtime.call("protect", operation(kind), text="event", hook="user_input") == "done"
    if kind == "sync":
        with ThreadPoolExecutor(1) as flusher:
            flushed = flusher.submit(runtime.client.flush)
            waiting_for(lambda: len(runtime.client._pending.unevaluated._waiters) == 1)
            released.set()
            with pytest.raises(OutcomesCompatibilityError):
                flushed.result(5)
    else:
        with pytest.raises(OutcomesCompatibilityError):
            await runtime.client.flush()
    await runtime.call("flush")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_flush_that_starts_after_a_background_check_failed_does_not_raise_its_error(kind):
    runtime = connect(kind, [(200, results(decision()))], mode="warn", outcomes={"scraping": SCRAPING})

    assert await runtime.call("protect", operation(kind), text="event", hook="user_input") == "done"
    if kind == "sync":
        waiting_for(lambda: not runtime.client._pending._outstanding)
    else:
        await asyncio.wait_for(asyncio.gather(*runtime.client._pending._outstanding), 5)

    await runtime.call("flush")


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["replaces", "raises"])
async def test_a_handler_that_decides_the_call_stops_the_outcomes_it_started(ending):
    later = {"started": False, "cancelled": False}

    async def decide(_ctx: Any, call_next: Any) -> Any:
        call_next()
        await asyncio.sleep(0)
        if ending == "raises":
            raise PermissionError("refused")
        return "replaced"

    async def wait_for_approval(_ctx: Any, call_next: Any) -> Any:
        later["started"] = True
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            later["cancelled"] = True
            raise
        return await call_next()

    runtime = connect(
        "async",
        [triggered("scraping", "refund_fraud")],
        outcomes={
            "scraping": {"prompt": SCRAPING, "handler": decide},
            "refund_fraud": {"prompt": "Fabricated refund claims.", "handler": wait_for_approval},
        },
    )

    if ending == "raises":
        with pytest.raises(PermissionError):
            await runtime.client.protect(operation("async"), text="event")
    else:
        assert await runtime.client.protect(operation("async"), text="event") == "replaced"
    assert later == {"started": True, "cancelled": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_that_returns_nothing_without_call_next_keeps_the_block(kind):
    audited: list[str] = []

    def audit(ctx: Any, _call_next: Any) -> None:
        audited.append(ctx.outcome)

    async def audit_async(ctx: Any, call_next: Any) -> None:
        audit(ctx, call_next)

    ran: list[Any] = []
    runtime = connect(
        kind,
        [triggered("scraping")],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": audit if kind == "sync" else audit_async}},
    )

    with pytest.raises(FirewallBlockedException):
        await runtime.call("protect", operation(kind, ran=ran), text="event")
    assert audited == ["scraping"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_call_next_after_its_handler_returned_is_refused(kind):
    kept: list[Any] = []

    def keep(_ctx: Any, call_next: Any) -> None:
        kept.append(call_next)

    runtime = connect(kind, [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": keep}})

    with pytest.raises(FirewallBlockedException):
        await runtime.call("protect", operation(kind), text="event")
    with pytest.raises(FirewallMiddlewareError, match="after it returned"):
        kept[0]()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("status", "body"),
    [(403, {"message": "Missing Authentication Token"}), (404, {"detail": "unserved"}), (405, "unserved")],
)
async def test_outcomes_a_deployment_does_not_serve_are_an_error_without_a_version_1_call(kind, status, body):
    runtime = connect(kind, [(status, body), CLEAN], outcomes={"scraping": SCRAPING})

    with pytest.raises(OutcomesCompatibilityError, match=f"version 2 of the classify API answered HTTP {status}") as raised:
        await runtime.call("classify", "event")
    assert isinstance(raised.value.__cause__, SilmarilApiError)
    assert raised.value.__cause__.status == status
    assert (await runtime.call("classify", "event")).action == "allow"

    assert runtime.urls == [V2_URL, V2_URL]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "body", [{"message": "Forbidden"}, {"message": "Missing Authentication Token "}, "Forbidden", ""]
)
async def test_a_403_that_is_not_the_gateways_missing_route_answer_is_an_api_error(kind, body):
    runtime = connect(kind, [(403, body), CLEAN], outcomes={"scraping": SCRAPING})

    with pytest.raises(SilmarilApiError) as raised:
        await runtime.call("classify", "event")
    assert raised.value.status == 403
    assert (await runtime.call("classify", "event")).action == "allow"

    assert runtime.urls == [V2_URL, V2_URL]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_primary_outcome_left_out_of_the_list_still_blocks_before_any_handler(kind):
    seen: list[str] = []
    runtime = connect(
        kind,
        [(200, results(model_block(outcome="secret_exposure", outcomes=["refund_fraud"])))],
        outcomes={"refund_fraud": {"prompt": "Fabricated refund claims.", "handler": continuing(kind, seen)}},
    )

    with pytest.raises(FirewallBlockedException) as raised:
        await runtime.call("protect", operation(kind), text="event", hook="user_input")

    assert raised.value.result.outcome == "secret_exposure"
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", ["classify", "protect"])
async def test_a_call_without_a_hook_is_refused_while_a_rule_is_limited_to_hooks(kind, method):
    limited = connect(kind, [CLEAN], outcomes={"scraping": SCRAPING, "bulk_export": {"prompt": EXPORT, "hooks": ["tool_call"]}})
    arguments = (operation(kind),) if method == "protect" else ()

    with pytest.raises(ValueError, match='custom outcome "bulk_export" is limited to hooks; pass a hook'):
        await limited.call(method, *arguments, text="event")
    assert limited.payloads == []

    await limited.call(method, *arguments, text="event", hook="user_input")
    assert limited.payloads[0]["outcomes"] == {"scraping": SCRAPING}

    unlimited = connect(kind, [CLEAN], outcomes={"scraping": SCRAPING})
    await unlimited.call(method, *arguments, text="event")
    assert unlimited.payloads[0]["outcomes"] == {"scraping": SCRAPING} and "hook" not in unlimited.payloads[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_hook_limited_rule_without_a_prompt_is_not_applied_on_a_call_without_a_hook(kind):
    seen: list[str] = []
    rules = {"scraping": SCRAPING, "secret_exposure": {"hooks": ["tool_call"], "handler": continuing(kind, seen)}}
    runtime = connect(kind, [triggered("secret_exposure"), triggered("secret_exposure")], outcomes=rules)

    with pytest.raises(FirewallBlockedException):
        await runtime.call("protect", operation(kind), text="event")
    assert seen == [] and runtime.payloads[0]["outcomes"] == {"scraping": SCRAPING}

    assert await runtime.call("protect", operation(kind), text="event", hook="tool_call") == "done"
    assert seen == ["secret_exposure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_plain_request_still_falls_back_while_outcomes_requests_still_try_version_2(kind):
    runtime = connect(kind, [(404, {"detail": "Not Found"}), (200, v1()), (200, v1()), CLEAN])

    assert (await runtime.call("classify", "event")).action == "allow"
    assert (await runtime.call("classify", "event")).action == "allow"
    assert (await runtime.call("classify", "event", outcomes={"scraping": SCRAPING})).action == "allow"

    assert runtime.urls == [V2_URL, V1_URL, V1_URL, V2_URL]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_version_1_primary_outcome_that_is_not_text_is_dropped(kind):
    runtime = connect(
        kind,
        [(404, {"detail": "Not Found"}), (200, v1("MALICIOUS", outcome_scores={"x": 1}, primary_outcome=7))],
    )

    with pytest.raises(FirewallBlockedException) as raised:
        await runtime.call("classify", "event")

    result = raised.value.result
    assert (result.action, result.outcome, result.outcomes) == ("block", None, None)


def test_every_concurrent_flush_sees_a_background_compatibility_error():
    released = threading.Event()

    def answer(_payload: dict[str, Any]) -> tuple[int, Any]:
        released.wait(5)
        return 200, results(decision())

    runtime = connect("sync", [], answer=answer, mode="shadow", outcomes={"scraping": SCRAPING})
    assert runtime.client.protect(lambda: "answer", text="prompt", hook="user_input") == "answer"
    raised: list[BaseException | None] = []

    def flush() -> None:
        try:
            runtime.client.flush()
        except BaseException as error:
            raised.append(error)
        else:
            raised.append(None)

    waiters = [threading.Thread(target=flush) for _ in range(2)]
    for waiter in waiters:
        waiter.start()
    waiting_for(lambda: len(runtime.client._pending.unevaluated._waiters) == 2)
    released.set()
    for waiter in waiters:
        waiter.join(5)

    assert [type(error) for error in raised] == [OutcomesCompatibilityError, OutcomesCompatibilityError]
    runtime.client.flush()


@pytest.mark.asyncio
async def test_every_concurrent_async_flush_sees_a_background_compatibility_error():
    runtime = connect("async", [(200, results(decision()))], mode="shadow", outcomes={"scraping": SCRAPING})

    async def answer() -> str:
        return "answer"

    assert await runtime.client.protect(answer, text="prompt", hook="user_input") == "answer"
    raised = await asyncio.gather(runtime.client.flush(), runtime.client.flush(), return_exceptions=True)

    assert [type(error) for error in raised] == [OutcomesCompatibilityError, OutcomesCompatibilityError]
    await runtime.client.flush()


def test_a_prompt_that_is_not_valid_unicode_is_refused():
    with pytest.raises(ValueError, match="not valid Unicode text"):
        Firewall(api_key="sk", api_url="https://api.test.invalid", outcomes={"scraping": "Truncated \ud83d"})


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_the_rules_are_kept_whatever_later_happens_to_the_callers_objects(kind):
    rule: dict[str, Any] = {"prompt": SCRAPING, "hooks": [HookLabel.USER_INPUT]}
    outcomes: dict[str, Any] = {"scraping": rule}
    runtime = connect(kind, [CLEAN, CLEAN], outcomes=outcomes)
    outcomes["Bad"] = "y"
    rule["prompt"] = "Changed."
    rule["hooks"].append(HookLabel.TOOL_CALL)

    await runtime.call("classify", "event", hook=HookLabel.USER_INPUT)
    await runtime.call("classify", "event", hook=HookLabel.TOOL_CALL)

    assert [payload.get("outcomes") for payload in runtime.payloads] == [{"scraping": SCRAPING}, None]


@pytest.mark.asyncio
async def test_an_async_handler_that_returns_call_next_without_awaiting_it_continues():
    async def forward(_ctx: Any, call_next: Any) -> Any:
        return call_next()

    runtime = connect("async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": forward}})

    assert await runtime.call("protect", operation("async", "answer"), text="event") == "answer"


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error:coroutine .* was never awaited:RuntimeWarning")
async def test_a_continuation_that_could_not_start_fails_with_its_own_error():
    async def off_the_loop(_ctx: Any, call_next: Any) -> Any:
        try:
            await asyncio.to_thread(call_next)
        except RuntimeError:
            return None

    runtime = connect("async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": off_the_loop}})

    with pytest.raises(RuntimeError, match="event loop"):
        await runtime.call("protect", operation("async", "answer"), text="event")


def test_outcomes_that_are_not_a_mapping_are_refused():
    with pytest.raises(ValueError, match="must be a mapping of slug to rule"):
        Firewall(api_key="sk", api_url="https://api.test.invalid", outcomes=[("scraping", SCRAPING)])


def _not_evaluated() -> Future[Any]:
    failed: Future[Any] = Future()
    failed.set_exception(OutcomesCompatibilityError("not evaluated"))
    return failed


def test_an_error_reaches_only_the_flushes_waiting_when_it_happened():
    unevaluated = _Unevaluated()
    unevaluated.report(_not_evaluated())
    with unevaluated.flushing():
        pass

    first, second = unevaluated.flushing(), unevaluated.flushing()
    first.__enter__()
    second.__enter__()
    unevaluated.report(_not_evaluated())
    with unevaluated.flushing():
        pass
    with pytest.raises(OutcomesCompatibilityError):
        second.__exit__(None, None, None)
    with pytest.raises(OutcomesCompatibilityError):
        first.__exit__(None, None, None)

    with unevaluated.flushing():
        pass


def test_a_flush_that_does_not_complete_discards_its_error():
    unevaluated = _Unevaluated()

    with pytest.raises(KeyboardInterrupt), unevaluated.flushing():
        unevaluated.report(_not_evaluated())
        raise KeyboardInterrupt
    with unevaluated.flushing():
        pass


def test_a_decision_that_cannot_be_scheduled_fails_instead_of_waiting_forever():
    pending = PendingVerdicts(1, 1)
    pending._deciders.shutdown()
    classified: Future[str] = Future()
    decided = pending.then(classified, lambda verdict: verdict, lambda _verdict: True)
    classified.set_result("verdict")

    with pytest.raises(RuntimeError, match="cannot schedule new futures"):
        decided.result(1)


def test_a_verdict_no_handler_decides_is_decided_where_it_arrives_and_any_other_on_the_queues_workers():
    pending = PendingVerdicts(1, 1)
    threads: list[Any] = []
    for handled in (False, True):
        classified: Future[str] = Future()
        decided = pending.then(
            classified, lambda _verdict: threads.append(threading.current_thread()), lambda _verdict, h=handled: h
        )
        classified.set_result("verdict")
        decided.result(1)

    assert threads[0] is threading.current_thread()
    assert threads[1].name.startswith("silmaril-outcome") and not threads[1].daemon


def test_a_handler_that_waits_on_another_handled_decision_does_not_deadlock(monkeypatch):
    monkeypatch.setattr(_pending, "MAX_OUTCOME_THREADS", 2)
    pending = PendingVerdicts(1, 1)
    inner_classified: Future[str] = Future()
    threads: list[str] = []

    def outer(_verdict: str) -> str:
        def inner_decision(verdict: str) -> str:
            threads.append(threading.current_thread().name)
            return verdict

        inner = pending.then(inner_classified, inner_decision, lambda _verdict: True)
        inner_classified.set_result("inner")
        return inner.result(5)

    outer_classified: Future[str] = Future()
    decided = pending.then(outer_classified, outer, lambda _verdict: True)
    outer_classified.set_result("outer")

    assert decided.result(10) == "inner"
    assert threads == ["silmaril-outcome-nested"]


def test_a_check_a_handler_starts_fails_rather_than_grows_threads_when_every_outcome_thread_is_busy(monkeypatch):
    monkeypatch.setattr(_pending, "MAX_OUTCOME_THREADS", 1)
    pending = PendingVerdicts(1, 1)
    inner_classified: Future[str] = Future()

    def outer(_verdict: str) -> str:
        inner = pending.then(inner_classified, lambda verdict: verdict, lambda _verdict: True)
        inner_classified.set_result("inner")
        return inner.result(5)

    outer_classified: Future[str] = Future()
    decided = pending.then(outer_classified, outer, lambda _verdict: True)
    outer_classified.set_result("outer")

    with pytest.raises(FirewallMiddlewareError, match="1 outcome handlers are already running"):
        decided.result(10)
    assert pending._capacity.acquire(blocking=False)


def test_a_cancelled_decision_takes_no_outcome_thread(monkeypatch):
    pending = PendingVerdicts(1, 1)
    scheduled: list[Any] = []
    monkeypatch.setattr(pending, "_on_pool", lambda *started: scheduled.append(started))
    classified: Future[str] = Future()
    decided = pending.then(classified, lambda verdict: verdict, lambda _verdict: True)

    assert decided.cancel()
    classified.set_result("verdict")
    assert scheduled == []


def test_a_decision_held_on_a_closed_event_loop_does_not_hang_flush():
    pending = PendingVerdicts(1, 1)
    loop = asyncio.new_event_loop()
    stalled = loop.create_future()

    async def holding() -> None:
        pending.hold(stalled)

    loop.run_until_complete(holding())
    loop.close()

    drained = threading.Thread(target=pending.drain, daemon=True)
    drained.start()
    drained.join(5)
    assert not drained.is_alive()


def test_cancelling_a_decision_lets_its_queued_classification_finish():
    pending = PendingVerdicts(1, 1)
    release = threading.Event()
    reported: list[str] = []

    def classify() -> str:
        release.wait(5)
        reported.append("on_classify")
        return "verdict"

    blocker = pending.submit(lambda: release.wait(5))
    classified = pending.submit(classify)
    decided = pending.then(classified, lambda verdict: verdict, lambda _verdict: True)

    assert decided.cancel()
    release.set()
    blocker.result(5)
    assert classified.result(5) == "verdict" and reported == ["on_classify"]
    pending.drain()


def test_handlers_of_queued_checks_share_a_bounded_pool_that_flush_waits_for():
    assert PendingVerdicts(1, 1)._deciders._max_workers == MAX_OUTCOME_THREADS == 2048

    pending = PendingVerdicts(1, 2)
    release = threading.Event()
    lock = threading.Lock()
    running: list[int] = []
    peak: list[int] = []

    def decide(_verdict: str) -> str:
        with lock:
            running.append(1)
            peak.append(len(running))
        release.wait(5)
        with lock:
            running.pop()
        return "decided"

    decisions = []
    for _ in range(3):
        classified: Future[str] = Future()
        decisions.append(pending.then(classified, decide, lambda _verdict: True))
        classified.set_result("verdict")
    drained = threading.Thread(target=pending.drain)
    drained.start()
    time.sleep(0.2)

    assert max(peak) == 3 and drained.is_alive()
    release.set()
    drained.join(5)
    assert not drained.is_alive()
    assert [decision.result(1) for decision in decisions] == ["decided"] * 3


@pytest.mark.asyncio
async def test_an_async_drain_waits_for_tracked_handlers_and_a_handler_can_flush():
    pending = AsyncPendingVerdicts(1, 2)
    release = asyncio.Event()
    finished: list[bool] = []
    classified = asyncio.get_running_loop().create_future()
    classified.set_result(None)

    async def handler() -> None:
        await release.wait()
        finished.append(True)

    tracked = pending.track(handler(), classified)
    drained = asyncio.ensure_future(pending.drain())
    await asyncio.sleep(0.05)
    assert not drained.done()
    release.set()
    await asyncio.wait_for(drained, 5)
    assert finished == [True] and tracked.done()

    async def flushing() -> str:
        await pending.drain(asyncio.current_task())
        return "flushed"

    assert await asyncio.wait_for(pending.track(flushing(), classified), 5) == "flushed"


def test_a_check_a_handler_starts_on_another_thread_does_not_deadlock():
    pending = PendingVerdicts(1, 1)
    inner_classified: Future[str] = Future()

    def inner_check() -> str:
        inner = pending.then(inner_classified, lambda verdict: verdict, lambda _verdict: True)
        inner_classified.set_result("inner")
        return inner.result(5)

    def outer(_verdict: str) -> str:
        with ThreadPoolExecutor(1) as handoff:
            return handoff.submit(inner_check).result(10)

    outer_classified: Future[str] = Future()
    decided = pending.then(outer_classified, outer, lambda _verdict: True)
    outer_classified.set_result("outer")

    assert decided.result(15) == "inner"


def test_a_check_whose_handlers_find_every_outcome_worker_busy_fails_instead_of_waiting(monkeypatch):
    monkeypatch.setattr(_pending, "MAX_OUTCOME_THREADS", 1)
    pending = PendingVerdicts(1, 1)
    release = threading.Event()

    def blocked_handler(_verdict: str) -> str:
        release.wait(5)
        return "first"

    first_classified: Future[str] = Future()
    first = pending.then(first_classified, blocked_handler, lambda _verdict: True)
    first_classified.set_result("verdict")
    second_classified: Future[str] = Future()
    second = pending.then(second_classified, lambda verdict: verdict, lambda _verdict: True)
    second_classified.set_result("verdict")

    with pytest.raises(FirewallMiddlewareError, match="1 outcome handlers are already running"):
        second.result(5)
    release.set()
    assert first.result(5) == "first"
    third_classified: Future[str] = Future()
    third = pending.then(third_classified, lambda verdict: verdict, lambda _verdict: True)
    third_classified.set_result("third")
    assert third.result(5) == "third"


def test_a_check_handed_to_another_thread_fails_rather_than_waits_when_the_pool_is_full(monkeypatch):
    monkeypatch.setattr(_pending, "MAX_OUTCOME_THREADS", 1)
    pending = PendingVerdicts(1, 1)
    inner_classified: Future[str] = Future()

    def inner_check() -> str:
        inner = pending.then(inner_classified, lambda verdict: verdict, lambda _verdict: True)
        inner_classified.set_result("inner")
        return inner.result(5)

    def outer(_verdict: str) -> str:
        with ThreadPoolExecutor(1) as handoff:
            return handoff.submit(inner_check).result(10)

    outer_classified: Future[str] = Future()
    decided = pending.then(outer_classified, outer, lambda _verdict: True)
    outer_classified.set_result("outer")

    with pytest.raises(FirewallMiddlewareError, match="already running"):
        decided.result(15)


def test_a_flush_a_handler_hands_to_a_thread_waits_for_other_work_but_not_for_its_own_decision():
    pending = PendingVerdicts(1, 1)
    other = threading.Event()
    pending.submit(lambda: other.wait(5))
    waited: list[bool] = []

    def decide(_verdict: str) -> str:
        context = copy_context()
        with ThreadPoolExecutor(1) as handoff:
            flushed = handoff.submit(context.run, pending.drain)
            time.sleep(0.05)
            waited.append(not flushed.done())
            other.set()
            flushed.result(5)
        return "decided"

    classified: Future[str] = Future()
    decided = pending.then(classified, decide, lambda _verdict: True)
    classified.set_result("verdict")

    assert decided.result(10) == "decided" and waited == [True]


def test_a_flush_inside_a_nested_handler_skips_every_decision_it_is_part_of():
    pending = PendingVerdicts(1, 1)
    inner_classified: Future[str] = Future()

    def inner(_verdict: str) -> str:
        context = copy_context()
        with ThreadPoolExecutor(1) as handoff:
            handoff.submit(context.run, pending.drain).result(5)
        return "inner"

    def outer(_verdict: str) -> str:
        decision = pending.then(inner_classified, inner, lambda _verdict: True)
        inner_classified.set_result("verdict")
        return decision.result(10)

    outer_classified: Future[str] = Future()
    decided = pending.then(outer_classified, outer, lambda _verdict: True)
    outer_classified.set_result("verdict")

    assert decided.result(15) == "inner"


def test_a_handler_cannot_flush_the_queue_it_runs_on():
    pending = PendingVerdicts(1, 2)
    classified: Future[str] = Future()
    decided = pending.then(classified, lambda _verdict: pending.drain(), lambda _verdict: True)
    classified.set_result("verdict")

    with pytest.raises(RuntimeError, match="flush"):
        decided.result(5)


def test_abandoning_a_scope_stops_its_pending_decisions():
    deferred = Deferred()
    waiting: Future[str] = Future()
    done: Future[str] = Future()
    done.set_result("verdict")
    deferred.add("run", waiting)
    deferred.add("run", done)

    deferred.abandon("run")

    assert waiting.cancelled() and done.result() == "verdict"
    assert deferred.pending("run") == []


@pytest.mark.asyncio
async def test_a_run_that_outlives_the_decision_it_started_in_joins_every_check_its_handlers_deferred():
    deferred = Deferred()
    pending = AsyncPendingVerdicts(1, 1)
    classified = asyncio.get_running_loop().create_future()
    classified.set_result(None)
    inner_check = asyncio.get_running_loop().create_future()
    inner_check.set_result(None)

    async def handler() -> None:
        deferred.add("run", inner_check)

    async def run() -> tuple[Any, list[Any]]:
        await outer
        decided = pending.track(handler(), classified)
        deferred.add("run", decided)
        await decided
        return decided, deferred.joined("run")

    async def outer_handler() -> asyncio.Task[tuple[Any, list[Any]]]:
        return asyncio.ensure_future(run())

    outer = pending.track(outer_handler(), classified)
    decided, joined = await asyncio.wait_for(await outer, 5)

    assert joined == [decided, inner_check]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_batch_reads_one_shot_hooks_once(kind):
    runtime = connect(kind, [(200, results(decision(), decision()))])

    batch = await runtime.call("classify_batch", ["a", "b"], hooks=(hook for hook in ["user_input", "tool_call"]))

    assert [result.action for result in batch] == ["allow", "allow"]
    assert runtime.payloads[0]["hooks"] == ["user_input", "tool_call"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_batch_is_refused_only_when_an_items_hook_would_send_custom_outcomes(kind):
    runtime = connect(
        kind,
        [(200, results(decision()))],
        outcomes={"bulk_export": {"prompt": EXPORT, "hooks": [HookLabel.TOOL_CALL]}},
    )

    with pytest.warns(DeprecationWarning):
        await runtime.call("classify_batch", ["hello"], hooks=["user_input"])
    with pytest.warns(DeprecationWarning), pytest.raises(OutcomesCompatibilityError):
        await runtime.call("classify_batch", ["export everyone"], hooks=["tool_call"])
    with pytest.warns(DeprecationWarning), pytest.raises(OutcomesCompatibilityError):
        await runtime.call("classify_batch", ["export everyone"], hooks=(hook for hook in ["tool_call"]))
    for hooks in [None, ["user_input", None]]:
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="limited to hooks; pass a hook"):
            await runtime.call("classify_batch", ["hello", "again"][: len(hooks or [None])], hooks=hooks)

    assert len(runtime.payloads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_hooks_may_be_any_iterable_of_hook_labels_and_are_kept(kind):
    shared = deque([HookLabel.TOOL_CALL])
    runtime = connect(
        kind,
        [CLEAN, CLEAN, CLEAN],
        outcomes={
            "bulk_export": {"prompt": EXPORT, "hooks": shared},
            "scraping": {"prompt": SCRAPING, "hooks": iter([HookLabel.TOOL_CALL])},
        },
    )
    shared.append(HookLabel.USER_INPUT)

    await runtime.call("classify", "event", hook=HookLabel.TOOL_CALL)
    await runtime.call("classify", "event", hook=HookLabel.TOOL_CALL)
    await runtime.call("classify", "event", hook=HookLabel.USER_INPUT)

    assert [payload.get("outcomes") for payload in runtime.payloads] == [
        {"bulk_export": EXPORT, "scraping": SCRAPING},
        {"bulk_export": EXPORT, "scraping": SCRAPING},
        None,
    ]


def test_an_async_handler_whose_call_next_timed_out_keeps_the_block():
    async def impatient(_ctx: Any, call_next: Any) -> None:
        try:
            await asyncio.wait_for(call_next(), 0.01)
        except asyncio.TimeoutError:
            return None

    async def slow() -> str:
        await asyncio.sleep(1)
        return "late"

    async def call() -> Any:
        runtime = connect(
            "async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": impatient}}
        )
        return await runtime.client.protect(slow, text="event")

    with pytest.raises(FirewallBlockedException):
        asyncio.run(call())


def test_a_cancelled_caller_is_cancelled_even_when_a_handler_swallows_the_cancellation():
    async def call() -> Any:
        entered = asyncio.Event()

        async def swallowing(_ctx: Any, call_next: Any) -> None:
            entered.set()
            try:
                await call_next()
            except asyncio.CancelledError:
                return None

        async def slow() -> str:
            await asyncio.sleep(5)
            return "late"

        runtime = connect(
            "async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": swallowing}}
        )
        protected = asyncio.ensure_future(runtime.client.protect(slow, text="event"))
        await asyncio.wait_for(entered.wait(), 5)
        protected.cancel()
        return await protected

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(call())


@pytest.mark.parametrize("calls_next", [True, False])
def test_a_cancelled_caller_is_cancelled_even_when_a_handler_answers_with_a_replacement(calls_next):
    async def call() -> Any:
        entered = asyncio.Event()

        async def replacing(_ctx: Any, call_next: Any) -> str:
            entered.set()
            try:
                await (call_next() if calls_next else asyncio.sleep(5))
            except asyncio.CancelledError:
                pass
            return "fallback"

        async def slow() -> str:
            await asyncio.sleep(5)
            return "late"

        runtime = connect(
            "async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": replacing}}
        )
        protected = asyncio.ensure_future(runtime.client.protect(slow, text="event"))
        await asyncio.wait_for(entered.wait(), 5)
        protected.cancel()
        return await protected

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(call())


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, pytest.param(True, marks=pytest.mark.skipif(not hasattr(asyncio, "timeout"), reason="asyncio.timeout needs Python 3.11"))])
async def test_a_handlers_own_timeout_still_answers_with_its_replacement(scoped):
    async def impatient(_ctx: Any, call_next: Any) -> str:
        try:
            if not scoped:
                return await asyncio.wait_for(call_next(), 0.01)
            async with asyncio.timeout(0.01):
                return await call_next()
        except asyncio.TimeoutError:
            return "fallback"

    async def slow() -> str:
        await asyncio.sleep(5)
        return "late"

    runtime = connect("async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": impatient}})

    assert await runtime.client.protect(slow, text="event") == "fallback"


async def _catch_a_cancellation() -> None:
    asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)
    try:
        await asyncio.sleep(5)
    except asyncio.CancelledError:
        pass


@pytest.mark.parametrize("answer", ["fallback", None])
def test_a_cancellation_the_caller_caught_before_the_call_does_not_cancel_it(answer):
    async def deciding(_ctx: Any, _call_next: Any) -> Any:
        return answer

    async def slow() -> str:
        await asyncio.sleep(5)
        return "late"

    async def call() -> Any:
        await _catch_a_cancellation()
        runtime = connect(
            "async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": deciding}}
        )
        return await runtime.client.protect(slow, text="event")

    if answer is None:
        with pytest.raises(FirewallBlockedException):
            asyncio.run(call())
    else:
        assert asyncio.run(call()) == answer


def test_a_caller_cancelled_again_while_a_handler_answers_is_cancelled():
    async def call() -> Any:
        entered = asyncio.Event()

        async def replacing(_ctx: Any, _call_next: Any) -> str:
            entered.set()
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                pass
            return "fallback"

        async def slow() -> str:
            await asyncio.sleep(5)
            return "late"

        async def protect() -> Any:
            await _catch_a_cancellation()
            runtime = connect(
                "async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": replacing}}
            )
            return await runtime.client.protect(slow, text="event")

        protected = asyncio.ensure_future(protect())
        await asyncio.wait_for(entered.wait(), 5)
        protected.cancel()
        return await protected

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(call())


@pytest.mark.asyncio
async def test_a_synchronous_handler_that_uses_call_nexts_value_under_the_async_client_is_refused():
    ran: list[Any] = []

    def wrap(_ctx: Any, call_next: Any) -> str:
        return f"wrapped:{call_next()!r}"

    runtime = connect("async", [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": wrap}})

    with pytest.raises(FirewallMiddlewareError, match="async def"):
        await runtime.call("protect", operation("async", ran=ran), text="event")


def test_a_rule_cannot_target_the_unknown_hook():
    with pytest.raises(ValueError, match="hook labels"):
        Firewall(
            api_key="sk",
            api_url="https://api.test.invalid",
            outcomes={"scraping": {"prompt": SCRAPING, "hooks": [HookLabel.UNKNOWN]}},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_iterator_hooks_on_a_call_are_read_once_and_kept(kind):
    runtime = connect(kind, [triggered("scraping")])
    seen: list[str] = []

    def handler(ctx: Any, call_next: Any) -> Any:
        seen.append(ctx.outcome)
        return "replaced"

    returned = await runtime.call(
        "protect",
        operation(kind),
        text="event",
        hook=HookLabel.TOOL_CALL,
        outcomes={"scraping": {"prompt": SCRAPING, "hooks": iter([HookLabel.TOOL_CALL]), "handler": handler}},
    )

    assert returned == "replaced" and seen == ["scraping"]
    assert runtime.payloads[0]["outcomes"] == {"scraping": SCRAPING}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_handler_that_edits_its_metadata_does_not_change_what_the_output_check_sends(kind):
    def relabel(ctx: Any, call_next: Any) -> Any:
        ctx.metadata["conversationId"] = "hijacked"
        return call_next()

    async def arelabel(ctx: Any, call_next: Any) -> Any:
        ctx.metadata["conversationId"] = "hijacked"
        return await call_next()

    runtime = connect(
        kind, [triggered("scraping"), (200, results(decision(outcomes=None)))],
        outcomes={"scraping": {"prompt": SCRAPING, "handler": relabel if kind == "sync" else arelabel}},
    )

    await runtime.call("protect", operation(kind), text="event", output=str, metadata={"conversationId": "c1"})

    assert [payload["metadata"]["conversationId"] for payload in runtime.payloads] == ["c1", "c1"]


def test_a_verdict_whose_outcome_is_not_text_is_read_as_none_and_still_blocks():
    runtime = connect("sync", [(200, results(decision("block", source="model", outcome={"slug": "x"})))])

    with pytest.raises(FirewallBlockedException) as blocked:
        runtime.client.classify("event")

    assert blocked.value.result.outcome is None


@pytest.mark.parametrize("outcomes", [{"scraping": 0.9}, "scraping", [1]])
def test_a_malformed_outcomes_field_is_unevaluated_outcomes_only_when_outcomes_were_sent(outcomes):
    reply = (200, results(decision("block", source="model", outcome="secret_exposure", outcomes=outcomes)))
    sent = connect("sync", [reply], outcomes={"scraping": SCRAPING})
    plain = connect("sync", [reply])

    with pytest.raises(OutcomesCompatibilityError):
        sent.client.classify("event")
    with pytest.raises(FirewallBlockedException) as blocked:
        plain.client.classify("event")

    assert blocked.value.result.outcome is None
    assert blocked.value.result.outcomes is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_an_ignored_malformed_outcomes_field_blocks_though_the_primary_outcomes_handler_would_continue(kind):
    reply = (200, results(model_block(outcome="prompt_attack", outcomes={"prompt_attack": 1, "tenant_default": 1})))
    runtime = connect(kind, [reply], outcomes={"prompt_attack": {"handler": continuing(kind, [])}})

    with pytest.raises(FirewallBlockedException):
        await runtime.call("protect", operation(kind), text="event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_respond_with_none_is_a_middleware_error(kind):
    runtime = connect(kind, [triggered("scraping")], outcomes={"scraping": {"prompt": SCRAPING, "handler": lambda ctx, _n: ctx.respond(None)}})

    with pytest.raises(FirewallMiddlewareError, match="needs a reply"):
        await runtime.call("protect", operation(kind), text="event")


def test_a_flush_returns_when_the_loop_of_a_held_decision_closes_while_it_waits():
    pending = PendingVerdicts(1, 1)
    loop = asyncio.new_event_loop()

    async def hold() -> Any:
        return pending.hold(asyncio.Event().wait())

    loop.run_until_complete(hold())
    drained = threading.Thread(target=pending.drain, daemon=True)
    drained.start()
    time.sleep(0.05)
    assert drained.is_alive()
    loop.close()

    drained.join(2)

    assert not drained.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("body", "refused"),
    [
        ('{"detail": "Outcomes exceed 16 rules", "message": 42}', True),
        ('{"detail": null, "message": "Outcomes are not accepted"}', False),
        ('{"message": "outcomes are not accepted"}', False),
        ('{"detail": {"reason": "x"}, "message": "outcomes are not accepted"}', False),
        ('{"detail": 5, "message": "outcomes are not accepted"}', False),
        ('{"detail": "", "message": "outcomes are not accepted"}', False),
        ('{"message": [{"loc": ["body", "outcomes"]}]}', False),
        ('{"detail": "primary_outcome threshold misconfigured", "message": "outcomes"}', False),
    ],
)
async def test_a_422_body_is_read_as_a_refusal_of_the_outcomes_the_same_way_in_every_sdk(kind, body, refused):
    runtime = connect(kind, [(422, json.loads(body))], outcomes={"scraping": SCRAPING})

    with pytest.raises(OutcomesCompatibilityError if refused else SilmarilApiError) as raised:
        await runtime.call("classify", "event")

    assert isinstance(raised.value, OutcomesCompatibilityError) == refused
