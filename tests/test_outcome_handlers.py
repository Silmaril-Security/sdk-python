# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from wire import connect, decision, governance_block, model_block, results, v1

from silmaril_security.sdk import (
    AsyncFirewall,
    Firewall,
    FirewallBlockedException,
    FirewallMiddlewareError,
    HookLabel,
    OutcomesCompatibilityError,
    SilmarilApiError,
)

KINDS = ["sync", "async"]
SCRAPING = "Bulk harvesting of pricing pages."
EXPORT = "Exporting bulk customer records."
CLEAN = (200, results(decision(outcomes=None)))


def triggered(*outcomes: str) -> tuple[int, dict[str, Any]]:
    return 200, results(model_block(outcome=outcomes[0], outcomes=list(outcomes)))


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
    await runtime.call("classify", "event", outcomes={"scraping": "Any page harvesting."})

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
    runtime = connect(kind, [(200, results(decision()))], outcomes={"secret_exposure": {}})

    result = await runtime.call("classify", "event")

    assert "outcomes" not in runtime.payloads[0]
    assert result.outcomes is None


@pytest.mark.parametrize("client", [Firewall, AsyncFirewall])
@pytest.mark.parametrize(
    ("outcomes", "message"),
    [
        ({"Bad Slug": "x"}, "not a usable custom outcome slug"),
        ({"abuse": "x"}, "not a usable custom outcome slug"),
        ({"scraping": " "}, "needs a non-blank prompt"),
        ({"secret_exposure": "x"}, "takes no prompt"),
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

    with pytest.raises(ValueError, match="not a usable custom outcome slug"):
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

    legacy = connect(kind, [(404, "missing"), (200, v1())], outcomes={"scraping": SCRAPING})
    with pytest.raises(OutcomesCompatibilityError, match="version 1"):
        await legacy.call("classify", "event")
    with pytest.raises(OutcomesCompatibilityError, match="version 1 only"):
        await legacy.call("classify", "event")
    assert len(legacy.urls) == 2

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
async def test_handlers_run_in_the_verdicts_order_and_the_last_call_next_joins_the_operation(kind):
    seen: list[str] = []
    handler = continuing(kind, seen)
    runtime = connect(
        kind,
        [triggered("secret_exposure", "scraping", "bulk_export")],
        outcomes={
            "bulk_export": {"prompt": EXPORT, "handler": handler},
            "scraping": {"prompt": SCRAPING, "handler": handler},
            "secret_exposure": {"handler": handler},
        },
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"
    assert seen == ["secret_exposure", "scraping", "bulk_export"]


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
    with pytest.raises(FirewallMiddlewareError, match="framework adapters"):
        ctx.respond("text")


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
        "protect", operation(kind, "def f(): ..."), text="write it", output=str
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


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_classify_batch_is_deprecated_and_sends_no_outcomes(kind):
    runtime = connect(kind, [(200, results(decision()))], outcomes={"scraping": SCRAPING})

    with pytest.warns(DeprecationWarning, match="send one classify\\(\\) per input"):
        await runtime.call("classify_batch", ["event"])

    assert "outcomes" not in runtime.payloads[0]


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
async def test_a_result_a_handler_changed_is_returned_without_the_output_check(kind):
    def redact(_ctx: Any, call_next: Any) -> Any:
        return {"redacted": call_next()}

    async def redact_async(_ctx: Any, call_next: Any) -> Any:
        return {"redacted": await call_next()}

    runtime = connect(
        kind,
        [triggered("scraping")],
        outcomes={
            "scraping": {
                "prompt": SCRAPING,
                "hooks": [HookLabel.USER_INPUT],
                "handler": redact if kind == "sync" else redact_async,
            }
        },
    )

    returned = await runtime.call(
        "protect",
        operation(kind, "raw secret"),
        text="event",
        hook="user_input",
        output=lambda result: result.upper(),
    )

    assert returned == {"redacted": "raw secret"}
    assert len(runtime.payloads) == 1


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
    refused = connect(
        kind,
        [(422, '{"detail": "outcome prompt contains a line break"}')],
        outcomes={"scraping": "line one\nline two"},
    )
    with pytest.raises(OutcomesCompatibilityError, match="refused the request.*line break"):
        await refused.call("classify", "event")

    echoed = '{"detail": [{"loc": ["body", "text"], "input": {"outcomes": {"scraping": "x"}}}]}'
    for outcomes, body in [
        (None, '{"detail": "text is required"}'),
        ({"scraping": SCRAPING}, '{"detail": "text is required"}'),
        ({"scraping": SCRAPING}, echoed),
        ({"scraping": SCRAPING}, "outcome service unavailable"),
    ]:
        unrelated = connect(kind, [(422, body)], outcomes=outcomes)
        with pytest.raises(SilmarilApiError):
            await unrelated.call("classify", "event")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_flush_raises_once_when_a_background_checks_outcomes_were_not_evaluated(kind):
    runtime = connect(
        kind, [(200, results(decision()))], mode="warn", outcomes={"scraping": SCRAPING}
    )

    assert await runtime.call("protect", operation(kind), text="event") == "done"
    with pytest.raises(OutcomesCompatibilityError):
        await runtime.call("flush")
    await runtime.call("flush")
