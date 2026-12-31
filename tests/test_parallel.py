# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future

import pytest
from held import WAIT_SECONDS, AsyncHeldClassification, HeldClassification, verdict

from silmaril_security.sdk import (
    AsyncFirewall,
    ClassifyEvent,
    Firewall,
    FirewallBlockedException,
    HookLabel,
    _pending,
)
from silmaril_security.sdk import firewall as firewall_module
from silmaril_security.sdk._pending import RETRY_LIMIT, decide_beside, race
from silmaril_security.sdk.firewall import _retry_budget

URL = "https://api.test.invalid/classify"


def _firewall(monkeypatch, held: HeldClassification, **options) -> Firewall:
    fw = Firewall(api_key="sk", api_url=URL, **options)
    monkeypatch.setattr(fw, "_classify_raw", held)
    return fw


def _async_firewall(monkeypatch, held: AsyncHeldClassification, **options) -> AsyncFirewall:
    fw = AsyncFirewall(api_key="sk", api_url=URL, **options)
    monkeypatch.setattr(fw, "_classify_raw", held)
    return fw


def test_protect_runs_the_operation_while_its_input_is_classified(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held)

    def operation() -> str:
        assert held.started.wait(WAIT_SECONDS)
        held.release.set()
        return "answer"

    assert fw.protect(operation, text="prompt", hook=HookLabel.USER_INPUT) == "answer"
    assert held.hooks == [HookLabel.USER_INPUT]


def test_protect_withholds_the_result_of_a_blocked_input(monkeypatch):
    held = HeldClassification("block")
    held.release.set()
    fw = _firewall(monkeypatch, held)
    finished = []

    with pytest.raises(FirewallBlockedException) as blocked:
        fw.protect(lambda: finished.append("ran"), text="attack", hook=HookLabel.USER_INPUT)

    assert finished == ["ran"]
    assert blocked.value.hook == HookLabel.USER_INPUT


def test_protect_checks_extracted_output_before_returning_it(monkeypatch):
    held = HeldClassification("allow", "block")
    held.release.set()
    fw = _firewall(monkeypatch, held)

    with pytest.raises(FirewallBlockedException) as blocked:
        fw.protect(lambda: "leaked secret", text="prompt", hook=HookLabel.USER_INPUT, output=str)

    assert blocked.value.hook == HookLabel.LLM_OUTPUT
    assert [text for text, _ in held.calls] == ["prompt", "leaked secret"]


def test_protect_in_shadow_returns_before_the_verdict(monkeypatch):
    held = HeldClassification("block")
    events: list[ClassifyEvent] = []
    fw = _firewall(monkeypatch, held, mode="shadow", on_classify=events.append)

    assert fw.protect(lambda: "answer", text="attack", hook=HookLabel.USER_INPUT) == "answer"
    assert events == []

    held.release.set()
    fw.flush()
    assert [event.blocked for event in events] == [True]


def test_sync_drain_finishes_when_a_deferred_decision_is_abandoned(monkeypatch):
    queue = _pending.PendingVerdicts(1, 1)
    classified = Future()
    handled = []
    decision = queue.then(classified, handled.append, lambda _: False)
    deferred = _pending.Deferred()
    deferred.add("run", decision)
    waiting = threading.Event()
    wait = _pending.wait

    def observe_wait(futures, timeout=None):
        if decision in futures:
            waiting.set()
        return wait(futures, timeout=timeout)

    monkeypatch.setattr(_pending, "wait", observe_wait)
    drain = threading.Thread(target=queue.drain, daemon=True)
    drain.start()
    assert waiting.wait(WAIT_SECONDS)
    deferred.abandon("run")
    classified.set_result("complete")
    drain.join(WAIT_SECONDS)
    assert not drain.is_alive()
    assert decision.cancelled()
    assert not handled


def test_sync_flush_rejects_its_own_queued_callback(monkeypatch):
    held = HeldClassification()
    held.release.set()
    calls = []

    def unexpected_wait(_outstanding):
        pytest.fail("the callback tried to wait for its own classification")

    monkeypatch.setattr("silmaril_security.sdk._pending.wait", unexpected_wait)

    def on_classify(_event: ClassifyEvent) -> None:
        with pytest.raises(RuntimeError, match="queued classification callback"):
            fw.flush()
        calls.append("callback completed")

    fw = _firewall(monkeypatch, held, on_classify=on_classify)
    assert fw.protect(lambda: "answer", text="prompt") == "answer"
    assert calls == ["callback completed"]


def test_background_classifications_for_one_conversation_are_sent_in_order(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow")

    fw.protect(
        lambda: "answer",
        text="prompt",
        hook=HookLabel.USER_INPUT,
        metadata={"conversationId": "conversation-1"},
        output=str,
    )
    assert held.started.wait(WAIT_SECONDS)
    assert [text for text, _ in held.calls] == ["prompt"]

    held.release.set()
    fw.flush()
    assert [text for text, _ in held.calls] == ["prompt", "answer"]
    assert held.hooks == [HookLabel.USER_INPUT, HookLabel.LLM_OUTPUT]


def test_full_conversation_queue_drops_background_classifications(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow", max_queued=1)
    metadata = {"conversationId": "conversation-1"}

    fw.protect(lambda: None, text="first", metadata=metadata)
    fw.protect(lambda: None, text="dropped", metadata=metadata)
    held.release.set()
    fw.flush()

    assert [text for text, _ in held.calls] == ["first"]


def test_block_mode_output_check_waits_its_turn_in_the_conversation_queue(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow")
    metadata = {"conversationId": "conversation-1"}
    fw.protect(lambda: None, text="earlier event", metadata=metadata)
    assert held.started.wait(WAIT_SECONDS)
    finished = threading.Event()

    def protected() -> None:
        fw.protect(
            lambda: "answer", text="prompt", metadata=metadata, mode="block", output=str
        )
        finished.set()

    caller = threading.Thread(target=protected)
    caller.start()
    assert [text for text, _ in held.calls] == ["earlier event"]
    assert not finished.is_set()

    held.release.set()
    caller.join(WAIT_SECONDS)
    assert finished.is_set()
    assert [text for text, _ in held.calls] == ["earlier event", "prompt", "answer"]


def test_queued_classification_keeps_the_metadata_it_was_started_with(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow")
    metadata = {"conversationId": "conversation-1", "tenant": {"plan": "trial"}}

    fw.protect(lambda: None, text="first", metadata=metadata)
    assert held.started.wait(WAIT_SECONDS)
    fw.protect(lambda: None, text="second", metadata=metadata)
    metadata["conversationId"] = "conversation-2"
    metadata["tenant"]["plan"] = "enterprise"
    held.release.set()
    fw.flush()

    assert [options["metadata"] for _, options in held.calls] == [
        {"conversationId": "conversation-1", "tenant": {"plan": "trial"}}
    ] * 2


def test_background_classifications_without_a_conversation_share_a_total_limit(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow", max_concurrent=1, max_queued=2)

    for text in ("first", "second", "dropped"):
        fw.protect(lambda: None, text=text)
    held.release.set()
    fw.flush()

    assert [text for text, _ in held.calls] == ["first", "second"]


def test_failed_operation_withdraws_a_verdict_that_was_not_sent(monkeypatch):
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow")
    metadata = {"conversationId": "conversation-1"}
    fw.protect(lambda: None, text="earlier event", metadata=metadata)
    assert held.started.wait(WAIT_SECONDS)

    def operation() -> None:
        raise LookupError("model unavailable")

    with pytest.raises(LookupError, match="model unavailable"):
        fw.protect(operation, text="never sent", metadata=metadata, mode="block")
    fw.protect(lambda: None, text="later event", metadata=metadata)
    assert [text for text, _ in held.calls] == ["earlier event"]

    held.release.set()
    fw.flush()
    assert [text for text, _ in held.calls] == ["earlier event", "later event"]


def test_foreground_does_not_use_background_conversation_capacity():
    fw = Firewall(api_key="sk", api_url=URL, max_concurrent=2, max_queued=1)
    hold = threading.Event()
    calls = []
    fw._pending.submit(lambda: hold.wait(WAIT_SECONDS), "same")
    try:
        fw._pending.submit(lambda: calls.append("first"), "same", background=True)
        fw._pending.submit(lambda: calls.append("second"), "same", background=True)
    finally:
        hold.set()
    fw.flush()
    assert calls == ["first"]


def test_background_observer_uses_its_own_retry_budget(monkeypatch):
    held = HeldClassification()
    held.release.set()
    budgets = []
    fw = _firewall(
        monkeypatch, held, mode="shadow", on_classify=lambda _: budgets.append(_retry_budget(5))
    )
    fw.protect(lambda: "answer", text="prompt")
    fw.flush()
    assert budgets == [5]


@pytest.mark.asyncio
async def test_async_background_observer_uses_its_own_retry_budget(monkeypatch):
    held = AsyncHeldClassification()
    held.release.set()
    budgets = []

    async def observe(_event):
        await asyncio.sleep(0)
        budgets.append(_retry_budget(5))

    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=observe)
    await fw.protect(lambda: asyncio.sleep(0), text="prompt")
    await fw.aclose()
    assert budgets == [5]


def test_background_classifications_retry_once():
    fw = Firewall(api_key="sk", api_url=URL)

    background = fw._pending.submit(lambda: _retry_budget(5), background=True)
    joined = fw._pending.submit(lambda: _retry_budget(5))

    assert (background.result(), joined.result()) == (1, 5)
    assert RETRY_LIMIT.get() is None


@pytest.mark.parametrize("option", ["max_concurrent", "max_queued"])
def test_limits_must_be_positive(option):
    with pytest.raises(ValueError, match=f"{option} must be positive"):
        Firewall(api_key="sk", api_url=URL, **{option: 0})
    with pytest.raises(ValueError, match=f"{option} must be positive"):
        AsyncFirewall(api_key="sk", api_url=URL, **{option: 0})


@pytest.mark.asyncio
async def test_async_protect_runs_the_operation_while_its_input_is_classified(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held)

    async def operation() -> str:
        await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
        held.release.set()
        return "answer"

    assert await fw.protect(operation, text="prompt", hook=HookLabel.USER_INPUT) == "answer"


@pytest.mark.asyncio
async def test_async_protect_cancels_the_operation_when_the_block_lands_first(monkeypatch):
    held = AsyncHeldClassification("block")
    held.release.set()
    fw = _async_firewall(monkeypatch, held)
    cancelled = asyncio.Event()

    async def operation() -> str:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cancelled.set()
        return "unreachable"

    with pytest.raises(FirewallBlockedException):
        await fw.protect(operation, text="attack", hook=HookLabel.USER_INPUT)

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_async_protect_in_shadow_returns_before_the_verdict_and_close_drains(monkeypatch):
    held = AsyncHeldClassification("block")
    events: list[ClassifyEvent] = []
    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=events.append)

    async def operation() -> str:
        return "answer"

    assert await fw.protect(operation, text="attack", hook=HookLabel.USER_INPUT, output=str) == "answer"
    assert events == []

    held.release.set()
    await fw.aclose()
    assert held.hooks == [HookLabel.USER_INPUT, HookLabel.LLM_OUTPUT]
    assert len(events) == 2


@pytest.mark.asyncio
async def test_async_protect_propagates_an_operation_failure(monkeypatch):
    held = AsyncHeldClassification()
    held.release.set()
    fw = _async_firewall(monkeypatch, held)

    async def operation() -> str:
        raise LookupError("model unavailable")

    with pytest.raises(LookupError, match="model unavailable"):
        await fw.protect(operation, text="prompt", hook=HookLabel.USER_INPUT)
    await fw.flush()


@pytest.mark.asyncio
async def test_async_block_mode_output_check_goes_through_the_queue(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held, max_concurrent=1)
    metadata = {"conversationId": "conversation-1"}
    earlier = fw._pending.submit(lambda: fw.classify("earlier event", metadata=metadata), "conversation-1")

    async def operation() -> str:
        return "answer"

    protected = asyncio.ensure_future(
        fw.protect(operation, text="prompt", metadata=metadata, output=str)
    )
    await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
    assert [text for text, _ in held.calls] == ["earlier event"]

    held.release.set()
    assert await protected == "answer"
    await earlier
    assert [text for text, _ in held.calls] == ["earlier event", "prompt", "answer"]


@pytest.mark.asyncio
async def test_cancelled_async_protect_leaves_nothing_queued(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held)
    metadata = {"conversationId": "conversation-1"}
    earlier = fw._pending.submit(lambda: fw.classify("earlier event", metadata=metadata), "conversation-1")
    await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
    operating = asyncio.Event()
    cancelled = asyncio.Event()

    async def operation() -> None:
        operating.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    protected = asyncio.ensure_future(fw.protect(operation, text="never sent", metadata=metadata))
    await asyncio.wait_for(operating.wait(), WAIT_SECONDS)
    protected.cancel()
    with pytest.raises(asyncio.CancelledError):
        await protected
    assert cancelled.is_set()
    later = fw._pending.submit(lambda: fw.classify("later event", metadata=metadata), "conversation-1")
    for _ in range(5):
        await asyncio.sleep(0)
    assert [text for text, _ in held.calls] == ["earlier event"]

    held.release.set()
    await earlier
    await later
    await fw.flush()
    assert [text for text, _ in held.calls] == ["earlier event", "later event"]
    assert fw._pending._outstanding == set()


@pytest.mark.asyncio
async def test_async_queued_classification_keeps_the_metadata_it_was_started_with(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held, mode="shadow")
    metadata = {"conversationId": "conversation-1", "tenant": {"plan": "trial"}}

    async def operation() -> None:
        return None

    await fw.protect(operation, text="first", metadata=metadata)
    await fw.protect(operation, text="second", metadata=metadata)
    metadata["tenant"]["plan"] = "enterprise"
    held.release.set()
    await fw.flush()

    assert [options["metadata"]["tenant"] for _, options in held.calls] == [{"plan": "trial"}] * 2


@pytest.mark.asyncio
async def test_cancelled_close_still_closes_the_pool_after_background_work(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held, mode="shadow")
    client = fw._ensure_client()

    async def operation() -> None:
        return None

    await fw.protect(operation, text="background")
    closing = asyncio.ensure_future(fw.aclose())
    await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing

    held.release.set()
    await fw.aclose()
    assert [text for text, _ in held.calls] == ["background"]
    assert client.is_closed


@pytest.mark.asyncio
async def test_closing_from_a_callback_does_not_wait_for_work_queued_behind_it(monkeypatch):
    held = AsyncHeldClassification()
    held.release.set()
    closed = asyncio.Event()

    async def close_on_first_event(event: ClassifyEvent) -> None:
        if event.hook == HookLabel.USER_INPUT:
            await fw.aclose()
            closed.set()

    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=close_on_first_event)

    async def operation() -> str:
        return "answer"

    await fw.protect(
        operation,
        text="prompt",
        hook=HookLabel.USER_INPUT,
        metadata={"conversationId": "conversation-1"},
        output=str,
    )

    await asyncio.wait_for(closed.wait(), WAIT_SECONDS)
    with pytest.raises(RuntimeError, match="closed"):
        fw._ensure_client()


def test_concurrent_conversations_keep_their_order_within_the_in_flight_limit(monkeypatch):
    fw = Firewall(api_key="sk", api_url=URL, mode="shadow", max_concurrent=2, max_queued=64)
    lock = threading.Lock()
    sent: dict[str, list[str]] = {}
    in_flight = 0
    peak = 0
    overlap = threading.Barrier(2, timeout=WAIT_SECONDS)

    def classify(text, **options):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
            sent.setdefault(options["metadata"]["conversationId"], []).append(text)
        if text == "0:prompt":
            overlap.wait()
        with lock:
            in_flight -= 1
        return verdict(mode=options.get("mode"))

    monkeypatch.setattr(fw, "_classify_raw", classify)

    def conversation(name: str) -> None:
        for turn in range(5):
            fw.protect(
                lambda: f"{turn}:answer",
                text=f"{turn}:prompt",
                metadata={"conversationId": name},
                output=str,
            )

    callers = [threading.Thread(target=conversation, args=(f"conversation-{i}",)) for i in range(8)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(WAIT_SECONDS)
    fw.flush()

    expected = [f"{turn}:{part}" for turn in range(5) for part in ("prompt", "answer")]
    assert sent == {f"conversation-{i}": expected for i in range(8)}
    assert peak == 2


@pytest.mark.asyncio
async def test_concurrent_async_conversations_keep_their_order_within_the_in_flight_limit(monkeypatch):
    fw = AsyncFirewall(api_key="sk", api_url=URL, mode="shadow", max_concurrent=2)
    sent: dict[str, list[str]] = {}
    in_flight = 0
    peak = 0

    async def classify(text, **options):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        sent.setdefault(options["metadata"]["conversationId"], []).append(text)
        await asyncio.sleep(0)
        in_flight -= 1
        return verdict(mode=options.get("mode"))

    monkeypatch.setattr(fw, "_classify_raw", classify)

    async def conversation(name: str) -> None:
        for turn in range(5):
            async def operation(turn: int = turn) -> str:
                return f"{turn}:answer"

            await fw.protect(
                operation, text=f"{turn}:prompt", metadata={"conversationId": name}, output=str
            )

    await asyncio.gather(*(conversation(f"conversation-{i}") for i in range(8)))
    await fw.flush()

    expected = [f"{turn}:{part}" for turn in range(5) for part in ("prompt", "answer")]
    assert sent == {f"conversation-{i}": expected for i in range(8)}
    assert peak == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("via_gather", [False, True])
async def test_close_from_a_callback_waits_for_independent_work_only(monkeypatch, via_gather):
    releases = {"prompt": asyncio.Event(), "independent": asyncio.Event(), "answer": asyncio.Event()}
    started = {text: asyncio.Event() for text in releases}
    releases["prompt"].set()
    closed = asyncio.Event()

    async def classify(text, **options):
        started[text].set()
        await asyncio.wait_for(releases[text].wait(), WAIT_SECONDS)
        return verdict(mode=options.get("mode"))

    async def close_on_prompt(event: ClassifyEvent) -> None:
        if event.text == "prompt":
            if via_gather:
                await asyncio.gather(fw.aclose(), fw.aclose())
            else:
                await fw.aclose()
            closed.set()

    fw = AsyncFirewall(api_key="sk", api_url=URL, mode="shadow", on_classify=close_on_prompt)
    monkeypatch.setattr(fw, "_classify_raw", classify)

    async def operation() -> str:
        return "answer"

    await fw.protect(operation, text="independent", metadata={"conversationId": "conversation-2"})
    await asyncio.wait_for(started["independent"].wait(), WAIT_SECONDS)
    await fw.protect(
        operation, text="prompt", metadata={"conversationId": "conversation-1"}, output=str
    )
    await asyncio.wait_for(started["prompt"].wait(), WAIT_SECONDS)
    for _ in range(10):
        await asyncio.sleep(0)
    assert not closed.is_set()
    assert not started["answer"].is_set()

    releases["independent"].set()
    await asyncio.wait_for(closed.wait(), WAIT_SECONDS)
    releases["answer"].set()
    with pytest.raises(RuntimeError, match="closed"):
        fw._ensure_client()


@pytest.mark.asyncio
async def test_cancelled_flush_leaves_background_work_running_for_the_next_flush(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held, mode="shadow")

    async def operation() -> str:
        return "answer"

    await asyncio.gather(*(
        fw.protect(operation, text=f"prompt-{i}", metadata={"conversationId": f"conversation-{i}"}, output=str)
        for i in range(4)
    ))
    flushing = asyncio.ensure_future(fw.flush())
    await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
    flushing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flushing

    held.release.set()
    await fw.flush()
    assert sorted(text for text, _ in held.calls) == sorted(
        [f"prompt-{i}" for i in range(4)] + ["answer"] * 4
    )
    assert fw._pending._outstanding == set()


@pytest.mark.asyncio
async def test_callback_close_during_a_close_started_elsewhere_does_not_deadlock(monkeypatch):
    held = AsyncHeldClassification()
    closed_from_callback = asyncio.Event()

    async def close_from_callback(event: ClassifyEvent) -> None:
        await fw.aclose()
        closed_from_callback.set()

    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=close_from_callback)
    client = fw._ensure_client()

    async def operation() -> None:
        return None

    await fw.protect(operation, text="background", metadata={"conversationId": "conversation-1"})
    await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
    outside = asyncio.ensure_future(fw.aclose())
    for _ in range(5):
        await asyncio.sleep(0)
    assert not outside.done()

    held.release.set()
    await asyncio.wait_for(outside, WAIT_SECONDS)
    await asyncio.wait_for(closed_from_callback.wait(), WAIT_SECONDS)
    assert client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("via_gather", [False, True])
async def test_flush_from_a_callback_does_not_hide_its_work_from_other_flushes(monkeypatch, via_gather):
    held = AsyncHeldClassification()
    held.release.set()
    flushed_inside = asyncio.Event()
    finish_callback = asyncio.Event()

    async def flush_then_keep_working(event: ClassifyEvent) -> None:
        if event.hook == HookLabel.USER_INPUT:
            if via_gather:
                await asyncio.gather(fw.flush(), fw.flush())
            else:
                await fw.flush()
            flushed_inside.set()
            await asyncio.wait_for(finish_callback.wait(), WAIT_SECONDS)

    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=flush_then_keep_working)

    async def operation() -> str:
        return "answer"

    await fw.protect(
        operation,
        text="prompt",
        hook=HookLabel.USER_INPUT,
        metadata={"conversationId": "conversation-1"},
        output=str,
    )
    await asyncio.wait_for(flushed_inside.wait(), WAIT_SECONDS)
    outside = asyncio.ensure_future(fw.flush())
    for _ in range(5):
        await asyncio.sleep(0)
    assert not outside.done()
    assert [text for text, _ in held.calls] == ["prompt"]

    finish_callback.set()
    await asyncio.wait_for(outside, WAIT_SECONDS)
    assert [text for text, _ in held.calls] == ["prompt", "answer"]


@pytest.mark.asyncio
async def test_concurrent_callbacks_that_flush_do_not_wait_for_each_other(monkeypatch):
    held = AsyncHeldClassification()
    held.release.set()
    flushed: list[str] = []
    both_flushed = asyncio.Event()
    inside = 0
    entered = asyncio.Event()

    async def flush_inside(event: ClassifyEvent) -> None:
        nonlocal inside
        inside += 1
        if inside == 2:
            entered.set()
        await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
        await fw.flush()
        flushed.append(event.text)
        if len(flushed) == 2:
            both_flushed.set()
        # Keep both callbacks alive until both inner flushes have returned.
        await asyncio.wait_for(both_flushed.wait(), WAIT_SECONDS)

    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=flush_inside)

    async def operation() -> None:
        return None

    await fw.protect(operation, text="first", metadata={"conversationId": "conversation-1"})
    await fw.protect(operation, text="second")
    await asyncio.wait_for(fw.flush(), WAIT_SECONDS)

    assert sorted(flushed) == ["first", "second"]
    assert fw._pending._outstanding == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", ["flush", "aclose"])
async def test_callback_that_drains_frees_its_slot_for_independent_work(monkeypatch, drain):
    drained = asyncio.Event()
    sent: list[str] = []

    async def classify(text, **options):
        sent.append(text)
        return verdict(mode=options.get("mode"))

    async def drain_on_first(event: ClassifyEvent) -> None:
        if event.text == "first":
            await getattr(fw, drain)()
            drained.set()

    fw = AsyncFirewall(
        api_key="sk", api_url=URL, mode="shadow", max_concurrent=1, on_classify=drain_on_first
    )
    monkeypatch.setattr(fw, "_classify_raw", classify)

    async def operation() -> str:
        return "answer"

    await fw.protect(operation, text="first", metadata={"conversationId": "conversation-1"})
    await fw.protect(operation, text="independent", metadata={"conversationId": "conversation-2"})
    await asyncio.wait_for(drained.wait(), WAIT_SECONDS)
    assert sent == ["first", "independent"]


def test_concurrent_first_use_shares_one_queue(monkeypatch):
    queues: list[object] = []
    original = firewall_module.PendingVerdicts

    def counted(*args, **kwargs):
        queue = original(*args, **kwargs)
        queues.append(queue)
        return queue

    monkeypatch.setattr(firewall_module, "PendingVerdicts", counted)
    held = HeldClassification()
    fw = _firewall(monkeypatch, held, mode="shadow", max_concurrent=1)
    assert len(queues) == 1
    start = threading.Barrier(2)

    def protect(index: int) -> None:
        start.wait(WAIT_SECONDS)
        fw.protect(lambda: "answer", text=f"prompt-{index}")

    threads = [threading.Thread(target=protect, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT_SECONDS)
    held.release.set()
    fw.flush()
    assert queues == [fw._pending]

@pytest.mark.asyncio
async def test_async_protect_withdraws_check_when_operation_factory_raises(monkeypatch):
    held = AsyncHeldClassification()
    fw = _async_firewall(monkeypatch, held, mode="block")

    def operation():
        raise ValueError("could not create operation")

    try:
        with pytest.raises(ValueError, match="could not create operation"):
            await fw.protect(operation, text="request")
        await asyncio.wait_for(fw.flush(), WAIT_SECONDS)
        assert not held.started.is_set()
    finally:
        held.release.set()
        await fw.aclose()


def test_queued_observer_cannot_join_its_own_worker(monkeypatch):
    held = HeldClassification()
    held.release.set()
    seen = []

    def observe(_event):
        with pytest.raises(RuntimeError, match="queued classification callback"):
            fw.protect(lambda: "nested", text="follow-up")
        seen.append(True)

    fw = _firewall(monkeypatch, held, max_concurrent=1, on_classify=observe)
    assert fw.protect(lambda: "answer", text="prompt") == "answer"
    assert seen == [True]


@pytest.mark.asyncio
async def test_queued_observer_cannot_join_its_own_conversation(monkeypatch):
    held = AsyncHeldClassification()
    held.release.set()
    metadata = {"conversationId": "same"}
    seen = []

    async def observe(_event):
        with pytest.raises(RuntimeError, match="same conversation"):
            await fw.protect(lambda: asyncio.sleep(0), text="follow-up", metadata=metadata)
        seen.append(True)

    fw = _async_firewall(monkeypatch, held, on_classify=observe)
    await asyncio.wait_for(fw.protect(lambda: asyncio.sleep(0), text="prompt", metadata=metadata), WAIT_SECONDS)
    assert seen == [True]
    await fw.aclose()


@pytest.mark.asyncio
async def test_observer_child_does_not_inherit_admission_during_close(monkeypatch):
    held = AsyncHeldClassification()
    seen = []

    async def observe(_event):
        async def check():
            with pytest.raises(RuntimeError, match="closing"):
                fw._check_client_lifecycle()
            seen.append(True)

        await asyncio.create_task(check())

    fw = _async_firewall(monkeypatch, held, mode="shadow", on_classify=observe)
    await fw.protect(lambda: asyncio.sleep(0), text="background")
    await asyncio.wait_for(held.started.wait(), WAIT_SECONDS)
    closing = asyncio.create_task(fw.aclose())
    await asyncio.sleep(0)
    held.release.set()
    await asyncio.wait_for(closing, WAIT_SECONDS)
    assert seen == [True]


@pytest.mark.asyncio
async def test_idle_flush_binds_and_checks_its_event_loop():
    fw = AsyncFirewall(api_key="sk", api_url=URL)
    await fw.flush()
    with pytest.raises(RuntimeError, match="different event loop"):
        await asyncio.to_thread(lambda: asyncio.run(fw.flush()))
    await fw.flush()
    await fw.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_race", [False, True])
async def test_cancellation_after_verdict_survives_operation_cleanup(use_race):
    joining = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def operation():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleaned_up.set()
            return "partial result"

    async def decide(result, join):
        joining.set()
        return await join()

    def stops(result):
        joining.set()
        return False

    pending = asyncio.sleep(0, result=verdict())
    protected = asyncio.create_task(
        race(pending, operation(), stops) if use_race else decide_beside(pending, operation(), decide)
    )
    await asyncio.wait_for(joining.wait(), WAIT_SECONDS)
    protected.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(protected, WAIT_SECONDS)
    assert cleaned_up.is_set()
