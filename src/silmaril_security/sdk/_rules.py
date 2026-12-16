# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Outcome rules: layering, the wire map, and handler dispatch."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from threading import Lock
from types import MethodType
from typing import Any, TypeVar
from weakref import ref

from silmaril_security.sdk.exceptions import FirewallMiddlewareError
from silmaril_security.sdk.hooks import HookLabel, hook_value
from silmaril_security.sdk.types import BlockResult, OutcomeContext, OutcomeHandler, Outcomes

_SLUG = re.compile(r"[a-z][a-z0-9_]{0,63}")
_HOOK_LABELS = frozenset(label.value for label in HookLabel) - {HookLabel.UNKNOWN.value}
_Result = TypeVar("_Result")
_HANDLER_IDS: dict[tuple[int, ...], tuple[tuple[ref[Any], ...], int]] = {}
_HANDLER_COUNT = count()
_HANDLER_LOCK = Lock()
_HELD_HANDLERS: OrderedDict[tuple[int, ...], tuple[tuple[Any, ...], int]] = OrderedDict()
_MAX_HELD_HANDLERS = 1024


@dataclass(frozen=True)
class Rule:
    prompt: str | None = None
    hooks: frozenset[str] | None = None
    handler: OutcomeHandler | None = None


Rules = dict[str, Rule]
"""Rules by slug, in declaration order."""


def snapshot_outcomes(outcomes: Outcomes | None) -> Outcomes | None:
    """A copy of outcome rules that later changes to the caller's objects cannot reach."""
    if outcomes is None or not isinstance(outcomes, Mapping):
        return outcomes
    return {
        slug: {**declared, **({"hooks": _owned_hooks(declared["hooks"])} if "hooks" in declared else {})}
        if isinstance(declared, Mapping)
        else declared
        for slug, declared in outcomes.items()
    }


def _owned_hooks(hooks: Any) -> Any:
    """Hooks the rule owns: a list or set copied, an immutable tuple kept, any other iterable read once."""
    if isinstance(hooks, list):
        return list(hooks)
    if isinstance(hooks, set):
        return set(hooks)
    if isinstance(hooks, Iterable) and not isinstance(hooks, str | bytes | Mapping | tuple | frozenset):
        return tuple(hooks)
    return hooks


def merge_outcomes(*layers: Outcomes | None) -> Rules:
    """Merge layers in order: a later layer adds rules and replaces a slug it repeats, in place."""
    rules: Rules = {}
    for layer in layers:
        if layer is not None and not isinstance(layer, Mapping):
            raise ValueError("Firewall: outcomes must be a mapping of slug to rule")
        for slug, declared in (layer or {}).items():
            rule = _valid_rule(slug, {"prompt": declared} if isinstance(declared, str) else declared)
            if rule.prompt is None and slug in rules and rules[slug].prompt is not None:
                raise ValueError(
                    f"Firewall: custom outcome {slug} needs a prompt; an earlier layer declares it with one"
                )
            rules[slug] = rule
    return rules


def _valid_rule(slug: Any, declared: Any) -> Rule:
    if not isinstance(declared, Mapping) or not set(declared) <= {"prompt", "hooks", "handler"}:
        raise ValueError(
            f"Firewall: outcome {slug!r} must be a prompt or a rule of prompt, hooks and handler"
        )
    prompt, hooks, handler = declared.get("prompt"), declared.get("hooks"), declared.get("handler")
    if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
        raise ValueError(f"Firewall: {slug!r} is not a usable outcome slug")
    if prompt is None:
        if handler is None:
            raise ValueError(f"Firewall: outcome {slug} needs a prompt or a handler")
    elif not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Firewall: custom outcome {slug} needs a non-blank prompt")
    elif not _well_formed(prompt):
        raise ValueError(f"Firewall: custom outcome {slug} prompt is not valid Unicode text")
    if handler is not None and not callable(handler):
        raise ValueError(f"Firewall: the handler of outcome {slug} must be callable")
    return Rule(prompt=prompt, hooks=None if hooks is None else _valid_hooks(slug, hooks), handler=handler)


def _well_formed(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _valid_hooks(slug: str, hooks: Any) -> frozenset[str]:
    given = list(hooks) if isinstance(hooks, Iterable) and not isinstance(hooks, str | bytes | Mapping) else []
    labels = [hook_value(hook) for hook in given if isinstance(hook, str)]
    if not labels or len(labels) != len(given) or not set(labels) <= _HOOK_LABELS:
        raise ValueError(
            f"Firewall: the hooks of outcome {slug} must be a non-empty list of hook labels"
        )
    return frozenset(labels)


def rules_for(rules: Rules, hook: Any) -> Rules:
    """The rules that apply to a call with this hook. A rule that names hooks applies only to those."""
    label = hook_value(hook)
    if not label:
        limited = next((slug for slug, rule in rules.items() if rule.hooks is not None and rule.prompt is not None), None)
        if limited is not None:
            raise ValueError(f'Firewall: custom outcome "{limited}" is limited to hooks; pass a hook')
    return {
        slug: rule for slug, rule in rules.items() if rule.hooks is None or label in rule.hooks
    }


def wire_outcomes(rules: Rules) -> dict[str, str] | None:
    """The flat ``{slug: prompt}`` map sent with a classification; None when no custom outcome applies."""
    prompts = {slug: rule.prompt for slug, rule in rules.items() if rule.prompt is not None}
    return prompts or None


def _handler_id(handler: Any) -> int:
    parts = (handler.__self__, handler.__func__) if isinstance(handler, MethodType) else (handler,)
    key = tuple(map(id, parts))
    with _HANDLER_LOCK:
        if not all(type(part).__weakrefoffset__ for part in parts):
            return _held_handler_id(key, parts)
        known = _HANDLER_IDS.get(key)
        if known is None or any(alive() is not part for alive, part in zip(known[0], parts)):
            refs = tuple(ref(part, partial(_forget, key)) for part in parts)
            known = _HANDLER_IDS[key] = (refs, next(_HANDLER_COUNT))
        return known[1]


def _forget(key: tuple[int, ...], dead: ref[Any]) -> None:
    known = _HANDLER_IDS.get(key)
    if known is not None and any(alive is dead for alive in known[0]):
        _HANDLER_IDS.pop(key, None)


def _held_handler_id(key: tuple[int, ...], parts: tuple[Any, ...]) -> int:
    held = _HELD_HANDLERS.get(key)
    if held is None:
        held = _HELD_HANDLERS[key] = (parts, next(_HANDLER_COUNT))
        if len(_HELD_HANDLERS) > _MAX_HELD_HANDLERS:
            _HELD_HANDLERS.popitem(last=False)
    else:
        _HELD_HANDLERS.move_to_end(key)
    return held[1]


def sent_outcomes(rules: Rules) -> dict[str, Any]:
    """The custom outcomes to send with a check, as a keyword only when there are any."""
    outcomes = wire_outcomes(rules)
    return {} if outcomes is None else {"outcomes": outcomes}


CONTINUED = object()


def outcomes_hash(rules: Rules) -> str | None:
    """Identify the rules a verdict was enforced under; None when there were none.

    Covers each rule's prompt and which handler decides it.
    """
    if not rules:
        return None
    identity = [
        [slug, rule.prompt, None if rule.handler is None else _handler_id(rule.handler)]
        for slug, rule in rules.items()
    ]
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


class OutcomeLayers:
    _outcomes: Outcomes | None

    def _rules(self, hook: Any, *layers: Outcomes | None) -> Rules:
        """The outcome rules for one call: the client's, then each later layer's, for its hook."""
        return rules_for(merge_outcomes(self._outcomes, *layers), hook)

    def _outcomes_hash(self, hook: Any, *layers: Outcomes | None) -> str | None:
        """Identify the rules a check with this hook is enforced under, for remembered verdicts."""
        return outcomes_hash(self._rules(hook, *layers))


def triggered_outcomes(result: BlockResult) -> tuple[str, ...]:
    """Every outcome a verdict triggered: those it lists and its primary one."""
    primary = (result.outcome,) if result.outcome else ()
    return tuple(dict.fromkeys((*(result.outcomes or ()), *primary)))


def dispatch_order(rules: Rules, result: BlockResult) -> tuple[str, ...]:
    """The order handlers run in: outcomes without a handler, declared or not, which block
    before any handler, then built-in outcomes and then custom ones, each as declared.

    A rule without a prompt handles a built-in outcome. The verdict only
    selects which outcomes triggered.
    """
    triggered = triggered_outcomes(result)
    handled = {slug: rule for slug, rule in rules.items() if rule.handler is not None and slug in triggered}
    blocking = [slug for slug in dict.fromkeys(triggered) if slug not in handled]
    builtin = [slug for slug, rule in handled.items() if rule.prompt is None]
    custom = [slug for slug, rule in handled.items() if rule.prompt is not None]
    return (*blocking, *builtin, *custom)


def _ends_before_handlers(result: BlockResult, triggered: tuple[str, ...]) -> bool:
    governed = result.governance is not None and result.governance.action == "block"
    return governed or not triggered


def _enforced(result: BlockResult) -> bool:
    return result.action != "allow" and (result.mode or "block") == "block"


class _Continuation:
    """One handler's ``call_next``: usable once, without overrides, while its handler runs.

    It keeps what continuing produced, so a handler that returns nothing after
    continuing gets that result, or that failure, rather than None.
    """

    def __init__(self, outcome: str, proceed: Callable[[], Any]) -> None:
        self._outcome = outcome
        self._proceed = proceed
        self.called = False
        self.finished = False
        self.value: Any = None
        self.error: BaseException | None = None

    def __call__(self, *overrides: Any, **named: Any) -> Any:
        if overrides or named:
            raise FirewallMiddlewareError("call_next() takes no overrides in this SDK version")
        if self.called:
            raise FirewallMiddlewareError(
                f"the {self._outcome} handler called call_next() more than once"
            )
        if self.finished:
            raise FirewallMiddlewareError(
                f"the {self._outcome} handler called call_next() after it returned"
            )
        self.called = True
        try:
            self.value = self._proceed()
        except BaseException as error:
            self.error = error
            raise
        return self.value

    def result(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.value


def _handler(rules: Rules, outcome: str) -> OutcomeHandler:
    rule = rules.get(outcome)
    return rule.handler if rule is not None and rule.handler is not None else _block


def _block(ctx: OutcomeContext, _call_next: Callable[..., Any]) -> Any:
    ctx.block()


def run_handlers(rules: Rules, event: OutcomeContext, proceed: Callable[[], _Result]) -> _Result:
    """Enforce one Block-mode verdict with synchronous handlers.

    A governance block, or a block that names no outcome, ends the call.
    Otherwise each triggered outcome's handler runs in dispatch order and the
    last ``call_next()`` is ``proceed``. A handler that returns nothing without
    calling ``call_next()`` leaves the block standing.
    """
    if not _enforced(event.result):
        return proceed()
    triggered = dispatch_order(rules, event.result)
    if _ends_before_handlers(event.result, triggered):
        event.block()

    def run(index: int) -> Any:
        if index == len(triggered):
            return proceed()
        outcome = triggered[index]
        call_next = _Continuation(outcome, lambda: run(index + 1))
        try:
            returned = _handler(rules, outcome)(_handled_event(event, outcome), call_next)
        finally:
            call_next.finished = True
        continued = call_next.called and returned is call_next.value
        if inspect.isawaitable(returned) and not continued:
            if inspect.iscoroutine(returned):
                returned.close()
            raise FirewallMiddlewareError(
                f"the {outcome} handler returned an awaitable after call_next(), which a synchronous client cannot await"
                if call_next.called
                else f"the {outcome} handler is asynchronous; use AsyncFirewall or its async adapters"
            )
        if returned is not None:
            return returned
        if call_next.called:
            return call_next.result()
        event.block()

    return run(0)


def _started(continuation: Awaitable[Any]) -> asyncio.Task[Any]:
    """Continue once, as a task every awaiter shares, whether or not the handler awaits it."""
    try:
        task = asyncio.ensure_future(continuation)
    except BaseException:
        if inspect.iscoroutine(continuation):
            continuation.close()
        raise
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    return task


async def _answer(handling: Awaitable[Any]) -> Any:
    """A handler's answer, awaited so that the caller's cancellation ends the call whatever the handler does with it."""
    answering = asyncio.ensure_future(handling)
    try:
        await asyncio.wait([answering])
    except asyncio.CancelledError:
        answering.cancel()
        await asyncio.wait([answering])
        if not answering.cancelled():
            answering.exception()
        raise
    return answering.result()


def _own_copy(value: Any) -> Any:
    try:
        return deepcopy(value)
    except Exception:
        return value


def _handled_event(event: OutcomeContext, outcome: str) -> OutcomeContext:
    """The event one handler sees, with its own copy of the tool input and metadata where they can be copied."""
    return replace(event, outcome=outcome, tool_input=_own_copy(event.tool_input), metadata=_own_copy(event.metadata))


async def _abandon(call_next: _Continuation) -> None:
    """Stop a continuation its handler started and did not finish, and wait for it to end.

    A handler that replaces the result or fails has decided the call, so the
    outcomes after it and the protected call must not keep running.
    """
    started = call_next.value
    if isinstance(started, asyncio.Task) and not started.done():
        started.cancel()
        await asyncio.gather(started, return_exceptions=True)


async def run_handlers_async(
    rules: Rules, event: OutcomeContext, proceed: Callable[[], Awaitable[_Result]]
) -> _Result:
    """Enforce one Block-mode verdict with handlers that may be ``async def``."""
    if not _enforced(event.result):
        return await proceed()
    triggered = dispatch_order(rules, event.result)
    if _ends_before_handlers(event.result, triggered):
        event.block()

    async def run(index: int) -> Any:
        if index == len(triggered):
            return await proceed()
        outcome = triggered[index]
        call_next = _Continuation(outcome, lambda: _started(run(index + 1)))
        try:
            returned = _handler(rules, outcome)(_handled_event(event, outcome), call_next)
            synchronous = not inspect.isawaitable(returned)
            if not synchronous:
                returned = await _answer(returned)
        except BaseException:
            await _abandon(call_next)
            raise
        finally:
            call_next.finished = True
        if call_next.called and (returned is None or returned is call_next.value):
            if call_next.error is not None:
                raise call_next.error
            if call_next.value.cancelled():
                event.block()
            return await call_next.value
        await _abandon(call_next)
        if returned is None:
            event.block()
        if synchronous and call_next.called:
            raise FirewallMiddlewareError(
                f"the {outcome} handler used call_next() synchronously; under an async client it returns a"
                " pending task, so make the handler async def or return call_next() itself"
            )
        return returned

    return await run(0)
