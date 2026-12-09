# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Outcome rules: layering, the wire map, and handler dispatch."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from silmaril_security.sdk.exceptions import FirewallMiddlewareError
from silmaril_security.sdk.hooks import HookLabel, hook_value
from silmaril_security.sdk.types import BlockResult, OutcomeContext, OutcomeHandler, Outcomes

SECURITY_OUTCOMES = (
    "information_disclosure",
    "secret_exposure",
    "control_abuse",
    "system_compromise",
    "service_disruption",
)
RESERVED_OUTCOMES = (*SECURITY_OUTCOMES, "benign", "clean", "abuse", "constructor")
_SLUG = re.compile(r"[a-z][a-z0-9_]{0,63}")
_HOOK_LABELS = frozenset(label.value for label in HookLabel)
_Result = TypeVar("_Result")


@dataclass(frozen=True)
class Rule:
    prompt: str | None = None
    hooks: frozenset[str] | None = None
    handler: OutcomeHandler | None = None


Rules = dict[str, Rule]
"""Rules by slug, in declaration order."""


def merge_outcomes(*layers: Outcomes | None) -> Rules:
    """Merge layers in order: a later layer adds rules and replaces a slug it repeats, in place."""
    rules: Rules = {}
    for layer in layers:
        for slug, declared in (layer or {}).items():
            rules[slug] = _valid_rule(slug, {"prompt": declared} if isinstance(declared, str) else declared)
    return rules


def _valid_rule(slug: Any, declared: Any) -> Rule:
    if not isinstance(declared, Mapping) or not set(declared) <= {"prompt", "hooks", "handler"}:
        raise ValueError(
            f"Firewall: outcome {slug!r} must be a prompt or a rule of prompt, hooks and handler"
        )
    prompt, hooks, handler = declared.get("prompt"), declared.get("hooks"), declared.get("handler")
    if slug in SECURITY_OUTCOMES:
        if prompt is not None:
            raise ValueError(f"Firewall: built-in outcome {slug} takes no prompt")
    elif not isinstance(slug, str) or not _SLUG.fullmatch(slug) or slug in RESERVED_OUTCOMES:
        raise ValueError(f"Firewall: {slug!r} is not a usable custom outcome slug")
    elif not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Firewall: custom outcome {slug} needs a non-blank prompt")
    if handler is not None and not callable(handler):
        raise ValueError(f"Firewall: the handler of outcome {slug} must be callable")
    return Rule(prompt=prompt, hooks=None if hooks is None else _valid_hooks(slug, hooks), handler=handler)


def _valid_hooks(slug: str, hooks: Any) -> frozenset[str]:
    labels = None if isinstance(hooks, str | bytes) else {hook_value(hook) for hook in hooks}
    if not labels or not labels <= _HOOK_LABELS:
        raise ValueError(
            f"Firewall: the hooks of outcome {slug} must be a non-empty list of hook labels"
        )
    return frozenset(labels)


def rules_for(rules: Rules, hook: Any) -> Rules:
    """The rules that apply to a call with this hook. A rule that names hooks applies only to those."""
    label = hook_value(hook)
    return {
        slug: rule for slug, rule in rules.items() if rule.hooks is None or label in rule.hooks
    }


def wire_outcomes(rules: Rules) -> dict[str, str] | None:
    """The flat ``{slug: prompt}`` map sent with a classification; None when no custom outcome applies."""
    prompts = {slug: rule.prompt for slug, rule in rules.items() if rule.prompt is not None}
    return prompts or None


def outcomes_hash(rules: Rules) -> str | None:
    """Identify the rules a verdict was enforced under; None when there were none.

    Covers each rule's prompt and whether a handler decides it.
    """
    if not rules:
        return None
    identity = [[slug, rule.prompt, rule.handler is not None] for slug, rule in rules.items()]
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def triggered_outcomes(result: BlockResult) -> tuple[str, ...]:
    """Every outcome a verdict triggered. A 2.0.0 runtime reports only the primary one."""
    if result.outcomes is not None:
        return result.outcomes
    return () if result.outcome is None else (result.outcome,)


def _ends_before_handlers(result: BlockResult, triggered: tuple[str, ...]) -> bool:
    governed = result.governance is not None and result.governance.action == "block"
    return governed or not triggered


def _enforced(result: BlockResult) -> bool:
    return result.action != "allow" and (result.mode or "block") == "block"


class _Continuation:
    """One handler's ``call_next``: usable once, without overrides.

    It keeps what continuing produced, so a handler that returns nothing after
    continuing gets that result, or that failure, rather than None.
    """

    def __init__(self, outcome: str, proceed: Callable[[], Any]) -> None:
        self._outcome = outcome
        self._proceed = proceed
        self.called = False
        self.value: Any = None
        self.error: BaseException | None = None

    def __call__(self, *overrides: Any, **named: Any) -> Any:
        if overrides or named:
            raise FirewallMiddlewareError("call_next() takes no overrides in this SDK version")
        if self.called:
            raise FirewallMiddlewareError(
                f"the {self._outcome} handler called call_next() more than once"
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
    Otherwise each triggered outcome's handler runs in order and the last
    ``call_next()`` is ``proceed``.
    """
    if not _enforced(event.result):
        return proceed()
    triggered = triggered_outcomes(event.result)
    if _ends_before_handlers(event.result, triggered):
        event.block()

    def run(index: int) -> Any:
        if index == len(triggered):
            return proceed()
        outcome = triggered[index]
        call_next = _Continuation(outcome, lambda: run(index + 1))
        returned = _handler(rules, outcome)(replace(event, outcome=outcome), call_next)
        continued = call_next.called and returned is call_next.value
        if inspect.isawaitable(returned) and not continued:
            if inspect.iscoroutine(returned):
                returned.close()
            raise FirewallMiddlewareError(
                f"the {outcome} handler is asynchronous; use AsyncFirewall or its async adapters"
            )
        return call_next.result() if returned is None and call_next.called else returned

    return run(0)


async def run_handlers_async(
    rules: Rules, event: OutcomeContext, proceed: Callable[[], Awaitable[_Result]]
) -> _Result:
    """Enforce one Block-mode verdict with handlers that may be ``async def``."""
    if not _enforced(event.result):
        return await proceed()
    triggered = triggered_outcomes(event.result)
    if _ends_before_handlers(event.result, triggered):
        event.block()

    async def run(index: int) -> Any:
        if index == len(triggered):
            return await proceed()
        outcome = triggered[index]
        call_next = _Continuation(outcome, lambda: _once(run(index + 1)))
        returned = _handler(rules, outcome)(replace(event, outcome=outcome), call_next)
        if inspect.isawaitable(returned):
            returned = await returned
        if returned is None and call_next.called:
            return await call_next.value
        return returned

    return await run(0)


class _once:
    """An awaitable that runs its coroutine at most once and can be awaited again.

    A later await gets the same result, or the same failure.
    """

    def __init__(self, coroutine: Awaitable[Any]) -> None:
        self._coroutine = coroutine
        self._done = False
        self._value: Any = None
        self._error: BaseException | None = None

    def __await__(self) -> Any:
        return self._resolve().__await__()

    async def _resolve(self) -> Any:
        if not self._done:
            self._done = True
            try:
                self._value = await self._coroutine
            except BaseException as error:
                self._error = error
        if self._error is not None:
            raise self._error
        return self._value
