# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Public data types for the Silmaril Firewall SDK."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn, TypedDict

from silmaril_security.sdk.hooks import HookLabel
from silmaril_security.sdk.outcomes import HarmfulOutcomeValue

DecisionAction = Literal["allow", "block"]
DecisionSource = Literal["model", "governance"]
DecisionConfidence = Literal["very_low", "low", "medium", "high", "very_high"]
DecisionSeverity = Literal["minimal", "low", "moderate", "high", "critical"]
FirewallMode = Literal["shadow", "warn", "block"]
ReviewLevel = Literal["standard", "deep"]
ClassificationMetadata = Mapping[str, Any]
GovernanceAction = Literal["allow", "block"]
GovernanceResourceKind = Literal[
    "agent", "tool", "mcp_server", "mcp_tool", "plugin", "skill", "extension"
]


@dataclass(frozen=True)
class GovernanceResource:
    kind: GovernanceResourceKind
    id: str | None = None
    parent_id: str | None = None


@dataclass(frozen=True)
class GovernanceContext:
    agent: str | None = None
    resource: GovernanceResource | None = None


@dataclass(frozen=True)
class GovernanceDecision:
    action: GovernanceAction
    policy_version: str
    rule_id: str | None = None
    resource: GovernanceResource | None = None
    identity_revision: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class BlockResult:
    """Decision of a firewall classification call."""

    action: DecisionAction
    source: DecisionSource | str | None = None
    confidence: DecisionConfidence | str | None = None
    severity: DecisionSeverity | str | None = None
    outcome: HarmfulOutcomeValue | None = None
    governance: GovernanceDecision | None = None
    model_id: str | None = None
    review: ReviewLevel | None = None
    mode: FirewallMode | None = None
    outcomes: tuple[str, ...] | None = None
    """Every outcome that triggered. None when none did, or when the deployment reports none."""

    @property
    def blocked(self) -> bool:
        return self.action != "allow"


@dataclass(frozen=True)
class OutcomeContext:
    """What an outcome handler sees about the event that triggered its outcome."""

    outcome: str
    result: BlockResult
    text: str
    hook: HookLabel | None = None
    tool_name: str | None = None
    tool_input: Any = None
    metadata: ClassificationMetadata | None = None
    _block: Callable[[], NoReturn] | None = field(default=None, repr=False, compare=False)
    _respond: Callable[[Any], Any] | None = field(default=None, repr=False, compare=False)

    def block(self) -> NoReturn:
        """Raise the `FirewallBlockedException` a rule without a handler raises."""
        from silmaril_security.sdk.exceptions import FirewallBlockedException

        if self._block is not None:
            self._block()
        raise FirewallBlockedException(
            prompt_text=self.text,
            hook=self.hook or HookLabel.UNKNOWN,
            tool_name=self.tool_name,
            result=self.result,
        )

    def respond(self, content: Any) -> Any:
        """The reply that replaces the protected call's result.

        An adapter's native reply or tool denial, or the content itself in
        ``protect()``. A bare LangChain callback handler cannot reply, so there
        it blocks.
        """
        from silmaril_security.sdk.exceptions import FirewallMiddlewareError

        if self._respond is None:
            raise FirewallMiddlewareError(
                "ctx.respond() is available only in framework adapters that can replace a result"
            )
        return self._respond(content)


OutcomeHandler = Callable[[OutcomeContext, Callable[..., Any]], Any]
"""Runs when its outcome triggers in Block mode.

``call_next()`` continues to the next triggered outcome and finally the protected
call. Returning without calling it replaces the result, and a raised exception
reaches the caller unchanged. `AsyncFirewall` accepts ``async def`` handlers.
"""


class OutcomeRule(TypedDict, total=False):
    prompt: str
    """What the outcome means. Required for a custom outcome; not allowed on a built-in one."""
    hooks: Sequence[HookLabel | str]
    """Limits the rule to calls with one of these hooks."""
    handler: OutcomeHandler
    """Defaults to blocking."""


Outcomes = Mapping[str, "str | OutcomeRule"]
"""Outcome rules by slug, in declaration order. A string is shorthand for ``{"prompt": ...}``."""


@dataclass(frozen=True, init=False)
class ClassifyEvent:
    """Classification decision emitted by direct calls and adapters."""

    hook: HookLabel
    tool_name: str | None
    text: str
    result: BlockResult
    blocked: bool
    shadow_mode: bool
    mode: FirewallMode

    def __init__(
        self,
        hook: HookLabel,
        tool_name: str | None,
        text: str,
        result: BlockResult,
        blocked: bool,
        shadow_mode: bool,
        *,
        mode: FirewallMode | None = None,
    ) -> None:
        """Preserve the pre-0.6 positional signature while adding effective mode."""
        effective_mode = mode or ("shadow" if shadow_mode else result.mode or "block")
        if effective_mode not in ("shadow", "warn", "block"):
            raise ValueError("Firewall: mode must be shadow, warn, or block")
        object.__setattr__(self, "hook", hook)
        object.__setattr__(self, "tool_name", tool_name)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "result", result)
        object.__setattr__(self, "blocked", blocked)
        object.__setattr__(self, "shadow_mode", effective_mode == "shadow")
        object.__setattr__(self, "mode", effective_mode)


@dataclass(frozen=True)
class BlockedBatchItem:
    """One blocked item from a batch classification call."""

    index: int
    text: str
    hook: HookLabel
    tool_name: str | None
    result: BlockResult
