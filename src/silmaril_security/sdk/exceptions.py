# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Exceptions raised by the Silmaril Firewall SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from typing_extensions import deprecated

from silmaril_security.sdk.hooks import HookLabel

if TYPE_CHECKING:
    from silmaril_security.sdk.types import BlockedBatchItem, BlockResult, ReviewLevel

_MAX_PROMPT_DISPLAY_LEN = 100
_EVIDENCE_FIELDS = ("action", "source", "confidence", "severity", "outcome")


def _evidence(result: BlockResult) -> str:
    return ", ".join(
        f"{name}={value}"
        for name in _EVIDENCE_FIELDS
        if (value := getattr(result, name)) is not None
    )


class SilmarilApiError(Exception):
    """Raised when the firewall API returns a non-success HTTP status."""

    def __init__(self, *, status: int, status_text: str, body: str) -> None:
        self.status = status
        self.status_text = status_text
        self.body = body
        super().__init__(f"Silmaril API error {status} {status_text}".rstrip())


APIError = SilmarilApiError


class ReviewCompatibilityError(Exception):
    """Raised when an explicit review selection is not acknowledged by the backend."""

    def __init__(self, *, requested: ReviewLevel, acknowledged: object) -> None:
        self.requested = requested
        self.acknowledged = acknowledged
        super().__init__(str(self))

    def __str__(self) -> str:
        return (
            "Firewall: backend did not acknowledge requested review "
            f"{self.requested!r} (got {self.acknowledged!r})"
        )


class OutcomesCompatibilityError(Exception):
    """Raised when custom outcomes were sent and the deployment did not evaluate them."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Firewall: custom outcomes were not evaluated: {reason}")


class FirewallMiddlewareError(Exception):
    """Raised when an outcome handler is misused or its outcome threads are all busy."""


class FirewallBlockedException(Exception):
    """Raised when a single classification is blocked by the Firewall."""

    def __init__(
        self,
        *,
        prompt_text: str,
        hook: HookLabel = HookLabel.UNKNOWN,
        tool_name: str | None = None,
        result: BlockResult,
        run_id: UUID | str | None = None,
    ) -> None:
        self.prompt_text = prompt_text
        self.hook = hook
        self.tool_name = tool_name
        self.result = result
        self.run_id = run_id
        super().__init__(str(self))

    def __str__(self) -> str:
        truncated = self.prompt_text
        if len(truncated) > _MAX_PROMPT_DISPLAY_LEN:
            truncated = truncated[:_MAX_PROMPT_DISPLAY_LEN] + "..."
        return f"Request blocked by Silmaril Firewall ({_evidence(self.result)}): {truncated!r}"


class BatchFirewallBlockedException(Exception):
    """Raised when one or more batch items are blocked by the Firewall."""

    def __init__(
        self,
        *,
        blocked: list[BlockedBatchItem],
        results: list[BlockResult],
    ) -> None:
        self.blocked = blocked
        self.results = results
        super().__init__(str(self))

    def __str__(self) -> str:
        if len(self.blocked) == 1:
            item = self.blocked[0]
            return (
                "Batch request blocked by Silmaril Firewall "
                f"at index {item.index} ({_evidence(item.result)})"
            )
        return f"Batch requests blocked by Silmaril Firewall ({len(self.blocked)} items)"


if TYPE_CHECKING:

    @deprecated("Use FirewallBlockedException instead.")
    class PromptBlockedException(FirewallBlockedException):
        pass

    @deprecated("Use BatchFirewallBlockedException instead.")
    class BatchPromptBlockedException(BatchFirewallBlockedException):
        pass

else:
    PromptBlockedException = FirewallBlockedException
    BatchPromptBlockedException = BatchFirewallBlockedException
