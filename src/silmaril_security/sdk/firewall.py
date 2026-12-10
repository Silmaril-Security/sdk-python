# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Core Silmaril Firewall client."""

from __future__ import annotations

import json
import logging
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import timezone
from email.utils import parsedate_to_datetime
from functools import partial
from itertools import repeat
from typing import Any, TypeVar, cast
from uuid import uuid4

import requests

from silmaril_security.sdk._classify_contract import (
    ClassifyRoute,
    adapt_v1_response,
    is_fallback_status,
    is_v2_response,
    v1_items,
)
from silmaril_security.sdk._pending import (
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_MAX_QUEUED,
    RETRY_LIMIT,
    PendingVerdicts,
    conversation_id,
    snapshot,
    validate_limits,
)
from silmaril_security.sdk._rules import (
    Rules,
    merge_outcomes,
    outcomes_hash,
    rules_for,
    run_handlers,
    snapshot_outcomes,
    wire_outcomes,
)
from silmaril_security.sdk._verdicts import VerdictCache
from silmaril_security.sdk._version import VERSION
from silmaril_security.sdk.exceptions import (
    BatchFirewallBlockedException,
    FirewallBlockedException,
    OutcomesCompatibilityError,
    ReviewCompatibilityError,
    SilmarilApiError,
)
from silmaril_security.sdk.hooks import HookLabel, hook_value, normalize_hook_label
from silmaril_security.sdk.sanitization import sanitize_text
from silmaril_security.sdk.types import (
    BlockedBatchItem,
    BlockResult,
    ClassificationMetadata,
    ClassifyEvent,
    FirewallMode,
    GovernanceContext,
    GovernanceDecision,
    GovernanceResource,
    GovernanceResourceKind,
    OutcomeContext,
    Outcomes,
    ReviewLevel,
)

LOG = logging.getLogger("silmaril_security.sdk")

DEFAULT_TIMEOUT = 10.0
DEFAULT_MAX_RETRIES = 5
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_MAX_BACKOFF_SECONDS = 30.0
_MAX_ERROR_BODY_BYTES = 1 << 16
_LEGACY_RESPONSE_MODE: FirewallMode = "block"
_MISSING = object()
_BATCH_DEPRECATION = (
    "classify_batch() is deprecated: send one classify() per input. "
    "A batch cannot carry custom outcomes."
)
_Result = TypeVar("_Result")


def _validate_mode(value: Any) -> FirewallMode:
    if value in ("shadow", "warn", "block"):
        return value
    raise ValueError("Firewall: backend mode must be shadow, warn, or block")


def _normalize_mode(
    value: Any,
    requested_mode: FirewallMode | None = None,
) -> FirewallMode | None:
    response_mode = _validate_mode(value) if value is not None else None
    # A supplied mode is the per-request override contract. Prefer it during
    # rolling upgrades so a missing or stale response field cannot strengthen
    # enforcement beyond what the caller requested.
    return requested_mode or response_mode


def _legacy_mode(shadow_mode: bool | None) -> FirewallMode | None:
    if shadow_mode is None:
        return None
    return "shadow" if shadow_mode else "block"


def _effective_mode(
    default_mode: FirewallMode | None,
    mode: FirewallMode | None,
    shadow_mode: bool | None,
) -> FirewallMode | None:
    if mode is not None:
        return _validate_mode(mode)
    legacy_mode = _legacy_mode(shadow_mode)
    if legacy_mode is not None:
        return legacy_mode
    return default_mode


def _validate_review(value: Any) -> ReviewLevel:
    if value in ("standard", "deep"):
        return value
    raise ValueError("Firewall: review must be standard or deep")


def _effective_review(
    default_review: ReviewLevel | None,
    review: ReviewLevel | None,
) -> ReviewLevel | None:
    if review is not None:
        return _validate_review(review)
    return default_review


def _require_review_acknowledgement(
    data: Mapping[str, Any],
    requested: ReviewLevel | None,
) -> ReviewLevel | None:
    if requested is None:
        return None
    if not isinstance(data, Mapping):
        raise ReviewCompatibilityError(requested=requested, acknowledged=None)
    acknowledged = data.get("review", _MISSING)
    if acknowledged != requested:
        raise ReviewCompatibilityError(
            requested=requested,
            acknowledged=None if acknowledged is _MISSING else acknowledged,
        )
    return requested


def _as_result(content: _Result) -> _Result:
    return content


def _version1_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The request a version 1 deployment is sent: never the custom outcomes it cannot evaluate."""
    return {key: value for key, value in payload.items() if key != "outcomes"}


def _block_result_from_json(
    item: Any,
    *,
    mode: FirewallMode | None,
    review: ReviewLevel | None,
) -> BlockResult:
    if not isinstance(item, Mapping) or not isinstance(item.get("action"), str):
        raise ValueError("Firewall: backend result missing required 'action' string")
    return BlockResult(
        action="allow" if item["action"] == "allow" else "block",
        source=item.get("source"),
        confidence=item.get("confidence"),
        severity=item.get("severity"),
        outcome=item.get("outcome"),
        governance=_governance_decision_from_json(item.get("governance")),
        model_id=item.get("model_id"),
        review=review,
        mode=mode,
        outcomes=_triggered_outcomes_from_json(item),
    )


def _refused_outcomes(
    payload: Mapping[str, Any], error: SilmarilApiError
) -> OutcomesCompatibilityError | None:
    """A request whose custom outcomes the deployment refused as invalid.

    Fail-open adapters let an API error through, and a rule the deployment
    refuses would otherwise switch every check off without anyone noticing.
    """
    if "outcomes" not in payload or error.status != 422:
        return None
    try:
        refusal = json.loads(error.body)
    except ValueError:
        return None
    detail = refusal.get("detail") if isinstance(refusal, Mapping) else None
    if not isinstance(detail, str) or "outcome" not in detail.lower():
        return None
    return OutcomesCompatibilityError(f"the deployment refused the request: {detail[:300]}")


def _triggered_outcomes_from_json(item: Mapping[str, Any]) -> tuple[str, ...] | None:
    outcomes = item.get("outcomes")
    if outcomes is None:
        return None
    if not isinstance(outcomes, list | tuple) or not all(isinstance(slug, str) for slug in outcomes):
        raise ValueError("Firewall: backend result 'outcomes' must be a list of strings or null")
    return tuple(outcomes)


def _block_results(
    body: Any,
    *,
    expected_length: int,
    mode: FirewallMode | None,
    review: ReviewLevel | None,
    outcomes_sent: bool = False,
) -> list[BlockResult]:
    _require_review_acknowledgement(body, review)
    if is_v2_response(body):
        results, response_modes = body["results"], repeat(None)
    else:
        response_modes = [item.get("mode") for item in v1_items(body)]
        results = adapt_v1_response(body)["results"]
        if outcomes_sent:
            raise OutcomesCompatibilityError("the deployment answered with a version 1 response")
    if not isinstance(results, list):
        raise ValueError("Firewall: backend response 'results' must be a list")
    if outcomes_sent and any(
        isinstance(item, Mapping) and "outcomes" not in item for item in results
    ):
        raise OutcomesCompatibilityError("the response has no outcomes field")
    if len(results) != expected_length:
        raise ValueError(
            f"Firewall: results length {len(results)} does not match texts length "
            f"{expected_length}"
        )
    return [
        _block_result_from_json(item, mode=_normalize_mode(response_mode, mode), review=review)
        for item, response_mode in zip(results, response_modes)
    ]


def _governance_decision_from_json(value: Any) -> GovernanceDecision | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("Firewall: response governance must be an object")
    action = value.get("action")
    if action not in ("allow", "block"):
        raise ValueError("Firewall: response governance action must be allow or block")
    version = value.get("policy_version")
    if not isinstance(version, str) or not version:
        raise ValueError("Firewall: response governance policy_version must be a non-empty string")
    rule_id = value.get("rule_id")
    if rule_id is not None and not isinstance(rule_id, str):
        raise ValueError("Firewall: response governance rule_id must be a string when provided")
    resource_raw = value.get("resource")
    identity_revision = value.get("identity_revision")
    if identity_revision is not None and (
        not isinstance(identity_revision, str) or not identity_revision.strip()
    ):
        raise ValueError(
            "Firewall: response governance identity_revision must be a non-empty string"
        )
    reason = value.get("reason")
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError(
            "Firewall: response governance reason must be a non-empty string when provided"
        )
    return GovernanceDecision(
        action=action,
        policy_version=version,
        rule_id=rule_id,
        resource=(
            _governance_resource_from_json(resource_raw)
            if resource_raw is not None
            else None
        ),
        identity_revision=identity_revision,
        reason=reason,
    )


def _governance_resource_from_json(value: Any) -> GovernanceResource:
    if not isinstance(value, Mapping):
        raise ValueError("Firewall: response governance resource must be an object")
    kind = value.get("kind")
    if not isinstance(kind, str):
        raise ValueError("Firewall: response governance resource kind must be a string")
    resource = GovernanceResource(
        kind=cast(GovernanceResourceKind, kind),
        id=value.get("id"),
        parent_id=value.get("parent_id"),
    )
    _governance_resource_to_wire(resource)
    return resource


def _governance_resource_to_wire(resource: GovernanceResource) -> dict[str, str]:
    if resource.kind not in {
        "agent", "tool", "mcp_server", "mcp_tool", "plugin", "skill", "extension"
    }:
        raise ValueError("Firewall: invalid governance resource kind")
    if not isinstance(resource.id, str) or not resource.id.strip():
        raise ValueError("Firewall: governance resource id must be a non-empty string")
    if resource.kind == "mcp_tool":
        if not isinstance(resource.parent_id, str) or not resource.parent_id.strip():
            raise ValueError("Firewall: mcp_tool resource requires a non-empty parent_id")
    elif resource.parent_id is not None:
        raise ValueError("Firewall: parent_id is valid only for mcp_tool resources")
    return {
        "kind": resource.kind,
        "id": resource.id,
        **({"parent_id": resource.parent_id} if resource.parent_id is not None else {}),
    }


def _governance_context_to_wire(context: GovernanceContext) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if context.agent is not None:
        payload["agent"] = context.agent
    if context.resource is not None:
        payload["resource"] = _governance_resource_to_wire(context.resource)
    return payload


def _sdk_metadata(
    metadata: ClassificationMetadata | None,
    *,
    request_id: str,
    input_index: int | None = None,
    governance: GovernanceContext | None = None,
) -> dict[str, Any]:
    payload = dict(metadata) if metadata is not None else {}
    existing = payload.get("silmaril")
    if existing is not None and not isinstance(existing, Mapping):
        raise ValueError("Firewall: metadata.silmaril must be an object when provided")
    namespace = dict(existing) if isinstance(existing, Mapping) else {}
    namespace.update(
        {
            "sdk_language": "python",
            "sdk_version": VERSION,
            "request_id": request_id,
            **({"input_index": input_index} if input_index is not None else {}),
        }
    )
    if governance is not None:
        namespace["governance"] = _governance_context_to_wire(governance)
    payload["silmaril"] = namespace
    return payload


def _retry_budget(max_retries: int) -> int:
    limit = RETRY_LIMIT.get()
    return max_retries if limit is None else min(max_retries, limit)


def _enforces(mode: FirewallMode | None) -> bool:
    return (mode or _LEGACY_RESPONSE_MODE) == "block"


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        seconds = int(stripped)
    except ValueError:
        try:
            when = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            # The obsolete asctime HTTP-date format omits its implicit UTC zone.
            when = when.replace(tzinfo=timezone.utc)
        delay = when.timestamp() - time.time()
        return max(delay, 0.0)
    return float(seconds) if seconds >= 0 else None


def _read_capped_error_body(response: Any, limit: int = _MAX_ERROR_BODY_BYTES) -> str:
    try:
        if hasattr(response, "iter_content"):
            chunks: list[bytes] = []
            remaining = limit
            for chunk in response.iter_content(chunk_size=min(8192, limit)):
                if not chunk:
                    continue
                if isinstance(chunk, str):
                    chunk = chunk.encode()
                if len(chunk) > remaining:
                    chunks.append(chunk[:remaining])
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
                if remaining <= 0:
                    break
            return b"".join(chunks).decode("utf-8", errors="replace")
        return str(response.text)[:limit]
    except (
        requests.exceptions.ChunkedEncodingError,
        requests.exceptions.ConnectionError,
        requests.exceptions.ContentDecodingError,
        requests.exceptions.Timeout,
    ):
        # A broken response stream follows the same retry policy as a failed send.
        raise
    except Exception:
        return ""


def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception:
        pass


def _single_payload(
    text: str,
    *,
    hook: HookLabel | str | None,
    tool_name: str | None,
    metadata: ClassificationMetadata | None,
    governance: GovernanceContext | None,
    request_id: str,
    mode: FirewallMode | None,
    review: ReviewLevel | None,
    outcomes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"text": sanitize_text(text)}
    if outcomes:
        payload["outcomes"] = dict(outcomes)
    if mode is not None:
        payload["mode"] = mode
    if review is not None:
        payload["review"] = review
    hook_str = hook_value(hook)
    if hook_str:
        payload["hook"] = hook_str
    if tool_name:
        payload["tool_name"] = tool_name
    if governance is not None and governance.resource is not None:
        payload["resource"] = _governance_resource_to_wire(governance.resource)
    payload["metadata"] = _sdk_metadata(metadata, request_id=request_id, governance=governance)
    return payload


def _batch_payload(
    texts: Sequence[str],
    *,
    hooks: Sequence[HookLabel | str | None] | None,
    tool_names: Sequence[str | None] | None,
    metadata: Sequence[ClassificationMetadata | None] | None,
    governance: Sequence[GovernanceContext | None] | None,
    request_id: str,
    mode: FirewallMode | None,
    review: ReviewLevel | None,
) -> tuple[list[str], dict[str, Any]]:
    text_list = [sanitize_text(text) for text in texts]
    if not text_list:
        raise ValueError("Firewall: texts must not be empty")
    if hooks is not None and len(hooks) != len(text_list):
        raise ValueError(
            f"Firewall: hooks length {len(hooks)} does not match texts length {len(text_list)}"
        )
    if tool_names is not None and len(tool_names) != len(text_list):
        raise ValueError(
            "Firewall: tool_names length "
            f"{len(tool_names)} does not match texts length {len(text_list)}"
        )
    if metadata is not None and len(metadata) != len(text_list):
        raise ValueError(
            f"Firewall: metadata length {len(metadata)} does not match texts length "
            f"{len(text_list)}"
        )
    if governance is not None and len(governance) != len(text_list):
        raise ValueError(
            f"Firewall: governance length {len(governance)} does not match texts length "
            f"{len(text_list)}"
        )

    payload: dict[str, Any] = {"texts": text_list}
    if mode is not None:
        payload["mode"] = mode
    if review is not None:
        payload["review"] = review
    if hooks:
        payload["hooks"] = [hook_value(h) for h in hooks]
    if tool_names:
        payload["tool_names"] = list(tool_names)
    payload["metadata"] = [
        _sdk_metadata(
            metadata[index] if metadata is not None else None,
            request_id=request_id,
            input_index=index,
            governance=governance[index] if governance is not None else None,
        )
        for index in range(len(text_list))
    ]
    if governance is not None:
        payload["resources"] = [
            _governance_resource_to_wire(context.resource)
            if context is not None and context.resource is not None else None
            for context in governance
        ]
    return text_list, payload


def _new_classify_event(
    *,
    text: str,
    hook: HookLabel | str | None,
    tool_name: str | None,
    result: BlockResult,
) -> ClassifyEvent:
    effective_mode = result.mode or _LEGACY_RESPONSE_MODE
    return ClassifyEvent(
        hook=normalize_hook_label(hook),
        tool_name=tool_name,
        text=text,
        result=result,
        blocked=result.blocked,
        mode=effective_mode,
        shadow_mode=effective_mode == "shadow",
    )


class Firewall:
    """Client for the Silmaril Firewall classify API."""

    def __init__(
        self,
        *,
        api_key: str,
        api_url: str,
        timeout: float = DEFAULT_TIMEOUT,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        review: ReviewLevel | None = None,
        on_classify: Callable[[ClassifyEvent], None] | None = None,
        session: requests.Session | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        max_queued: int = DEFAULT_MAX_QUEUED,
        outcomes: Outcomes | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Firewall: api_key is required")
        if not api_url:
            raise ValueError("Firewall: api_url is required")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"Firewall: timeout must be positive and finite, got {timeout}")
        if max_retries < 0:
            raise ValueError(f"Firewall: max_retries must be non-negative, got {max_retries}")
        validate_limits(max_concurrent, max_queued)
        self.max_concurrent = max_concurrent
        self.max_queued = max_queued
        self.api_key = api_key
        self.api_url = api_url
        self.timeout = timeout
        self.mode = _validate_mode(mode) if mode is not None else _legacy_mode(shadow_mode)
        self.shadow_mode = self.mode == "shadow"
        self.review = _validate_review(review) if review is not None else None
        self.on_classify = on_classify
        self.max_retries = max_retries
        self._session = session or requests.Session()
        self._pending = PendingVerdicts(max_concurrent, max_queued)
        self._verdicts = VerdictCache()
        self._route = ClassifyRoute.from_api_url(api_url)
        self._outcomes = snapshot_outcomes(outcomes)
        merge_outcomes(self._outcomes)

    def _rules(self, hook: HookLabel | str | None, *layers: Outcomes | None) -> Rules:
        """The outcome rules for one call: the client's, then each later layer's, for its hook."""
        return rules_for(merge_outcomes(self._outcomes, *layers), hook)

    def _outcomes_hash(self, hook: HookLabel | str | None, *layers: Outcomes | None) -> str | None:
        """Identify the rules a check with this hook is enforced under, for remembered verdicts."""
        return outcomes_hash(self._rules(hook, *layers))

    def classify(
        self,
        text: str,
        *,
        hook: HookLabel | str | None = None,
        tool_name: str | None = None,
        metadata: ClassificationMetadata | None = None,
        governance: GovernanceContext | None = None,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        review: ReviewLevel | None = None,
        request_id: str | None = None,
        outcomes: Outcomes | None = None,
    ) -> BlockResult:
        """Classify a single text and enforce the backend decision.

        ``outcomes`` are added to the client's. Their prompts are sent and no
        handler runs: a block in Block mode raises.
        """
        event = self._classified(
            text,
            hook=hook,
            tool_name=tool_name,
            metadata=metadata,
            governance=governance,
            mode=mode,
            shadow_mode=shadow_mode,
            review=review,
            request_id=request_id,
            outcomes=outcomes,
        )
        if event.blocked and event.mode == "block":
            raise FirewallBlockedException(
                prompt_text=text,
                hook=event.hook,
                tool_name=tool_name,
                result=event.result,
            )
        return event.result

    def _verdict(self, text: str, **request: Any) -> BlockResult:
        """Classify one text and report it to ``on_classify`` without enforcing the decision."""
        return self._classified(text, **request).result

    def _classified(
        self,
        text: str,
        *,
        hook: HookLabel | str | None = None,
        tool_name: str | None = None,
        metadata: ClassificationMetadata | None = None,
        governance: GovernanceContext | None = None,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        review: ReviewLevel | None = None,
        request_id: str | None = None,
        outcomes: Outcomes | None = None,
    ) -> ClassifyEvent:
        result = self._classify_raw(
            text,
            hook=hook,
            tool_name=tool_name,
            metadata=metadata,
            governance=governance,
            request_id=request_id or str(uuid4()),
            mode=self._effective_mode(mode, shadow_mode),
            review=self._effective_review(review),
            outcomes=wire_outcomes(self._rules(hook, outcomes)),
        )
        event = self._new_classify_event(text=text, hook=hook, tool_name=tool_name, result=result)
        self._fire_on_classify(event)
        return event

    def _enforce(
        self,
        result: BlockResult,
        *,
        text: str,
        proceed: Callable[[], Any],
        hook: HookLabel | str | None = None,
        tool_name: str | None = None,
        metadata: ClassificationMetadata | None = None,
        outcomes: Outcomes | None = None,
    ) -> Any:
        """Enforce one verdict: run the handlers of the outcomes it triggered, ending in ``proceed``."""
        return run_handlers(
            self._rules(hook, outcomes),
            OutcomeContext(
                outcome="",
                result=result,
                text=text,
                hook=normalize_hook_label(hook) if hook is not None else None,
                tool_name=tool_name,
                metadata=metadata,
                _respond=_as_result,
            ),
            proceed,
        )

    def classify_batch(
        self,
        texts: Sequence[str],
        *,
        hooks: Sequence[HookLabel | str | None] | None = None,
        tool_names: Sequence[str | None] | None = None,
        metadata: Sequence[ClassificationMetadata | None] | None = None,
        governance: Sequence[GovernanceContext | None] | None = None,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        review: ReviewLevel | None = None,
        request_id: str | None = None,
    ) -> list[BlockResult]:
        """Classify multiple independent texts and enforce the backend decisions.

        .. deprecated:: 1.1.0
            Send one ``classify()`` per input. A batch cannot carry custom outcomes.

        A ``None`` entry in ``hooks`` uses the API default for that item.
        """
        warnings.warn(_BATCH_DEPRECATION, DeprecationWarning, stacklevel=2)
        if any(wire_outcomes(self._rules(hook)) is not None for hook in (hooks or [None])):
            raise OutcomesCompatibilityError(
                "classify_batch() cannot send custom outcomes; send one classify() per input"
            )
        request_id_value = request_id or str(uuid4())
        requested_mode = self._effective_mode(mode, shadow_mode)
        requested_review = self._effective_review(review)
        # Observers can mutate the caller's inputs while we report the results.
        sent_texts = list(texts)
        sent_hooks = list(hooks) if hooks is not None else None
        sent_tool_names = list(tool_names) if tool_names is not None else None
        results = self._classify_batch_raw(
            sent_texts,
            hooks=sent_hooks,
            tool_names=sent_tool_names,
            metadata=metadata,
            governance=governance,
            request_id=request_id_value,
            mode=requested_mode,
            review=requested_review,
        )
        blocked: list[BlockedBatchItem] = []
        for index, result in enumerate(results):
            text = sent_texts[index]
            hook = sent_hooks[index] if sent_hooks is not None else None
            tool_name = sent_tool_names[index] if sent_tool_names is not None else None
            event = self._new_classify_event(
                text=text,
                hook=hook,
                tool_name=tool_name,
                result=result,
            )
            self._fire_on_classify(event)
            if event.blocked and event.mode == "block":
                blocked.append(
                    BlockedBatchItem(
                        index=index,
                        text=text,
                        hook=event.hook,
                        tool_name=tool_name,
                        result=result,
                    )
                )
        if blocked:
            raise BatchFirewallBlockedException(blocked=blocked, results=results)
        return results

    def protect(
        self,
        operation: Callable[[], _Result],
        *,
        text: str,
        hook: HookLabel | str | None = None,
        tool_name: str | None = None,
        metadata: ClassificationMetadata | None = None,
        governance: GovernanceContext | None = None,
        mode: FirewallMode | None = None,
        review: ReviewLevel | None = None,
        request_id: str | None = None,
        output: Callable[[_Result], str] | None = None,
        outcomes: Outcomes | None = None,
    ) -> _Result:
        """Run an operation while its input is classified and withhold a blocked result.

        In Block mode each triggered outcome's handler runs in dispatch order. One
        that returns a value replaces the result; one that returns nothing without
        calling ``call_next()`` keeps the block.
        """
        metadata = snapshot(metadata)
        outcomes = snapshot_outcomes(outcomes)
        self._rules(hook, outcomes)
        classify = partial(
            self._verdict, metadata=metadata, mode=mode, review=review, outcomes=outcomes
        )
        conversation = conversation_id(metadata)
        enforcing = _enforces(self._effective_mode(mode, None))
        pending = self._pending.submit(
            partial(
                classify,
                text,
                hook=hook,
                tool_name=tool_name,
                governance=governance,
                request_id=request_id,
            ),
            conversation,
            background=not enforcing,
        )
        try:
            result = operation()
        except BaseException:
            if enforcing:
                pending.cancel()
            raise
        if not enforcing:
            if output is not None:
                self._pending.submit(
                    partial(classify, output(result), hook=HookLabel.LLM_OUTPUT),
                    conversation,
                    background=True,
                )
            return result
        joined: list[_Result] = []

        def join() -> _Result:
            joined.append(result)
            return result

        enforced = self._enforce(
            pending.result(),
            text=text,
            proceed=join,
            hook=hook,
            tool_name=tool_name,
            metadata=metadata,
            outcomes=outcomes,
        )
        if not joined or output is None:
            return cast(_Result, enforced)
        generated = output(enforced)
        return cast(
            _Result,
            self._enforce(
                self._pending.submit(
                    partial(classify, generated, hook=HookLabel.LLM_OUTPUT), conversation
                ).result(),
                text=generated,
                proceed=lambda: enforced,
                hook=HookLabel.LLM_OUTPUT,
                metadata=metadata,
                outcomes=outcomes,
            ),
        )

    def flush(self) -> None:
        """Wait for every check queued on this client, foreground or background.

        ``protect()`` and the parallel or background checks of framework handlers
        are queued. Direct ``classify()`` and ``classify_batch()`` calls are not,
        and the operation that ``protect()`` runs is not awaited.
        Calling this from a callback for a check on this queue raises
        `RuntimeError` because that check is still running.
        Raises `OutcomesCompatibilityError` once when a background check's
        custom outcomes were not evaluated.
        """
        unevaluated = self._pending.unevaluated
        unevaluated.enter()
        completed = False
        try:
            self._pending.drain()
            completed = True
        finally:
            error = unevaluated.leave(completed=completed)
        if error is not None:
            raise error

    def as_langchain_handler(self, **options: Any) -> Any:
        """Create a synchronous LangChain callback handler."""
        from silmaril_security.sdk.langchain import SilmarilFirewallHandler

        return SilmarilFirewallHandler(self, **options)

    def as_async_langchain_handler(self, **options: Any) -> Any:
        """Create an asynchronous LangChain callback handler."""
        from silmaril_security.sdk.langchain import AsyncSilmarilFirewallHandler

        return AsyncSilmarilFirewallHandler(self, **options)

    def _classify_raw(
        self,
        text: str,
        *,
        hook: HookLabel | str | None = None,
        tool_name: str | None = None,
        metadata: ClassificationMetadata | None = None,
        governance: GovernanceContext | None = None,
        request_id: str,
        mode: FirewallMode | None = None,
        review: ReviewLevel | None = None,
        outcomes: Mapping[str, str] | None = None,
    ) -> BlockResult:
        requested_review = self._effective_review(review)
        payload = _single_payload(
            text,
            hook=hook,
            tool_name=tool_name,
            metadata=metadata,
            governance=governance,
            request_id=request_id,
            mode=mode,
            review=requested_review,
            outcomes=outcomes,
        )
        return self._decide(payload, expected_length=1, mode=mode, review=requested_review)[0]

    def _classify_batch_raw(
        self,
        texts: Sequence[str],
        *,
        hooks: Sequence[HookLabel | str | None] | None = None,
        tool_names: Sequence[str | None] | None = None,
        metadata: Sequence[ClassificationMetadata | None] | None = None,
        governance: Sequence[GovernanceContext | None] | None = None,
        request_id: str,
        mode: FirewallMode | None = None,
        review: ReviewLevel | None = None,
    ) -> list[BlockResult]:
        requested_review = self._effective_review(review)
        text_list, payload = _batch_payload(
            texts,
            hooks=hooks,
            tool_names=tool_names,
            metadata=metadata,
            governance=governance,
            request_id=request_id,
            mode=mode,
            review=requested_review,
        )
        return self._decide(
            payload, expected_length=len(text_list), mode=mode, review=requested_review
        )

    def _decide(
        self,
        payload: dict[str, Any],
        *,
        expected_length: int,
        mode: FirewallMode | None,
        review: ReviewLevel | None,
    ) -> list[BlockResult]:
        try:
            return self._answer(payload, expected_length=expected_length, mode=mode, review=review)
        except SilmarilApiError as error:
            refused = _refused_outcomes(payload, error)
            if refused is None:
                raise
            raise refused from error

    def _answer(
        self,
        payload: dict[str, Any],
        *,
        expected_length: int,
        mode: FirewallMode | None,
        review: ReviewLevel | None,
    ) -> list[BlockResult]:
        outcomes_sent = "outcomes" in payload
        if outcomes_sent and self._route.legacy:
            raise OutcomesCompatibilityError("the deployment serves version 1 only")
        decode = partial(
            _block_results,
            expected_length=expected_length,
            mode=mode,
            review=review,
            outcomes_sent=outcomes_sent,
        )
        body = json.dumps(payload)
        version1 = json.dumps(_version1_payload(payload)) if outcomes_sent else body
        unserved: SilmarilApiError | None = None
        if not self._route.legacy:
            try:
                return decode(self._post_json(self._route.v2_url, body))
            except SilmarilApiError as error:
                if not is_fallback_status(error.status):
                    raise
                unserved = error
        results = _block_results(
            self._post_json(self._route.v1_url, version1),
            expected_length=expected_length,
            mode=mode,
            review=review,
        )
        self._route.legacy = True
        if outcomes_sent:
            raise OutcomesCompatibilityError("the deployment serves version 1 only") from unserved
        return results

    def _post_json(self, url: str, body: str) -> Any:
        max_retries = _retry_budget(self.max_retries)
        for attempt in range(max_retries + 1):
            try:
                response = self._session.post(
                    url,
                    data=body,
                    headers={
                        "x-api-key": self.api_key,
                        "content-type": "application/json",
                    },
                    timeout=self.timeout,
                    allow_redirects=False,
                    stream=True,
                )
                try:
                    if response.status_code < 300:
                        return response.json()
                    if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == max_retries:
                        try:
                            error_body = _read_capped_error_body(response)
                        except requests.RequestException:
                            if (
                                url == self._route.v2_url
                                and is_fallback_status(response.status_code)
                            ):
                                error_body = ""
                            else:
                                raise
                        raise SilmarilApiError(
                            status=response.status_code,
                            status_text=getattr(response, "reason", "") or "",
                            body=error_body,
                        )
                finally:
                    _close_response(response)
            except requests.exceptions.JSONDecodeError:
                # A malformed successful response is not a transport failure.
                raise
            except requests.RequestException:
                if attempt < max_retries:
                    self._sleep_before_retry(attempt, None)
                    continue
                raise

            self._sleep_before_retry(attempt, response)

        raise RuntimeError("Firewall: exhausted retries")

    def _sleep_before_retry(self, attempt: int, response: requests.Response | None) -> None:
        retry_after = (
            _retry_after_seconds(response.headers.get("Retry-After"))
            if response is not None
            else None
        )
        wait = retry_after if retry_after is not None else min(2**attempt, _MAX_BACKOFF_SECONDS)
        LOG.debug("retrying firewall request in %.2fs after attempt %d", wait, attempt + 1)
        time.sleep(wait)

    def _effective_mode(
        self,
        mode: FirewallMode | None,
        shadow_mode: bool | None,
    ) -> FirewallMode | None:
        return _effective_mode(self.mode, mode, shadow_mode)

    def _effective_review(self, review: ReviewLevel | None) -> ReviewLevel | None:
        return _effective_review(self.review, review)

    def _new_classify_event(
        self,
        *,
        text: str,
        hook: HookLabel | str | None,
        tool_name: str | None,
        result: BlockResult,
    ) -> ClassifyEvent:
        return _new_classify_event(text=text, hook=hook, tool_name=tool_name, result=result)

    def _fire_on_classify(self, event: ClassifyEvent) -> None:
        if self.on_classify is None:
            return
        try:
            self.on_classify(event)
        except Exception:
            LOG.warning("on_classify callback raised", exc_info=True)


SilmarilFirewall = Firewall
