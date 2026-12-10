# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Native asynchronous Silmaril Firewall client."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar, cast
from uuid import uuid4

from silmaril_security.sdk._classify_contract import ClassifyRoute, is_fallback_status
from silmaril_security.sdk._pending import (
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_MAX_QUEUED,
    QUEUED,
    AsyncPendingVerdicts,
    conversation_id,
    decide_beside,
    release_slot,
    snapshot,
    validate_limits,
)
from silmaril_security.sdk._rules import (
    Rules,
    merge_outcomes,
    outcomes_hash,
    rules_for,
    run_handlers_async,
    snapshot_outcomes,
    wire_outcomes,
)
from silmaril_security.sdk._verdicts import VerdictCache
from silmaril_security.sdk.exceptions import (
    BatchFirewallBlockedException,
    FirewallBlockedException,
    OutcomesCompatibilityError,
    SilmarilApiError,
)
from silmaril_security.sdk.firewall import (
    _BATCH_DEPRECATION,
    _MAX_BACKOFF_SECONDS,
    _MAX_ERROR_BODY_BYTES,
    _RETRYABLE_STATUS_CODES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    _as_result,
    _batch_payload,
    _block_results,
    _effective_mode,
    _effective_review,
    _enforces,
    _new_classify_event,
    _refused_outcomes,
    _retry_after_seconds,
    _retry_budget,
    _single_payload,
    _validate_mode,
    _validate_review,
    _version1_payload,
)
from silmaril_security.sdk.hooks import HookLabel, normalize_hook_label
from silmaril_security.sdk.types import (
    BlockedBatchItem,
    BlockResult,
    ClassificationMetadata,
    ClassifyEvent,
    FirewallMode,
    GovernanceContext,
    OutcomeContext,
    Outcomes,
    ReviewLevel,
)

if TYPE_CHECKING:
    import httpx

LOG = logging.getLogger("silmaril_security.sdk")
_Result = TypeVar("_Result")


@dataclass(slots=True)
class _RequestScope:
    active: bool = True


async def _aread_capped_error_body(
    response: Any,
    transport_error: type[BaseException],
    limit: int = _MAX_ERROR_BODY_BYTES,
) -> str:
    """Read at most ``limit`` bytes of a streamed error body."""
    chunks: list[bytes] = []
    remaining = limit
    try:
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            if len(chunk) >= remaining:
                chunks.append(chunk[:remaining])
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except transport_error:
        # A stream that breaks before the cap is a transport failure, so it
        # follows the retry policy instead of reporting a partial error body.
        raise
    except Exception:
        LOG.debug("failed to read firewall error body", exc_info=True)
    return b"".join(chunks).decode("utf-8", errors="replace")


class AsyncFirewall:
    """Async client for the Silmaril Firewall classify API."""

    def __init__(
        self,
        *,
        api_key: str,
        api_url: str,
        timeout: float = DEFAULT_TIMEOUT,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        review: ReviewLevel | None = None,
        on_classify: Callable[[ClassifyEvent], None | Awaitable[None]] | None = None,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        max_queued: int = DEFAULT_MAX_QUEUED,
        outcomes: Outcomes | None = None,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - exercised by packaging consumers
            raise ImportError(
                'AsyncFirewall requires the async extra: pip install "silmaril-security-sdk[async]"'
            ) from exc

        if not api_key:
            raise ValueError("Firewall: api_key is required")
        if not api_url:
            raise ValueError("Firewall: api_url is required")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"Firewall: timeout must be positive and finite, got {timeout}")
        if max_retries < 0:
            raise ValueError(f"Firewall: max_retries must be non-negative, got {max_retries}")
        validate_limits(max_concurrent, max_queued)

        self.api_key = api_key
        self.api_url = api_url
        self.timeout = timeout
        self.mode = (
            _validate_mode(mode)
            if mode is not None
            else ("shadow" if shadow_mode else "block" if shadow_mode is False else None)
        )
        self.shadow_mode = self.mode == "shadow"
        self.review = _validate_review(review) if review is not None else None
        self.on_classify = on_classify
        self.max_retries = max_retries
        self._httpx = httpx
        self._route = ClassifyRoute.from_api_url(api_url)
        self._client = http_client
        self._owns_client = http_client is None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing = False
        self._closed = False
        self._active_requests = 0
        self._request_scopes: ContextVar[tuple[_RequestScope, ...]] = ContextVar(
            "firewall_request_scopes", default=()
        )
        self._idle = asyncio.Event()
        self._idle.set()
        self._close_task: asyncio.Task[None] | None = None
        self._pending = AsyncPendingVerdicts(max_concurrent, max_queued)
        self._verdicts = VerdictCache()
        self._outcomes = snapshot_outcomes(outcomes)
        merge_outcomes(self._outcomes)

    async def __aenter__(self) -> AsyncFirewall:
        self._ensure_client()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop accepting work, drain active requests, then close an SDK-owned client.

        New classifications are rejected as soon as shutdown starts, while requests
        that are already sending or waiting to retry run to completion. Close is
        idempotent, every caller returns only once an SDK-owned client is actually
        closed, and a caller-injected client stays caller-owned.

        Closing from inside one's own in-flight request raises ``RuntimeError``
        without starting shutdown, because draining would deadlock on the calling
        task and closing early would break that task's own request. An
        ``on_classify`` callback runs after its request completes, so closing from
        a callback is supported.

        Cancelling a task that is awaiting ``aclose()`` cancels only that waiter.
        The drain-and-close work continues on a shared close task, so an SDK-owned
        pool is not leaked. A failed close is logged, re-raised to remaining
        waiters, and can be retried; it does not leave a permanent closing state.
        """
        if self._closed:
            return
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif loop is not self._loop:
            raise RuntimeError("AsyncFirewall cannot be used from a different event loop")
        if any(scope.active for scope in self._request_scopes.get()):
            raise RuntimeError(
                "AsyncFirewall.aclose() cannot be called from inside an active "
                "classification or its child tasks; close it after the call returns"
            )
        blocker = self._pending.skip(asyncio.current_task())
        try:
            await asyncio.shield(self._ensure_close_task())
        finally:
            self._pending.unskip(blocker)

    def _ensure_close_task(self) -> asyncio.Task[None]:
        if self._close_task is None:
            self._closing = True
            self._pending.closing = True
            task = asyncio.get_running_loop().create_task(self._drain_and_close())
            task.add_done_callback(self._observe_close_task)
            self._close_task = task
        return self._close_task

    async def _drain_and_close(self) -> None:
        try:
            await self._pending.drain(closing=True)
            if self._active_requests:
                await self._idle.wait()
            if self._owns_client and self._client is not None:
                await self._client.aclose()
            self._closed = True
        except BaseException:
            self._closing = False
            self._pending.closing = False
            self._close_task = None
            raise

    def _observe_close_task(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            LOG.warning("AsyncFirewall close task was cancelled")
            return
        exc = task.exception()
        if exc is not None:
            LOG.warning("AsyncFirewall close failed", exc_info=exc)

    async def classify(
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
        """Classify one text without blocking the event loop.

        ``outcomes`` are added to the client's. Their prompts are sent and no
        handler runs: a block in Block mode raises.
        """
        event = await self._classified(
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

    def _rules(self, hook: HookLabel | str | None, *layers: Outcomes | None) -> Rules:
        """The outcome rules for one call: the client's, then each later layer's, for its hook."""
        return rules_for(merge_outcomes(self._outcomes, *layers), hook)

    def _outcomes_hash(self, hook: HookLabel | str | None, *layers: Outcomes | None) -> str | None:
        """Identify the rules a check with this hook is enforced under, for remembered verdicts."""
        return outcomes_hash(self._rules(hook, *layers))

    async def _verdict(self, text: str, **request: Any) -> BlockResult:
        """Classify one text and report it to ``on_classify`` without enforcing the decision."""
        return (await self._classified(text, **request)).result

    async def _classified(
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
        result = await self._classify_raw(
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
        event = _new_classify_event(text=text, hook=hook, tool_name=tool_name, result=result)
        await self._fire_on_classify(event)
        return event

    async def _enforce(
        self,
        result: BlockResult,
        *,
        text: str,
        proceed: Callable[[], Awaitable[Any]],
        hook: HookLabel | str | None = None,
        tool_name: str | None = None,
        metadata: ClassificationMetadata | None = None,
        outcomes: Outcomes | None = None,
    ) -> Any:
        """Enforce one verdict: run the handlers of the outcomes it triggered, ending in ``proceed``."""
        return await run_handlers_async(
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

    async def classify_batch(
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
        """Classify independent texts in one async request.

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
        # Results must describe the request that was sent, so the inputs are
        # snapshotted before the caller can mutate them during the await.
        sent_texts = list(texts)
        sent_hooks = list(hooks) if hooks is not None else None
        sent_tool_names = list(tool_names) if tool_names is not None else None
        results = await self._classify_batch_raw(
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
            hook = sent_hooks[index] if sent_hooks is not None else None
            tool_name = sent_tool_names[index] if sent_tool_names is not None else None
            event = _new_classify_event(
                text=sent_texts[index],
                hook=hook,
                tool_name=tool_name,
                result=result,
            )
            await self._fire_on_classify(event)
            if event.blocked and event.mode == "block":
                blocked.append(
                    BlockedBatchItem(
                        index=index,
                        text=sent_texts[index],
                        hook=event.hook,
                        tool_name=tool_name,
                        result=result,
                    )
                )
        if blocked:
            raise BatchFirewallBlockedException(blocked=blocked, results=results)
        return results

    async def protect(
        self,
        operation: Callable[[], Awaitable[_Result]],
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
        that returns a value without joining the operation replaces the result and
        cancels it; one that returns nothing without calling ``call_next()`` keeps
        the block.
        """
        self._check_client_lifecycle()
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
        if not enforcing:
            result = await operation()
            if output is not None:
                self._pending.submit(
                    partial(classify, output(result), hook=HookLabel.LLM_OUTPUT),
                    conversation,
                    background=True,
                )
            return result
        try:
            running = operation()
        except BaseException:
            pending.cancel()
            raise
        joined: list[_Result] = []

        async def decide(verdict: BlockResult, join: Callable[[], Awaitable[_Result]]) -> Any:
            async def proceed() -> _Result:
                joined.append(await join())
                return joined[0]

            return await self._enforce(
                verdict,
                text=text,
                proceed=proceed,
                hook=hook,
                tool_name=tool_name,
                metadata=metadata,
                outcomes=outcomes,
            )

        enforced = await decide_beside(pending, running, decide)
        if not joined or output is None:
            return cast(_Result, enforced)
        generated = output(enforced)

        async def keep() -> Any:
            return enforced

        return cast(
            _Result,
            await self._enforce(
                await self._pending.submit(
                    partial(classify, generated, hook=HookLabel.LLM_OUTPUT), conversation
                ),
                text=generated,
                proceed=keep,
                hook=HookLabel.LLM_OUTPUT,
                metadata=metadata,
                outcomes=outcomes,
            ),
        )

    async def flush(self) -> None:
        """Wait for every check queued on this client, foreground or background.

        ``protect()`` and the parallel or background checks of framework handlers
        are queued. Direct ``classify()`` and ``classify_batch()`` calls are not,
        and the operation that ``protect()`` runs is not awaited.
        """
        unevaluated = self._pending.unevaluated
        unevaluated.enter()
        completed = False
        try:
            await self._pending.drain(asyncio.current_task())
            completed = True
        finally:
            error = unevaluated.leave(completed=completed)
        if error is not None:
            raise error

    def as_async_langchain_handler(self, **options: Any) -> Any:
        """Create an asynchronous LangChain callback handler sharing this client."""
        from silmaril_security.sdk.langchain import AsyncSilmarilFirewallHandler

        return AsyncSilmarilFirewallHandler(self, **options)

    async def _classify_raw(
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
        return (await self._decide(payload, expected_length=1, mode=mode, review=requested_review))[
            0
        ]

    async def _classify_batch_raw(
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
        return await self._decide(
            payload, expected_length=len(text_list), mode=mode, review=requested_review
        )

    async def _decide(
        self,
        payload: dict[str, Any],
        *,
        expected_length: int,
        mode: FirewallMode | None,
        review: ReviewLevel | None,
    ) -> list[BlockResult]:
        try:
            return await self._answer(
                payload, expected_length=expected_length, mode=mode, review=review
            )
        except SilmarilApiError as error:
            refused = _refused_outcomes(payload, error)
            if refused is None:
                raise
            raise refused from error

    async def _answer(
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
        client = self._ensure_client()
        scope = _RequestScope()
        reset_scope = self._request_scopes.set((*self._request_scopes.get(), scope))
        self._begin_request()
        unserved: SilmarilApiError | None = None
        try:
            request = self._build_request(
                client,
                self._route.v1_url if self._route.legacy else self._route.v2_url,
                json=payload,
            )
            version1 = (
                self._build_request(client, self._route.v1_url, json=_version1_payload(payload))
                if outcomes_sent
                else None
            )
            if not self._route.legacy:
                try:
                    return decode(await self._post_json(client, request))
                except SilmarilApiError as error:
                    if not is_fallback_status(error.status):
                        raise
                    unserved = error
                request = version1 or self._build_request(
                    client, self._route.v1_url, content=request.content
                )
            results = _block_results(
                await self._post_json(client, request),
                expected_length=expected_length,
                mode=mode,
                review=review,
            )
            self._route.legacy = True
            if outcomes_sent:
                raise OutcomesCompatibilityError("the deployment serves version 1 only") from unserved
            return results
        finally:
            scope.active = False
            self._request_scopes.reset(reset_scope)
            self._end_request()

    def _build_request(
        self, client: httpx.AsyncClient, url: str | httpx.URL, **body: Any
    ) -> httpx.Request:
        # HTTPX replaces a URL's query with client-level params unless the URL
        # query is supplied as request params. Let public build_request() merge
        # them so URL values win on collisions and repeated values are retained.
        if getattr(client, "params", None):
            body["params"] = self._httpx.URL(url).params
        return client.build_request(
            "POST",
            url,
            headers={"x-api-key": self.api_key, "content-type": "application/json"},
            timeout=self.timeout,
            **body,
        )

    async def _post_json(self, client: httpx.AsyncClient, first_request: httpx.Request) -> Any:
        max_retries = _retry_budget(self.max_retries)
        v2_url = self._httpx.URL(self._route.v2_url)
        is_v2_attempt = (
            first_request.url.scheme,
            first_request.url.host,
            first_request.url.port,
            first_request.url.path,
        ) == (v2_url.scheme, v2_url.host, v2_url.port, v2_url.path)
        for attempt in range(max_retries + 1):
            request = (
                first_request
                if attempt == 0
                else self._build_request(client, first_request.url, content=first_request.content)
            )
            retry_after: str | None = None
            should_retry = False
            # Sending and streaming the body share one retry scope, so a
            # transport failure mid-download is retried like a failed send.
            try:
                response = await client.send(
                    request,
                    stream=True,
                    follow_redirects=False,
                )
                fallback_status = is_v2_attempt and is_fallback_status(response.status_code)
                cancelled = False
                try:
                    if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                        retry_after = response.headers.get("Retry-After")
                        should_retry = True
                    elif response.status_code >= 300:
                        # Read the error body as a capped stream so an oversized
                        # response is never buffered in full just to be truncated.
                        try:
                            error_body = await _aread_capped_error_body(
                                response, self._httpx.HTTPError
                            )
                        except self._httpx.HTTPError:
                            if fallback_status:
                                error_body = ""
                            else:
                                raise
                        raise SilmarilApiError(
                            status=response.status_code,
                            status_text=response.reason_phrase,
                            body=error_body,
                        )
                    else:
                        await response.aread()
                except asyncio.CancelledError:
                    cancelled = True
                    raise
                finally:
                    try:
                        await response.aclose()
                    except Exception as cleanup_error:
                        if not cancelled and not (
                            fallback_status and isinstance(cleanup_error, self._httpx.HTTPError)
                        ):
                            raise
            except self._httpx.HTTPError:
                if attempt < max_retries:
                    # A retryable response can advertise a delay before cleanup fails.
                    await self._sleep_before_retry(attempt, retry_after)
                    continue
                raise

            if should_retry:
                await self._sleep_before_retry(attempt, retry_after)
                continue
            return response.json()
        raise RuntimeError("Firewall: exhausted retries")

    def _begin_request(self) -> None:
        self._active_requests += 1
        self._idle.clear()

    def _end_request(self) -> None:
        self._active_requests -= 1
        if self._active_requests == 0:
            self._idle.set()

    def _check_client_lifecycle(self) -> None:
        if self._closed:
            raise RuntimeError("AsyncFirewall is closed")
        if self._closing and not QUEUED.get():
            raise RuntimeError("AsyncFirewall is closing")
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif loop is not self._loop:
            raise RuntimeError("AsyncFirewall cannot be used from a different event loop")
        if self._client is not None and getattr(self._client, "is_closed", False):
            raise RuntimeError("AsyncFirewall HTTP client is closed")

    def _ensure_client(self) -> Any:
        self._check_client_lifecycle()
        if self._client is None:
            self._client = self._httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
            )
        return self._client

    async def _sleep_before_retry(self, attempt: int, retry_after: str | None) -> None:
        parsed_retry_after = _retry_after_seconds(retry_after)
        wait = (
            parsed_retry_after
            if parsed_retry_after is not None
            else min(2**attempt, _MAX_BACKOFF_SECONDS)
        )
        LOG.debug("retrying firewall request in %.2fs after attempt %d", wait, attempt + 1)
        await asyncio.sleep(wait)

    def _effective_mode(
        self,
        mode: FirewallMode | None,
        shadow_mode: bool | None,
    ) -> FirewallMode | None:
        return _effective_mode(self.mode, mode, shadow_mode)

    def _effective_review(self, review: ReviewLevel | None) -> ReviewLevel | None:
        return _effective_review(self.review, review)

    async def _fire_on_classify(self, event: ClassifyEvent) -> None:
        release_slot()
        if self.on_classify is None:
            return
        try:
            callback_result = self.on_classify(event)
            if inspect.isawaitable(callback_result):
                await callback_result
        except Exception:
            LOG.warning("on_classify callback raised", exc_info=True)
