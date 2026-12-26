# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Optional LangChain callback handlers for Silmaril Firewall."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import wait
from functools import partial
from typing import Any, TypeVar
from uuid import UUID, uuid4

from silmaril_security.sdk._pending import (
    AsyncPendingVerdicts,
    Deferred,
    _retrieve,
    conversation_id,
    observer_retries,
    release_slot,
)
from silmaril_security.sdk._rules import (
    CONTINUED,
    merge_outcomes,
    run_handlers,
    run_handlers_async,
    sent_outcomes,
    snapshot_outcomes,
)
from silmaril_security.sdk._thread_identity import (
    ThreadRuns,
    reject_conversation_options,
    thread_identity,
    track_callback,
)
from silmaril_security.sdk._utils import (
    extract_last_user_text,
    extract_text_from_documents,
    extract_text_from_llm_result,
    extract_text_from_prompts,
    extract_text_from_tool_input,
    find_last_user_message,
)
from silmaril_security.sdk._verdicts import VerdictKey, verdict_key
from silmaril_security.sdk.async_firewall import AsyncFirewall
from silmaril_security.sdk.exceptions import (
    FirewallBlockedException,
    FirewallMiddlewareError,
    OutcomesCompatibilityError,
    ReviewCompatibilityError,
)
from silmaril_security.sdk.firewall import Firewall
from silmaril_security.sdk.hooks import (
    FIREWALL_HOOK_TO_LABEL,
    FirewallHook,
    HookLabel,
    resolve_hooks,
)
from silmaril_security.sdk.types import (
    BlockResult,
    ClassificationMetadata,
    ClassifyEvent,
    FirewallMode,
    OutcomeContext,
    Outcomes,
)

try:
    from langchain_core.callbacks import AsyncCallbackHandler, BaseCallbackHandler
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
    from langchain_core.runnables import Runnable, RunnableBinding, RunnableConfig
    from langchain_core.runnables.base import RunnableBindingBase
    from langchain_core.runnables.fallbacks import RunnableWithFallbacks
    from langchain_core.tools import BaseTool

    from silmaril_security.sdk._langchain_runnable import (
        PreservingRunnable,
        register_handler,
        reply_text,
    )
except ImportError as exc:  # pragma: no cover - exercised by packaging consumers
    raise ImportError(
        "LangChain support requires the langchain extra: "
        'pip install "silmaril-security-sdk[langchain]"'
    ) from exc

LOG = logging.getLogger("silmaril_security.sdk.langchain")
MAX_HELD_CHUNKS = 1024
_DEFERRED_LABELS = frozenset({HookLabel.USER_INPUT, HookLabel.TOOL_RESPONSE})
_Input = TypeVar("_Input")
_Output = TypeVar("_Output")


class _OutcomeReply(FirewallBlockedException):
    """Carries a handler's replacement result from a callback to the protected runnable.

    Wherever nothing can return it, it is the block the outcome would have been.
    """

    def __init__(self, blocked: FirewallBlockedException, content: Any, answerer: Any) -> None:
        super().__init__(
            prompt_text=blocked.prompt_text,
            hook=blocked.hook,
            tool_name=blocked.tool_name,
            result=blocked.result,
            run_id=blocked.run_id,
        )
        self.content = content
        self.answerer = answerer

    def __str__(self) -> str:
        return f"{super().__str__()}; an outcome handler supplied a reply"


def _outcome_context(
    answerer: Any,
    blocked: Callable[[], FirewallBlockedException],
    text: str,
    metadata: ClassificationMetadata,
    tool_input: Any = None,
) -> OutcomeContext:
    """What an outcome handler sees. Only a protected runnable's own run can return a reply."""
    block = blocked()

    def raise_block() -> Any:
        raise blocked()

    return OutcomeContext(
        outcome="",
        result=block.result,
        text=text,
        hook=block.hook,
        tool_name=block.tool_name,
        tool_input=tool_input,
        metadata=metadata,
        _block=raise_block,
        _respond=lambda content: _reply_or_block(answerer, blocked, content),
    )


def _reply_or_block(
    answerer: Any, blocked: Callable[[], FirewallBlockedException], content: Any
) -> _OutcomeReply:
    """A protected runnable's own run returns a reply; a callback handler or an inner step blocks."""
    if answerer is None:
        raise blocked()
    return _OutcomeReply(blocked(), content, answerer)


def _settle_handlers(
    answerer: Any, returned: Any, blocked: Callable[[], FirewallBlockedException]
) -> None:
    """Raise unless the handlers let the event continue. A callback cannot return a value."""
    if isinstance(returned, _OutcomeReply):
        raise returned
    if returned is not CONTINUED:
        raise blocked() if answerer is None else _OutcomeReply(blocked(), returned, answerer)


class SilmarilFirewallHandler(BaseCallbackHandler):
    """Synchronous LangChain callback handler.

    Infrastructure errors are fail-open by default. Set ``fail_open=False`` to
    propagate API and transport failures.
    """

    raise_error: bool = True
    run_inline: bool = True

    def __init__(
        self,
        firewall: Firewall,
        *,
        hooks: Iterable[FirewallHook | str] | None = None,
        include_system: bool = True,
        include_tool: bool = True,
        fail_open: bool = True,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        on_classify: Callable[[ClassifyEvent], None] | None = None,
        logger: logging.Logger | None = None,
        parallel: bool = False,
        outcomes: Outcomes | None = None,
        **removed_options: Any,
    ) -> None:
        reject_conversation_options(removed_options)
        if removed_options:
            raise TypeError(f"Unexpected options: {sorted(removed_options)}")
        super().__init__()
        self._thread_runs = ThreadRuns()
        self._deferred = Deferred()
        self.firewall = firewall
        self.outcomes = snapshot_outcomes(outcomes)
        merge_outcomes(firewall._outcomes, self.outcomes)
        self._replies = False
        self._replies_from_any_run = False
        self._enabled_hooks = resolve_hooks(hooks)
        self.include_system = include_system
        self.include_tool = include_tool
        self.fail_open = fail_open
        self.mode = firewall._effective_mode(mode, shadow_mode)
        self.shadow_mode = self.mode == "shadow"
        self.background = self.mode in ("shadow", "warn") and fail_open
        self.parallel = parallel
        self.on_classify = on_classify
        self.logger = logger or LOG

    @track_callback(start=True)
    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._check(run_id)

    @track_callback(start=False)
    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._settle_root(run_id)

    @track_callback(start=False)
    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if self._thread_runs.root(run_id) == str(run_id):
            self._deferred.abandon(str(run_id))

    on_llm_error = on_chain_error
    on_tool_error = on_chain_error
    on_retriever_error = on_chain_error

    def on_llm_new_token(self, token: str, *, run_id: UUID, **kwargs: Any) -> None:
        self._check(run_id)

    def _fire_on_classify(self, event: ClassifyEvent) -> None:
        if self.on_classify is None:
            return
        try:
            with observer_retries():
                self.on_classify(event)
        except Exception:
            self.logger.warning("on_classify callback raised", exc_info=True)

    def _check(self, run_id: UUID | str) -> None:
        """Raise a deferred block that has already landed, without waiting for the rest."""
        scope = self._thread_runs.root(run_id)
        failure = self._deferred.failure(scope)
        if failure is not None:
            self._forget_root(scope, run_id)
            raise failure

    def _forget_root(self, scope: str, run_id: UUID | str) -> None:
        """A failed verdict stays visible to sibling callbacks until its root run ends."""
        if scope == str(run_id):
            self._deferred.abandon(scope)

    def _settle(self, run_id: UUID | str) -> None:
        """Wait for every verdict deferred by this execution before it proceeds."""
        scope = self._thread_runs.root(run_id)
        try:
            for pending in self._deferred.joined(scope):
                pending.result()
        except BaseException:
            self._forget_root(scope, run_id)
            raise
        self._deferred.settled(scope)

    def _settle_root(self, run_id: UUID | str) -> None:
        if self._thread_runs.root(run_id) == str(run_id):
            self._settle(run_id)

    def _classify(
        self,
        text: str,
        run_id: UUID | str,
        hook_label: HookLabel,
        tool_name: str | None = None,
        key: VerdictKey | None = None,
        tool_input: Any = None,
    ) -> None:
        metadata = self._thread_runs.metadata(run_id)
        classified = partial(self._classified, text, hook_label, tool_name, metadata)
        answers = self._replies and (self._replies_from_any_run or self._thread_runs.root(run_id) == str(run_id))
        answerer = self if answers else None
        decide = partial(
            self._decide, text, run_id, hook_label, tool_name, metadata, key, tool_input=tool_input, answerer=answerer
        )
        conversation = conversation_id(metadata)
        if self.background:
            self.firewall._pending.submit(lambda: decide(classified()), conversation, background=True)
        elif not self.parallel:
            decide(classified())
        elif hook_label in _DEFERRED_LABELS:
            pending = self.firewall._pending
            self._deferred.add(
                self._thread_runs.root(run_id),
                pending.then(pending.submit(classified, conversation), decide, partial(self._handled, hook_label)),
            )
        else:
            self._settle(run_id)
            decide(self.firewall._pending.submit(classified, conversation).result())

    def _classified(
        self, text: str, hook_label: HookLabel, tool_name: str | None, metadata: ClassificationMetadata,
    ) -> BlockResult | None:
        """The verdict for one text, or None when a failure is let through."""
        try:
            result = self.firewall._classify_raw(
                text,
                hook=hook_label,
                tool_name=tool_name,
                metadata=metadata,
                request_id=str(uuid4()),
                mode=self.mode,
                **sent_outcomes(self.firewall._rules(hook_label, self.outcomes)),
            )
        except (ReviewCompatibilityError, OutcomesCompatibilityError):
            raise
        except Exception:
            if not self.fail_open:
                raise
            self.logger.warning(
                "Firewall classification failed, allowing prompt through",
                exc_info=True,
            )
            return None
        effective_mode = self.mode or result.mode or "block"
        self._fire_on_classify(ClassifyEvent(
            hook=hook_label,
            tool_name=tool_name,
            text=text,
            result=result,
            blocked=result.blocked,
            mode=effective_mode,
            shadow_mode=effective_mode == "shadow",
        ))
        return result

    def _handled(self, hook_label: HookLabel, result: BlockResult | None) -> bool:
        """Whether outcome handlers will run for this verdict."""
        if result is None or not result.blocked or (self.mode or result.mode or "block") != "block":
            return False
        return any(rule.handler is not None for rule in self.firewall._rules(hook_label, self.outcomes).values())

    def _decide(
        self,
        text: str,
        run_id: UUID | str,
        hook_label: HookLabel,
        tool_name: str | None,
        metadata: ClassificationMetadata,
        key: VerdictKey | None,
        result: BlockResult | None,
        *,
        tool_input: Any = None,
        answerer: Any = None,
    ) -> None:
        """Enforce one reported verdict, running its outcome handlers outside the queue."""
        if result is None:
            return
        if result.blocked and (self.mode or result.mode or "block") == "block":
            blocked = partial(
                FirewallBlockedException,
                prompt_text=text,
                hook=hook_label,
                tool_name=tool_name,
                result=result,
                run_id=run_id,
            )
            returned = run_handlers(
                self.firewall._rules(hook_label, self.outcomes),
                _outcome_context(answerer, blocked, text, metadata, tool_input),
                lambda: CONTINUED,
            )
            _settle_handlers(answerer, returned, blocked)
            return
        self.firewall._verdicts.remember(key, False)

    @track_callback(start=True)
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.CHAT_MODEL_START not in self._enabled_hooks:
            return

        all_messages: list[Any] = []
        for batch in messages:
            all_messages.extend(batch)

        key = verdict_key(
            conversation_id(self._thread_runs.metadata(run_id)),
            find_last_user_message(all_messages),
            self.mode,
            self.firewall._outcomes_hash(
                FIREWALL_HOOK_TO_LABEL[FirewallHook.CHAT_MODEL_START], self.outcomes
            ),
        )
        if self.firewall._verdicts.get(key) is False:
            return
        text = extract_last_user_text(all_messages)
        if text:
            self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.CHAT_MODEL_START], key=key)


    @track_callback(start=True)
    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.LLM_START not in self._enabled_hooks:
            return
        text = extract_text_from_prompts(prompts)
        if text:
            self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.LLM_START])

    @track_callback(start=True)
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if not self.include_tool or FirewallHook.TOOL_START not in self._enabled_hooks:
            return
        text = extract_text_from_tool_input(input_str)
        if text:
            self._classify(
                text,
                run_id,
                FIREWALL_HOOK_TO_LABEL[FirewallHook.TOOL_START],
                tool_name=serialized.get("name") or kwargs.get("name"),
                tool_input=inputs if (inputs := kwargs.get("inputs")) is not None else input_str,
            )

    @track_callback(start=True)
    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.RETRIEVER_START not in self._enabled_hooks:
            return
        text = query.strip()
        if text:
            self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.RETRIEVER_START])

    @track_callback(start=False)
    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._settle(run_id)
        if FirewallHook.LLM_END not in self._enabled_hooks:
            return
        text = extract_text_from_llm_result(response)
        if text:
            self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.LLM_END])

    @track_callback(start=False)
    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if not self.include_tool or FirewallHook.TOOL_END not in self._enabled_hooks:
            return
        text = str(output).strip()
        if text:
            self._classify(
                text,
                run_id,
                FIREWALL_HOOK_TO_LABEL[FirewallHook.TOOL_END],
                tool_name=kwargs.get("name"),
            )
        self._settle_root(run_id)

    @track_callback(start=False)
    def on_retriever_end(
        self,
        documents: Sequence[Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.RETRIEVER_END not in self._enabled_hooks:
            return
        text = extract_text_from_documents(documents)
        if text:
            self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.RETRIEVER_END])
        self._settle_root(run_id)


class AsyncSilmarilFirewallHandler(AsyncCallbackHandler):
    """Asynchronous LangChain callback handler."""

    raise_error: bool = True
    run_inline: bool = True

    def __init__(
        self,
        firewall: Firewall | AsyncFirewall,
        *,
        hooks: Iterable[FirewallHook | str] | None = None,
        include_system: bool = True,
        include_tool: bool = True,
        fail_open: bool = True,
        mode: FirewallMode | None = None,
        shadow_mode: bool | None = None,
        on_classify: Callable[[ClassifyEvent], None | Awaitable[None]] | None = None,
        logger: logging.Logger | None = None,
        parallel: bool = False,
        outcomes: Outcomes | None = None,
        **removed_options: Any,
    ) -> None:
        reject_conversation_options(removed_options)
        if removed_options:
            raise TypeError(f"Unexpected options: {sorted(removed_options)}")
        super().__init__()
        self._thread_runs = ThreadRuns()
        self._deferred = Deferred()
        self._pending = (
            firewall._pending
            if isinstance(firewall, AsyncFirewall)
            else AsyncPendingVerdicts(firewall.max_concurrent, firewall.max_queued)
        )
        self._sync_handler = SilmarilFirewallHandler(
            firewall,
            hooks=hooks,
            include_system=include_system,
            include_tool=include_tool,
            fail_open=fail_open,
            mode=mode,
            shadow_mode=shadow_mode,
            on_classify=None,
            logger=logger,
            parallel=parallel,
            outcomes=outcomes,
        )
        self.on_classify = on_classify
        self.logger = logger or LOG

    @track_callback(start=True)
    async def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._check(run_id)

    @track_callback(start=False)
    async def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        await self._settle_root(run_id)

    @track_callback(start=False)
    async def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if self._thread_runs.root(run_id) == str(run_id):
            self._deferred.abandon(str(run_id))

    on_llm_error = on_chain_error
    on_tool_error = on_chain_error
    on_retriever_error = on_chain_error

    async def on_llm_new_token(self, token: str, *, run_id: UUID, **kwargs: Any) -> None:
        self._check(run_id)

    def _check(self, run_id: UUID | str) -> None:
        """Raise a deferred block that has already landed, without waiting for the rest."""
        scope = self._thread_runs.root(run_id)
        failure = self._deferred.failure(scope)
        if failure is not None:
            self._forget_root(scope, run_id)
            raise failure

    def _forget_root(self, scope: str, run_id: UUID | str) -> None:
        """A failed verdict stays visible to sibling callbacks until its root run ends."""
        if scope == str(run_id):
            self._deferred.abandon(scope)

    async def _settle(self, run_id: UUID | str) -> None:
        """Wait for every verdict deferred by this execution before it proceeds."""
        scope = self._thread_runs.root(run_id)
        try:
            for pending in self._deferred.joined(scope):
                await asyncio.shield(pending)
        except BaseException:
            self._forget_root(scope, run_id)
            raise
        self._deferred.settled(scope)

    async def flush(self) -> None:
        """Wait for every check queued on this handler, foreground or background.

        Parallel and background checks are queued; sequential checks are not.
        Raises `OutcomesCompatibilityError` when a background check's custom
        outcomes were not evaluated while this flush waited.
        """
        with self._pending.unevaluated.flushing():
            await self._pending.drain(asyncio.current_task())

    async def _settle_root(self, run_id: UUID | str) -> None:
        if self._thread_runs.root(run_id) == str(run_id):
            await self._settle(run_id)

    async def _fire_on_classify(self, event: ClassifyEvent) -> None:
        release_slot()
        if self.on_classify is None:
            return
        try:
            with observer_retries():
                result = self.on_classify(event)
                if inspect.isawaitable(result):
                    await result
        except Exception:
            self.logger.warning("on_classify callback raised", exc_info=True)

    async def _classify(
        self,
        text: str,
        run_id: UUID | str,
        hook_label: HookLabel,
        tool_name: str | None = None,
        key: VerdictKey | None = None,
        tool_input: Any = None,
    ) -> None:
        metadata = self._thread_runs.metadata(run_id)
        classified = partial(self._classified, text, hook_label, tool_name, metadata)
        handler = self._sync_handler
        answers = handler._replies and (handler._replies_from_any_run or self._thread_runs.root(run_id) == str(run_id))
        answerer = handler if answers else None
        decide = partial(
            self._decide, text, run_id, hook_label, tool_name, metadata, key, tool_input=tool_input, answerer=answerer
        )
        conversation = conversation_id(metadata)

        async def queued(checked: Awaitable[BlockResult | None]) -> None:
            await decide(await checked)

        async def deferred(submitted: asyncio.Future[BlockResult | None]) -> None:
            await decide(await asyncio.shield(submitted))

        if self._sync_handler.background:

            async def check() -> None:
                await decide(await classified())

            self._pending.submit(check, conversation, background=True)
        elif not self._sync_handler.parallel:
            await decide(await classified())
        elif hook_label in _DEFERRED_LABELS:
            submitted = self._pending.submit(classified, conversation)
            verdict = self._pending.track(deferred(submitted), submitted)
            verdict.add_done_callback(_retrieve)
            self._deferred.add(self._thread_runs.root(run_id), verdict)
        else:
            await self._settle(run_id)
            await queued(self._pending.submit(classified, conversation))

    async def _classified(
        self, text: str, hook_label: HookLabel, tool_name: str | None, metadata: ClassificationMetadata,
    ) -> BlockResult | None:
        """The verdict for one text, or None when a failure is let through."""
        handler = self._sync_handler
        try:
            result = await _async_classify_raw(
                self._sync_handler.firewall,
                text,
                hook=hook_label,
                tool_name=tool_name,
                metadata=metadata,
                request_id=str(uuid4()),
                mode=handler.mode,
                **sent_outcomes(handler.firewall._rules(hook_label, handler.outcomes)),
            )
        except (ReviewCompatibilityError, OutcomesCompatibilityError):
            raise
        except Exception:
            if not handler.fail_open:
                raise
            self.logger.warning(
                "Firewall classification failed, allowing prompt through",
                exc_info=True,
            )
            return None
        effective_mode = handler.mode or result.mode or "block"
        await self._fire_on_classify(ClassifyEvent(
            hook=hook_label,
            tool_name=tool_name,
            text=text,
            result=result,
            blocked=result.blocked,
            mode=effective_mode,
            shadow_mode=effective_mode == "shadow",
        ))
        return result

    async def _decide(
        self,
        text: str,
        run_id: UUID | str,
        hook_label: HookLabel,
        tool_name: str | None,
        metadata: ClassificationMetadata,
        key: VerdictKey | None,
        result: BlockResult | None,
        *,
        tool_input: Any = None,
        answerer: Any = None,
    ) -> None:
        """Enforce one reported verdict, running its outcome handlers outside the queue."""
        if result is None:
            return
        if result.blocked and (self._sync_handler.mode or result.mode or "block") == "block":
            blocked = partial(
                FirewallBlockedException,
                prompt_text=text,
                hook=hook_label,
                tool_name=tool_name,
                result=result,
                run_id=run_id,
            )

            async def continued() -> Any:
                return CONTINUED

            returned = await run_handlers_async(
                self._sync_handler.firewall._rules(hook_label, self._sync_handler.outcomes),
                _outcome_context(answerer, blocked, text, metadata, tool_input),
                continued,
            )
            _settle_handlers(answerer, returned, blocked)
            return
        self._sync_handler.firewall._verdicts.remember(key, False)

    @track_callback(start=True)
    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.CHAT_MODEL_START not in self._sync_handler._enabled_hooks:
            return
        all_messages: list[Any] = []
        for batch in messages:
            all_messages.extend(batch)
        key = verdict_key(
            conversation_id(self._thread_runs.metadata(run_id)),
            find_last_user_message(all_messages),
            self._sync_handler.mode,
            self._sync_handler.firewall._outcomes_hash(
                FIREWALL_HOOK_TO_LABEL[FirewallHook.CHAT_MODEL_START], self._sync_handler.outcomes
            ),
        )
        if self._sync_handler.firewall._verdicts.get(key) is False:
            return
        text = extract_last_user_text(all_messages)
        if text:
            await self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.CHAT_MODEL_START], key=key)

    @track_callback(start=True)
    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.LLM_START not in self._sync_handler._enabled_hooks:
            return
        text = extract_text_from_prompts(prompts)
        if text:
            await self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.LLM_START])

    @track_callback(start=True)
    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if not self._sync_handler.include_tool or FirewallHook.TOOL_START not in self._sync_handler._enabled_hooks:
            return
        text = extract_text_from_tool_input(input_str)
        if text:
            await self._classify(
                text,
                run_id,
                FIREWALL_HOOK_TO_LABEL[FirewallHook.TOOL_START],
                tool_name=serialized.get("name") or kwargs.get("name"),
                tool_input=inputs if (inputs := kwargs.get("inputs")) is not None else input_str,
            )

    @track_callback(start=True)
    async def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.RETRIEVER_START not in self._sync_handler._enabled_hooks:
            return
        text = query.strip()
        if text:
            await self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.RETRIEVER_START])

    @track_callback(start=False)
    async def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        await self._settle(run_id)
        if FirewallHook.LLM_END not in self._sync_handler._enabled_hooks:
            return
        text = extract_text_from_llm_result(response)
        if text:
            await self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.LLM_END])

    @track_callback(start=False)
    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if not self._sync_handler.include_tool or FirewallHook.TOOL_END not in self._sync_handler._enabled_hooks:
            return
        text = str(output).strip()
        if text:
            await self._classify(
                text,
                run_id,
                FIREWALL_HOOK_TO_LABEL[FirewallHook.TOOL_END],
                tool_name=kwargs.get("name"),
            )
        await self._settle_root(run_id)

    @track_callback(start=False)
    async def on_retriever_end(
        self,
        documents: Sequence[Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if FirewallHook.RETRIEVER_END not in self._sync_handler._enabled_hooks:
            return
        text = extract_text_from_documents(documents)
        if text:
            await self._classify(text, run_id, FIREWALL_HOOK_TO_LABEL[FirewallHook.RETRIEVER_END])
        await self._settle_root(run_id)


async def _async_classify_raw(
    firewall: Firewall | AsyncFirewall,
    text: str,
    *,
    hook: HookLabel | str | None,
    tool_name: str | None,
    metadata: ClassificationMetadata | None = None,
    request_id: str | None = None,
    mode: FirewallMode | None = None,
    outcomes: Mapping[str, str] | None = None,
) -> BlockResult:
    request_id_value = request_id or str(uuid4())
    if isinstance(firewall, AsyncFirewall):
        return await firewall._classify_raw(
            text,
            hook=hook,
            tool_name=tool_name,
            metadata=metadata,
            request_id=request_id_value,
            mode=mode,
            outcomes=outcomes,
        )

    async with AsyncFirewall(
        api_key=firewall.api_key,
        api_url=firewall.api_url,
        timeout=firewall.timeout,
        mode=firewall.mode,
        review=firewall.review,
        max_retries=firewall.max_retries,
    ) as async_firewall:
        async_firewall._route = firewall._route
        return await async_firewall._classify_raw(
            text,
            hook=hook,
            tool_name=tool_name,
            metadata=metadata,
            request_id=request_id_value,
            mode=mode,
            outcomes=outcomes,
        )


def _verdicts_passed(handlers: Sequence[SilmarilFirewallHandler | AsyncSilmarilFirewallHandler]) -> bool:
    """Streamed chunks wait until every check running beside them has passed."""
    return all(handler._deferred.passed() for handler in handlers)


def _verdicts(handlers: Sequence[SilmarilFirewallHandler | AsyncSilmarilFirewallHandler]) -> list[Any]:
    return [verdict for handler in handlers for verdict in handler._deferred.verdicts()]


def _answering(runnable: Any) -> Any:
    """The runnable a protected one answers as, looking through bindings and fallbacks."""
    while isinstance(runnable, RunnableWithFallbacks | RunnableBindingBase):
        runnable = runnable.runnable if isinstance(runnable, RunnableWithFallbacks) else runnable.bound
    return runnable


def _reply(reply: _OutcomeReply, *, chat_model: bool, chunk: bool = False, tool_call: Any = None) -> Any:
    """A handler's reply as the runnable's result.

    A chat model answers with a message, streamed as a chunk, and anything but
    a message as its text. A tool called with a tool call answers with its
    message. Anything else is returned as given.
    """
    if tool_call is not None:
        content = reply.content
        if type(content).__name__ == "Command" and type(content).__module__.startswith("langgraph"):
            raise FirewallMiddlewareError("a Command cannot answer a tool call; reply with content or a ToolMessage")
        if isinstance(content, ToolMessage):
            return content.model_copy(
                update={"tool_call_id": tool_call["id"], "name": tool_call.get("name") or content.name, "id": None}
            )
        return ToolMessage(
            content=content.content if isinstance(content, BaseMessage)
            else content if isinstance(content, str)
            else json.dumps(content, ensure_ascii=False, default=str),
            tool_call_id=tool_call["id"],
            name=tool_call.get("name"),
        )
    content = reply.content
    if not chat_model:
        return content
    if not chunk:
        if isinstance(content, AIMessage):
            return content
        return AIMessage(content=content.content if isinstance(content, BaseMessage) else reply_text(content))
    if isinstance(content, AIMessageChunk):
        return content
    if isinstance(content, AIMessage):
        return AIMessageChunk(**content.model_dump(exclude={"type"}))
    return AIMessageChunk(content=content.content if isinstance(content, BaseMessage) else reply_text(content))


def _answered(handlers: list[Any], reply: _OutcomeReply) -> bool:
    """Whether the reply is for the invocation that created these handlers, not one around it."""
    return any(getattr(handler, "_sync_handler", handler) is reply.answerer for handler in handlers)


class _Gathered:
    def __init__(self) -> None:
        self.value: Any = None
        self._started = False

    def add(self, chunk: Any) -> Any:
        try:
            self.value = self.value + chunk if self._started else chunk
        except TypeError:
            self.value = chunk
        self._started = True
        return chunk

    async def athrough(self, chunks: AsyncIterator[Any]) -> AsyncIterator[Any]:
        async for chunk in chunks:
            yield self.add(chunk)


def _released(
    chunks: Iterator[_Output], handlers: list[Any], chat_model: bool, tool_call: Callable[[], Any] = lambda: None
) -> Iterator[_Output]:
    """Hold chunks until every check started beside them has passed, waiting once the buffer is full.

    A handler's reply is the only chunk when none was delivered. Chunks already
    delivered cannot be taken back, so a later reply ends the stream as the
    block it stands for.
    """
    held: list[_Output] = []
    delivered = False
    try:
        for chunk in chunks:
            held.append(chunk)
            if len(held) >= MAX_HELD_CHUNKS:
                wait(_verdicts(handlers))
            if _verdicts_passed(handlers):
                delivered = delivered or bool(held)
                yield from held
                held.clear()
        delivered = delivered or bool(held)
        yield from held
    except _OutcomeReply as reply:
        if delivered or not _answered(handlers, reply):
            raise
        yield _reply(reply, chat_model=chat_model, chunk=True, tool_call=tool_call())
    finally:
        for handler in handlers:
            handler._thread_runs.clear()


async def _areleased(
    chunks: AsyncIterator[_Output], handlers: list[Any], chat_model: bool, tool_call: Callable[[], Any] = lambda: None
) -> AsyncIterator[_Output]:
    held: list[_Output] = []
    delivered = False
    try:
        async for chunk in chunks:
            held.append(chunk)
            verdicts = _verdicts(handlers)
            if len(held) >= MAX_HELD_CHUNKS and verdicts:
                await asyncio.wait([asyncio.wrap_future(verdict) for verdict in verdicts])
            if _verdicts_passed(handlers):
                for released in held:
                    delivered = True
                    yield released
                held.clear()
        for released in held:
            delivered = True
            yield released
    except _OutcomeReply as reply:
        if delivered or not _answered(handlers, reply):
            raise
        yield _reply(reply, chat_model=chat_model, chunk=True, tool_call=tool_call())
    finally:
        try:
            close = getattr(chunks, "aclose", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result
        finally:
            for handler in handlers:
                handler._thread_runs.clear()


def protect_langchain_runnable(
    firewall: Firewall | AsyncFirewall, runnable: Runnable[_Input, _Output], **handler_options: Any,
) -> Runnable[_Input, _Output]:
    """Protect a runnable using its native config at every invocation boundary.

    The standard binding retains normal invoke/ainvoke, batch and streaming
    behavior. Existing callbacks and configuration are merged by LangChain.
    Use asynchronous invocation with ``AsyncFirewall``.
    """
    from langchain_core.runnables.config import ensure_config, merge_configs

    reject_conversation_options(handler_options)
    if "outcomes" in handler_options:
        handler_options = {**handler_options, "outcomes": snapshot_outcomes(handler_options["outcomes"])}
    if handler_options.get("hooks") is not None:
        handler_options = {**handler_options, "hooks": tuple(handler_options["hooks"])}
    if isinstance(runnable, RunnableBindingBase):
        # Keep existing bindings outside protection. Their saved defaults and
        # dynamic config factories then run exactly once before we snapshot
        # native identity at the actual model/tool invocation boundary.
        protected = protect_langchain_runnable(firewall, runnable.bound, **handler_options)
        copy = getattr(runnable, "model_copy", None) or runnable.copy
        return PreservingRunnable(copy(update={"bound": protected}))

    # Validate options eagerly; each actual invocation gets an independent
    # handler so no thread identity is stored on the reusable binding.
    handler_type = AsyncSilmarilFirewallHandler if isinstance(firewall, AsyncFirewall) else SilmarilFirewallHandler
    handler_type(firewall, **handler_options)
    answering = _answering(runnable)
    chat_model = isinstance(answering, BaseChatModel)

    tool = isinstance(answering, BaseTool)

    def tool_call(value: Any) -> Any:
        called = tool and isinstance(value, dict) and value.get("type") == "tool_call"
        return value if called and value.get("id") else None

    def make_callbacks(config):
        handler = handler_type(firewall, **handler_options)
        replying = getattr(handler, "_sync_handler", handler)
        replying._replies = True
        replying._replies_from_any_run = isinstance(answering, BaseLanguageModel) or tool
        register_handler(handler)
        normalized = ensure_config(config)
        _, identity = thread_identity(normalized, ambient=False)
        handler._thread_snapshot = (True, identity)
        # Binding merges explicit callbacks itself. When callbacks are only
        # inherited from a parent runnable, retain that manager before adding
        # ours; otherwise a fresh callback list would replace it.
        callbacks = {"callbacks": [handler]}
        if config.get("callbacks") is None:
            callbacks = merge_configs({"callbacks": normalized.get("callbacks")}, callbacks)
        return handler, callbacks

    def native_callbacks(config, *, created_handlers=None):
        handler, callbacks = make_callbacks(config)
        if created_handlers is not None:
            created_handlers.append(handler)
        return callbacks

    class _ProtectedBinding(RunnableBinding[_Input, _Output]):
        def __init__(self, **data: Any) -> None:
            # Older core releases rebuild bindings without config_factories
            # in with_config/bind/with_types. Never lose the protection factory.
            factories = list(data.get("config_factories") or [])
            if native_callbacks not in factories:
                factories.append(native_callbacks)
            super().__init__(**{**data, "config_factories": factories})

        def with_retry(self, **kwargs: Any) -> Runnable[_Input, _Output]:
            # Retry the protected boundary, rather than moving the callback
            # factory outside an unprotected model retry runnable.
            return Runnable.with_retry(self, **kwargs)

        def invoke(self, input: _Input, config: RunnableConfig | None = None, **kwargs: Any) -> _Output:
            created: list[Any] = []
            try:
                return self._binding(created).invoke(input, config, **kwargs)
            except _OutcomeReply as reply:
                if not _answered(created, reply):
                    raise
                return _reply(reply, chat_model=chat_model, tool_call=tool_call(input))

        async def ainvoke(
            self, input: _Input, config: RunnableConfig | None = None, **kwargs: Any
        ) -> _Output:
            created: list[Any] = []
            try:
                return await self._binding(created).ainvoke(input, config, **kwargs)
            except _OutcomeReply as reply:
                if not _answered(created, reply):
                    raise
                return _reply(reply, chat_model=chat_model, tool_call=tool_call(input))

        def batch(
            self, inputs: list[_Input], config: Any = None, *, return_exceptions: bool = False, **kwargs: Any
        ) -> list[_Output]:
            return Runnable.batch(self, inputs, config, return_exceptions=return_exceptions, **kwargs)

        async def abatch(
            self, inputs: list[_Input], config: Any = None, *, return_exceptions: bool = False, **kwargs: Any
        ) -> list[_Output]:
            return await Runnable.abatch(self, inputs, config, return_exceptions=return_exceptions, **kwargs)

        def _binding(self, created_handlers):
            return RunnableBinding(
                bound=self.bound, kwargs=self.kwargs, config=self.config,
                config_factories=[
                    partial(native_callbacks, created_handlers=created_handlers)
                    if factory is native_callbacks else factory
                    for factory in self.config_factories
                ],
                custom_input_type=self.custom_input_type,
                custom_output_type=self.custom_output_type,
                name=self.name,
            )

        def stream(self, input: _Input, config: RunnableConfig | None = None, **kwargs: Any) -> Iterator[_Output]:
            created: list[Any] = []
            return _released(
                self._binding(created).stream(input, config, **kwargs),
                created, chat_model, partial(tool_call, input),
            )

        def transform(
            self, input: Iterator[_Input], config: RunnableConfig | None = None, **kwargs: Any,
        ) -> Iterator[_Output]:
            created: list[Any] = []
            gathered = _Gathered()
            return _released(
                self._binding(created).transform(map(gathered.add, input) if tool else input, config, **kwargs),
                created, chat_model, lambda: tool_call(gathered.value),
            )

        def astream(
            self, input: _Input, config: RunnableConfig | None = None, **kwargs: Any,
        ) -> AsyncIterator[_Output]:
            created: list[Any] = []
            return _areleased(
                self._binding(created).astream(input, config, **kwargs),
                created, chat_model, partial(tool_call, input),
            )

        def atransform(
            self, input: AsyncIterator[_Input], config: RunnableConfig | None = None, **kwargs: Any,
        ) -> AsyncIterator[_Output]:
            created: list[Any] = []
            gathered = _Gathered()
            return _areleased(
                self._binding(created).atransform(gathered.athrough(input) if tool else input, config, **kwargs),
                created, chat_model, lambda: tool_call(gathered.value),
            )

    return PreservingRunnable(_ProtectedBinding(bound=runnable, config_factories=[native_callbacks]))
