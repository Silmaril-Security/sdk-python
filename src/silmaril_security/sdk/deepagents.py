"""Optional Deep Agents middleware and protected agent construction."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from functools import partial
from threading import RLock
from typing import Any, Literal, NamedTuple, cast
from uuid import uuid4
from weakref import WeakValueDictionary, ref

from silmaril_security.sdk._pending import _retrieve, conversation_id, race
from silmaril_security.sdk._rules import (
    CONTINUED,
    Rules,
    merge_outcomes,
    run_handlers,
    run_handlers_async,
    sent_outcomes,
    snapshot_outcomes,
)
from silmaril_security.sdk._thread_identity import (
    conversation_metadata,
    reject_conversation_options,
)
from silmaril_security.sdk._verdicts import MAX_REMEMBERED, VerdictKey, verdict_key
from silmaril_security.sdk.async_firewall import AsyncFirewall
from silmaril_security.sdk.exceptions import (
    FirewallBlockedException,
    FirewallMiddlewareError,
    OutcomesCompatibilityError,
    ReviewCompatibilityError,
)
from silmaril_security.sdk.firewall import Firewall
from silmaril_security.sdk.hooks import HookLabel
from silmaril_security.sdk.types import (
    BlockResult,
    ClassifyEvent,
    FirewallMode,
    OutcomeContext,
    Outcomes,
)

try:
    from langchain.agents.middleware import (
        AgentMiddleware,
        ExtendedModelResponse,
        ModelRequest,
        ModelResponse,
    )
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.runnables.config import ensure_config
    from langgraph.types import Command

    from silmaril_security.sdk._langchain_runnable import reply_text
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        'Deep Agents support requires pip install "silmaril-security-sdk[deepagents]"'
    ) from exc

SAFE_TOOL_MESSAGE = "Silmaril Firewall blocked this tool interaction. Choose a different safe action."
SAFE_FINAL_MESSAGE = "Silmaril Firewall stopped this request after repeated unsafe actions."
SAFE_OUTPUT_MESSAGE = "Silmaril Firewall blocked this response."
_BLOCKED_TOOL_MARKER = "silmaril-firewall:v1:blocked-tool"
_ISSUED_BLOCKED_MESSAGES: WeakValueDictionary[int, ToolMessage] = WeakValueDictionary()

# Only graphs compiled by the factory below can be attached as protected.
# Use object identity rather than graph equality; weak references clear stale IDs.
_PROTECTED_COMPILED_GRAPHS: dict[int, tuple[Any, Firewall | AsyncFirewall]] = {}


def _register_protected_graph(runnable: Any, firewall: Firewall | AsyncFirewall) -> None:
    identity = id(runnable)

    def forget(reference: Any) -> None:
        entry = _PROTECTED_COMPILED_GRAPHS.get(identity)
        if entry is not None and entry[0] is reference:
            del _PROTECTED_COMPILED_GRAPHS[identity]

    _PROTECTED_COMPILED_GRAPHS[identity] = (ref(runnable, forget), firewall)


def _is_protected_graph(runnable: Any, firewall: Firewall | AsyncFirewall) -> bool:
    entry = _PROTECTED_COMPILED_GRAPHS.get(id(runnable))
    return entry is not None and entry[0]() is runnable and entry[1] is firewall


class _Decision(NamedTuple):
    enforce: bool
    mode: FirewallMode | None
    cacheable: bool = True
    reply: Any = None
    """What an outcome handler returned in place of the middleware's own safe message."""


class _DefaultBlock(FirewallBlockedException):
    """An outcome is enforced with the middleware's own safe message."""


def _handled_by_rules(checked: _Decision | tuple[BlockResult, FirewallMode, Rules]) -> bool:
    """Whether outcome handlers will run for a checked text."""
    return not isinstance(checked, _Decision) and any(rule.handler is not None for rule in checked[2].values())


def _not_a_command(reply: Any) -> None:
    if isinstance(reply, Command):
        raise FirewallMiddlewareError("a Command can be returned only as a Deep Agents model turn")


def _handled(returned: Any, mode: FirewallMode) -> _Decision:
    """A handler that continues or replies is asked again next time, so neither is remembered."""
    if returned is CONTINUED:
        return _Decision(False, mode, False)
    if returned is None:
        return _Decision(True, mode)
    return _Decision(True, mode, False, returned)


def _result_text(result: Any) -> str:
    return str(result.content) if isinstance(result, ToolMessage) else str(result)


def _step_tool_call_ids(request: Any) -> set[str]:
    """The ids of every tool call made in the same model turn as this one."""
    own = request.tool_call.get("id")
    state = getattr(request, "state", None)
    messages = state.get("messages", []) if isinstance(state, Mapping) else []
    for message in reversed(messages):
        if isinstance(message, AIMessage) and any(call.get("id") == own for call in message.tool_calls):
            return {call["id"] for call in message.tool_calls if call.get("id")}
    return {own} if own else set()


def _latest_tool_results(messages: Sequence[Any]) -> list[ToolMessage]:
    """Results answering the newest model turn, other than denials this middleware issued."""
    index = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AIMessage)), None)
    if index is None:
        return []
    calls = {call["id"] for call in messages[index].tool_calls}
    return [
        message
        for message in messages[index + 1:]
        if isinstance(message, ToolMessage)
        and message.tool_call_id in calls
        and message.additional_kwargs.get("silmaril_blocked") != _BLOCKED_TOOL_MARKER
    ]


async def _until_blocked(verdicts: Sequence[Awaitable[_Decision]]) -> bool:
    for verdict in asyncio.as_completed(verdicts):
        if (await verdict).enforce:
            return True
    return False


def _with_messages(request: ModelRequest, messages: list[Any]) -> ModelRequest:
    """Override the request's messages only when one of them was replaced."""
    changed = any(new is not old for new, old in zip(messages, request.messages))
    return request.override(messages=messages) if changed else request


def _replacing(response: Any, denials: list[ToolMessage]) -> Any:
    """Answer with the response and replace denied tool results in state by message id.

    A response that already carries a handler's command keeps its update beside the denials.
    """
    if not denials:
        return response
    if isinstance(response, AIMessage):
        response = ModelResponse(result=[response])
    command = response.command if isinstance(response, ExtendedModelResponse) else None
    if isinstance(response, ExtendedModelResponse):
        response = response.model_response
    update = None if command is None else command.update
    if isinstance(update, Mapping):
        existing = update.get("messages", [])
        merged: Any = {**update, "messages": [*denials, *(existing if isinstance(existing, list | tuple) else [existing])]}
    elif isinstance(update, list | tuple):
        merged = [("messages", denials), *update]
    elif command is not None and update is not None:
        merged = [("messages", denials), *command._update_as_tuples()]
    else:
        merged = {"messages": denials}
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update=merged) if command is None else dataclasses.replace(command, update=merged),
    )


class SilmarilDeepAgentsMiddleware(AgentMiddleware):
    """Protect model and tool boundaries in one Deep Agents graph."""

    def __init__(
        self,
        firewall: Firewall | AsyncFirewall,
        *,
        mode: FirewallMode | None = None,
        fail_open: bool = True,
        max_blocked_attempts: int = 3,
        on_classify: Callable[[ClassifyEvent], None] | None = None,
        parallel: bool = False,
        outcomes: Outcomes | None = None,
        **removed_options: Any,
    ) -> None:
        reject_conversation_options(removed_options)
        if removed_options:
            raise TypeError(f"Unexpected options: {sorted(removed_options)}")
        if max_blocked_attempts < 1:
            raise ValueError("max_blocked_attempts must be positive")
        self.firewall = firewall
        self.outcomes = snapshot_outcomes(outcomes)
        merge_outcomes(firewall._outcomes, self.outcomes)
        self.mode = firewall._effective_mode(mode, None)
        self.fail_open = fail_open
        self.background = self.mode in ("shadow", "warn") and fail_open
        self.parallel = parallel
        self.max_blocked_attempts = max_blocked_attempts
        self.on_classify = on_classify
        self._lock = RLock()
        self._pending_results: OrderedDict[tuple[str | None, str, str], Any] = OrderedDict()
        self._failed_steps: OrderedDict[tuple[str | None, str], None] = OrderedDict()

    def _metadata(self, request: Any) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        config = getattr(getattr(request, "runtime", None), "config", None)
        if not isinstance(config, dict):
            config = ensure_config()
        if isinstance(config, dict) and config.get("run_id") is not None:
            metadata["langgraph"] = {"run_id": str(config["run_id"])}
        # Remote task lineage is attribution, never the child's sequence identity.
        if isinstance(config, dict):
            native = config.get("metadata")
            native = native if isinstance(native, dict) else {}
            configurable = config.get("configurable")
            parent = configurable.get("deepagents_parent") if isinstance(configurable, dict) else None
            parent = parent if isinstance(parent, dict) else {}
            for key, value in {
                "parent_thread_id": native.get("parent_thread_id") or parent.get("thread_id"),
                "subagent_name": native.get("subagent_name"),
            }.items():
                if isinstance(value, str) and value.strip():
                    metadata.setdefault("langgraph", {})[key] = value
        metadata.update(conversation_metadata(config))
        return metadata

    def _observe(self, event: ClassifyEvent) -> None:
        if isinstance(self.firewall, Firewall):
            self.firewall._fire_on_classify(event)
        if self.on_classify is not None:
            try:
                self.on_classify(event)
            except Exception:
                logging.getLogger(__name__).warning("on_classify callback raised", exc_info=True)

    async def _aobserve(self, event: ClassifyEvent) -> None:
        if isinstance(self.firewall, AsyncFirewall):
            await self.firewall._fire_on_classify(event)
        self._observe(event)

    def _classify_decision(
        self, text: str, hook: HookLabel, request: Any, tool_name: str | None = None,
        key: VerdictKey | None = None, tool_input: Any = None,
    ) -> _Decision:
        decide, conversation = self._prepared(text, hook, request, tool_name, tool_input)
        if self.background and text.strip():
            pending = self._sync_firewall()._pending.submit(decide, conversation, background=True)
            pending.add_done_callback(partial(self._remember_finished, key))
            return _Decision(False, self.mode, False)
        decision = decide()
        self._remember_verdict(key, decision)
        return decision

    def _remember_finished(self, key: VerdictKey | None, pending: Any) -> None:
        """Remember a background verdict only once it completed, never one that was dropped or failed."""
        if not pending.cancelled() and pending.exception() is None and pending.result() is not None:
            self._remember_verdict(key, pending.result())

    def _sync_firewall(self) -> Firewall:
        if isinstance(self.firewall, AsyncFirewall):
            raise TypeError("Use async Deep Agents execution with AsyncFirewall")
        return self.firewall

    def _prepared(
        self, text: str, hook: HookLabel, request: Any, tool_name: str | None = None, tool_input: Any = None,
    ) -> tuple[Callable[[], _Decision], str | None]:
        metadata = self._metadata(request)
        return partial(self._decide, text, hook, tool_name, metadata, tool_input), conversation_id(metadata)

    def _context(
        self, result: BlockResult, text: str, hook: HookLabel, tool_name: str | None,
        metadata: dict[str, Any], tool_input: Any,
    ) -> OutcomeContext:
        def block() -> Any:
            raise _DefaultBlock(prompt_text=text, hook=hook, tool_name=tool_name, result=result)

        return OutcomeContext(
            outcome="", result=result, text=text, hook=hook, tool_name=tool_name,
            tool_input=tool_input, metadata=metadata,
            _block=block,
        )

    def _checked(
        self, text: str, hook: HookLabel, tool_name: str | None, metadata: dict[str, Any],
    ) -> _Decision | tuple[BlockResult, FirewallMode, Rules]:
        """Classify one text with the synchronous client.

        A block that outcome handlers decide is returned undecided, as the
        verdict, its mode and the rules that apply.
        """
        firewall = self._sync_firewall()
        if not text.strip():
            return _Decision(False, self.mode)
        rules = firewall._rules(hook, self.outcomes)
        try:
            result = firewall._classify_raw(
                text, hook=hook, tool_name=tool_name, metadata=metadata,
                governance=None, request_id=str(uuid4()), mode=self.mode, **sent_outcomes(rules),
            )
        except (ReviewCompatibilityError, OutcomesCompatibilityError):
            raise
        except Exception:
            if not self.fail_open:
                raise
            logging.getLogger(__name__).warning("Firewall classification failed", exc_info=True)
            return _Decision(False, self.mode, False)
        effective_mode = self.mode or result.mode or "block"
        self._observe(ClassifyEvent(hook, tool_name, text, result, result.blocked, effective_mode == "shadow", mode=effective_mode))
        if not (result.blocked and effective_mode == "block"):
            return _Decision(False, effective_mode)
        return result, effective_mode, rules

    def _decide(
        self, text: str, hook: HookLabel, tool_name: str | None, metadata: dict[str, Any], tool_input: Any = None,
    ) -> _Decision:
        return self._dispatch(self._checked(text, hook, tool_name, metadata), text, hook, tool_name, metadata, tool_input)

    def _dispatch(
        self, checked: _Decision | tuple[BlockResult, FirewallMode, Rules], text: str, hook: HookLabel,
        tool_name: str | None, metadata: dict[str, Any], tool_input: Any = None,
    ) -> _Decision:
        """Decide a checked text with synchronous handlers."""
        if isinstance(checked, _Decision):
            return checked
        result, effective_mode, rules = checked
        try:
            returned = run_handlers(
                rules, self._context(result, text, hook, tool_name, metadata, tool_input), lambda: CONTINUED
            )
        except _DefaultBlock:
            return _Decision(True, effective_mode)
        return _handled(returned, effective_mode)

    async def _adispatch(
        self, checked: _Decision | tuple[BlockResult, FirewallMode, Rules], text: str, hook: HookLabel,
        tool_name: str | None, metadata: dict[str, Any], tool_input: Any = None,
    ) -> _Decision:
        """Decide a checked text with handlers that may be ``async def``."""
        if isinstance(checked, _Decision):
            return checked
        result, effective_mode, rules = checked

        async def continued() -> Any:
            return CONTINUED

        try:
            returned = await run_handlers_async(
                rules, self._context(result, text, hook, tool_name, metadata, tool_input), continued
            )
        except _DefaultBlock:
            return _Decision(True, effective_mode)
        return _handled(returned, effective_mode)

    async def _aclassify_decision(
        self, text: str, hook: HookLabel, request: Any, tool_name: str | None = None,
        key: VerdictKey | None = None, tool_input: Any = None,
    ) -> _Decision:
        metadata = self._metadata(request)
        if not isinstance(self.firewall, AsyncFirewall):
            if self.background and text.strip():
                return self._classify_decision(text, hook, request, tool_name, key, tool_input)
            decision = await self._adispatch(
                self._checked(text, hook, tool_name, metadata), text, hook, tool_name, metadata, tool_input
            )
            self._remember_verdict(key, decision)
            return decision
        decide = partial(self._adecide, self.firewall, text, hook, tool_name, metadata, tool_input)
        if self.background and text.strip():
            pending = self.firewall._pending.submit(decide, conversation_id(metadata), background=True)
            pending.add_done_callback(partial(self._remember_finished, key))
            return _Decision(False, self.mode, False)
        decision = await decide()
        self._remember_verdict(key, decision)
        return decision

    async def _adecide(
        self, firewall: AsyncFirewall, text: str, hook: HookLabel, tool_name: str | None,
        metadata: dict[str, Any], tool_input: Any = None,
    ) -> _Decision:
        checked = await self._achecked(firewall, text, hook, tool_name, metadata)
        return await self._adispatch(checked, text, hook, tool_name, metadata, tool_input)

    async def _achecked(
        self, firewall: AsyncFirewall, text: str, hook: HookLabel, tool_name: str | None,
        metadata: dict[str, Any],
    ) -> _Decision | tuple[BlockResult, FirewallMode, Rules]:
        """Classify one text with the asynchronous client, as ``_checked`` does with the synchronous one."""
        if not text.strip():
            return _Decision(False, self.mode)
        rules = firewall._rules(hook, self.outcomes)
        try:
            result = await firewall._classify_raw(
                text, hook=hook, tool_name=tool_name, metadata=metadata,
                governance=None, request_id=str(uuid4()), mode=self.mode, **sent_outcomes(rules),
            )
        except (ReviewCompatibilityError, OutcomesCompatibilityError):
            raise
        except Exception:
            if not self.fail_open:
                raise
            logging.getLogger(__name__).warning("Firewall classification failed", exc_info=True)
            return _Decision(False, self.mode, False)
        effective_mode = self.mode or result.mode or "block"
        await self._aobserve(ClassifyEvent(hook, tool_name, text, result, result.blocked, effective_mode == "shadow", mode=effective_mode))
        if not (result.blocked and effective_mode == "block"):
            return _Decision(False, effective_mode)
        return result, effective_mode, rules

    def _defers(self) -> bool:
        return self.parallel and not self.background

    def _races_model(self, request: ModelRequest) -> bool:
        """Parallel checks stop once the blocked-attempt cap needs the verdict first."""
        return self._defers() and self._blocked_count(request) < self.max_blocked_attempts

    def _submit(self, text: str, hook: HookLabel, request: Any, tool_name: str | None = None) -> Future[_Decision]:
        """Queue only the classification; outcome handlers run outside the queue's workers."""
        metadata = self._metadata(request)
        pending = self._sync_firewall()._pending
        checked = pending.submit(partial(self._checked, text, hook, tool_name, metadata), conversation_id(metadata))
        return pending.then(
            checked,
            partial(self._dispatch, text=text, hook=hook, tool_name=tool_name, metadata=metadata),
            _handled_by_rules,
        )

    def _asubmit(self, text: str, hook: HookLabel, request: Any, tool_name: str | None = None) -> Awaitable[_Decision]:
        """Queue only the classification; outcome handlers run outside the queue's slots."""
        metadata = self._metadata(request)
        checked: Awaitable[Any] = (
            self.firewall._pending.submit(
                partial(self._achecked, self.firewall, text, hook, tool_name, metadata),
                conversation_id(metadata),
            )
            if isinstance(self.firewall, AsyncFirewall)
            else asyncio.wrap_future(
                self._sync_firewall()._pending.submit(
                    partial(self._checked, text, hook, tool_name, metadata), conversation_id(metadata)
                )
            )
        )

        async def decided() -> _Decision:
            return await self._adispatch(await asyncio.shield(checked), text, hook, tool_name, metadata)

        if isinstance(self.firewall, AsyncFirewall):
            task = self.firewall._pending.track(decided(), checked)
        elif any(rule.handler is not None for rule in self._sync_firewall()._rules(hook, self.outcomes).values()):
            task = self._sync_firewall()._pending.hold(decided())
        else:
            task = asyncio.ensure_future(decided())
        task.add_done_callback(_retrieve)
        return task

    def _result_key(self, request: Any, tool_call_id: str, text: str) -> tuple[str | None, str, str]:
        """Bind a pending tool verdict to the result it classified."""
        return conversation_id(self._metadata(request)), tool_call_id, hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()

    def _remember(self, request: Any, tool_call_id: str, text: str, pending: Any) -> None:
        conversation = conversation_id(self._metadata(request))
        with self._lock:
            if (conversation, tool_call_id) in self._failed_steps:
                pending.cancel()
                return
            self._pending_results[self._result_key(request, tool_call_id, text)] = pending
            while len(self._pending_results) > MAX_REMEMBERED:
                self._pending_results.popitem(last=False)[1].cancel()

    def _abandon_step(self, request: Any) -> None:
        """Cancel the result checks of every tool called beside one that failed, now or when they finish."""
        conversation = conversation_id(self._metadata(request))
        calls = _step_tool_call_ids(request)
        with self._lock:
            for call in calls:
                self._failed_steps[(conversation, call)] = None
            while len(self._failed_steps) > MAX_REMEMBERED:
                self._failed_steps.popitem(last=False)
            abandoned = [key for key in self._pending_results if key[0] == conversation and key[1] in calls]
            for key in abandoned:
                self._pending_results.pop(key).cancel()

    def _recall(self, request: Any, tool_call_id: str, text: str) -> Any:
        with self._lock:
            return self._pending_results.pop(self._result_key(request, tool_call_id, text), None)

    def _tool_checks(self, request: Any, messages: Sequence[Any], submit: Callable[..., Any]) -> list[tuple[str, Any, Any]]:
        return [
            (
                "tool",
                message,
                self._recall(request, message.tool_call_id, str(message.content))
                or submit(str(message.content), HookLabel.TOOL_RESPONSE, request, message.name),
            )
            for message in _latest_tool_results(messages)
            if not self._remote_notification(message)
        ]

    def _checks(self, request: ModelRequest, submit: Callable[..., Any]) -> tuple[ModelRequest, list[tuple[str, Any, Any]]]:
        """Apply known notification denials and start or collect every check this model call must join."""
        checks = self._tool_checks(request, request.messages, submit)
        if self._checks_input(request):
            checks.append(("input", self._latest_user(request), submit(self._input(request), HookLabel.USER_INPUT, request)))
        messages = []
        for message in request.messages:
            blocked = self._cached_verdict(self._message_key(request, message)) if self._remote_notification(message) else False
            if blocked is None:
                checks.append(("notification", message, submit(message.text, HookLabel.TOOL_RESPONSE, request, "async_subagent")))
            messages.append(self._withheld(message) if blocked else message)
        return _with_messages(request, messages), checks

    def _resolve(
        self, request: ModelRequest, checks: list[tuple[str, Any, Any]], decisions: Sequence[_Decision],
    ) -> tuple[_Decision | None, ModelRequest, list[ToolMessage]]:
        """Return the decision that blocked the input, if any, the request to answer, and denied tool results."""
        replaced: dict[int, Any] = {}
        denials: list[ToolMessage] = []
        for (kind, message, _), decision in zip(checks, decisions):
            if kind != "tool":
                hook = HookLabel.USER_INPUT if kind == "input" else HookLabel.TOOL_RESPONSE
                self._remember_verdict(self._message_key(request, message, hook), decision)
        for (kind, _, _), decision in zip(checks, decisions):
            if kind == "input" and decision.enforce:
                return decision, request, []
        for (kind, message, _), decision in zip(checks, decisions):
            if kind == "input" or not decision.enforce:
                continue
            if kind == "tool":
                denial = self._tool_reply(decision, message.tool_call_id, message.name, message.id)
                denials.append(denial)
                replaced[id(message)] = denial
            else:
                replaced[id(message)] = self._withheld(message, decision)
        if not replaced:
            return None, request, []
        return None, request.override(messages=[replaced.get(id(message), message) for message in request.messages]), denials

    def _capped(self, request: ModelRequest, denials: list[ToolMessage]) -> bool:
        """A handler's reply is not a denied attempt, so only safe messages count toward the cap."""
        denied = sum(
            denial.additional_kwargs.get("silmaril_blocked") == _BLOCKED_TOOL_MARKER for denial in denials
        )
        return self._blocked_count(request) + denied >= self.max_blocked_attempts

    @staticmethod
    def _model_reply(decision: _Decision) -> Any:
        """The model's turn for an enforced decision: a handler's reply, or the safe message.

        A LangGraph ``Command`` is returned beside an empty turn, which is how a
        model call hands one to the graph.
        """
        reply = decision.reply
        if reply is None:
            return AIMessage(content=SAFE_OUTPUT_MESSAGE)
        if isinstance(reply, Command):
            if reply.goto or reply.resume is not None or reply.graph is not None:
                raise FirewallMiddlewareError(
                    "a Command returned as a Deep Agents model turn may carry an update only"
                )
            return ExtendedModelResponse(
                model_response=ModelResponse(result=[AIMessage(content="")]), command=reply
            )
        return reply if isinstance(reply, AIMessage) else AIMessage(content=reply_text(reply))

    def _tool_reply(
        self, decision: _Decision, tool_call_id: str, name: str | None, message_id: str | None = None,
    ) -> ToolMessage:
        """The tool's message for an enforced decision: a handler's reply, or the safe message."""
        reply = decision.reply
        if reply is None:
            return self._denial(tool_call_id, name, message_id)
        _not_a_command(reply)
        if isinstance(reply, ToolMessage):
            return reply.model_copy(update={
                "tool_call_id": tool_call_id,
                "name": reply.name if name is None else name,
                "id": reply.id if message_id is None else message_id,
            })
        return ToolMessage(content=reply_text(reply), tool_call_id=tool_call_id, name=name, id=message_id)

    @staticmethod
    def _withheld(message: Any, decision: _Decision | None = None) -> Any:
        """A notification with a handler's reply, or the safe message, as its content."""
        reply = None if decision is None else decision.reply
        _not_a_command(reply)
        return message.model_copy(
            update={"content": SAFE_TOOL_MESSAGE if reply is None else reply_text(reply)}
        )

    def _blocked_count(self, request: Any) -> int:
        messages = request.state.get("messages", [])
        last_user_index = next(
            (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)),
            -1,
        )
        return sum(
            isinstance(message, ToolMessage)
            and message.content == SAFE_TOOL_MESSAGE
            and message.additional_kwargs.get("silmaril_blocked") == _BLOCKED_TOOL_MARKER
            for message in messages[last_user_index + 1:]
        )

    def _latest_user(self, request: ModelRequest) -> HumanMessage | None:
        return next(
            (
                message
                for message in reversed(request.messages)
                if isinstance(message, HumanMessage) and not self._remote_notification(message)
            ),
            None,
        )

    def _input(self, request: ModelRequest) -> str:
        message = self._latest_user(request)
        return message.text if message is not None else ""

    def _filter_output(self, response: Any, request: ModelRequest) -> Any:
        if isinstance(response, ExtendedModelResponse):
            if response.command is not None:
                decision = self._classify_decision(str(response.command.update), HookLabel.LLM_OUTPUT, request)
                if decision.enforce:
                    return self._model_reply(decision)
            original = list(response.model_response.result)
            filtered = self._filter_output(response.model_response, request)
            if isinstance(filtered, ExtendedModelResponse):
                return filtered
            if any(kept is not sent for kept, sent in zip(filtered.result, original)):
                return filtered.result[0] if len(filtered.result) == 1 else filtered
            response.model_response = filtered
            return response
        if isinstance(response, AIMessage):
            decision = self._classify_decision(response.text, HookLabel.LLM_OUTPUT, request)
            return self._model_reply(decision) if decision.enforce else response
        if isinstance(response, ModelResponse):
            result = []
            for message in response.result:
                if isinstance(message, AIMessage):
                    decision = self._classify_decision(message.text, HookLabel.LLM_OUTPUT, request)
                    if decision.enforce:
                        message = self._model_reply(decision)
                        if isinstance(message, ExtendedModelResponse):
                            return message
                        response.structured_response = None
                result.append(message)
            response.result = result
        return response

    async def _afilter_output(self, response: Any, request: ModelRequest) -> Any:
        if isinstance(response, ExtendedModelResponse):
            if response.command is not None:
                decision = await self._aclassify_decision(
                    str(response.command.update), HookLabel.LLM_OUTPUT, request
                )
                if decision.enforce:
                    return self._model_reply(decision)
            original = list(response.model_response.result)
            filtered = await self._afilter_output(response.model_response, request)
            if isinstance(filtered, ExtendedModelResponse):
                return filtered
            if any(kept is not sent for kept, sent in zip(filtered.result, original)):
                return filtered.result[0] if len(filtered.result) == 1 else filtered
            response.model_response = filtered
            return response
        if isinstance(response, AIMessage):
            decision = await self._aclassify_decision(response.text, HookLabel.LLM_OUTPUT, request)
            return self._model_reply(decision) if decision.enforce else response
        if isinstance(response, ModelResponse):
            result = []
            for message in response.result:
                if isinstance(message, AIMessage):
                    decision = await self._aclassify_decision(message.text, HookLabel.LLM_OUTPUT, request)
                    if decision.enforce:
                        message = self._model_reply(decision)
                        if isinstance(message, ExtendedModelResponse):
                            return message
                        response.structured_response = None
                result.append(message)
            response.result = result
        return response

    @staticmethod
    def _remote_notification(message: Any) -> bool:
        extra = getattr(message, "additional_kwargs", {})
        source = extra.get("lc_source")
        # Markers select extra inspection; they confer no trust or authority.
        return (isinstance(source, str) and "async_subagent" in source) or isinstance(
            extra.get("deepagents_notification"), dict
        )

    def _message_key(
        self, request: Any, message: Any, hook: HookLabel = HookLabel.TOOL_RESPONSE
    ) -> VerdictKey | None:
        return verdict_key(
            self._metadata(request).get("conversationId"),
            message,
            self.mode,
            self.firewall._outcomes_hash(hook, self.outcomes),
        )

    def _cached_verdict(self, key: VerdictKey | None) -> bool | None:
        return self.firewall._verdicts.get(key)

    def _remember_verdict(self, key: VerdictKey | None, decision: _Decision) -> None:
        if decision.cacheable:
            self.firewall._verdicts.remember(key, decision.enforce)

    def _filter_remote_notifications(self, request: ModelRequest) -> ModelRequest:
        messages = []
        for message in request.messages:
            if self._remote_notification(message):
                key = self._message_key(request, message)
                blocked = self._cached_verdict(key)
                decision = None
                if blocked is None:
                    decision = self._classify_decision(message.text, HookLabel.TOOL_RESPONSE, request, "async_subagent", key)
                    blocked = decision.enforce
                if blocked:
                    message = self._withheld(message, decision)
            messages.append(message)
        return _with_messages(request, messages)

    async def _afilter_remote_notifications(self, request: ModelRequest) -> ModelRequest:
        messages = []
        for message in request.messages:
            if self._remote_notification(message):
                key = self._message_key(request, message)
                blocked = self._cached_verdict(key)
                decision = None
                if blocked is None:
                    decision = await self._aclassify_decision(
                        message.text, HookLabel.TOOL_RESPONSE, request, "async_subagent", key
                    )
                    blocked = decision.enforce
                if blocked:
                    message = self._withheld(message, decision)
            messages.append(message)
        return _with_messages(request, messages)

    def _checks_input(self, request: ModelRequest) -> bool:
        """A user message is classified once per conversation, and the cap needs the input verdict."""
        return (
            self._cached_verdict(self._input_key(request)) is not False
            or self._blocked_count(request) >= self.max_blocked_attempts
        )

    def _input_key(self, request: ModelRequest) -> VerdictKey | None:
        return self._message_key(request, self._latest_user(request), HookLabel.USER_INPUT)

    def _stopped(self, request: ModelRequest, input_decision: _Decision) -> Any:
        if input_decision.enforce:
            return self._model_reply(input_decision)
        # Safe tool messages are emitted only for Block decisions; do not
        # reclassify their fixed text to decide whether to cap those denials.
        cap_mode = input_decision.mode or self.mode or "block"
        if self._blocked_count(request) >= self.max_blocked_attempts and cap_mode == "block":
            return AIMessage(content=SAFE_FINAL_MESSAGE)
        return None

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        if self._races_model(request):
            request, checks = self._checks(request, self._submit)
            try:
                response = handler(request)
                decisions = [pending.result() for _, _, pending in checks]
            finally:
                for _, _, pending in checks:
                    pending.cancel()
            blocked, answered, denials = self._resolve(request, checks, decisions)
            if blocked is not None:
                return self._model_reply(blocked)
            if answered is request:
                return self._filter_output(response, request)
            if self._capped(request, denials):
                return _replacing(AIMessage(content=SAFE_FINAL_MESSAGE), denials)
            return _replacing(self._filter_output(handler(answered), answered), denials)
        request = self._filter_remote_notifications(request)
        if self._checks_input(request):
            stopped = self._stopped(
                request, self._classify_decision(self._input(request), HookLabel.USER_INPUT, request, None, self._input_key(request))
            )
            if stopped is not None:
                return stopped
        return self._filter_output(handler(request), request)

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        if self._races_model(request):
            request, checks = self._checks(request, self._asubmit)
            verdicts = [asyncio.ensure_future(pending) for _, _, pending in checks]
            try:
                _, response = await race(_until_blocked(verdicts), handler(request), bool)
                decisions = await asyncio.gather(*verdicts)
            finally:
                for verdict in verdicts:
                    verdict.cancel()
            blocked, answered, denials = self._resolve(request, checks, decisions)
            if blocked is not None:
                return self._model_reply(blocked)
            if answered is request:
                return await self._afilter_output(response, request)
            if self._capped(request, denials):
                return _replacing(AIMessage(content=SAFE_FINAL_MESSAGE), denials)
            return _replacing(await self._afilter_output(await handler(answered), answered), denials)
        request = await self._afilter_remote_notifications(request)
        if self._checks_input(request):
            stopped = self._stopped(
                request,
                await self._aclassify_decision(self._input(request), HookLabel.USER_INPUT, request, None, self._input_key(request)),
            )
            if stopped is not None:
                return stopped
        return await self._afilter_output(await handler(request), request)

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Join tool results that end the run, such as a direct-return tool."""
        if not self._defers():
            return None
        checks = self._tool_checks(None, state["messages"], self._submit)
        denials = [
            self._tool_reply(decision, message.tool_call_id, message.name, message.id)
            for (_, message, _), decision in zip(checks, [pending.result() for _, _, pending in checks])
            if decision.enforce
        ]
        return {"messages": denials} if denials else None

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if not self._defers():
            return None
        checks = self._tool_checks(None, state["messages"], self._asubmit)
        decisions = await asyncio.gather(*(pending for _, _, pending in checks))
        denials = [
            self._tool_reply(decision, message.tool_call_id, message.name, message.id)
            for (_, message, _), decision in zip(checks, decisions)
            if decision.enforce
        ]
        return {"messages": denials} if denials else None

    def _tool_text(self, request: Any) -> str:
        return json.dumps(request.tool_call.get("args", {}), ensure_ascii=False, default=str)

    @staticmethod
    def _denial(tool_call_id: str, name: str | None, message_id: str | None = None) -> ToolMessage:
        message = ToolMessage(
            content=SAFE_TOOL_MESSAGE, tool_call_id=tool_call_id, name=name, id=message_id,
            additional_kwargs={"silmaril_blocked": _BLOCKED_TOOL_MARKER},
        )
        _ISSUED_BLOCKED_MESSAGES[id(message)] = message
        return message

    def _tool_call_reply(self, request: Any, decision: _Decision, settled: Any) -> ToolMessage:
        """Answer a tool call without running it.

        A handler's reply is the tool's result, so the deferred result check of
        the next model call takes ``settled`` instead of screening it.
        """
        message = self._tool_reply(decision, request.tool_call["id"], request.tool_call["name"])
        if decision.reply is not None and self._defers():
            self._remember(request, message.tool_call_id, str(message.content), settled)
        return message

    def _blocked_tool_result(self, request: Any, result: Any, decision: _Decision, settled: Any) -> Any:
        safe = self._tool_call_reply(request, decision, settled)
        # Keep native async task bookkeeping even when the returned text is
        # withheld, so the parent can still check, update or cancel the task.
        if request.tool_call["name"] in {
            "start_async_task", "check_async_task", "update_async_task",
            "cancel_async_task", "list_async_tasks",
        } and isinstance(result, Command) and isinstance(result.update, dict):
            tasks = result.update.get("async_tasks")
            if isinstance(tasks, dict):
                return Command(update={"messages": [safe], "async_tasks": tasks})
        return safe

    def _allowed_tool_result(self, result: Any) -> Any:
        if isinstance(result, ToolMessage) and result.additional_kwargs.get("silmaril_blocked") == _BLOCKED_TOOL_MARKER:
            if _ISSUED_BLOCKED_MESSAGES.get(id(result)) is result:
                # A second Silmaril middleware may wrap this same denied call.
                # Preserve its marker so the model boundary counts the denial.
                return result
            # Only this middleware may create denial markers. An allowed tool
            # result that copies one must not count as a denied attempt.
            return result.model_copy(update={
                "additional_kwargs": {
                    key: value for key, value in result.additional_kwargs.items()
                    if key != "silmaril_blocked"
                },
            })
        if isinstance(result, Command) and isinstance(result.update, dict):
            messages = result.update.get("messages")
            if isinstance(messages, list):
                result.update["messages"] = [self._allowed_tool_result(message) for message in messages]
        return result

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        name = request.tool_call["name"]
        called = self._classify_decision(
            self._tool_text(request), HookLabel.TOOL_CALL, request, name,
            tool_input=request.tool_call.get("args"),
        )
        if called.enforce:
            settled: Future[_Decision] = Future()
            settled.set_result(_Decision(False, called.mode, False))
            return self._tool_call_reply(request, called, settled)
        try:
            result = handler(request)
        except BaseException:
            self._abandon_step(request)
            raise
        if self._defers() and isinstance(result, ToolMessage):
            self._remember(
                request, request.tool_call["id"], _result_text(result),
                self._submit(_result_text(result), HookLabel.TOOL_RESPONSE, request, name),
            )
        else:
            returned = self._classify_decision(_result_text(result), HookLabel.TOOL_RESPONSE, request, name)
            if returned.enforce:
                settled = Future()
                settled.set_result(_Decision(False, returned.mode, False))
                return self._blocked_tool_result(request, result, returned, settled)
        return self._allowed_tool_result(result)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        name = request.tool_call["name"]
        called = await self._aclassify_decision(
            self._tool_text(request), HookLabel.TOOL_CALL, request, name,
            tool_input=request.tool_call.get("args"),
        )
        if called.enforce:
            settled = asyncio.get_running_loop().create_future()
            settled.set_result(_Decision(False, called.mode, False))
            return self._tool_call_reply(request, called, settled)
        try:
            result = await handler(request)
        except BaseException:
            self._abandon_step(request)
            raise
        if self._defers() and isinstance(result, ToolMessage):
            self._remember(
                request, request.tool_call["id"], _result_text(result),
                self._asubmit(_result_text(result), HookLabel.TOOL_RESPONSE, request, name),
            )
        else:
            returned = await self._aclassify_decision(
                _result_text(result), HookLabel.TOOL_RESPONSE, request, name
            )
            if returned.enforce:
                settled = asyncio.get_running_loop().create_future()
                settled.set_result(_Decision(False, returned.mode, False))
                return self._blocked_tool_result(request, result, returned, settled)
        return self._allowed_tool_result(result)


def create_deepagents_middleware(firewall: Firewall | AsyncFirewall, **kwargs: Any) -> SilmarilDeepAgentsMiddleware:
    """Create optional middleware for a Deep Agents graph."""
    return SilmarilDeepAgentsMiddleware(firewall, **kwargs)


def _with_protection(
    middleware: Sequence[Any],
    firewall: Firewall | AsyncFirewall,
    options: dict[str, Any],
) -> list[Any]:
    """Append one Silmaril boundary or retain an equivalent existing one."""
    result = list(middleware)
    existing = [
        entry for entry in result if isinstance(entry, SilmarilDeepAgentsMiddleware)
    ]
    if any(entry.firewall is not firewall for entry in existing):
        raise ValueError(
            "A Deep Agents middleware stack cannot use multiple Firewall clients"
        )
    if len(existing) > 1:
        raise ValueError(
            "A Deep Agents middleware stack must contain exactly one Silmaril "
            "boundary; remove duplicate SilmarilDeepAgentsMiddleware entries"
        )

    requested = create_deepagents_middleware(firewall, **options)
    if existing:
        current = existing[0]
        conflicts = [
            attribute
            for attribute in ("mode", "fail_open", "max_blocked_attempts", "parallel")
            if getattr(current, attribute) != getattr(requested, attribute)
        ]
        if list(merge_outcomes(current.outcomes).items()) != list(
            merge_outcomes(requested.outcomes).items()
        ):
            conflicts.append("outcomes")
        if current.on_classify is not requested.on_classify:
            conflicts.append("on_classify")
        if conflicts:
            raise ValueError(
                "Existing SilmarilDeepAgentsMiddleware conflicts with requested "
                f"middleware_options for: {', '.join(conflicts)}"
            )
        return result

    result.append(requested)
    return result


def _owned_options(options: dict[str, Any] | None) -> dict[str, Any]:
    owned = dict(options or {})
    if "outcomes" in owned:
        owned["outcomes"] = snapshot_outcomes(owned["outcomes"])
    return owned


def _validate_compiled_mode(spec: dict[str, Any]) -> None:
    mode = spec.get("mode")
    if "mode" in spec and mode not in ("isolated", "fork"):
        raise ValueError(
            f"Compiled subagent {spec.get('name')!r} has invalid mode {mode!r}; "
            "expected 'isolated' or 'fork'"
        )


def create_protected_compiled_subagent(
    firewall: Firewall | AsyncFirewall, *, name: str, description: str,
    model: Any, tools: Sequence[Any] = (), middleware: Sequence[Any] = (),
    middleware_options: dict[str, Any] | None = None,
    mode: Literal["isolated", "fork"] | None = None,
    **agent_kwargs: Any,
) -> dict[str, Any]:
    """Compile a subagent with Silmaril installed and register its graph identity."""
    from langchain.agents import create_agent

    reject_conversation_options(agent_kwargs)
    if mode not in (None, "isolated", "fork"):
        raise ValueError("mode must be 'isolated', 'fork', or None")
    options = _owned_options(middleware_options)
    runnable = create_agent(
        model=model, tools=list(tools),
        middleware=_with_protection(middleware, firewall, options),
        **agent_kwargs,
    )
    _register_protected_graph(runnable, firewall)
    spec = {"name": name, "description": description, "runnable": runnable}
    if mode is not None:
        spec["mode"] = mode
    return spec


def create_protected_deep_agent(
    firewall: Firewall | AsyncFirewall, *, subagents: Sequence[dict[str, Any]] = (),
    protected_compiled_subagents: Sequence[dict[str, Any]] = (),
    middleware_options: dict[str, Any] | None = None, **kwargs: Any,
) -> Any:
    """Protect this graph and inline children; support native remote subagent specs.

    Deploy remote children with this same constructor on their own Agent Protocol
    server. Parent middleware protects delegation/results, not remote internals.
    """
    try:
        from deepagents import create_deep_agent
    except ImportError as exc:  # pragma: no cover
        raise ImportError('Install "silmaril-security-sdk[deepagents]"') from exc
    from silmaril_security.sdk._deepagents_compat import (
        protected_default_subagent,
        resolve_model_and_profile,
    )

    reject_conversation_options(kwargs)
    options = _owned_options(middleware_options)
    supplied_root_middleware = list(kwargs.pop("middleware", ()) or ())
    root_middleware = _with_protection(
        supplied_root_middleware, firewall, options
    )
    protected: list[dict[str, Any]] = []
    for spec in subagents:
        if "runnable" in spec:
            raise ValueError("Compiled subagents must be protected inside their compiled graph")
        if "graph_id" in spec:
            # AsyncSubAgent runs on its server; an injected local middleware field
            # would be ignored. The deployed graph installs its own protection.
            protected.append(dict(spec))
        else:
            protected.append({
                **spec,
                "middleware": _with_protection(
                    spec.get("middleware") or (), firewall, options
                ),
            })
    for spec in protected_compiled_subagents:
        runnable = spec.get("runnable")
        if runnable is None or not _is_protected_graph(runnable, firewall):
            raise ValueError(
                "Compiled subagents must be built with create_protected_compiled_subagent "
                "for this Firewall client"
            )
        _validate_compiled_mode(spec)
        protected.append(dict(spec))

    parent_model, profile = resolve_model_and_profile(kwargs.pop("model", None))
    default = protected_default_subagent(
        profile,
        create_deepagents_middleware(firewall, **options),
        has_explicit_default=any(
            "graph_id" not in spec and spec.get("name") == "general-purpose"
            for spec in protected
        ),
        root_middleware=[
            entry
            for entry in supplied_root_middleware
            if not isinstance(entry, SilmarilDeepAgentsMiddleware)
        ],
        tools=kwargs.get("tools"),
        skills=kwargs.get("skills"),
    )
    if default is not None:
        protected.insert(0, default)
    return create_deep_agent(
        model=parent_model,
        subagents=cast(Any, protected),
        middleware=root_middleware,
        **kwargs,
    )
