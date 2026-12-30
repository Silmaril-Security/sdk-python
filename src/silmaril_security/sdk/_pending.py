# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Classifications that run beside the host flow and are joined at a later boundary."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
from threading import BoundedSemaphore, Lock, Thread, local
from typing import Any, TypeVar
from weakref import WeakKeyDictionary

from silmaril_security.sdk.exceptions import FirewallMiddlewareError, OutcomesCompatibilityError

LOG = logging.getLogger("silmaril_security.sdk")

DEFAULT_MAX_CONCURRENT = 32
DEFAULT_MAX_QUEUED = 64
BACKGROUND_RETRIES = 1
MAX_DEFERRED_SCOPES = 4096
_CLOSED_LOOP_RECHECK_SECONDS = 0.1
RETRY_LIMIT: ContextVar[int | None] = ContextVar("silmaril_retry_limit", default=None)
QUEUED: ContextVar[AsyncPendingVerdicts | None] = ContextVar("silmaril_queued", default=None)
SLOT: ContextVar[Callable[[], None] | None] = ContextVar("silmaril_slot", default=None)
_ASYNC_LINKS: ContextVar[tuple[asyncio.Task[Any], ...]] = ContextVar("silmaril_async_links", default=())
_DECISIONS: ContextVar[tuple[Future[Any], ...]] = ContextVar("silmaril_decisions", default=())
MAX_OUTCOME_THREADS = DEFAULT_MAX_CONCURRENT * DEFAULT_MAX_QUEUED

_Verdict = TypeVar("_Verdict")
_Result = TypeVar("_Result")


@contextmanager
def observer_retries() -> Iterator[None]:
    """Nested calls from an observer use their own client's retry budget."""
    token = RETRY_LIMIT.set(None)
    try:
        yield
    finally:
        RETRY_LIMIT.reset(token)


def conversation_id(metadata: Any) -> str | None:
    value = metadata.get("conversationId") if isinstance(metadata, Mapping) else None
    return value if isinstance(value, str) and value else None


def snapshot(metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Copy caller-owned request data so a later send cannot observe its mutation."""
    return None if metadata is None else deepcopy(dict(metadata))


def validate_limits(max_concurrent: int, max_queued: int) -> None:
    if max_concurrent < 1:
        raise ValueError(f"Firewall: max_concurrent must be positive, got {max_concurrent}")
    if max_queued < 1:
        raise ValueError(f"Firewall: max_queued must be positive, got {max_queued}")


def release_slot() -> None:
    """Return a queued classification's send slot once its response has arrived.

    Its ``on_classify`` callback then runs outside the concurrency limit, so a
    callback that flushes or closes cannot hold the slot that independent
    queued work needs to finish.
    """
    # The send has finished. Client and framework observers (and tasks
    # they create) are independent of the admission granted to that send.
    QUEUED.set(None)
    release = SLOT.get()
    if release is not None:
        release()


def _deciding(decided: Future[Any], decide: Callable[[_Verdict], _Result], verdict: _Verdict) -> _Result:
    _DECISIONS.set((*_DECISIONS.get(), decided))
    return decide(verdict)


def _join_async_links() -> None:
    unfinished = (link for link in _ASYNC_LINKS.get() if not link.done())
    _ASYNC_LINKS.set((*unfinished, asyncio.current_task()))


def _enclosing_decisions() -> frozenset[Any]:
    """The unfinished queued decisions the caller runs inside, none of which can finish before it does."""
    return frozenset(decision for decision in (*_DECISIONS.get(), *_ASYNC_LINKS.get()) if not decision.done())


def _close_unstarted(decision: Awaitable[Any]) -> None:
    if inspect.iscoroutine(decision) and inspect.getcoroutinestate(decision) == inspect.CORO_CREATED:
        decision.close()


def _report(done: Future[Any] | asyncio.Future[Any]) -> None:
    if not done.cancelled() and done.exception() is not None:
        LOG.warning("background classification failed", exc_info=done.exception())


class _Waiter:
    error: OutcomesCompatibilityError | None = None


class _Unevaluated:
    """Gives a background check's unevaluated outcomes to every flush waiting when it happened.

    Nothing joins a background check, so only a flush can raise it; a flush that
    starts afterwards does not.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._waiters: set[_Waiter] = set()

    def report(self, done: Future[Any] | asyncio.Future[Any]) -> None:
        _report(done)
        error = None if done.cancelled() else done.exception()
        if isinstance(error, OutcomesCompatibilityError):
            with self._lock:
                for waiter in self._waiters:
                    waiter.error = waiter.error or error

    @contextmanager
    def flushing(self) -> Iterator[None]:
        """Raise the error once the flush inside completes; one that does not discards it."""
        waiter = _Waiter()
        with self._lock:
            self._waiters.add(waiter)
        try:
            yield
        finally:
            with self._lock:
                self._waiters.discard(waiter)
        if waiter.error is not None:
            raise waiter.error


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _retrieve(done: asyncio.Future[Any]) -> None:
    if not done.cancelled():
        done.exception()


def _passed(pending: Any) -> bool:
    return pending.done() and not pending.cancelled() and pending.exception() is None


class _Depths:
    """Bounded counts of unjoined classifications, per conversation and in the background."""

    def __init__(self, max_concurrent: int, max_queued: int) -> None:
        self._max_queued = max_queued
        self._max_background = max_concurrent * max_queued
        self._background = 0
        self._depths: dict[str, int] = {}

    def enter(self, conversation: str | None, background: bool) -> bool:
        if not background:
            return True
        depth = self._depths.get(conversation, 0) if conversation is not None else 0
        if depth >= self._max_queued or self._background >= self._max_background:
            LOG.warning("dropped background classification: queue is full")
            return False
        if conversation is not None:
            self._depths[conversation] = depth + 1
        self._background += 1
        return True

    def leave(self, conversation: str | None, background: bool) -> None:
        if not background:
            return
        self._background -= 1
        if conversation is None:
            return
        depth = self._depths[conversation] - 1
        if depth:
            self._depths[conversation] = depth
        else:
            del self._depths[conversation]


class PendingVerdicts:
    """Thread-backed classifications sent in order within one conversation.

    Each classification owns a link that later ones wait on. The link completes
    only when its turn is over, so withdrawing a classification never lets a
    later one overtake earlier work.
    """

    def __init__(self, max_concurrent: int, max_queued: int) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent, thread_name_prefix="silmaril-classify"
        )
        self._deciders = ThreadPoolExecutor(max_workers=MAX_OUTCOME_THREADS, thread_name_prefix="silmaril-outcome")
        self._capacity = BoundedSemaphore(MAX_OUTCOME_THREADS)
        self._lock = Lock()
        self._worker = local()
        self._depths = _Depths(max_concurrent, max_queued)
        self._tails: dict[str, Future[None]] = {}
        self._outstanding: set[Future[None]] = set()
        self._loops: dict[Future[Any], asyncio.AbstractEventLoop] = {}
        self._flushers: dict[object, tuple[set[Future[None]], set[Future[None]]]] = {}
        self.unevaluated = _Unevaluated()

    def submit(
        self,
        call: Callable[[], _Verdict],
        conversation: str | None = None,
        *,
        background: bool = False,
    ) -> Future[_Verdict | None]:
        """Start a classification; a background one is never joined by its caller.

        Cancelling the returned future before it is sent withdraws the request.
        """
        # A worker cannot safely join a second classification on the same pool.
        if not background and getattr(self._worker, "classifying", False):
            raise RuntimeError("cannot wait for a classification inside a queued classification callback")
        pending: Future[_Verdict | None] = Future()
        link: Future[None] = Future()
        context = copy_context()
        if background:
            context.run(RETRY_LIMIT.set, BACKGROUND_RETRIES)
            pending.add_done_callback(self.unevaluated.report)
        with self._lock:
            if not self._depths.enter(conversation, background):
                pending.set_result(None)
                return pending
            previous = self._tails.get(conversation) if conversation is not None else None
            if conversation is not None:
                self._tails[conversation] = link
            self._outstanding.add(link)

        def start(_: Any = None) -> None:
            self._executor.submit(
                self._run, context.run, call, pending, link, conversation, background
            )

        if previous is None:
            start()
        else:
            previous.add_done_callback(start)
        return pending

    def then(
        self,
        classified: Future[_Verdict],
        decide: Callable[[_Verdict], _Result],
        handled: Callable[[_Verdict], bool],
    ) -> Future[_Result]:
        """A queued classification's decision, made once the verdict arrives.

        A verdict whose outcome handlers will run is decided on the queue's
        outcome workers, because a handler may wait on a person or call the
        client again and must not hold a classification worker. Any other is
        decided where it arrives.
        """
        decided: Future[_Result] = Future()
        context = copy_context()
        nested = bool(_DECISIONS.get())
        with self._lock:
            self._outstanding.add(decided)
        decided.add_done_callback(self._forget)

        def run(done: Future[_Verdict]) -> None:
            if not decided.set_running_or_notify_cancel():
                return
            active = getattr(self._worker, "active", False)
            self._worker.active = True
            try:
                decided.set_result(context.run(_deciding, decided, decide, done.result()))
            except BaseException as error:
                decided.set_exception(error)
            finally:
                self._worker.active = active

        def start(done: Future[_Verdict]) -> None:
            if decided.cancelled():
                # cancel() ran the done callbacks, but wait() still needs the
                # executor notification, even when we skip dispatch entirely.
                decided.set_running_or_notify_cancel()
                return
            try:
                if not done.cancelled() and done.exception() is None and handled(done.result()):
                    self._on_pool(run, done, nested)
                    return
            except BaseException as error:
                if decided.set_running_or_notify_cancel():
                    decided.set_exception(error)
                return
            run(done)

        classified.add_done_callback(start)
        return decided

    def _on_pool(self, run: Callable[[Future[Any]], None], done: Future[Any], nested: bool) -> None:
        if not self._capacity.acquire(blocking=False):
            raise FirewallMiddlewareError(
                f"{MAX_OUTCOME_THREADS} outcome handlers are already running; this check's handlers cannot start"
            )

        def released() -> None:
            try:
                run(done)
            finally:
                self._capacity.release()

        try:
            if nested:
                Thread(target=released, name="silmaril-outcome-nested").start()
            else:
                self._deciders.submit(released)
        except BaseException:
            self._capacity.release()
            raise

    def hold(self, decision: Awaitable[_Result]) -> asyncio.Task[_Result]:
        held: Future[None] = Future()

        async def holding() -> _Result:
            _DECISIONS.set((*_DECISIONS.get(), held))
            return await decision

        task = asyncio.ensure_future(holding())
        task.add_done_callback(lambda done: _close_unstarted(decision) if done.cancelled() else None)
        with self._lock:
            self._outstanding.add(held)
            self._loops[held] = task.get_loop()
        held.add_done_callback(self._forget)
        task.add_done_callback(lambda _done: held.set_result(None))
        return task

    def _forget(self, done: Future[Any]) -> None:
        with self._lock:
            self._outstanding.discard(done)
            self._loops.pop(done, None)

    def _run(
        self,
        run: Callable[[Callable[[], Any]], Any],
        call: Callable[[], Any],
        pending: Future[Any],
        link: Future[None],
        conversation: str | None,
        background: bool,
    ) -> None:
        self._worker.active = True
        self._worker.classifying = True
        try:
            if pending.set_running_or_notify_cancel():
                try:
                    outcome = run(call)
                except BaseException as exc:
                    pending.set_exception(exc)
                else:
                    pending.set_result(outcome)
        finally:
            self._worker.classifying = False
            self._worker.active = False
            with self._lock:
                self._outstanding.discard(link)
                self._depths.leave(conversation, background)
                if conversation is not None and self._tails.get(conversation) is link:
                    del self._tails[conversation]
            link.set_result(None)

    def drain(self) -> None:
        """Wait for every classification queued so far, foreground or background.

        A drain carrying an outcome handler's context, such as one the handler
        runs through ``asyncio.to_thread``, skips the decisions that handler is
        part of, because none of them can finish first.
        """
        if getattr(self._worker, "active", False):
            raise RuntimeError("flush() cannot run inside a queued classification callback")
        token = object()
        with self._lock:
            own = self._outstanding.intersection(_DECISIONS.get())
            excluded = own.copy()
            if own:
                # Remember overlapping handlers until this caller returns, even
                # if a peer finishes flushing before our next wait iteration.
                for peer, peer_excluded in self._flushers.values():
                    peer_excluded.update(own)
                    excluded.update(peer)
                self._flushers[token] = (own, excluded)
        try:
            self._wait_for_pending(excluded)
        finally:
            if own:
                with self._lock:
                    del self._flushers[token]

    def _wait_for_pending(self, excluded: set[Future[None]]) -> None:
        inside = bool(excluded)
        while True:
            with self._lock:
                # External callers have no exclusions.
                waiting = self._outstanding.difference(excluded)
                loops = {held: self._loops[held] for held in waiting if held in self._loops}
                closed = {held for held, loop in loops.items() if loop.is_closed()}
                for held in closed:
                    self._outstanding.discard(held)
                    self._loops.pop(held, None)
                outstanding = waiting - closed
            if not outstanding:
                return
            if _running_loop() in loops.values():
                raise RuntimeError("flush() would block the event loop its checks run on; call it with asyncio.to_thread()")
            # A peer can start flushing after the snapshot was taken.
            wait(outstanding, timeout=_CLOSED_LOOP_RECHECK_SECONDS if loops or inside else None)


class AsyncPendingVerdicts:
    """Task-backed classifications sent in order within one conversation.

    Each classification owns a link task that later ones wait on, separate from
    the verdict its caller holds. Cancelling the verdict withdraws the request
    without completing the link early, so later work cannot overtake.
    """

    def __init__(self, max_concurrent: int, max_queued: int) -> None:
        self.closing = False
        self._max_concurrent = max_concurrent
        self._slots: asyncio.Semaphore | None = None
        self._depths = _Depths(max_concurrent, max_queued)
        self._tails: dict[str, asyncio.Task[None]] = {}
        self._outstanding: set[asyncio.Task[None]] = set()
        self._previous: dict[asyncio.Task[Any], asyncio.Task[None]] = {}
        self._links: dict[asyncio.Future[Any], asyncio.Task[None]] = {}
        self._closers: dict[asyncio.Task[Any], tuple[asyncio.Task[Any], ...]] = {}
        self._flushers: dict[
            asyncio.Task[Any], tuple[tuple[asyncio.Task[Any], ...], set[asyncio.Task[Any]]]
        ] = {}
        self._skips = asyncio.Event()
        self.unevaluated = _Unevaluated()

    def submit(
        self,
        call: Callable[[], Awaitable[_Verdict]],
        conversation: str | None = None,
        *,
        background: bool = False,
    ) -> asyncio.Future[_Verdict | None]:
        """Start a classification; a background one is never joined by its caller.

        Cancelling the returned future withdraws the request.
        """
        if self.closing:
            raise RuntimeError("AsyncFirewall is closing")
        # An observer and its child tasks still hold the conversation link.
        if not background and conversation is not None and self._skippable(
            self._tails.get(conversation), set(self._active_links())
        ):
            raise RuntimeError("cannot wait for the same conversation inside a queued classification callback")
        loop = asyncio.get_running_loop()
        if self._slots is None:
            self._slots = asyncio.Semaphore(self._max_concurrent)
        verdict: asyncio.Future[_Verdict | None] = loop.create_future()
        verdict.add_done_callback(self.unevaluated.report if background else _retrieve)
        if not self._depths.enter(conversation, background):
            verdict.set_result(None)
            return verdict
        previous = self._tails.get(conversation) if conversation is not None else None
        link = loop.create_task(self._run(call, previous, verdict, background))
        self._outstanding.add(link)
        self._links[verdict] = link
        link.add_done_callback(lambda _done: self._links.pop(verdict, None))
        if previous is not None:
            self._previous[link] = previous
        if conversation is not None:
            self._tails[conversation] = link
        link.add_done_callback(lambda done: self._finish(done, conversation, background))
        return verdict

    async def _run(
        self,
        call: Callable[[], Awaitable[Any]],
        previous: asyncio.Task[None] | None,
        verdict: asyncio.Future[Any],
        background: bool,
    ) -> None:
        if background:
            RETRY_LIMIT.set(BACKGROUND_RETRIES)
        QUEUED.set(self)
        if previous is not None:
            await asyncio.wait({previous})
        slots = self._slots
        assert slots is not None
        await slots.acquire()
        held = True

        def release() -> None:
            nonlocal held
            if held:
                held = False
                slots.release()

        try:
            if verdict.done():
                return
            SLOT.set(release)
            _join_async_links()
            sending = asyncio.ensure_future(call())
            verdict.add_done_callback(lambda done: sending.cancel() if done.cancelled() else None)
            try:
                await asyncio.wait({sending})
            except asyncio.CancelledError:
                sending.cancel()
                raise
            if verdict.done():
                _retrieve(sending)
            elif sending.cancelled():
                verdict.cancel()
            elif sending.exception() is not None:
                verdict.set_exception(sending.exception())
            else:
                verdict.set_result(sending.result())
        finally:
            release()

    def track(self, decision: Awaitable[_Result], after: asyncio.Future[Any]) -> asyncio.Task[_Result]:
        async def tracked() -> _Result:
            _join_async_links()
            return await decision

        task = asyncio.ensure_future(tracked())
        task.add_done_callback(lambda done: _close_unstarted(decision) if done.cancelled() else None)
        self._outstanding.add(task)
        link = self._links.get(after)
        if link is not None:
            self._previous[task] = link
        task.add_done_callback(self._untrack)
        return task

    def _untrack(self, done: asyncio.Task[Any]) -> None:
        self._outstanding.discard(done)
        self._previous.pop(done, None)

    def _finish(
        self, done: asyncio.Task[None], conversation: str | None, background: bool
    ) -> None:
        self._outstanding.discard(done)
        self._previous.pop(done, None)
        self._depths.leave(conversation, background)
        if conversation is not None and self._tails.get(conversation) is done:
            del self._tails[conversation]
        _retrieve(done)

    def _skippable(
        self, link: asyncio.Task[None] | None, skipped: set[asyncio.Task[Any]]
    ) -> bool:
        while link is not None:
            if link in skipped:
                return True
            link = self._previous.get(link)
        return False

    def _active_links(self) -> tuple[asyncio.Task[Any], ...]:
        # Child tasks created by a classification callback inherit its links.
        return tuple(link for link in _ASYNC_LINKS.get() if link in self._outstanding)

    def skip(self, caller: asyncio.Task[Any] | None) -> asyncio.Task[Any] | None:
        """Exclude from the closing drain the work held open by a caller awaiting the close.

        A caller running inside a queued classification, such as its
        ``on_classify`` callback, keeps that classification and everything
        queued behind it from finishing. Pass the result to ``unskip`` when the
        caller stops waiting.
        """
        links = self._active_links()
        if caller is None or not links:
            return None
        self._closers[caller] = links
        self._skips.set()
        return caller

    def unskip(self, caller: asyncio.Task[Any] | None) -> None:
        if caller is not None:
            self._closers.pop(caller, None)

    async def drain(self, caller: asyncio.Task[Any] | None = None, *, closing: bool = False) -> None:
        """Wait for every classification queued so far, foreground or background.

        A drain awaited from inside a queued classification cannot wait for that
        classification, nor for others whose callbacks are themselves waiting on
        a drain or a close, because none of them can finish first. A drain from
        outside waits for all of them; the closing drain skips only callers
        that are awaiting the close.
        """
        own = self._active_links() if caller is not None else ()
        peers = set(own)
        if caller is not None and own:
            # A peer can finish flushing before this task wakes up, yet keep
            # its callback open until our own flush completes.
            for links, skipped in self._flushers.values():
                skipped.update(own)
                peers.update(links)
            self._flushers[caller] = (own, peers)
            self._skips.set()
        try:
            while True:
                excluded = set() if closing else peers.copy()
                if closing or own:
                    for links in self._closers.values():
                        excluded.update(links)
                waiting = {link for link in self._outstanding if not self._skippable(link, excluded)}
                if not waiting:
                    return
                self._skips.clear()
                skipped = asyncio.ensure_future(self._skips.wait())
                try:
                    await asyncio.wait({*waiting, skipped}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    skipped.cancel()
        finally:
            if caller is not None and own:
                self._flushers.pop(caller, None)


async def race(
    pending: Awaitable[_Verdict],
    operation: Awaitable[_Result],
    stops: Callable[[_Verdict], bool] = lambda verdict: False,
) -> tuple[_Verdict, _Result | None]:
    """Run an operation beside its verdict and cancel it once the verdict stops it.

    A caller that is cancelled, or an operation that fails, withdraws a verdict
    that is still waiting. A cancelled operation is awaited before returning, so
    its cleanup finishes and its outcome is collected.
    """
    verdict_task = asyncio.ensure_future(pending)
    running = asyncio.ensure_future(operation)
    try:
        await asyncio.wait({verdict_task, running}, return_when=asyncio.FIRST_COMPLETED)
        if verdict_task.done() and stops(verdict_task.result()):
            return verdict_task.result(), None
        # Let finally cancel the child. Its cleanup may catch CancelledError
        # and return a value, which must not swallow the caller's cancellation.
        # Collect an already finished operation before a waiting handler runs.
        result = await asyncio.shield(running)
        verdict = await asyncio.shield(verdict_task)
        return verdict, None if stops(verdict) else result
    finally:
        verdict_task.cancel()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def decide_beside(
    pending: Awaitable[_Verdict],
    operation: Awaitable[_Result],
    decide: Callable[[_Verdict, Callable[[], Awaitable[_Result]]], Awaitable[_Result]],
) -> _Result:
    """Run an operation beside the verdict that decides its result.

    ``decide`` receives the verdict and a ``join`` that awaits the operation. It
    resolves with the operation's result, by calling ``join``, or with a
    replacement. An operation that is not joined, or either side failing,
    cancels the operation, which is awaited so its cleanup finishes.
    """
    verdict_task = asyncio.ensure_future(pending)
    running = asyncio.ensure_future(operation)
    try:
        await asyncio.wait({verdict_task, running}, return_when=asyncio.FIRST_COMPLETED)
        if running.done() and not verdict_task.done():
            running.result()

        async def join() -> _Result:
            # Leave cancellation to finally. A child that handles CancelledError
            # must not turn cancellation of this caller into a successful result.
            await asyncio.wait({running})
            return running.result()

        return await decide(await verdict_task, join)
    finally:
        verdict_task.cancel()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


class Deferred:
    """Pending verdicts grouped by the execution that must join them.

    A verdict that is unfinished or failed is kept until its execution ends.
    Past ``MAX_DEFERRED_SCOPES`` only executions whose verdicts all passed are
    forgotten, which covers runs whose end callback never arrived.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._scopes: dict[str, list[Any]] = {}
        self._deferred_inside: WeakKeyDictionary[Any, frozenset[Any]] = WeakKeyDictionary()

    def add(self, scope: str, pending: Any) -> None:
        inside = _enclosing_decisions()
        with self._lock:
            self._deferred_inside[pending] = inside
            if scope not in self._scopes and len(self._scopes) >= MAX_DEFERRED_SCOPES:
                self._scopes = {
                    kept: verdicts
                    for kept, verdicts in self._scopes.items()
                    if not all(_passed(verdict) for verdict in verdicts)
                }
            self._scopes.setdefault(scope, []).append(pending)

    def pending(self, scope: str) -> list[Any]:
        """Return the scope's verdicts, which stay visible to every joining callback."""
        with self._lock:
            return list(self._scopes.get(scope, ()))

    def joined(self, scope: str) -> list[Any]:
        """The scope's verdicts the caller waits for.

        A run that an outcome handler starts waits only for verdicts deferred
        inside every unfinished decision it runs inside. The others belong to
        the run around it, whose own boundaries wait for every verdict, and
        the handler's own decision cannot finish before the handler does.
        """
        inside = _enclosing_decisions()
        with self._lock:
            return [
                pending for pending in self._scopes.get(scope, ())
                if inside <= self._deferred_inside.get(pending, frozenset())
            ]

    def settled(self, scope: str) -> None:
        """Forget verdicts that passed; a failed one stays until the scope is taken."""
        with self._lock:
            remaining = [
                pending for pending in self._scopes.get(scope, ()) if not _passed(pending)
            ]
            if remaining:
                self._scopes[scope] = remaining
            else:
                self._scopes.pop(scope, None)

    def abandon(self, scope: str) -> None:
        with self._lock:
            abandoned = self._scopes.pop(scope, [])
        for pending in abandoned:
            pending.cancel()

    def verdicts(self) -> list[Any]:
        """Every verdict held for any execution."""
        with self._lock:
            return [pending for verdicts in self._scopes.values() for pending in verdicts]

    def passed(self) -> bool:
        """Whether every verdict held for any execution has finished without failing."""
        return all(_passed(pending) for pending in self.verdicts())

    def failure(self, scope: str) -> BaseException | None:
        """Return the failure of a finished verdict without waiting for the rest."""
        finished = [
            pending for pending in self.pending(scope) if pending.done() and not pending.cancelled()
        ]
        return next(
            (pending.exception() for pending in finished if pending.exception() is not None),
            None,
        )
