# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Verdicts remembered per conversation message, so later model calls skip a repeat check."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from threading import RLock
from typing import Any

MAX_REMEMBERED = 1024

VerdictKey = tuple[str, str, str, str | None, str | None]


def verdict_key(
    conversation: str | None, message: Any, mode: str | None, outcomes_hash: str | None = None
) -> VerdictKey | None:
    """Identify a message by conversation, message id, content, local mode and the rules it was checked under.

    None when the message cannot be identified.
    """
    message_id = getattr(message, "id", None)
    if not conversation or not isinstance(message_id, str) or not message_id:
        return None
    try:
        payload = json.dumps([message.content, message.additional_kwargs], sort_keys=True)
    except (TypeError, ValueError):
        return None
    digest = hashlib.sha256(payload.encode("ascii")).hexdigest()
    return conversation, message_id, digest, mode, outcomes_hash


class VerdictCache:
    """Bounded, thread-safe memory of whether a message was blocked."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._verdicts: OrderedDict[VerdictKey, bool] = OrderedDict()

    def get(self, key: VerdictKey | None) -> bool | None:
        with self._lock:
            if key not in self._verdicts:
                return None
            self._verdicts.move_to_end(key)
            return self._verdicts[key]

    def remember(self, key: VerdictKey | None, blocked: bool) -> None:
        if key is None:
            return
        with self._lock:
            self._verdicts[key] = blocked
            self._verdicts.move_to_end(key)
            while len(self._verdicts) > MAX_REMEMBERED:
                self._verdicts.popitem(last=False)
