# Copyright (c) 2024-2026 Silmaril Security Inc. All rights reserved.

"""Classify wire bodies and transports shared by client tests."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import requests

from silmaril_security.sdk import AsyncFirewall, Firewall

TEST_API_URL = "https://api.test.invalid/classify"
V1_URL = TEST_API_URL
V2_URL = "https://api.test.invalid/v2/classify"


def decision(action: str = "allow", **evidence: Any) -> dict[str, Any]:
    return {
        "action": action,
        "source": None,
        "confidence": None,
        "severity": None,
        "outcome": None,
        "governance": None,
        "model_id": None,
        **evidence,
    }


def model_block(**evidence: Any) -> dict[str, Any]:
    return decision("block", source="model", **evidence)


def governance_block(governance: dict[str, Any]) -> dict[str, Any]:
    return decision("block", source="governance", governance=governance)


def results(*decisions: dict[str, Any], **envelope: Any) -> dict[str, Any]:
    return {"results": list(decisions), **envelope}


def v1(prediction: str = "BENIGN", **fields: Any) -> dict[str, Any]:
    return {"prediction": prediction, "score": 0.5, "threshold": 0.5, **fields}


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        body: dict[str, Any] | str,
        *,
        reason: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.reason = reason or f"status-{status_code}"
        self.headers = headers or {}

    @property
    def text(self) -> str:
        return self._body if isinstance(self._body, str) else str(self._body)

    def json(self) -> dict[str, Any]:
        assert isinstance(self._body, dict)
        return self._body


class RecordingAdapter(requests.adapters.BaseAdapter):
    def __init__(self, responses: list[tuple[int, dict[str, Any] | str]]) -> None:
        self.responses = responses
        self.requests: list[requests.PreparedRequest] = []

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        self.requests.append(request)
        status_code, body = self.respond(request)
        response = requests.Response()
        response.status_code = status_code
        response.request = request
        response.url = request.url
        response._content = json.dumps(body).encode() if isinstance(body, dict) else body.encode()
        response._content_consumed = True
        return response

    def respond(self, request: requests.PreparedRequest) -> tuple[int, Any]:
        return self.responses.pop(0)

    def close(self) -> None:
        pass


@dataclass
class Runtime:
    client: Firewall | AsyncFirewall = field(init=False)
    urls: list[str] = field(default_factory=list)
    payloads: list[dict[str, Any]] = field(default_factory=list)
    api_keys: list[str] = field(default_factory=list)

    def record(self, url: str, body: bytes, api_key: str) -> None:
        self.urls.append(url)
        self.payloads.append(json.loads(body))
        self.api_keys.append(api_key)

    async def call(self, method: str, *args: Any, **options: Any) -> Any:
        outcome = getattr(self.client, method)(*args, **options)
        return await outcome if inspect.isawaitable(outcome) else outcome


Answer = Callable[[dict[str, Any]], tuple[int, Any]]
"""Chooses the reply to a request from its body, for checks that run concurrently."""


class RuntimeAdapter(RecordingAdapter):
    def __init__(self, responses: list[tuple[int, Any]], runtime: Runtime, answer: Answer | None) -> None:
        super().__init__(responses)
        self.runtime = runtime
        self.answer = answer

    def respond(self, request: requests.PreparedRequest) -> tuple[int, Any]:
        return self.answer(json.loads(request.body)) if self.answer else super().respond(request)

    def send(self, request: requests.PreparedRequest, **options: Any) -> requests.Response:
        self.runtime.record(request.url, request.body, request.headers["x-api-key"])
        return super().send(request, **options)


def connect(
    kind: str,
    responses: list[tuple[int, Any]],
    *,
    api_url: str = V1_URL,
    answer: Answer | None = None,
    **options: Any,
) -> Runtime:
    runtime = Runtime()
    options = {"api_key": "sk-contract", "api_url": api_url, "max_retries": 0, **options}
    if kind == "sync":
        session = requests.Session()
        adapter = RuntimeAdapter(responses, runtime, answer)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        runtime.client = Firewall(session=session, **options)
        return runtime

    def handle(request: httpx.Request) -> httpx.Response:
        runtime.record(str(request.url), request.content, request.headers["x-api-key"])
        status, body = answer(json.loads(request.content)) if answer else responses.pop(0)
        content = {"text": body} if isinstance(body, str) else {"json": body}
        return httpx.Response(status, request=request, **content)

    runtime.client = AsyncFirewall(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), **options
    )
    return runtime
