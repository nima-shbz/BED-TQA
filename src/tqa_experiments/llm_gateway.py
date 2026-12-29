"""Versioned LiteLLM gateway with per-call usage records.

Imports are lazy so offline verification requires no provider package or API call.
The ``providers`` optional dependency installs LiteLLM for fresh model execution.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .detector_support import LLMCallError
from .policy_types import UsageRecord


class ProviderCostCeilingExceeded(RuntimeError):
    """Raised before a call that would exceed a frozen paid-run ceiling."""


@dataclass
class ProviderCallGuard:
    allowed_chat_model: str
    allowed_embedding_model: str
    chat_input_usd_per_million: float
    chat_output_usd_per_million: float
    embedding_input_usd_per_million: float
    maximum_provider_calls: int
    maximum_reserved_cost_usd: float
    calls_reserved: int = 0
    reserved_cost_usd: float = 0.0
    checkpoint_path: str | None = None
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    @staticmethod
    def _byte_token_upper_bound(values: list[str], overhead: int) -> int:
        return overhead + sum(len(value.encode("utf-8")) for value in values)

    def _reserve(self, upper_cost: float) -> None:
        with self._lock:
            if self.calls_reserved + 1 > self.maximum_provider_calls:
                raise ProviderCostCeilingExceeded(
                    f"provider-call ceiling reached: {self.calls_reserved}/"
                    f"{self.maximum_provider_calls}"
                )
            if self.reserved_cost_usd + upper_cost > self.maximum_reserved_cost_usd:
                raise ProviderCostCeilingExceeded(
                    f"reserved-cost ceiling reached: ${self.reserved_cost_usd:.6f} + "
                    f"${upper_cost:.6f} > ${self.maximum_reserved_cost_usd:.6f}"
                )
            self.calls_reserved += 1
            self.reserved_cost_usd += upper_cost
            self._checkpoint()

    def _checkpoint(self) -> None:
        if self.checkpoint_path is None:
            return
        path = Path(self.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "calls_reserved": self.calls_reserved,
                    "reserved_cost_usd": self.reserved_cost_usd,
                    "maximum_provider_calls": self.maximum_provider_calls,
                    "maximum_reserved_cost_usd": self.maximum_reserved_cost_usd,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def reserve_chat(
        self,
        *,
        model: str,
        prompt: str,
        system: str | None,
        maximum_output_tokens: int,
    ) -> None:
        if model != self.allowed_chat_model:
            raise ProviderCostCeilingExceeded(
                f"unpriced chat model {model!r}; expected {self.allowed_chat_model!r}"
            )
        input_upper = self._byte_token_upper_bound([prompt, system or ""], overhead=1024)
        upper_cost = (
            input_upper * self.chat_input_usd_per_million
            + maximum_output_tokens * self.chat_output_usd_per_million
        ) / 1_000_000
        self._reserve(upper_cost)

    def reserve_embedding(self, *, model: str, values: list[str]) -> None:
        if model != self.allowed_embedding_model:
            raise ProviderCostCeilingExceeded(
                f"unpriced embedding model {model!r}; expected {self.allowed_embedding_model!r}"
            )
        input_upper = self._byte_token_upper_bound(values, overhead=256)
        self._reserve(input_upper * self.embedding_input_usd_per_million / 1_000_000)

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "allowed_chat_model": self.allowed_chat_model,
                "allowed_embedding_model": self.allowed_embedding_model,
                "maximum_provider_calls": self.maximum_provider_calls,
                "maximum_reserved_cost_usd": self.maximum_reserved_cost_usd,
                "calls_reserved": self.calls_reserved,
                "reserved_cost_usd": self.reserved_cost_usd,
            }


def _parse_json(text: str) -> Any:
    stripped = text.strip()
    candidates = [stripped]
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE)
    if fenced != stripped:
        candidates.append(fenced)
    for opening, closing in (("[", "]"), ("{", "}")):
        start, end = stripped.find(opening), stripped.rfind(closing)
        if start >= 0 and end > start:
            candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise json.JSONDecodeError("could not extract JSON", stripped, 0)


def _usage(response: Any, latency: float, model: str, cost: float | None) -> UsageRecord:
    usage = getattr(response, "usage", None)
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    completion = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    total = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    reasoning = int(getattr(details, "reasoning_tokens", 0) or 0) if details else 0
    return UsageRecord(
        calls=1,
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        total_tokens=total or prompt + completion,
        latency_seconds=latency,
        monetary_cost_usd=cost,
        model_id=model,
    )


def _is_transient_provider_error(error: Exception) -> bool:
    """Return whether a provider failure is safe to retry without changing input."""

    message = f"{type(error).__name__}: {error}".lower()
    return any(
        marker in message
        for marker in (
            "ratelimiterror",
            "resource_exhausted",
            "resource exhausted",
            "status code: 429",
            '"code": 429',
            "service unavailable",
            "status code: 500",
            "status code: 502",
            "status code: 503",
            "status code: 504",
        )
    )


class LiteLLMGateway:
    def __init__(
        self,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        max_completion_tokens: int = 8192,
        reasoning_effort: str | None = "minimal",
        response_format_json_object: bool = False,
        guard: ProviderCallGuard | None = None,
    ) -> None:
        self.temperature = temperature
        self.seed = seed
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.response_format_json_object = response_format_json_object
        self.guard = guard

    def complete_json(
        self, prompt: str, model: str, system: str | None, max_retries: int
    ) -> tuple[Any, UsageRecord]:
        import litellm

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        original = prompt
        last_error: Exception | None = None
        accumulated = UsageRecord()
        for attempt in range(max_retries):
            current = (
                original
                if not isinstance(last_error, json.JSONDecodeError)
                else ("Return only valid JSON with no markdown or commentary.\n\n" + original)
            )
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [*messages, {"role": "user", "content": current}],
                "seed": self.seed,
            }
            if self.response_format_json_object:
                kwargs["response_format"] = {"type": "json_object"}
            if model.startswith("gpt-5"):
                kwargs["max_completion_tokens"] = self.max_completion_tokens
                if self.reasoning_effort is not None:
                    kwargs["reasoning_effort"] = self.reasoning_effort
            elif "gemini-3." in model:
                # Gemini 3.8 Flash supports LOW/MEDIUM/HIGH thinking levels and
                # rejects the deterministic temperature setting used by older
                # non-OpenAI backends. LiteLLM maps reasoning_effort to the
                # provider-specific thinking level.
                kwargs["max_tokens"] = self.max_completion_tokens
                if self.reasoning_effort is not None:
                    kwargs["reasoning_effort"] = self.reasoning_effort
            else:
                kwargs["max_tokens"] = self.max_completion_tokens
                kwargs["temperature"] = self.temperature
            if self.guard is not None:
                self.guard.reserve_chat(
                    model=model,
                    prompt=current,
                    system=system,
                    maximum_output_tokens=self.max_completion_tokens,
                )
            started = time.perf_counter()
            try:
                response = litellm.completion(**kwargs)
            except Exception as error:
                if _is_transient_provider_error(error) and attempt + 1 < max_retries:
                    # Vertex may transiently return 429 RESOURCE_EXHAUSTED even at
                    # modest client concurrency.  Retry the identical request with
                    # bounded backoff; every retry is separately guard-reserved.
                    last_error = error
                    time.sleep(min(10.0 * (3**attempt), 30.0))
                    continue
                raise LLMCallError(
                    f"provider call failed: {type(error).__name__}: {error}",
                    usage=accumulated,
                    kind="provider_error",
                    provider_attempts=attempt + 1,
                ) from error
            latency = time.perf_counter() - started
            try:
                cost = float(litellm.completion_cost(completion_response=response))
            except Exception:  # noqa: BLE001 - provider-specific cost metadata is optional
                cost = None
            accumulated += _usage(response, latency, model, cost)
            content = response.choices[0].message.content or ""
            try:
                return _parse_json(content), accumulated
            except json.JSONDecodeError as error:
                last_error = error
        assert last_error is not None
        raise LLMCallError(
            f"JSON parsing failed after {max_retries} provider attempts: {last_error}",
            usage=accumulated,
            kind="json_parse_exhausted",
            provider_attempts=max_retries,
        ) from last_error

    def embed(self, values: list[str], model: str) -> tuple[list[list[float]], UsageRecord]:
        import litellm

        if self.guard is not None:
            self.guard.reserve_embedding(model=model, values=values)
        started = time.perf_counter()
        response = litellm.embedding(model=model, input=values)
        latency = time.perf_counter() - started
        try:
            cost = float(litellm.completion_cost(completion_response=response))
        except Exception:  # noqa: BLE001 - provider-specific cost metadata is optional
            cost = None
        embeddings = [list(item["embedding"]) for item in response.data]
        return embeddings, _usage(response, latency, model, cost)
