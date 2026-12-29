"""Pricing-aware token accounting for semantic calibration stages."""

from __future__ import annotations

from typing import Any, Mapping


def usage_cost(usage: Mapping[str, Any], pricing: Mapping[str, Any]) -> float:
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    details = usage.get("input_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens", 0))
    cache_write_tokens = int(details.get("cache_write_tokens", 0))
    regular_tokens = input_tokens - cached_tokens - cache_write_tokens
    if regular_tokens < 0:
        raise ValueError("cached and cache-write tokens exceed reported input tokens")
    input_rate = float(pricing["input_usd_per_million_tokens"])
    cached_rate = float(
        pricing.get("cached_input_usd_per_million_tokens", input_rate)
    )
    cache_write_rate = input_rate * float(
        pricing.get("cache_write_input_multiplier", 1.0)
    )
    output_rate = float(pricing["output_usd_per_million_tokens"])
    return (
        regular_tokens * input_rate
        + cached_tokens * cached_rate
        + cache_write_tokens * cache_write_rate
        + output_tokens * output_rate
    ) / 1_000_000


def response_cost(response: Mapping[str, Any], pricing: Mapping[str, Any]) -> float:
    return usage_cost(response.get("usage") or {}, pricing)
