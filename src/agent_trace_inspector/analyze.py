"""Aggregate latency, reliability and configurable deterministic policy gates."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .model import Span, group_and_validate, valid_identifier, MAX_NUMBER


@dataclass(frozen=True, slots=True)
class Policy:
    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    max_trace_ms: int = 5_000
    max_cost_microusd: int = 100_000
    max_tool_calls: int = 10
    fail_on_any_error: bool = True
    max_trace_tokens: int | None = None

    def __post_init__(self) -> None:
        if not all(valid_identifier(name) for name in self.allowed_tools):
            raise ValueError("invalid allowed-tool identifier")
        for bound in (self.max_trace_ms, self.max_cost_microusd, self.max_tool_calls):
            if type(bound) is not int or not 0 <= bound <= MAX_NUMBER:
                raise ValueError("policy bounds must be nonnegative integers within limit")
        if self.max_trace_tokens is not None and (
            type(self.max_trace_tokens) is not int or not 0 <= self.max_trace_tokens <= MAX_NUMBER
        ):
            raise ValueError("token budget must be a nonnegative integer within limit")


def percentile(values: list[int], probability: float) -> int | None:
    """Nearest-rank percentile; no estimate for an empty sample."""
    if not values:
        return None
    if not 0 < probability <= 1:
        raise ValueError("probability must be in (0, 1]")
    return sorted(values)[math.ceil(len(values) * probability) - 1]


def _latency(values: list[int]) -> dict:
    return {
        "count": len(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "max_ms": max(values) if values else None,
    }


def _union_ms(intervals: list[tuple[int, int]]) -> int:
    """Time covered by one or more intervals, counting overlaps only once."""
    total = 0
    end = -1
    for start, stop in sorted(intervals):
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return total


def analyze(spans: list[Span], policy: Policy) -> dict:
    traces = group_and_validate(spans)
    if not traces:
        raise ValueError("at least one trace is required")

    trace_durations: list[int] = []
    tool_durations: list[int] = []
    tool_active_ms: list[int] = []
    tool_overlap_ms: list[int] = []
    tool_buckets: dict[str, list[Span]] = {}
    failures = Counter()
    model_durations: list[int] = []
    model_errors = model_tokens_in = model_tokens_out = model_cost = 0
    recovered_error_traces = 0
    error_traces = passed = successful_roots = 0
    tokens_in = tokens_out = total_cost = 0

    for trace in traces:
        root = trace[0]
        trace_durations.append(root.duration_ms)
        tools = [s for s in trace if s.kind == "tool"]
        elapsed_tools = _union_ms([(s.start_ms, s.end_ms) for s in tools])
        tool_active_ms.append(elapsed_tools)
        tool_overlap_ms.append(sum(s.duration_ms for s in tools) - elapsed_tools)
        has_error = any(s.status == "error" for s in trace)
        models = [s for s in trace if s.kind == "model"]
        model_durations.extend(s.duration_ms for s in models)
        model_errors += sum(s.status == "error" for s in models)
        model_tokens_in += sum(s.input_tokens for s in models)
        model_tokens_out += sum(s.output_tokens for s in models)
        model_cost += sum(s.cost_microusd for s in models)
        recovered_error_traces += has_error and root.status == "ok"
        trace_cost = sum(s.cost_microusd for s in trace)
        total_cost += trace_cost
        trace_tokens_in = sum(s.input_tokens for s in trace)
        trace_tokens_out = sum(s.output_tokens for s in trace)
        tokens_in += trace_tokens_in
        tokens_out += trace_tokens_out
        successful_roots += root.status == "ok"
        error_traces += has_error

        for tool in tools:
            # Only report names explicitly supplied by the operator. The other
            # bucket cannot collide with a valid name (leading "_" forbidden).
            bucket = tool.name if tool.name in policy.allowed_tools else "__unapproved__"
            tool_buckets.setdefault(bucket, []).append(tool)
            tool_durations.append(tool.duration_ms)

        flags = {
            "unapproved_tool": any(s.name not in policy.allowed_tools for s in tools),
            "trace_latency": root.duration_ms > policy.max_trace_ms,
            "cost_budget": trace_cost > policy.max_cost_microusd,
            "token_budget": policy.max_trace_tokens is not None
            and trace_tokens_in + trace_tokens_out > policy.max_trace_tokens,
            "tool_call_budget": len(tools) > policy.max_tool_calls,
            "span_error": policy.fail_on_any_error and has_error,
            "root_error": root.status == "error",
        }
        failed = [rule for rule, violated in flags.items() if violated]
        failures.update(failed)
        passed += not failed

    count = len(traces)
    return {
        "schema_version": 1,
        "traces": {
            "count": count,
            "root_success_count": successful_roots,
            "root_success_rate": successful_roots / count,
            "with_any_error_count": error_traces,
            "successful_root_with_child_error_count": recovered_error_traces,
            "latency": _latency(trace_durations),
        },
        "tools": {
            "calls": len(tool_durations),
            "active_time_per_trace": _latency(tool_active_ms),
            "active_time_total_ms": sum(tool_active_ms),
            "overlap_time_total_ms": sum(tool_overlap_ms),
            "errors": sum(s.status == "error" for items in tool_buckets.values() for s in items),
            "latency": _latency(tool_durations),
            "by_name": {
                name: {
                    "calls": len(items),
                    "errors": sum(s.status == "error" for s in items),
                    "latency": _latency([s.duration_ms for s in items]),
                }
                for name, items in sorted(tool_buckets.items())
            },
        },
        "models": {
            "calls": len(model_durations),
            "errors": model_errors,
            "latency": _latency(model_durations),
            "usage": {"input_tokens": model_tokens_in, "output_tokens": model_tokens_out,
                      "cost_microusd": model_cost},
        },
        "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out, "cost_microusd": total_cost},
        "policy": {
            "passed": passed,
            "failed": count - passed,
            "pass_rate": passed / count,
            "violating_trace_counts": dict(sorted(failures.items())),
        },
    }
