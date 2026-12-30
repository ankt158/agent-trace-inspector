"""Deterministic synthetic agent traces; no provider credentials or calls."""

from dataclasses import asdict
from .model import Span


def demo_rows() -> list[dict]:
    spans = [
        Span("trace-a", "root", None, "agent", "assistant", 0, 800, "ok"),
        Span("trace-a", "m1", "root", "model", "toy-model", 0, 200, "ok", 300, 50, 1_000),
        Span("trace-a", "t1", "root", "tool", "lookup", 200, 350, "ok"),
        Span("trace-a", "t2", "root", "tool", "search", 210, 500, "ok"),
        Span("trace-a", "m2", "root", "model", "toy-model", 500, 800, "ok", 500, 60, 2_000),
        Span("trace-b", "root", None, "agent", "assistant", 0, 6_200, "ok"),
        Span("trace-b", "t1", "root", "tool", "lookup", 500, 5_500, "error"),
        Span("trace-b", "m1", "root", "model", "toy-model", 5_500, 6_200, "ok", 500, 40, 2_000),
        Span("trace-c", "root", None, "agent", "assistant", 0, 300, "error"),
        Span("trace-c", "t1", "root", "tool", "unexpected-tool", 20, 120, "error"),
    ]
    return [asdict(span) for span in spans]
