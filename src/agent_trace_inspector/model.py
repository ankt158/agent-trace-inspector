"""Strict, bounded parsing and validation; never retain arbitrary payloads."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import BinaryIO

MAX_LINE_BYTES = 65_536
MAX_SPANS = 100_000
MAX_NUMBER = 10**15
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
REQUIRED = {"trace_id", "span_id", "parent_id", "kind", "name", "start_ms", "end_ms", "status"}
OPTIONAL = {"input_tokens", "output_tokens", "cost_microusd"}


class TraceInputError(ValueError):
    """An invalid or incomplete input; messages never include source values."""


@dataclass(frozen=True, slots=True)
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    kind: str
    name: str
    start_ms: int
    end_ms: int
    status: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_microusd: int = 0

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


def valid_identifier(value: object) -> bool:
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def _integer(value: object) -> bool:
    return type(value) is int and 0 <= value <= MAX_NUMBER


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise TraceInputError("duplicate JSON key")
        result[key] = value
    return result


def parse_span(raw: bytes) -> Span:
    try:
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError):
        raise TraceInputError("invalid JSON object") from None
    if not isinstance(row, dict) or not REQUIRED <= set(row) or set(row) - REQUIRED - OPTIONAL:
        raise TraceInputError("unexpected or missing fields")
    return validate_span(Span(**row))


def validate_span(span: Span) -> Span:
    """Apply the same validation to direct Python API calls as JSONL input."""
    if not isinstance(span, Span):
        raise TraceInputError("expected Span instance")
    if not all(valid_identifier(value) for value in (span.trace_id, span.span_id, span.name)):
        raise TraceInputError("invalid identifier")
    if span.parent_id is not None and not valid_identifier(span.parent_id):
        raise TraceInputError("invalid parent identifier")
    if span.kind not in ("agent", "model", "tool") or span.status not in ("ok", "error"):
        raise TraceInputError("invalid kind or status")
    if not all(_integer(getattr(span, key)) for key in ("start_ms", "end_ms", *OPTIONAL)):
        raise TraceInputError("timestamps and usage must be bounded nonnegative integers")
    if span.end_ms < span.start_ms:
        raise TraceInputError("end timestamp precedes start")
    return span


def read_spans(stream: BinaryIO) -> list[Span]:
    spans: list[Span] = []
    line_number = 0
    while raw := stream.readline(MAX_LINE_BYTES + 1):
        line_number += 1
        if len(raw) > MAX_LINE_BYTES:
            raise TraceInputError(f"line {line_number}: size limit exceeded")
        if not raw.strip():
            raise TraceInputError(f"line {line_number}: empty line")
        if len(spans) == MAX_SPANS:
            raise TraceInputError("span count limit exceeded")
        try:
            spans.append(parse_span(raw))
        except TraceInputError as exc:
            raise TraceInputError(f"line {line_number}: {exc}") from None
    if not spans:
        raise TraceInputError("no spans supplied")
    return spans


def group_and_validate(spans: list[Span]) -> list[list[Span]]:
    """Return root-first groups. Reject ambiguous and malformed graphs."""
    if len(spans) > MAX_SPANS:
        raise TraceInputError("span count limit exceeded")
    grouped: dict[str, dict[str, Span]] = {}
    for span in spans:
        validate_span(span)
        group = grouped.setdefault(span.trace_id, {})
        if span.span_id in group:
            raise TraceInputError("duplicate span identifier within trace")
        group[span.span_id] = span

    result = []
    for group in grouped.values():
        roots = [s for s in group.values() if s.parent_id is None]
        if len(roots) != 1 or roots[0].kind != "agent":
            raise TraceInputError("trace must have exactly one agent root")
        root = roots[0]
        children: dict[str, list[str]] = {span_id: [] for span_id in group}
        for span in group.values():
            if span.parent_id is None:
                continue
            if span.parent_id not in group:
                raise TraceInputError("missing parent span")
            parent = group[span.parent_id]
            if not (parent.start_ms <= span.start_ms <= span.end_ms <= parent.end_ms):
                raise TraceInputError("child interval outside parent interval")
            children[parent.span_id].append(span.span_id)

        visited: set[str] = set()
        stack = [root.span_id]
        ordered: list[Span] = []
        while stack:
            span_id = stack.pop()
            if span_id in visited:
                raise TraceInputError("cycle in trace graph")
            visited.add(span_id)
            ordered.append(group[span_id])
            stack.extend(children[span_id])
        if len(visited) != len(group):
            raise TraceInputError("disconnected or cyclic trace graph")
        result.append(ordered)
    return result
