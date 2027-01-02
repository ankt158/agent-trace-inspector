from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import unittest
from dataclasses import replace

from agent_trace_inspector.analyze import Policy, analyze, percentile
from agent_trace_inspector.demo import demo_rows
from agent_trace_inspector.model import MAX_LINE_BYTES, Span, TraceInputError, read_spans


def encode(rows):
    return io.BytesIO(b"".join(json.dumps(row).encode() + b"\n" for row in rows))


def load_demo():
    return read_spans(encode(demo_rows()))


class InputTests(unittest.TestCase):
    def test_strict_parse_bool_and_reversed_time(self):
        rows = demo_rows()
        for field, value in [("start_ms", True), ("end_ms", -1), ("end_ms", 1.5), ("input_tokens", False)]:
            with self.subTest(field=field, value=value):
                bad = dict(rows[0], **{field: value})
                with self.assertRaises(TraceInputError):
                    read_spans(encode([bad]))
        with self.assertRaises(TraceInputError):
            read_spans(encode([dict(rows[0], start_ms=10, end_ms=5)]))

    def test_rejects_arbitrary_payload_without_echoing_it(self):
        row = dict(demo_rows()[0], payload="private-prompt-123")
        with self.assertRaises(TraceInputError) as caught:
            read_spans(encode([row]))
        self.assertNotIn("private-prompt-123", str(caught.exception))

    def test_duplicate_json_keys(self):
        with self.assertRaises(TraceInputError):
            read_spans(io.BytesIO(b'{"trace_id":"a","trace_id":"b"}\n'))

    def test_line_limit_and_empty_input(self):
        for raw in [b"x" * (MAX_LINE_BYTES + 1), b"", b"\n", b"\xff\n"]:
            with self.subTest(length=len(raw)), self.assertRaises(TraceInputError):
                read_spans(io.BytesIO(raw))

    def test_name_restrictions(self):
        for name in ("", "x\nprivate", "__unapproved__", "x" * 129):
            with self.subTest(length=len(name)), self.assertRaises(TraceInputError):
                read_spans(encode([dict(demo_rows()[0], name=name)]))

    def test_direct_api_cannot_bypass_validation(self):
        root = load_demo()[0]
        for bad in (replace(root, end_ms=-1), replace(root, input_tokens=True),
                    replace(root, name="private\nname"), replace(root, status="bogus"),
                    replace(root, parent_id=10), {"span_id": "x"}):
            with self.subTest(bad=bad), self.assertRaises(TraceInputError):
                analyze([bad], Policy())

    def test_direct_api_count_limit(self):
        from unittest.mock import patch
        with patch("agent_trace_inspector.model.MAX_SPANS", 1):
            with self.assertRaisesRegex(TraceInputError, "span count limit"):
                analyze(load_demo(), Policy())

    def test_duplicate_span_id(self):
        spans = load_demo()
        with self.assertRaisesRegex(TraceInputError, "duplicate span"):
            analyze([*spans, spans[0]], Policy())

    def test_orphan(self):
        spans = load_demo()
        spans[1] = replace(spans[1], parent_id="does-not-exist")
        with self.assertRaisesRegex(TraceInputError, "missing parent"):
            analyze(spans, Policy())

    def test_wrong_parent_interval(self):
        spans = load_demo()
        spans[1] = replace(spans[1], end_ms=8000)
        with self.assertRaisesRegex(TraceInputError, "outside parent"):
            analyze(spans, Policy())

    def test_cycle_even_with_equal_time_intervals(self):
        root = Span("a", "root", None, "agent", "root", 0, 10, "ok")
        a = Span("a", "one", "two", "tool", "lookup", 0, 10, "ok")
        b = Span("a", "two", "one", "tool", "lookup", 0, 10, "ok")
        with self.assertRaisesRegex(TraceInputError, "cyclic"):
            analyze([root, a, b], Policy())

    def test_multiple_roots(self):
        spans = load_demo()
        spans[1] = replace(spans[1], parent_id=None)
        with self.assertRaisesRegex(TraceInputError, "exactly one"):
            analyze(spans, Policy())


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy(allowed_tools=frozenset({"search", "lookup"}))

    def test_demo_expected_metrics(self):
        report = analyze(load_demo(), self.policy)
        self.assertEqual(report["traces"]["count"], 3)
        self.assertEqual(report["traces"]["root_success_count"], 2)
        self.assertEqual(report["traces"]["latency"]["p95_ms"], 6200)
        self.assertEqual(report["tools"]["calls"], 4)
        self.assertEqual(report["tools"]["errors"], 2)
        self.assertEqual(report["tools"]["latency"]["p50_ms"], 150)
        self.assertEqual(report["usage"], {"input_tokens": 1300, "output_tokens": 150, "cost_microusd": 5000})
        self.assertEqual(report["policy"]["passed"], 1)
        self.assertEqual(report["policy"]["violating_trace_counts"], {
            "root_error": 1, "span_error": 2, "trace_latency": 1, "unapproved_tool": 1
        })
        self.assertNotIn("unexpected-tool", json.dumps(report))
        self.assertNotIn("trace-a", json.dumps(report))

    def test_order_independent_and_parallel_spans(self):
        spans = load_demo()
        self.assertEqual(analyze(spans, self.policy), analyze(list(reversed(spans)), self.policy))
        report = analyze(spans[:5], self.policy)
        self.assertEqual(report["traces"]["latency"]["max_ms"], 800)

    def test_tool_active_time_counts_overlap_only_once(self):
        report = analyze(load_demo(), self.policy)["tools"]
        self.assertEqual(report["active_time_total_ms"], 5400)
        self.assertEqual(report["overlap_time_total_ms"], 140)
        self.assertEqual(report["active_time_per_trace"], {
            "count": 3, "p50_ms": 300, "p95_ms": 5000, "max_ms": 5000
        })

    def test_tool_active_time_nested_disjoint_zero_duration(self):
        root = Span("x", "root", None, "agent", "root", 0, 100, "ok")
        spans = [
            root, Span("x", "a", "root", "tool", "lookup", 10, 40, "ok"),
            Span("x", "b", "a", "tool", "lookup", 12, 15, "ok"),
            Span("x", "c", "root", "tool", "lookup", 50, 70, "ok"),
            Span("x", "d", "root", "tool", "lookup", 90, 90, "ok"),
        ]
        report = analyze(spans, self.policy)["tools"]
        self.assertEqual(report["active_time_total_ms"], 50)
        self.assertEqual(report["overlap_time_total_ms"], 3)
        self.assertEqual(analyze([root], self.policy)["tools"]["active_time_total_ms"], 0)

    def test_model_metrics_and_recovered_errors(self):
        report = analyze(load_demo(), self.policy)
        self.assertEqual(report["traces"]["successful_root_with_child_error_count"], 1)
        self.assertEqual(report["models"], {
            "calls": 3, "errors": 0,
            "latency": {"count": 3, "p50_ms": 300, "p95_ms": 700, "max_ms": 700},
            "usage": {"input_tokens": 1300, "output_tokens": 150, "cost_microusd": 5000}
        })
        self.assertNotIn("toy-model", json.dumps(report))

    def test_model_metrics_distinguish_nonmodel_usage(self):
        root = replace(load_demo()[0], input_tokens=7, cost_microusd=3)
        model = replace(load_demo()[1], status="error")
        report = analyze([root, model], self.policy)
        self.assertEqual(report["models"]["errors"], 1)
        self.assertEqual(report["models"]["usage"]["input_tokens"], 300)
        self.assertEqual(report["usage"]["input_tokens"], 307)
        empty = analyze([root], self.policy)["models"]
        self.assertEqual(empty["calls"], 0)
        self.assertIsNone(empty["latency"]["p95_ms"])
        self.assertEqual(empty["usage"]["cost_microusd"], 0)

    def test_custom_budgets(self):
        policy = Policy(allowed_tools=self.policy.allowed_tools, max_cost_microusd=2999, max_tool_calls=1)
        result = analyze(load_demo()[:5], policy)
        self.assertEqual(result["policy"]["failed"], 1)
        self.assertEqual(result["policy"]["violating_trace_counts"], {
            "cost_budget": 1, "tool_call_budget": 1
        })

    def test_optional_token_budget_is_per_trace_and_inclusive(self):
        trace = load_demo()[:5]
        for budget, passed in ((909, 0), (910, 1), (None, 1)):
            with self.subTest(budget=budget):
                report = analyze(trace, Policy(allowed_tools=self.policy.allowed_tools,
                                               max_trace_tokens=budget))
                self.assertEqual(report["policy"]["passed"], passed)
                self.assertEqual("token_budget" in report["policy"]["violating_trace_counts"], not passed)
        for invalid in (-1, True, 1.2, 10**15 + 1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Policy(max_trace_tokens=invalid)

    def test_recovered_error_can_be_allowed_but_root_failure_cannot(self):
        policy = Policy(allowed_tools=self.policy.allowed_tools, fail_on_any_error=False, max_trace_ms=10000)
        report = analyze(load_demo(), policy)
        self.assertEqual(report["policy"]["passed"], 2)
        self.assertEqual(report["traces"]["with_any_error_count"], 2)
        self.assertEqual(report["policy"]["violating_trace_counts"], {
            "root_error": 1, "unapproved_tool": 1
        })

    def test_empty_tool_metrics(self):
        report = analyze([load_demo()[0]], self.policy)
        self.assertEqual(report["tools"]["latency"], {
            "count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None,
        })

    def test_percentile(self):
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(percentile([5, 1, 3, 2, 4], 0.5), 3)
        self.assertEqual(percentile([5, 1, 3, 2, 4], 0.95), 5)

    def test_invalid_policy(self):
        for policy in ({"max_cost_microusd": -1}, {"allowed_tools": frozenset({"bad\nname"})}, {"max_tool_calls": True}):
            with self.assertRaises(ValueError):
                Policy(**policy)


class CLITests(unittest.TestCase):
    def test_demo_pipeline_and_gate_exit_codes(self):
        invocation = [sys.executable, "-m", "agent_trace_inspector"]
        demo = subprocess.run([*invocation, "demo"], capture_output=True, check=True)
        command = [*invocation, "inspect", "-", "--allow-tool", "search", "--allow-tool", "lookup"]
        report = subprocess.run(command, input=demo.stdout, capture_output=True)
        self.assertEqual(report.returncode, 0)
        self.assertEqual(json.loads(report.stdout)["policy"]["passed"], 1)
        gated = subprocess.run([*command, "--gate"], input=demo.stdout, capture_output=True)
        self.assertEqual(gated.returncode, 1)
        self.assertEqual(gated.stdout, report.stdout)
        invalid = subprocess.run([*command, "--gate"], input=b"not-json", capture_output=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertEqual(invalid.stdout, b"")
        self.assertNotIn(b"not-json", invalid.stderr)

    def test_output_cli_writes_full_report_and_preserves_gate_status(self):
        invocation = [sys.executable, "-m", "agent_trace_inspector", "inspect", "-", "--gate"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            result = subprocess.run([*invocation, "--output", str(path)],
                                    input=encode(demo_rows()).getvalue(), capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, b"")
            self.assertEqual(json.loads(path.read_text())["policy"]["failed"], 3)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_output_cannot_replace_existing_files_or_aliases(self):
        invocation = [sys.executable, "-m", "agent_trace_inspector", "inspect"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            original = encode(demo_rows()).getvalue()
            source.write_bytes(original)
            hardlink = Path(directory) / "alias"
            os.link(source, hardlink)
            symlink = Path(directory) / "link"
            symlink.symlink_to(Path(directory) / "absent")
            for path in (source, hardlink, symlink):
                result = subprocess.run([*invocation, str(source), "--output", str(path)], capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                self.assertEqual(source.read_bytes(), original)
            self.assertTrue(symlink.is_symlink())
            self.assertEqual(set(Path(directory).iterdir()), {source, hardlink, symlink})

    def test_invalid_input_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            result = subprocess.run([sys.executable, "-m", "agent_trace_inspector",
                                     "inspect", "-", "--output", str(path)],
                                    input=b"invalid", capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_token_gate_cli(self):
        invocation = [sys.executable, "-m", "agent_trace_inspector"]
        command = [*invocation, "inspect", "-", "--gate", "--max-trace-tokens", "0"]
        root = dict(demo_rows()[0], input_tokens=1)
        gated = subprocess.run(command, input=encode([root]).getvalue(), capture_output=True)
        self.assertEqual(gated.returncode, 1)
        self.assertEqual(json.loads(gated.stdout)["policy"]["violating_trace_counts"], {"token_budget": 1})


if __name__ == "__main__":
    unittest.main()
