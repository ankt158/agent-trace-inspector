# Agent Trace Inspector

An offline, dependency-free Python CLI that turns structured agent execution traces into reliability, latency, consumption and deterministic policy-gate reports. This portfolio prototype was developed with AI assistance. All bundled examples are synthetic: there are no live provider calls, credentials, user conversations, or production benchmark claims.

## Why it exists

An agent can appear successful at the root while an underlying tool failed or it called an unexpected integration. A trace-aware quality gate makes those failure modes visible during regression testing and helps teams check explicit execution budgets before deploying changes.

## Features

- Validates each trace's parent-child graph, unique spans, root agent and time intervals, independently of input ordering.
- Measures end-to-end root latency and tool latency (nearest-rank p50/p95/max), root success, recovered failures, tool calls, errors and supplied token/cost usage. Tool wall-clock coverage counts overlapping or nested tool intervals only once per trace.
- Separate aggregate model-call count, errors, latency and incremental usage, alongside a count of successful roots with child errors. Model names are never reported.
- Configurable per-trace limits for duration, cost, optional combined input/output token count, tool-call count and an explicit tool allowlist; optional recovered-error tolerance.
- JSON report suitable for CI, with exit code 1 on policy failure when gating is enabled.
- Bounded JSONL parsing without arbitrary payload fields; no raw trace/span identifiers or unapproved tool names in output.

## Architecture

```text
local JSONL / stdin
    -> bounded parser (model.py)
    -> graph validation (model.py)
    -> aggregate metrics and policy checks (analyze.py)
    -> versioned JSON report and optional gate exit code (cli.py)

demo.py -> deterministic synthetic JSONL
```

## Setup

Python 3.11 or newer, no runtime dependencies. From the cloned repository:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install .
agent-trace-inspector --help
```

Run without installation using `PYTHONPATH=src python -m agent_trace_inspector` from the repo root on POSIX systems.

## Run an example

```bash
agent-trace-inspector demo > synthetic.jsonl
agent-trace-inspector inspect synthetic.jsonl --allow-tool lookup --allow-tool search
```

Example selected report fields (the CLI prints the complete report):

```json
{
  "traces": {
    "count": 3,
    "root_success_count": 2,
    "with_any_error_count": 2,
    "latency": {"count": 3, "p50_ms": 800, "p95_ms": 6200, "max_ms": 6200}
  },
  "tools": {"calls": 4, "errors": 2},
  "usage": {"input_tokens": 1300, "output_tokens": 150, "cost_microusd": 5000},
  "policy": {
    "passed": 1,
    "failed": 2,
    "violating_trace_counts": {
      "root_error": 1,
      "span_error": 2,
      "trace_latency": 1,
      "unapproved_tool": 1
    }
  }
}
```

Two failing traces demonstrate slow/erroring tool execution and an unapproved tool. The latter is reported in the `__unapproved__` bucket, not by raw tool name. The demo is intentionally mixed rather than a success-only benchmark.

Use it as a CI quality gate (the synthetic demo intentionally exits 1):

```bash
agent-trace-inspector inspect synthetic.jsonl \
  --allow-tool lookup --allow-tool search \
  --max-trace-ms 5000 --max-tool-calls 10 \
  --max-cost-microusd 100000 --gate
```

Use `--output report.json` to write the complete JSON report to a **new** path instead of stdout. The CLI creates the report atomically using a same-directory temporary file and a hard link, refusing to overwrite existing files or symlinks; this protects source traces and existing reports. The output filesystem must support regular-file hard links. The report is saved even when a valid analysis fails the policy gate. Invalid input creates no report.

Pipe from stdin with `agent-trace-inspector inspect -`. The default allowlist is empty (deny all tool names). Use `--max-trace-tokens N` to enforce the sum of incremental input and output tokens per trace (disabled by default). Repeat `--allow-tool` to explicitly permit more. Use `--allow-recovered-errors` when child errors are intentionally tolerated; root errors always fail, and error metrics are retained.

Exit codes: **0** valid analysis (without `--gate`, policy failures are informational), **1** at least one trace failed with `--gate`, **2** invalid or unreadable input / invalid command or policy arguments / report creation failure.

## JSONL schema and assumptions

One complete span per UTF-8 line; each root is an `agent` with a null parent. A child may be `agent`, `model`, or `tool`. Status is `ok` or `error`. Every child interval must fit within its parent, while sibling intervals may overlap. Times are integer milliseconds on a common trace clock (relative times are fine). Optional token and micro-US-dollar usage values are integer **incremental** amounts per span (not inclusive parent rollups); defaults to zero. Nonnegative numeric fields are bounded at 10^15. Names and identifiers must be 1–128 characters of alphanumeric, `_`, `.`, `:`, `-`, starting with alphanumeric.

```json
{"trace_id":"example","span_id":"root","parent_id":null,"kind":"agent","name":"assistant","start_ms":0,"end_ms":500,"status":"ok"}
{"trace_id":"example","span_id":"tool1","parent_id":"root","kind":"tool","name":"lookup","start_ms":50,"end_ms":150,"status":"ok"}
```

See [examples/minimal.jsonl](examples/minimal.jsonl) for a passing fixture. The parser rejects duplicate JSON keys, extra fields, oversized lines (>65,536 bytes), or more than 100,000 spans. The Python API applies the same span field and count limits to in-memory Span objects. Conversion from provider/OpenTelemetry format is a separate pre-processing responsibility.

Latency percentiles use nearest rank; p95 for three traces is therefore the highest value. Root durations, rather than sums of span durations, represent elapsed time. Tool active time sums the union of tool intervals within each trace; overlap time is total tool span duration minus union duration (not the duration of simultaneous calls when three or more overlap). Across separate traces, these metrics are summed without assuming a shared global clock. Policy failure counts count each violated rule once per trace; their sum may exceed the failed-trace count. Cost is reported in micro-USD (1,000,000 micro-USD = $1) and is not independently priced.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite exercises malformed/unsafe input, parent graph checks, latency and cost aggregation, policy semantics, output minimization and end-to-end CLI behavior. GitHub Actions runs the suite and the synthetic CLI example across Python 3.11–3.13.

## Limitations

- This is an offline analyzer, not a runtime authorization layer. A tool allowlist is checked after execution; it does not prevent side effects.
- Root status and error rates are operational indicators, not evidence of correctness or task quality. Semantic evaluation needs separate ground truth and task-specific scoring.
- No authentication, server, telemetry exporter, distributed clock correction, retry deduplication, or provider price lookup is implemented.
- The bounded in-memory graph model is aimed at test fixtures and small analysis batches. Very large trace stores require streaming or external aggregation.
- Some legitimate asynchronous tracing models allow children to outlive parents; these are outside the strict schema here.
- Use only sanitized input with identifier names that contain no private data. The parser minimizes fields and reports but is not a general-purpose PII detector. Aggregate metrics may still be sensitive, and operator-supplied allowlist labels appear in output. Never share reports without checking them.

## License

MIT; see [LICENSE](LICENSE).
