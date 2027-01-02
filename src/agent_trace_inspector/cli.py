"""CLI: generate synthetic data and inspect local JSONL with optional CI gating."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from .analyze import Policy, analyze
from .demo import demo_rows
from .model import TraceInputError, read_spans


def _write_new_report(destination: str, serialized: str) -> None:
    """Install a complete report without replacing any existing path."""
    path = Path(destination)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".trace-report-", mode="w", encoding="utf-8",
            newline="\n", delete=False
        ) as stream:
            temporary = stream.name
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        # Unlike replace(), link() fails if the destination already exists.
        # This protects input files, hardlink aliases and even dangling symlinks.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            os.unlink(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-trace-inspector")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="write deterministic synthetic JSONL to stdout")
    inspect = sub.add_parser("inspect", help="analyze local JSONL; '-' reads stdin")
    inspect.add_argument("file")
    inspect.add_argument("--allow-tool", action="append", default=[], metavar="NAME")
    inspect.add_argument("--max-trace-ms", type=int, default=5_000)
    inspect.add_argument("--max-cost-microusd", type=int, default=100_000)
    inspect.add_argument("--max-trace-tokens", type=int, default=None, help="optional sum of input and output token budget per trace")
    inspect.add_argument("--max-tool-calls", type=int, default=10)
    inspect.add_argument("--allow-recovered-errors", action="store_true", help="ignore child errors for policy gate, not metrics")
    inspect.add_argument("--output", metavar="PATH", help="write complete report to a new file instead of stdout; never overwrite")
    inspect.add_argument("--gate", action="store_true", help="exit 1 if any trace fails policy")
    args = parser.parse_args(argv)

    if args.command == "demo":
        for row in demo_rows():
            print(json.dumps(row, sort_keys=True))
        return 0
    try:
        policy = Policy(
            allowed_tools=frozenset(args.allow_tool),
            max_trace_ms=args.max_trace_ms,
            max_cost_microusd=args.max_cost_microusd,
            max_tool_calls=args.max_tool_calls,
            max_trace_tokens=args.max_trace_tokens,
            fail_on_any_error=not args.allow_recovered_errors,
        )
        if args.file == "-":
            spans = read_spans(sys.stdin.buffer)
        else:
            with open(args.file, "rb") as stream:
                spans = read_spans(stream)
        result = analyze(spans, policy)
    except OSError:
        print("error: unable to read trace input", file=sys.stderr)
        return 2
    except (TraceInputError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        try:
            _write_new_report(args.output, serialized)
        except OSError:
            print("error: unable to create report (destination must not exist)", file=sys.stderr)
            return 2
    else:
        sys.stdout.write(serialized)
    return int(args.gate and result["policy"]["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
