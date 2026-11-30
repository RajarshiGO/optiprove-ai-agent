"""MCP server: lets any MCP-capable agent (Claude Code, Cursor, Gemini CLI, ...) use the
OptiProve verifier as a tool, so *their* code edits get the same correctness gate."""

from __future__ import annotations

import os
from pathlib import Path

from .orchestrator import new_run_dir
from .sandbox import make_runner
from .spec import load_spec, load_suite
from .verify import Verifier

SUITE = Path(os.getenv("OPTIPROVE_SUITE", Path.cwd() / "bench" / "kernels"))
RUNS = Path(os.getenv("OPTIPROVE_RUNS", Path.cwd() / "runs"))


def main() -> None:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("optiprove")
    sandbox = os.getenv("OPTIPROVE_SANDBOX", "auto")

    @server.tool()
    def list_kernels() -> list[dict]:
        """List benchmark kernels with their signatures."""
        return [
            {"name": s.name, "signature": s.prototype, "description": s.description}
            for s in load_suite(SUITE)
        ]

    @server.tool()
    def get_kernel(name: str) -> dict:
        """Reference source and contract of one kernel."""
        s = load_spec(SUITE / name)
        return {
            "signature": s.prototype,
            "reference": s.reference,
            "compare": s.compare,
            "bench_size": s.bench_size,
        }

    @server.tool()
    def verify_candidate(name: str, code: str) -> dict:
        """Verify a C candidate for kernel `name`: static guards, sanitizers, differential
        fuzzing and (for integer kernels) a CBMC bounded-equivalence proof."""
        spec = load_spec(SUITE / name)
        wd = new_run_dir(RUNS, "mcp-verify")
        with make_runner(sandbox, wd) as r:
            return Verifier(r).verify(spec, code, wd / name).to_dict()

    @server.tool()
    def benchmark_candidate(name: str, code: str) -> dict:
        """Median run time of reference vs candidate at the benchmark size."""
        spec = load_spec(SUITE / name)
        wd = new_run_dir(RUNS, "mcp-bench")
        with make_runner(sandbox, wd) as r:
            b = Verifier(r).benchmark(spec, code, wd / name)
        return {
            "ok": b.ok,
            "ref_ms": b.ref_ns / 1e6,
            "opt_ms": b.opt_ns / 1e6,
            "speedup": b.speedup,
            "error": b.error,
        }

    server.run()
