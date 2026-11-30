"""Command-line interface: `optiprove --help`."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table

from .orchestrator import KernelOptimizer, SearchConfig, new_run_dir
from .sandbox import DOCKER_IMAGE, LocalRunner, docker_available, make_runner
from .spec import load_spec, load_suite
from .verify import Verifier

app = typer.Typer(add_completion=False, help="Make C code faster, and prove it still works.")
console = Console()
ROOT = Path.cwd()
SUITE = ROOT / "bench" / "kernels"


def _spec(kernel: str):
    p = Path(kernel)
    return load_spec(p if (p / "spec.toml").exists() else SUITE / kernel)


def _llm(model: str | None, budget: float | None, cache: bool, replay: bool):
    from .llm import DEFAULT_MODEL, CachedLLM, FallbackLLM, GeminiLLM, Meter, MeteredLLM

    load_dotenv(ROOT / ".env")
    model = model or os.getenv("OPTIPROVE_MODEL", DEFAULT_MODEL)
    backups = [
        m.strip() for m in os.getenv("OPTIPROVE_FALLBACK_MODELS", "").split(",") if m.strip()
    ]
    inner = None
    if not replay:
        chain = [GeminiLLM(m, max_retries=4 if backups else 6) for m in [model, *backups]]
        inner = FallbackLLM(chain) if backups else chain[0]
    llm = (
        CachedLLM(inner, ROOT / ".cache" / "llm", model=model, replay_only=replay)
        if (cache or replay)
        else inner
    )
    meter = Meter(model, budget)
    return MeteredLLM(llm, meter), meter


def _progress(kernel: str, phase: str, msg: str) -> None:
    colour = {"done": "green", "plan": "cyan", "verify": "white", "round": "magenta"}.get(
        phase, "dim"
    )
    console.print(f"[dim]{kernel:>22}[/] [{colour}]{phase:>8}[/] {escape(msg)}")


SandboxOpt = typer.Option("auto", help="local | docker | auto (docker if image is built)")


@app.command()
def verify(
    kernel: str,
    candidate: Path,
    sandbox: str = SandboxOpt,
    cbmc: bool = typer.Option(True, help="run the CBMC bounded proof if available"),
):
    """Check a candidate file against a kernel's reference."""
    spec = _spec(kernel)
    wd = new_run_dir(ROOT / "runs", "verify")
    with make_runner(sandbox, wd) as runner:
        v = Verifier(runner).verify(spec, candidate.read_text(), wd / spec.name, run_cbmc=cbmc)
    console.print_json(json.dumps(v.to_dict()))
    raise typer.Exit(0 if v.ok else 1)


@app.command()
def bench(kernel: str, candidate: Path, sandbox: str = SandboxOpt, samples: int = 21):
    """Time a candidate against the reference (no correctness check)."""
    spec = _spec(kernel)
    wd = new_run_dir(ROOT / "runs", "bench")
    with make_runner(sandbox, wd) as runner:
        b = Verifier(runner).benchmark(spec, candidate.read_text(), wd / spec.name, samples)
    console.print(
        f"reference {b.ref_ns / 1e6:.3f} ms, candidate {b.opt_ns / 1e6:.3f} ms, "
        f"speedup [bold]{b.speedup:.2f}x[/]"
        if b.ok
        else f"[red]{b.error}"
    )


@app.command()
def optimize(
    kernel: str,
    rounds: int = 3,
    width: int = 3,
    repairs: int = 2,
    model: str | None = None,
    budget: float | None = typer.Option(1.0, help="USD cap"),
    sandbox: str = SandboxOpt,
    cache: bool = True,
    replay: bool = False,
    no_tools: bool = False,
    no_cbmc: bool = False,
):
    """Run the multi-agent optimizer on one kernel (a suite name or a folder with spec.toml)."""
    spec = _spec(kernel)
    llm, meter = _llm(model, budget, cache, replay)
    run_dir = new_run_dir(ROOT / "runs", spec.name)
    cfg = SearchConfig(
        rounds=rounds, width=width, repairs=repairs, use_tools=not no_tools, use_cbmc=not no_cbmc
    )
    with make_runner(sandbox, run_dir) as runner:
        console.print(
            f"sandbox: [bold]{runner.name}[/] ({runner.cc}, sanitizers={runner.sanitizers}, "
            f"cbmc={'yes' if runner.has_cbmc else 'no'}), model: [bold]{meter.model}[/]"
        )
        res = KernelOptimizer(llm, runner, run_dir, cfg, _progress, meter).optimize(spec)
    console.rule(f"{spec.name}: {res.speedup:.2f}x  [{res.level}]")
    console.print(Syntax(res.best_code, "c", theme="ansi_dark"))  # not markup: C has [i]
    console.print(f"LLM: {meter.snapshot()}\nrun dir: {run_dir}")


@app.command(name="eval")
def eval_(
    mode: str = typer.Option("agent", help="agent | oneshot | bestofk"),
    kernels: list[str] | None = typer.Option(None, "--kernel", "-k"),
    k: int = 4,
    rounds: int = 3,
    width: int = 3,
    repairs: int = 2,
    model: str | None = None,
    budget: float | None = typer.Option(5.0, help="USD cap"),
    sandbox: str = SandboxOpt,
    cache: bool = True,
    replay: bool = False,
    no_tools: bool = False,
    no_cbmc: bool = False,
    label: str = "",
):
    """Run the benchmark suite in one mode and write results.json + summary.md."""
    from .evaluate import run_eval

    specs = load_suite(SUITE, kernels)
    llm, meter = _llm(model, budget, cache, replay)
    run_dir = new_run_dir(ROOT / "runs", label or f"eval-{mode}")
    cfg = SearchConfig(
        rounds=rounds, width=width, repairs=repairs, use_tools=not no_tools, use_cbmc=not no_cbmc
    )
    with make_runner(sandbox, run_dir) as runner:
        out = run_eval(
            specs, mode, llm, runner, run_dir, cfg if mode == "agent" else None, k, meter, _progress
        )
    console.print((run_dir / "summary.md").read_text())
    console.print(f"run dir: {run_dir}")
    return out


@app.command()
def report(run_dirs: list[Path], out: Path = Path("docs/report.html")):
    """Build a self-contained HTML report from one or more eval run directories."""
    from .report import build_report

    build_report(run_dirs, out)
    console.print(f"wrote {out}")


@app.command()
def doctor():
    """Check the local toolchain, sandbox and API key."""
    load_dotenv(ROOT / ".env")
    r = LocalRunner()
    t = Table("check", "status")
    t.add_row("host compiler", r.cc)
    t.add_row(
        "host sanitizers",
        r.sanitizers
        + ("" if "address" in r.sanitizers else "  (ASan broken here; use --sandbox docker)"),
    )
    t.add_row("host cbmc", "yes" if r.has_cbmc else "no (use the docker sandbox)")
    t.add_row("docker", "yes" if shutil.which("docker") else "no")
    t.add_row(
        f"image {DOCKER_IMAGE}",
        "built"
        if docker_available()
        else "missing: docker build -t optiprove-sandbox -f docker/Dockerfile .",
    )
    t.add_row(
        "GEMINI_API_KEY", "set" if os.getenv("GEMINI_API_KEY") else "missing (see .env.example)"
    )
    t.add_row("model", os.getenv("OPTIPROVE_MODEL", "gemini-3.5-flash-lite (default)"))
    console.print(t)


@app.command()
def mcp():
    """Serve the verifier and benchmark as MCP tools (stdio), for use by other agents."""
    from .mcp_server import main

    main()


if __name__ == "__main__":
    app()
