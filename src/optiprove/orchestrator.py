"""The search loop that ties agents and verifier together.

    for each round:
        analyst  --(tools)-->  K hypotheses
        for each hypothesis (in parallel):
            optimizer -> candidate
            repeat up to R times:  verifier -> ok? benchmark : repairer(feedback)
        keep the fastest *verified* candidate
    final gate: held-out verification (new seeds, more trials, bigger sizes) + CBMC

Control flow is deterministic code; the LLM only fills the creative slots. A candidate can only
become the "best" after it passes the verifier, so a confident but wrong LLM cannot win.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import profile
from .agents import (
    AgentContext,
    Analyst,
    AttemptRecord,
    Hypothesis,
    Optimizer,
    Repairer,
    write_text,
)
from .llm import LLM, BudgetExceeded
from .sandbox import Runner
from .spec import KernelSpec
from .verify import Verifier


@dataclass
class SearchConfig:
    rounds: int = 3
    width: int = 3  # hypotheses per round (run in parallel)
    repairs: int = 2  # repair attempts per hypothesis
    min_gain: float = 1.05  # a new best must beat the old by >5% (timing noise ~±5%)
    patience: int = 2  # stop after this many rounds without gain
    use_tools: bool = True  # ablation: analyst without profiling tools
    use_cbmc: bool = True  # ablation: no formal step
    max_workers: int = 3


@dataclass
class Step:
    kind: str  # "draft" | "repair"
    verdict: dict
    notes: str
    speedup: float | None = None


@dataclass
class Attempt:
    id: str
    round: int
    hypothesis: dict
    steps: list[Step] = field(default_factory=list)
    final_code: str = ""
    verified: bool = False
    speedup: float = 0.0
    error: str = ""

    def outcome(self) -> str:
        if self.error:
            return f"error: {self.error[:80]}"
        if not self.verified:
            last = self.steps[-1].verdict if self.steps else {}
            return f"rejected after {len(self.steps)} tries ({last.get('stage', '?')})"
        return f"verified {self.speedup:.2f}x"


@dataclass
class KernelResult:
    kernel: str
    speedup: float
    level: str  # "fuzz+proof" | "fuzz" | "none"
    best_code: str
    attempts: list[Attempt]
    final_verdict: dict
    llm: dict
    seconds: float
    reference_ms: float
    best_ms: float

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("best_code")
        d["attempts"] = len(self.attempts)
        d["verified_attempts"] = sum(a.verified for a in self.attempts)
        d["rejections"] = _rejections(self.attempts)
        return d


def _rejections(attempts: list[Attempt]) -> dict[str, int]:
    out: dict[str, int] = {}
    for a in attempts:
        for s in a.steps:
            if not s.verdict.get("ok"):
                out[s.verdict["stage"]] = out.get(s.verdict["stage"], 0) + 1
    return out


class Tracer:
    """Append-only JSONL event log; the HTML report is built from it."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.t0 = time.time()

    def __call__(self, event: str, **data) -> None:
        rec = {"t": round(time.time() - self.t0, 3), "event": event, **data}
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


class KernelOptimizer:
    def __init__(
        self,
        llm: LLM,
        runner: Runner,
        run_dir: Path,
        cfg: SearchConfig | None = None,
        on_progress=None,
        meter=None,
    ):
        self.llm, self.runner, self.cfg = llm, runner, cfg or SearchConfig()
        self.run_dir = Path(run_dir)
        self.verifier = Verifier(runner)
        self.on_progress = on_progress or (lambda *a, **k: None)
        self.meter = meter

    def optimize(self, spec: KernelSpec) -> KernelResult:
        t0 = time.time()
        kdir = self.run_dir / spec.name
        trace = Tracer(kdir / "trace.jsonl")
        llm_before = self.meter.snapshot() if self.meter else {}

        base = self.verifier.verify(spec, spec.reference, kdir / "baseline", run_cbmc=False)
        if not base.ok:
            raise RuntimeError(f"reference of {spec.name} fails its own checks: {base.feedback}")
        ref_bench = self.verifier.benchmark(spec, spec.reference, kdir / "baseline")
        trace("baseline", ref_ns=ref_bench.ref_ns)
        self.on_progress(spec.name, "baseline", f"reference {ref_bench.ref_ns / 1e6:.2f} ms")

        ctx = AgentContext(spec, spec.reference, 1.0)
        attempts: list[Attempt] = []
        stale = 0
        for rnd in range(1, self.cfg.rounds + 1):
            try:
                hyps = self._plan(spec, ctx, kdir / f"r{rnd}" / "analysis", trace)
            except BudgetExceeded:
                break
            except Exception as e:  # noqa: BLE001 - e.g. every model overloaded; keep best so far
                trace("plan_error", round=rnd, error=f"{type(e).__name__}: {e}"[:500])
                self.on_progress(spec.name, "error", f"round {rnd}: planning failed ({e})"[:160])
                break
            trace("plan", round=rnd, hypotheses=[asdict(h) for h in hyps])
            self.on_progress(spec.name, "plan", f"round {rnd}: " + "; ".join(h.title for h in hyps))
            with ThreadPoolExecutor(self.cfg.max_workers) as pool:
                futures = [
                    pool.submit(self._attempt, spec, ctx, h, rnd, i, kdir, trace)
                    for i, h in enumerate(hyps)
                ]
                round_attempts = [f.result() for f in futures]
            attempts += round_attempts
            improved = False
            for a in round_attempts:
                ctx.history.append(AttemptRecord(a.hypothesis["title"], a.outcome()))
                if a.verified and a.speedup >= ctx.best_speedup * self.cfg.min_gain:
                    ctx.best_code, ctx.best_speedup, improved = a.final_code, a.speedup, True
            trace("round_end", round=rnd, best=ctx.best_speedup)
            self.on_progress(spec.name, "round", f"round {rnd}: best {ctx.best_speedup:.2f}x")
            stale = 0 if improved else stale + 1
            if stale >= self.cfg.patience or (self.meter and self._over_budget()):
                break

        # ---- final gate on fresh randomness ---------------------------------------------
        final = self.verifier.verify(
            spec,
            ctx.best_code,
            kdir / "final",
            seeds=(101, 202, 303),
            trials=max(30, spec.fuzz_trials),
            run_cbmc=self.cfg.use_cbmc,
        )
        if not final.ok:  # held-out tests found a bug the search missed: fall back safely
            trace("final_rejected", feedback=final.feedback)
            ctx.best_code, ctx.best_speedup = spec.reference, 1.0
            final = self.verifier.verify(spec, spec.reference, kdir / "final", run_cbmc=False)
        bench = self.verifier.benchmark(spec, ctx.best_code, kdir / "final", samples=21)
        speedup = bench.speedup if ctx.best_code != spec.reference else 1.0
        write_text(kdir / "best.c", ctx.best_code)
        trace("final", speedup=speedup, verdict=final.to_dict())
        llm_after = self.meter.snapshot() if self.meter else {}
        llm = {
            k: round(llm_after[k] - llm_before.get(k, 0), 4)
            for k in llm_after
            if isinstance(llm_after[k], (int, float))
        }
        level = final.level if ctx.best_code != spec.reference else "none"
        res = KernelResult(
            spec.name,
            round(speedup, 3),
            level,
            ctx.best_code,
            attempts,
            final.to_dict(),
            llm,
            round(time.time() - t0, 1),
            round(bench.ref_ns / 1e6, 3),
            round(bench.opt_ns / 1e6, 3),
        )
        write_text(kdir / "result.json", json.dumps(res.summary(), indent=2, default=str))
        write_text(kdir / "attempts.json", json.dumps([asdict(a) for a in attempts], indent=2))
        self.on_progress(spec.name, "done", f"{speedup:.2f}x ({level})")
        return res

    def _over_budget(self) -> bool:
        m = self.meter
        return m.budget_usd is not None and m.cost_usd >= m.budget_usd

    # ------------------------------------------------------------------------------------
    def _plan(self, spec: KernelSpec, ctx: AgentContext, wd: Path, trace) -> list[Hypothesis]:
        tools = {
            "compiler_remarks": lambda: profile.compiler_remarks(
                self.runner, spec, ctx.best_code, wd
            ),
            "assembly": lambda: profile.assembly(self.runner, spec, ctx.best_code, wd),
            "scaling": lambda: profile.scaling(self.runner, spec, ctx.best_code, wd),
        }
        analyst = Analyst(
            self.llm, tools, width=self.cfg.width, use_tools=self.cfg.use_tools, on_event=trace
        )
        return analyst.plan(ctx)

    def _attempt(self, spec, ctx, h: Hypothesis, rnd: int, idx: int, kdir: Path, trace) -> Attempt:
        a = Attempt(id=f"r{rnd}h{idx}", round=rnd, hypothesis=asdict(h))
        adir = kdir / f"r{rnd}" / a.id
        try:
            draft = Optimizer(self.llm, trace).draft(ctx, h)
            kind = "draft"
            for step in range(self.cfg.repairs + 1):
                write_text(adir / f"step{step}.c", draft.code)
                v = self.verifier.verify(
                    spec, draft.code, adir / f"v{step}", run_cbmc=self.cfg.use_cbmc
                )
                st = Step(kind, v.to_dict(), draft.notes)
                a.steps.append(st)
                trace(
                    "verify",
                    attempt=a.id,
                    step=step,
                    kind=kind,
                    ok=v.ok,
                    stage=v.stage,
                    cbmc=v.cbmc,
                    feedback=v.feedback[:1500],
                )
                self.on_progress(
                    spec.name, "verify", f"{a.id}.{step} {'PASS' if v.ok else 'FAIL ' + v.stage}"
                )
                if v.ok:
                    b = self.verifier.benchmark(spec, draft.code, adir / f"v{step}")
                    st.speedup = round(b.speedup, 3)
                    a.verified, a.speedup, a.final_code = True, b.speedup, draft.code
                    trace(
                        "bench", attempt=a.id, speedup=b.speedup, ref_ns=b.ref_ns, opt_ns=b.opt_ns
                    )
                    break
                if step < self.cfg.repairs:
                    draft = Repairer(self.llm, trace).repair(ctx, draft.code, v.feedback, h)
                    kind = "repair"
        except BudgetExceeded as e:
            a.error = str(e)
        except Exception as e:  # noqa: BLE001 - one bad attempt must not kill the search
            a.error = f"{type(e).__name__}: {e}"
            trace("attempt_error", attempt=a.id, error=a.error)
        return a


def new_run_dir(root: Path, label: str = "run") -> Path:
    d = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}-{uuid.uuid4().hex[:4]}"
    d.mkdir(parents=True, exist_ok=True)
    return d
