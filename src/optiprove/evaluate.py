"""Benchmark harness: the full agent against simpler baselines.

* ``oneshot`` - ask the LLM once to optimize. This is what most "AI optimizer" demos do.
                We still verify the output, to measure how often it would ship wrong code.
* ``bestofk`` - k independent samples, keep the fastest one that verifies. No feedback.
* ``agent``   - analyst + optimizer + repairer + verifier search (this project).

Kernels whose output is rejected count as 1.0x (you keep the reference), which is how a
careful engineer would deploy them.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from .agents import AgentContext, Optimizer, write_text
from .llm import LLM, BudgetExceeded
from .orchestrator import KernelOptimizer, SearchConfig
from .sandbox import Runner
from .spec import KernelSpec
from .verify import Verifier


def geomean(xs: list[float]) -> float:
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def _sample_baseline(
    spec: KernelSpec, llm: LLM, runner: Runner, run_dir: Path, k: int, meter
) -> dict:
    t0 = time.time()
    before = meter.snapshot() if meter else {}
    v = Verifier(runner)
    ctx = AgentContext(spec, spec.reference, 1.0)
    samples = []
    for i in range(k):
        d = run_dir / spec.name / f"s{i}"
        try:
            draft = Optimizer(llm).draft(ctx, None, sample=i)
        except BudgetExceeded:
            break
        except Exception as e:  # noqa: BLE001 - an API failure counts as a missing sample
            samples.append(
                {
                    "ok": False,
                    "stage": "api_error",
                    "level": "rejected",
                    "speedup": 0.0,
                    "unverified_speedup": 0.0,
                    "error": str(e)[:300],
                }
            )
            continue
        write_text(d / "candidate.c", draft.code)
        verdict = v.verify(spec, draft.code, d)
        speed = v.benchmark(spec, draft.code, d).speedup if verdict.ok else 0.0
        # What an unverified pipeline would have reported (it benchmarks whatever it got).
        claimed = 0.0
        if not verdict.ok and verdict.stage in ("fuzz", "cbmc", "sanitizer"):
            claimed = v.benchmark(spec, draft.code, d / "unverified").speedup
        samples.append(
            {
                "ok": verdict.ok,
                "stage": verdict.stage,
                "level": verdict.level,
                "speedup": round(speed, 3),
                "unverified_speedup": round(claimed, 3),
            }
        )
    good = [s for s in samples if s["ok"]]
    best = max(good, key=lambda s: s["speedup"], default=None)
    after = meter.snapshot() if meter else {}
    return {
        "kernel": spec.name,
        "speedup": round(max(1.0, best["speedup"]) if best else 1.0, 3),
        "level": best["level"] if best and best["speedup"] > 1.0 else "none",
        "first_sample_wrong": bool(samples)
        and not samples[0]["ok"]
        and samples[0]["stage"] in ("fuzz", "cbmc", "sanitizer"),
        "samples": samples,
        "llm": {
            k_: round(after[k_] - before.get(k_, 0), 4)
            for k_ in after
            if isinstance(after[k_], (int, float))
        },
        "seconds": round(time.time() - t0, 1),
    }


def run_eval(
    specs: list[KernelSpec],
    mode: str,
    llm: LLM,
    runner: Runner,
    run_dir: Path,
    cfg: SearchConfig | None = None,
    k: int = 4,
    meter=None,
    on_progress=None,
) -> dict:
    rows = []
    for spec in specs:
        if on_progress:
            on_progress(spec.name, "start", mode)
        if mode == "agent":
            res = KernelOptimizer(llm, runner, run_dir, cfg, on_progress, meter).optimize(spec)
            row = res.summary()
        elif mode in ("oneshot", "bestofk"):
            row = _sample_baseline(spec, llm, runner, run_dir, 1 if mode == "oneshot" else k, meter)
        else:
            raise ValueError(mode)
        rows.append(row)
        write_text(
            run_dir / "results.json",
            json.dumps({"mode": mode, "rows": rows}, indent=2, default=str),
        )
        if on_progress:
            on_progress(spec.name, "done", f"{row['speedup']:.2f}x ({row['level']})")

    summary = summarize(mode, rows, cfg, meter)
    write_text(
        run_dir / "results.json",
        json.dumps({"mode": mode, "summary": summary, "rows": rows}, indent=2, default=str),
    )
    write_text(run_dir / "summary.md", summary_markdown(summary, rows))
    return {"summary": summary, "rows": rows}


def summarize(mode: str, rows: list[dict], cfg, meter) -> dict:
    sp = [r["speedup"] for r in rows]
    s = {
        "mode": mode,
        "kernels": len(rows),
        "geomean_speedup": round(geomean(sp), 3),
        "median_speedup": round(sorted(sp)[len(sp) // 2], 3) if sp else 0,
        "improved_kernels": sum(x >= 1.1 for x in sp),
        "proved_kernels": sum(r["level"] == "fuzz+proof" for r in rows),
        "cost_usd": round(sum(r.get("llm", {}).get("cost_usd", 0) for r in rows), 4),
        "llm_calls": int(sum(r.get("llm", {}).get("calls", 0) for r in rows)),
        "seconds": round(sum(r.get("seconds", 0) for r in rows), 1),
        "model": meter.model if meter else "",
        # Which models really answered (fallbacks included); cached replays are not counted.
        "models": {m: v["calls"] for m, v in meter.snapshot()["by_model"].items()} if meter else {},
    }
    if len(s["models"]) == 1:
        s["model"] = next(iter(s["models"]))
    elif s["models"]:
        s["model"] = ", ".join(f"{m} x{n}" for m, n in s["models"].items())
    if mode != "agent":
        s["first_sample_wrong_rate"] = round(
            sum(r.get("first_sample_wrong", False) for r in rows) / max(1, len(rows)), 3
        )
    if cfg is not None:
        s["config"] = asdict(cfg)
    return s


def summary_markdown(s: dict, rows: list[dict]) -> str:
    out = [
        f"# OptiProve eval: `{s['mode']}` ({s.get('model', '')})",
        "",
        f"- kernels: {s['kernels']}, geomean speedup **{s['geomean_speedup']}x**, "
        f"median {s['median_speedup']}x",
        f"- improved >=1.1x: {s['improved_kernels']}, formally proved (CBMC): "
        f"{s['proved_kernels']}",
        f"- LLM calls: {s['llm_calls']}, cost ${s['cost_usd']}, wall time {s['seconds']}s",
    ]
    if "first_sample_wrong_rate" in s:
        out.append(f"- first LLM answer was wrong code: {s['first_sample_wrong_rate']:.0%}")
    out += [
        "",
        "| kernel | speedup | verification | LLM calls | cost $ | time s |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        llm = r.get("llm", {})
        out.append(
            f"| {r['kernel']} | {r['speedup']:.2f}x | {r['level']} | "
            f"{int(llm.get('calls', 0))} | {llm.get('cost_usd', 0):.4f} | {r['seconds']} |"
        )
    return "\n".join(out) + "\n"
