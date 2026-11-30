"""Evidence-gathering tools for the analyst agent.

They answer the questions a performance engineer asks first:
  * What does the compiler already do, and why did it refuse to vectorize?  (remarks, asm)
  * How does run time grow with n?  Is this an algorithmic problem?          (scaling)
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .harness import bench_harness, proto_header
from .sandbox import Runner
from .spec import KernelSpec


def _write(spec: KernelSpec, code: str, workdir: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "proto.h").write_text(proto_header(spec))
    (workdir / "candidate.c").write_text(code)
    (workdir / "reference.c").write_text(spec.reference)


def compiler_remarks(runner: Runner, spec: KernelSpec, code: str, workdir: Path) -> str:
    """Vectorizer / loop-optimizer remarks for the code at -O3."""
    _write(spec, code, workdir)
    if "clang" in runner.cc:
        flags = [
            "-Rpass=loop-vectorize|slp-vectorizer|licm|loop-unroll",
            "-Rpass-missed=loop-vectorize",
            "-Rpass-analysis=loop-vectorize",
        ]
    else:
        flags = ["-fopt-info-vec-all", "-fopt-info-loop-optimized"]
    r = runner.run(
        [
            runner.cc,
            "-std=c11",
            "-O3",
            *runner.native_flags(),
            *flags,
            "-include",
            "proto.h",
            "-c",
            "candidate.c",
            "-o",
            "remarks.o",
        ],
        workdir,
        60,
    )
    lines = []
    for ln in r.stderr.splitlines():
        if "candidate.c:" in ln and (
            "remark" in ln or "optimized" in ln or "missed" in ln or "note" in ln
        ):
            ln = re.sub(r"^.*candidate\.c:", "line ", ln)
            if ln not in lines:
                lines.append(ln)
    return "\n".join(lines[:40]) or "(no loop remarks)"


def assembly(runner: Runner, spec: KernelSpec, code: str, workdir: Path, limit: int = 120) -> str:
    """-O3 assembly of `kernel`, without directives. Shows whether SIMD is used."""
    _write(spec, code, workdir)
    r = runner.run(
        [
            runner.cc,
            "-std=c11",
            "-O3",
            *runner.native_flags(),
            "-include",
            "proto.h",
            "-S",
            "-o",
            "-",
            "candidate.c",
        ],
        workdir,
        60,
    )
    if not r.ok:
        return r.stderr[:1500]
    body = [
        ln
        for ln in r.stdout.splitlines()
        if ln.strip()
        and not ln.lstrip().startswith((".", "#", ";", "//"))
        or re.match(r"^_?kernel:", ln)
    ]
    simd = sum(bool(re.search(r"\b(v\d+\.\d*[bhsd]|q\d+|xmm|ymm|zmm)\b", ln)) for ln in body)
    head = f"{len(body)} instructions, {simd} use vector registers\n"
    return head + "\n".join(body[:limit])


def scaling(runner: Runner, spec: KernelSpec, code: str, workdir: Path) -> str:
    """Time the code at n/4, n/2, n and fit t ~ n^k."""
    _write(spec, code, workdir)
    (workdir / "bench.c").write_text(bench_harness(spec))
    flags = ["-O3", *runner.native_flags()]
    for src, name in (("reference.c", "ref"), ("candidate.c", "opt")):
        r = runner.run(
            [
                runner.cc,
                "-std=c11",
                *flags,
                "-include",
                "proto.h",
                f"-Dkernel={name}_kernel",
                "-c",
                src,
                "-o",
                f"{name}.o",
            ],
            workdir,
            60,
        )
        if not r.ok:
            return "compile error:\n" + r.stderr[:1000]
    r = runner.run(
        [runner.cc, *flags, "bench.c", "ref.o", "opt.o", "-lm", "-o", "bench"], workdir, 60
    )
    if not r.ok:
        return "link error:\n" + r.stderr[:1000]
    sizes = [max(1, spec.bench_size // 4), max(1, spec.bench_size // 2), spec.bench_size]
    times = []
    for n in sizes:
        r = runner.run(["./bench", str(n), "3"], workdir, 120)
        if not r.ok:
            return "benchmark failed"
        times.append(json.loads(r.stdout.strip().splitlines()[-1])["opt_ns"])
    k = math.log(max(times[2], 1) / max(times[0], 1)) / math.log(4)
    rows = "\n".join(f"  n={n:>10}: {t / 1e6:9.3f} ms" for n, t in zip(sizes, times, strict=True))
    return f"{rows}\nempirical growth: time ~ n^{k:.2f}"
