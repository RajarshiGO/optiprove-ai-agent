"""The verification ladder. LLMs propose; this module decides.

    guards  ->  compile  ->  differential fuzzing under ASan+UBSan  ->  CBMC bounded proof

Every rung returns *actionable feedback* (a compiler error, a concrete counterexample, a
sanitizer report, or a CBMC trace summary) that the repair agent receives verbatim.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from . import guards
from .harness import bench_harness, cbmc_harness, fuzz_harness, proto_header
from .sandbox import Runner
from .spec import KernelSpec

Stage = Literal["guard", "compile", "fuzz", "sanitizer", "timeout", "cbmc", "passed"]
CbmcStatus = Literal["proved", "refuted", "inconclusive", "skipped", "unavailable"]

WARN_FLAGS = [
    "-Wall",
    "-Wextra",
    "-Wno-unused-parameter",
    "-Werror=implicit-function-declaration",
    "-Werror=return-type",
    "-Werror=incompatible-pointer-types",
    "-Werror=int-conversion",
]


def san_flags(runner: Runner) -> list[str]:
    return [
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        f"-fsanitize={runner.sanitizers}",
        "-fno-sanitize-recover=all",
    ]


@dataclass
class Verdict:
    ok: bool
    stage: Stage
    feedback: str = ""  # short, for the LLM
    fuzz_checks: int = 0
    cbmc: CbmcStatus = "skipped"
    cbmc_sizes: list[int] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    @property
    def level(self) -> str:
        if not self.ok:
            return "rejected"
        return "fuzz+proof" if self.cbmc == "proved" else "fuzz"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["level"] = self.level
        return d


@dataclass
class BenchResult:
    ok: bool
    ref_ns: float = 0.0
    opt_ns: float = 0.0
    error: str = ""

    @property
    def speedup(self) -> float:
        return self.ref_ns / self.opt_ns if self.ok and self.opt_ns > 0 else 0.0


def _trim(text: str, limit: int = 1800) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


def _sanitizer_summary(stderr: str) -> str:
    """Keep the error line, the first few stack frames, and SUMMARY."""
    keep: list[str] = []
    for line in stderr.splitlines():
        s = line.strip()
        if (
            "ERROR: AddressSanitizer" in s
            or "runtime error:" in s
            or s.startswith("SUMMARY")
            or re.match(r"#[0-4] ", s)
            or s.startswith("READ of")
            or s.startswith("WRITE of")
        ):
            keep.append(re.sub(r"0x[0-9a-f]{6,}", "0x…", s))
    return _trim("\n".join(keep) or stderr, 1500)


class RWLock:
    """Many verifications may run together; a benchmark runs alone (timing must be quiet)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False

    def shared(self):
        lock = self

        class _S:
            def __enter__(self):
                with lock._cond:
                    while lock._writer:
                        lock._cond.wait()
                    lock._readers += 1

            def __exit__(self, *exc):
                with lock._cond:
                    lock._readers -= 1
                    lock._cond.notify_all()

        return _S()

    def exclusive(self):
        lock = self

        class _X:
            def __enter__(self):
                with lock._cond:
                    while lock._writer or lock._readers:
                        lock._cond.wait()
                    lock._writer = True

            def __exit__(self, *exc):
                with lock._cond:
                    lock._writer = False
                    lock._cond.notify_all()

        return _X()


EXEC_LOCK = RWLock()


class Verifier:
    def __init__(self, runner: Runner, cbmc_timeout: float = 90, fuzz_timeout: float = 60):
        self.runner = runner
        self.cbmc_timeout = cbmc_timeout
        self.fuzz_timeout = fuzz_timeout

    # ------------------------------------------------------------------ helpers
    def _cc(self, args: list[str], cwd: Path, timeout: float = 90):
        return self.runner.run([self.runner.cc, "-std=c11", *args], cwd, timeout)

    def _prepare(self, spec: KernelSpec, candidate: str, workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "proto.h").write_text(proto_header(spec))
        (workdir / "reference.c").write_text(spec.reference)
        (workdir / "candidate.c").write_text(candidate)

    def _compile_tu(self, src: str, name: str, extra: list[str], cwd: Path):
        return self._cc(
            [
                *extra,
                *WARN_FLAGS,
                "-include",
                "proto.h",
                f"-Dkernel={name}_kernel",
                "-c",
                src,
                "-o",
                f"{name}{'_san' if '-fsanitize' in ' '.join(extra) else ''}.o",
            ],
            cwd,
        )

    # ------------------------------------------------------------------ verify
    def verify(
        self,
        spec: KernelSpec,
        candidate: str,
        workdir: Path,
        *,
        seeds: tuple[int, ...] = (1,),
        trials: int | None = None,
        run_cbmc: bool = True,
    ) -> Verdict:
        g = guards.check(candidate)
        if not g.ok:
            return Verdict(
                False, "guard", "Rejected by static guards:\n- " + "\n- ".join(g.problems)
            )

        self._prepare(spec, candidate, workdir)
        (workdir / "fuzz.c").write_text(fuzz_harness(spec))

        sflags = san_flags(self.runner)
        for src, name in (("reference.c", "ref"), ("candidate.c", "opt")):
            r = self._compile_tu(src, name, sflags, workdir)
            if not r.ok:
                if name == "ref":
                    raise RuntimeError(f"reference for {spec.name} does not compile:\n{r.stderr}")
                return Verdict(False, "compile", "Compilation failed:\n" + _trim(r.stderr))
            if name == "opt" and "warning:" in r.stderr:
                warn = _trim(r.stderr, 800)
            else:
                warn = ""
        r = self._cc([*sflags, "fuzz.c", "ref_san.o", "opt_san.o", "-lm", "-o", "fuzz"], workdir)
        if not r.ok:
            return Verdict(False, "compile", "Linking failed:\n" + _trim(r.stderr))

        checks = 0
        for seed in seeds:
            args = ["./fuzz", str(seed)] + ([str(trials)] if trials else [])
            with EXEC_LOCK.shared():
                r = self.runner.run(args, workdir, self.fuzz_timeout)
            if r.timed_out:
                return Verdict(
                    False,
                    "timeout",
                    f"Differential tests timed out after {self.fuzz_timeout}s "
                    "(infinite loop, or far slower than the reference on small inputs).",
                )
            line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
            try:
                res = json.loads(line)
            except json.JSONDecodeError:
                res = {}
            if r.returncode != 0 and res.get("status") != "mismatch":
                return Verdict(
                    False,
                    "sanitizer",
                    "Crashed or triggered undefined behaviour under ASan/UBSan:\n"
                    + _sanitizer_summary(r.stderr),
                    details={"seed": seed},
                )
            if res.get("status") == "mismatch":
                return Verdict(False, "fuzz", _mismatch_feedback(res), details=res)
            checks += int(res.get("checks", 0))

        verdict = Verdict(
            True,
            "passed",
            fuzz_checks=checks,
            feedback=("Compiler warnings:\n" + warn) if warn else "",
        )
        if run_cbmc:
            self._cbmc(spec, workdir, verdict)
        return verdict

    # ------------------------------------------------------------------ CBMC
    def _cbmc(self, spec: KernelSpec, workdir: Path, verdict: Verdict) -> None:
        if not spec.cbmc_applicable:
            verdict.cbmc = "skipped"
            return
        if not self.runner.has_cbmc:
            verdict.cbmc = "unavailable"
            return
        (workdir / "cbmc.c").write_text(cbmc_harness(spec))
        gcc = ["goto-cc", "-std=c11", "-include", "proto.h"]
        for src, name in (("reference.c", "ref"), ("candidate.c", "opt")):
            r = self.runner.run(
                [*gcc, f"-Dkernel={name}_kernel", "-c", src, "-o", f"{name}.gb"], workdir, 60
            )
            if not r.ok:
                verdict.cbmc = "inconclusive"
                verdict.details["cbmc_error"] = _trim(r.stderr, 600)
                return
        proved: list[int] = []
        for n in spec.cbmc_sizes:
            r = self.runner.run(
                [
                    "goto-cc",
                    "-std=c11",
                    f"-DN={n}",
                    "cbmc.c",
                    "ref.gb",
                    "opt.gb",
                    "-o",
                    f"cbmc_{n}.gb",
                ],
                workdir,
                60,
            )
            if not r.ok:
                verdict.cbmc = "inconclusive"
                verdict.details["cbmc_error"] = _trim(r.stderr, 600)
                return
            unwind = max(66, 2 * spec.max_len(n) + 2)
            with EXEC_LOCK.shared():
                r = self.runner.run(
                    [
                        "cbmc",
                        f"cbmc_{n}.gb",
                        "--unwind",
                        str(unwind),
                        "--unwinding-assertions",
                        "--bounds-check",
                        "--pointer-check",
                        "--signed-overflow-check",
                        "--div-by-zero-check",
                        "--trace",
                        "--compact-trace",
                    ],
                    workdir,
                    self.cbmc_timeout,
                )
            out = r.stdout
            if r.timed_out or (
                "VERIFICATION FAILED" in out
                and "unwinding assertion" in out
                and _only_unwinding_failed(out)
            ):
                break  # cannot conclude at this size; keep what is proved so far
            if "VERIFICATION SUCCESSFUL" in out:
                proved.append(n)
                continue
            if "VERIFICATION FAILED" in out:
                verdict.ok = False
                verdict.stage = "cbmc"
                verdict.cbmc = "refuted"
                verdict.feedback = (
                    f"CBMC found an input of size n={n} where the candidate differs "
                    "from the reference or has undefined behaviour:\n" + _cbmc_summary(out)
                )
                verdict.cbmc_sizes = proved
                return
            break
        verdict.cbmc_sizes = proved
        verdict.cbmc = (
            "proved" if proved and len(proved) == len(spec.cbmc_sizes) else ("inconclusive")
        )

    # ------------------------------------------------------------------ benchmark
    def benchmark(
        self,
        spec: KernelSpec,
        candidate: str,
        workdir: Path,
        samples: int = 11,
        n: int | None = None,
    ) -> BenchResult:
        self._prepare(spec, candidate, workdir)
        (workdir / "bench.c").write_text(bench_harness(spec))
        flags = ["-O3", *self.runner.native_flags()]
        for src, name in (("reference.c", "ref"), ("candidate.c", "opt")):
            r = self._compile_tu(src, name, flags, workdir)
            if not r.ok:
                return BenchResult(False, error=_trim(r.stderr))
        r = self._cc([*flags, "bench.c", "ref.o", "opt.o", "-lm", "-o", "bench"], workdir)
        if not r.ok:
            return BenchResult(False, error=_trim(r.stderr))
        with EXEC_LOCK.exclusive():
            r = self.runner.run(["./bench", str(n or spec.bench_size), str(samples)], workdir, 300)
        if not r.ok:
            return BenchResult(False, error=_trim(r.stderr or "benchmark failed"))
        res = json.loads(r.stdout.strip().splitlines()[-1])
        return BenchResult(True, float(res["ref_ns"]), float(res["opt_ns"]))


def _mismatch_feedback(res: dict) -> str:
    what = res.get("what")
    if what == "input-modified":
        return (
            f"The candidate wrote to the read-only input `{res['arg']}` "
            f"(n={res['n']}). Inputs must not be modified."
        )
    loc = "the return value" if what == "return" else f"`{res['arg']}[{res['index']}]`"
    extra = {
        k: v
        for k, v in res.items()
        if k not in ("status", "what", "arg", "index", "expected", "got", "trial")
    }
    return (
        f"Wrong result for {loc}: expected {res['expected']}, got {res['got']}.\n"
        f"Counterexample: {json.dumps(extra)}\n"
        "(pattern: 0 random, 1 all-min, 2 all-max, 3 ascending, 4 descending, 5 zeros)"
    )


def _only_unwinding_failed(out: str) -> bool:
    failed = [ln for ln in out.splitlines() if ln.strip().endswith("FAILURE")]
    return bool(failed) and all("unwinding assertion" in ln for ln in failed)


def _cbmc_summary(out: str) -> str:
    lines = out.splitlines()
    fails = [ln.strip() for ln in lines if ln.strip().endswith("FAILURE")]
    trace_start = next((i for i, ln in enumerate(lines) if ln.startswith("Trace for")), None)
    trace = lines[trace_start : trace_start + 40] if trace_start is not None else []
    return _trim("\n".join(fails[:5] + [""] + trace), 1500)
