"""Static checks that run before any compilation.

They block the cheap ways an optimizer can *look* fast without being correct or fair:
hidden state between calls (caching results), timers, randomness, threads, I/O, inline
assembly, and target-specific intrinsics the formal verifier cannot model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_LINES = 400

_RULES: list[tuple[str, str]] = [
    (
        r"\bstatic\b(?!\s+(?:inline\b|const\b))[^;{()]*[;=]",
        "mutable static storage (state kept between calls); use `static const` for tables",
    ),
    (r"\b(?:_Thread_local|thread_local)\b", "thread-local storage"),
    (
        r"#\s*include\s*<(?:time|sys/time|pthread|threads|omp|unistd|stdio|signal|setjmp)\.h>",
        "forbidden header (timers, threads, I/O, signals)",
    ),
    (
        r"#\s*include\s*<(?:immintrin|x86intrin|emmintrin|xmmintrin|arm_neon|arm_sve)\.h>",
        "target intrinsics (write portable C; the compiler vectorizes)",
    ),
    (r"#\s*pragma\s+omp\b", "OpenMP (comparison is single-threaded)"),
    (r"\b(?:asm|__asm__|__asm)\b", "inline assembly"),
    (
        r"\b(?:clock|time|gettimeofday|clock_gettime|rand|srand|random|getenv|system|fopen|"
        r"malloc|calloc|realloc|free|alloca|setjmp|longjmp|exit|abort)\s*\(",
        "forbidden call (timers, randomness, environment, I/O, heap, control escape)",
    ),
    (r"__attribute__\s*\(\(\s*(?:constructor|destructor)", "constructor/destructor attribute"),
    (r"#\s*include\s*\"", "local includes"),
]


@dataclass
class GuardResult:
    ok: bool
    problems: list[str]


def strip_comments_and_strings(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)
    src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
    return src


def check(src: str) -> GuardResult:
    problems: list[str] = []
    code = strip_comments_and_strings(src)
    if src.count("\n") > MAX_LINES:
        problems.append(f"candidate longer than {MAX_LINES} lines")
    if not re.search(r"\bkernel\s*\(", code):
        problems.append("candidate does not define `kernel`")
    for pattern, why in _RULES:
        m = re.search(pattern, code)
        if m:
            snippet = m.group(0).strip().replace("\n", " ")[:60]
            problems.append(f"{why}: `{snippet}`")
    return GuardResult(ok=not problems, problems=problems)
