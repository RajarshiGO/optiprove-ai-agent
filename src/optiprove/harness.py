"""Generate C test harnesses from a :class:`KernelSpec`.

The reference and the candidate are always compiled as *separate translation units*:

    cc -include proto.h -Dkernel=ref_kernel -c reference.c
    cc -include proto.h -Dkernel=opt_kernel -c candidate.c

``proto.h`` holds the declared prototype, so a candidate that changes the signature fails
to compile instead of silently mis-linking. Static helpers in either file cannot clash.

Three harnesses are generated:

* ``fuzz.c``  - differential testing on edge-case + random inputs (run under ASan/UBSan).
* ``bench.c`` - interleaved timing of reference vs candidate at the benchmark size.
* ``cbmc.c``  - bounded equivalence proof for small ``n`` with CBMC (exact kernels only).
"""

from __future__ import annotations

from .spec import FLOAT_TYPES, Arg, KernelSpec

_DEFAULT_RANGES = {
    "uint8_t": (0, 255),
    "int8_t": (-128, 127),
    "char": (-128, 127),
    "uint16_t": (0, 65535),
    "int16_t": (-32768, 32767),
    "uint32_t": (0, 4294967295),
    "unsigned": (0, 4294967295),
    "int32_t": (-1000, 1000),
    "int": (-1000, 1000),
    "long": (-1000, 1000),
    "int64_t": (-1000, 1000),
    "uint64_t": (0, 1 << 40),
    "float": (-1.0, 1.0),
    "double": (-1.0, 1.0),
}


def value_range(a: Arg) -> tuple[float, float]:
    lo, hi = _DEFAULT_RANGES.get(a.type, (-1000, 1000))
    return (a.lo if a.lo is not None else lo, a.hi if a.hi is not None else hi)


def proto_header(spec: KernelSpec) -> str:
    return (
        "#pragma once\n"
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdbool.h>\n"
        "#include <string.h>\n#include <math.h>\n#include <limits.h>\n"
        f"{spec.prototype};\n"
    )


def _decls(spec: KernelSpec) -> str:
    """Prototypes of ref_kernel / opt_kernel for the harness TU."""
    params = ", ".join(a.c_param() for a in spec.args)
    return f"{spec.returns} ref_kernel({params});\n{spec.returns} opt_kernel({params});\n"


_PRELUDE = r"""
#define _POSIX_C_SOURCE 200809L   /* clock_gettime + snprintf under -std=c11 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static uint64_t rng_s = 88172645463325252ull;
static uint64_t rng_next(void) {            /* xorshift64*: deterministic, seedable */
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    return rng_s * 2685821657736338717ull;
}
static double rng_unit(void) { return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0); }
static void *xalloc(size_t count, size_t size) {
    void *p = malloc(count ? count * size : 1);       /* exact size => ASan sees overflows */
    if (!p) { fprintf(stderr, "out of memory\n"); exit(3); }
    return p;
}
"""


def _gen_value(a: Arg, pattern_var: str, idx: str, len_var: str) -> str:
    """C expression producing one input value for arg ``a`` under an input pattern.

    Patterns: 0 random, 1 all-min, 2 all-max, 3 ascending, 4 descending, 5 zeros/mid.
    """
    lo, hi = value_range(a)
    if a.type in FLOAT_TYPES:
        span = f"({hi!r} - ({lo!r}))"
        asc = f"(({lo!r}) + {span} * (double)({idx}) / (double)({len_var} > 1 ? {len_var} - 1 : 1))"
        desc = (
            f"(({hi!r}) - {span} * (double)({idx}) / (double)({len_var} > 1 ? {len_var} - 1 : 1))"
        )
        zero = "0.0" if lo <= 0 <= hi else f"({lo!r})"
        rnd = f"(({lo!r}) + {span} * rng_unit())"
        lo_s, hi_s = repr(float(lo)), repr(float(hi))
    else:
        lo_i, hi_i = int(lo), int(hi)
        width = hi_i - lo_i + 1
        lo_s, hi_s = f"{lo_i}LL", f"{hi_i}LL"
        rnd = f"((long long){lo_i}LL + (long long)(rng_next() % {width}ULL))"
        asc = f"((long long){lo_i}LL + (long long)((unsigned long long)({idx}) % {width}ULL))"
        desc = f"((long long){hi_i}LL - (long long)((unsigned long long)({idx}) % {width}ULL))"
        zero = "0LL" if lo_i <= 0 <= hi_i else f"{lo_i}LL"
    return (
        f"({a.type})({pattern_var} == 1 ? {lo_s} : {pattern_var} == 2 ? {hi_s} : "
        f"{pattern_var} == 3 ? {asc} : {pattern_var} == 4 ? {desc} : "
        f"{pattern_var} == 5 ? {zero} : {rnd})"
    )


def _scalar_init(a: Arg) -> str:
    if a.kind == "size":
        # The harness already has `long long n`; the prototype converts it at the call.
        return "" if a.name == "n" else f"{a.type} {a.name} = ({a.type})n;"
    if a.value is not None:
        return f"{a.type} {a.name} = ({a.type})({a.value});"
    return f"{a.type} {a.name} = {_gen_value(a, '0', '0', '1')};"


def _call_args(spec: KernelSpec, suffix: str) -> str:
    out = []
    for a in spec.args:
        if a.kind in ("out", "inout"):
            out.append(f"{a.name}_{suffix}")
        else:
            out.append(a.name)
    return ", ".join(out)


def _fmt(t: str) -> tuple[str, str]:
    """printf format + cast for a value of type t."""
    if t in FLOAT_TYPES:
        return "%.17g", "(double)"
    return "%lld", "(long long)"


def _close(spec: KernelSpec, expected: str, got: str, t: str) -> str:
    if spec.compare == "exact" or t not in FLOAT_TYPES:
        return f"({expected} == {got})"
    return (
        f"((isnan((double){expected}) && isnan((double){got})) || "
        f"fabs((double){expected} - (double){got}) <= {spec.atol!r} + {spec.rtol!r} * "
        f"fabs((double){expected}))"
    )


def _sort_helpers(spec: KernelSpec) -> str:
    out = []
    for t in sorted({a.type for a in spec.args if a.sorted}):
        fn = t.replace(" ", "_")
        out.append(
            f"static int cmp_{fn}(const void *a, const void *b) {{ {t} x = *(const {t} *)a, "
            f"y = *(const {t} *)b; return (x > y) - (x < y); }}"
        )
    return "\n".join(out) + "\n"


def _sort_stmt(a: Arg, buf: str, ln: str, indent: str) -> list[str]:
    if not a.sorted:
        return []
    return [
        f"{indent}if ({ln} > 1) qsort({buf}, {ln}, sizeof({a.type}), cmp_{a.type.replace(' ', '_')});"
    ]


def fuzz_harness(spec: KernelSpec) -> str:
    sizes = ", ".join(str(s) for s in spec.fuzz_sizes)
    lines = [_PRELUDE, _sort_helpers(spec), _decls(spec)]
    lines.append(f"static const long long SIZES[] = {{{sizes}}};")
    # The harness may exit early on a mismatch without freeing its buffers. That is not the
    # candidate's fault (candidates cannot allocate), so leak checking is off.
    lines.append('const char *__asan_default_options(void) { return "detect_leaks=0"; }')
    lines.append(r"""
static void report(const char *what, long long n, int trial, int pattern, const char *arg,
                   long long index, const char *expected, const char *got) {
    printf("{\"status\":\"mismatch\",\"what\":\"%s\",\"n\":%lld,\"trial\":%d,\"pattern\":%d,"
           "\"arg\":\"%s\",\"index\":%lld,\"expected\":\"%s\",\"got\":\"%s\"",
           what, n, trial, pattern, arg, index, expected, got);
}
""")
    lines.append("int main(int argc, char **argv) {")
    lines.append("  rng_s ^= (argc > 1 ? strtoull(argv[1], 0, 10) : 1ull) * 0x9E3779B97F4A7C15ull;")
    lines.append(f"  int trials = argc > 2 ? atoi(argv[2]) : {spec.fuzz_trials};")
    lines.append("  long long checks = 0;")
    lines.append("  for (size_t si = 0; si < sizeof(SIZES)/sizeof(SIZES[0]); si++) {")
    lines.append("   long long n = SIZES[si];")
    lines.append("   for (int trial = 0; trial < trials; trial++) {")
    lines.append("    int pattern = trial < 6 ? trial : 0;")
    for a in spec.args:
        if a.is_array:
            lines.append(f"    long long len_{a.name} = (long long)({a.length});")
    for a in spec.args:
        if not a.is_array:
            lines.append(f"    {_scalar_init(a)}")
    for a in spec.args:
        if not a.is_array:
            continue
        t, nm, ln = a.type, a.name, f"len_{a.name}"
        gen = _gen_value(a, "pattern", "i", ln)
        if a.kind == "in":
            lines.append(f"    {t} *{nm} = xalloc({ln}, sizeof({t}));")
            lines.append(f"    {t} *{nm}_orig = xalloc({ln}, sizeof({t}));")
            lines.append(f"    for (long long i = 0; i < {ln}; i++) {nm}[i] = {gen};")
            lines += _sort_stmt(a, nm, ln, "    ")
            lines.append(f"    if ({ln}) memcpy({nm}_orig, {nm}, {ln} * sizeof({t}));")
        else:
            fill = gen if a.kind == "inout" else _gen_value(a, "0", "i", ln)
            lines.append(f"    {t} *{nm}_ref = xalloc({ln}, sizeof({t}));")
            lines.append(f"    {t} *{nm}_opt = xalloc({ln}, sizeof({t}));")
            lines.append(f"    for (long long i = 0; i < {ln}; i++) {nm}_ref[i] = {fill};")
            lines += _sort_stmt(a, f"{nm}_ref", ln, "    ")
            lines.append(f"    if ({ln}) memcpy({nm}_opt, {nm}_ref, {ln} * sizeof({t}));")
    if spec.returns != "void":
        lines.append(f"    {spec.returns} r_ref = ref_kernel({_call_args(spec, 'ref')});")
        lines.append(f"    {spec.returns} r_opt = opt_kernel({_call_args(spec, 'opt')});")
        f, c = _fmt(spec.returns)
        lines.append(f"    if (!{_close(spec, 'r_ref', 'r_opt', spec.returns)}) {{")
        lines.append(
            f'      char e[64], g[64]; snprintf(e, 64, "{f}", {c}r_ref); '
            f'snprintf(g, 64, "{f}", {c}r_opt);'
        )
        lines.append(
            '      report("return", n, trial, pattern, "<return>", -1, e, g); goto fail; }'
        )
        lines.append("    checks++;")
    else:
        lines.append(f"    ref_kernel({_call_args(spec, 'ref')});")
        lines.append(f"    opt_kernel({_call_args(spec, 'opt')});")
    for a in spec.args:
        if not a.is_array:
            continue
        f, c = _fmt(a.type)
        if a.kind == "in":
            lines.append(
                f"    if (len_{a.name} && memcmp({a.name}, {a.name}_orig, "
                f"len_{a.name} * sizeof({a.type})) != 0) {{"
            )
            lines.append(
                f'      report("input-modified", n, trial, pattern, "{a.name}", -1, '
                '"unchanged", "modified"); goto fail; }'
            )
        else:
            e, g = f"{a.name}_ref[i]", f"{a.name}_opt[i]"
            lines.append(f"    for (long long i = 0; i < len_{a.name}; i++) {{")
            lines.append(f"      if (!{_close(spec, e, g, a.type)}) {{")
            lines.append(
                f'        char es[64], gs[64]; snprintf(es, 64, "{f}", {c}{e}); '
                f'snprintf(gs, 64, "{f}", {c}{g});'
            )
            lines.append(
                f'        report("output", n, trial, pattern, "{a.name}", i, es, gs); goto fail; }}'
            )
            lines.append("      checks++; }")
    for a in spec.args:
        if a.kind == "in":
            lines.append(f"    free({a.name}); free({a.name}_orig);")
        elif a.is_array:
            lines.append(f"    free({a.name}_ref); free({a.name}_opt);")
    lines.append("    continue;")
    lines.append("   fail:")
    # Print a short input prefix so the repair agent sees a concrete counterexample.
    for a in spec.args:
        f, c = _fmt(a.type)
        if a.kind == "scalar":
            lines.append(f'    printf(",\\"{a.name}\\":\\"{f}\\"", {c}{a.name});')
        elif a.kind in ("in", "inout"):
            src = f"{a.name}_orig" if a.kind == "in" else f"{a.name}_ref"
            if a.kind == "inout":
                # _ref was overwritten by the call; regenerate is impractical, so show output.
                continue
            lines.append(f'    printf(",\\"{a.name}_prefix\\":[");')
            lines.append(
                f"    for (long long i = 0; i < len_{a.name} && i < 16; i++) "
                f'printf(i ? ",{f}" : "{f}", {c}{src}[i]);'
            )
            lines.append('    printf("]");')
    # Flush before returning: under ASan, LeakSanitizer can end the process before stdio
    # buffers are written, and the counterexample would be lost.
    lines.append('    printf("}\\n"); fflush(stdout); return 1;')
    lines.append("   }")
    lines.append("  }")
    lines.append('  printf("{\\"status\\":\\"ok\\",\\"checks\\":%lld}\\n", checks);')
    lines.append("  return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def bench_harness(spec: KernelSpec, samples: int = 11) -> str:
    lines = [_PRELUDE, _sort_helpers(spec), _decls(spec)]
    lines.append(r"""
static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}
volatile double sink;
""")
    lines.append("int main(int argc, char **argv) {")
    lines.append(f"  long long n = argc > 1 ? atoll(argv[1]) : {spec.bench_size}LL;")
    lines.append(f"  int samples = argc > 2 ? atoi(argv[2]) : {samples};")
    lines.append("  int pattern = 0;")
    for a in spec.args:
        if a.is_array:
            lines.append(f"  long long len_{a.name} = (long long)({a.length});")
    for a in spec.args:
        if not a.is_array:
            lines.append(f"  {_scalar_init(a)}")
    for a in spec.args:
        if not a.is_array:
            continue
        t, nm, ln = a.type, a.name, f"len_{a.name}"
        gen = _gen_value(a, "pattern", "i", ln)
        if a.kind == "in":
            lines.append(f"  {t} *{nm} = xalloc({ln}, sizeof({t}));")
            lines.append(f"  for (long long i = 0; i < {ln}; i++) {nm}[i] = {gen};")
            lines += _sort_stmt(a, nm, ln, "  ")
        else:
            lines.append(f"  {t} *{nm}_init = xalloc({ln}, sizeof({t}));")
            lines.append(f"  for (long long i = 0; i < {ln}; i++) {nm}_init[i] = {gen};")
            lines += _sort_stmt(a, f"{nm}_init", ln, "  ")
            for sfx in ("ref", "opt"):
                lines.append(f"  {t} *{nm}_{sfx} = xalloc({ln}, sizeof({t}));")
    lines.append(
        "  double *tr = xalloc(samples, sizeof(double)), *to = xalloc(samples, sizeof(double));"
    )
    lines.append("  for (int s = -1; s < samples; s++) {      /* s = -1 is a warm-up round */")
    for which in ("ref", "opt"):
        for a in spec.args:
            if a.kind in ("out", "inout"):
                lines.append(
                    f"    memcpy({a.name}_{which}, {a.name}_init, "
                    f"(len_{a.name} ? len_{a.name} : 1) * sizeof({a.type}));"
                )
        call = f"{which}_kernel({_call_args(spec, which)})"
        lines.append("    { double t0 = now_ns();")
        if spec.returns != "void":
            lines.append(f"      sink += (double){call};")
        else:
            lines.append(f"      {call};")
        arr = "tr" if which == "ref" else "to"
        lines.append(f"      double dt = now_ns() - t0; if (s >= 0) {arr}[s] = dt; }}")
    lines.append("  }")
    lines.append(
        "  qsort(tr, samples, sizeof(double), cmp_d); qsort(to, samples, sizeof(double), cmp_d);"
    )
    lines.append(
        '  printf("{\\"n\\":%lld,\\"ref_ns\\":%.0f,\\"opt_ns\\":%.0f,'
        '\\"ref_min_ns\\":%.0f,\\"opt_min_ns\\":%.0f}\\n", n, tr[samples/2], '
        "to[samples/2], tr[0], to[0]);"
    )
    lines.append("  return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def cbmc_harness(spec: KernelSpec) -> str:
    """Bounded equivalence: for every input in range at size N, ref and opt agree.

    ``N`` is passed with ``-DN=<value>``. Arrays are fixed-size locals so CBMC can reason
    about them precisely.
    """
    lines = [
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>",
        "int nondet_int(void); long long nondet_ll(void); unsigned long long nondet_ull(void);",
        _decls(spec),
        "int main(void) {",
        "  long long n = N;",
    ]
    for a in spec.args:
        if a.is_array:
            lines.append(f"  long long len_{a.name} = (long long)({a.length});")
    for a in spec.args:
        if a.kind == "size":
            if a.name != "n":
                lines.append(f"  {a.type} {a.name} = ({a.type})n;")
        elif a.kind == "scalar":
            if a.value is not None:
                lines.append(f"  {a.type} {a.name} = ({a.type})({a.value});")
            else:
                lo, hi = value_range(a)
                lines.append(f"  {a.type} {a.name} = ({a.type})nondet_ll();")
                lines.append(
                    f"  __CPROVER_assume({a.name} >= {int(lo)}LL && {a.name} <= {int(hi)}LL);"
                )
    for a in spec.args:
        if not a.is_array:
            continue
        lo, hi = value_range(a)
        t, nm = a.type, a.name
        cap = f"(len_{nm} ? len_{nm} : 1)"
        if a.kind == "in":
            lines.append(f"  {t} {nm}[{cap}];")
            lines.append(
                f"  for (long long i = 0; i < len_{nm}; i++) {{ {nm}[i] = ({t})nondet_ll(); "
                f"__CPROVER_assume({nm}[i] >= {int(lo)}LL && {nm}[i] <= {int(hi)}LL); }}"
            )
            if a.sorted:
                lines.append(
                    f"  for (long long i = 1; i < len_{nm}; i++) "
                    f"__CPROVER_assume({nm}[i - 1] <= {nm}[i]);"
                )
        else:
            lines.append(f"  {t} {nm}_ref[{cap}], {nm}_opt[{cap}];")
            assume = (
                (f" __CPROVER_assume({nm}_ref[i] >= {int(lo)}LL && {nm}_ref[i] <= {int(hi)}LL);")
                if a.kind == "inout"
                else ""
            )
            lines.append(
                f"  for (long long i = 0; i < len_{nm}; i++) {{ {nm}_ref[i] = ({t})nondet_ll();"
                f"{assume} {nm}_opt[i] = {nm}_ref[i]; }}"
            )
    if spec.returns != "void":
        lines.append(f"  {spec.returns} r_ref = ref_kernel({_call_args(spec, 'ref')});")
        lines.append(f"  {spec.returns} r_opt = opt_kernel({_call_args(spec, 'opt')});")
        lines.append('  __CPROVER_assert(r_ref == r_opt, "return values equal");')
    else:
        lines.append(f"  ref_kernel({_call_args(spec, 'ref')});")
        lines.append(f"  opt_kernel({_call_args(spec, 'opt')});")
    for a in spec.outputs():
        lines.append(
            f"  for (long long i = 0; i < len_{a.name}; i++) "
            f'__CPROVER_assert({a.name}_ref[i] == {a.name}_opt[i], "{a.name} equal");'
        )
    lines.append("  return 0;\n}")
    return "\n".join(lines) + "\n"
