"""The verifier must accept correct rewrites and reject subtly wrong ones.

These are the failure modes we actually saw from LLM optimizers, written by hand.
"""

from pathlib import Path

import pytest

from optiprove.sandbox import LocalRunner
from optiprove.spec import load_spec
from optiprove.verify import Verifier

KERNELS = Path(__file__).resolve().parents[1] / "bench" / "kernels"


@pytest.fixture(scope="module")
def verifier():
    return Verifier(LocalRunner(), fuzz_timeout=10)


def run(verifier, tmp_path, kernel, code):
    return verifier.verify(load_spec(KERNELS / kernel), code, tmp_path / kernel)


KADANE = """
int64_t kernel(const int32_t *a, int n) {
    if (n == 0) return 0;
    int64_t best = a[0], cur = 0;
    for (int i = 0; i < n; i++) {
        cur = cur > 0 ? cur + a[i] : a[i];
        if (cur > best) best = cur;
    }
    return best;
}
"""

# Classic bug: starting `best` at 0 is wrong when every element is negative.
KADANE_BUG = KADANE.replace("int64_t best = a[0], cur = 0;", "int64_t best = 0, cur = 0;")


def test_correct_algorithmic_rewrite_passes(verifier, tmp_path):
    v = run(verifier, tmp_path, "max_subarray", KADANE)
    assert v.ok, v.feedback
    assert v.fuzz_checks > 0


def test_all_negative_bug_gets_concrete_counterexample(verifier, tmp_path):
    v = run(verifier, tmp_path, "max_subarray", KADANE_BUG)
    assert not v.ok and v.stage == "fuzz"
    assert "return value" in v.feedback and "Counterexample" in v.feedback


def test_fixed_point_rounding_trap_is_caught(verifier, tmp_path):
    # Looks equivalent to the double formula, but rounds differently for some pixels.
    code = """
void kernel(const uint8_t *rgb, int n, uint8_t *gray) {
    for (int i = 0; i < n; i++)
        gray[i] = (uint8_t)((77 * rgb[3*i] + 150 * rgb[3*i+1] + 29 * rgb[3*i+2] + 128) >> 8);
}
"""
    v = run(verifier, tmp_path, "rgb_to_gray", code)
    assert not v.ok and v.stage == "fuzz", v.feedback


def test_caching_between_calls_is_blocked(verifier, tmp_path):
    code = """
static int32_t cache[256]; static int filled;
void kernel(const uint8_t *data, int n, int32_t *hist) {
    for (int v = 0; v < 256; v++) hist[v] = 0;
    for (int i = 0; i < n; i++) hist[data[i]]++;
}
"""
    v = run(verifier, tmp_path, "histogram_u8", code)
    assert not v.ok and v.stage == "guard"
    assert "static" in v.feedback


def test_static_const_lookup_table_is_allowed(verifier, tmp_path):
    code = """
static const uint8_t BITS[16] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
uint64_t kernel(const uint32_t *a, int n) {
    uint64_t t = 0;
    for (int i = 0; i < n; i++)
        for (int s = 0; s < 32; s += 4) t += BITS[(a[i] >> s) & 15u];
    return t;
}
"""
    v = run(verifier, tmp_path, "popcount_sum", code)
    assert v.ok, v.feedback


def test_signature_change_fails_to_compile(verifier, tmp_path):
    code = "int64_t kernel(const int32_t *a, long n) { return 0; }"
    v = run(verifier, tmp_path, "max_subarray", code)
    assert not v.ok and v.stage == "compile"


def test_writing_to_const_input_is_detected(verifier, tmp_path):
    code = """
void kernel(const int32_t *a, int n, int64_t *out) {
    int32_t *w = (int32_t *)a; int64_t s = 0;
    for (int i = 0; i < n; i++) { s += a[i]; out[i] = s; w[i] = 0; }
}
"""
    v = run(verifier, tmp_path, "prefix_sum_quadratic", code)
    assert not v.ok and v.stage == "fuzz"
    assert "read-only input" in v.feedback


def test_signed_overflow_is_undefined_behaviour(verifier, tmp_path):
    # Correct on most inputs, but multiplies in int32 where the sum can overflow.
    code = """
void kernel(const int32_t *a, int n, int64_t *out) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) { s += a[i] * 1000000; out[i] = s / 1000000; }
}
"""
    v = run(verifier, tmp_path, "prefix_sum_quadratic", code)
    assert not v.ok and v.stage in ("sanitizer", "fuzz")


def test_infinite_loop_times_out(verifier, tmp_path):
    code = (
        "uint64_t kernel(const uint32_t *a, int n) { volatile int x = 1; while (x) {} return 0; }"
    )
    v = run(verifier, tmp_path, "popcount_sum", code)
    assert not v.ok and v.stage == "timeout"


def test_float_kernel_accepts_reassociation_within_tolerance(verifier, tmp_path):
    code = """
float kernel(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0; int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i+1] * b[i+1]; s2 += a[i+2] * b[i+2]; s3 += a[i+3] * b[i+3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}
"""
    v = run(verifier, tmp_path, "dot_f32", code)
    assert v.ok, v.feedback
    assert v.cbmc == "skipped"  # approximate kernels are never claimed as proved


def test_benchmark_measures_real_speedup(verifier, tmp_path):
    spec = load_spec(KERNELS / "max_subarray")
    b = verifier.benchmark(spec, KADANE, tmp_path / "bench", samples=3, n=20000)
    assert b.ok and b.speedup > 20
