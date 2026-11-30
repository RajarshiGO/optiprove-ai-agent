"""Checks that need the Linux sandbox (full ASan + CBMC). Skipped if the image is missing:
docker build -t optiprove-sandbox -f docker/Dockerfile .
"""

from pathlib import Path

import pytest

from optiprove.sandbox import DockerRunner, docker_available
from optiprove.spec import load_spec
from optiprove.verify import Verifier

pytestmark = pytest.mark.skipif(not docker_available(), reason="sandbox image not built")
KERNELS = Path(__file__).resolve().parents[1] / "bench" / "kernels"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("docker")
    with DockerRunner(root) as runner:
        yield Verifier(runner, fuzz_timeout=20), root


def test_reference_is_proved_equivalent_to_itself(env):
    v, root = env
    spec = load_spec(KERNELS / "max_subarray")
    r = v.verify(spec, spec.reference, root / "self")
    assert r.ok and r.cbmc == "proved" and r.level == "fuzz+proof"


def test_rare_input_bug_passes_fuzzing_but_cbmc_refutes_it(env):
    """A wrong answer on one specific input: random tests miss it, the proof does not."""
    v, root = env
    spec = load_spec(KERNELS / "max_subarray")
    code = """
int64_t kernel(const int32_t *a, int n) {
    if (n == 0) return 0;
    if (n == 3 && a[0] == -997 && a[2] == 991) return 0;   /* hidden wrong case */
    int64_t best = a[0], cur = 0;
    for (int i = 0; i < n; i++) {
        cur = cur > 0 ? cur + a[i] : a[i];
        if (cur > best) best = cur;
    }
    return best;
}
"""
    fuzz_only = v.verify(spec, code, root / "rare_fuzz", run_cbmc=False)
    assert fuzz_only.ok, "fuzzing alone should miss this bug"
    r = v.verify(spec, code, root / "rare_cbmc")
    assert not r.ok and r.stage == "cbmc" and r.cbmc == "refuted"
    assert "n=3" in r.feedback


def test_out_of_bounds_read_is_caught_by_asan(env):
    v, root = env
    spec = load_spec(KERNELS / "prefix_sum_quadratic")
    code = """
void kernel(const int32_t *a, int n, int64_t *out) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        s += a[i]; out[i] = s;
        if (a[i + 1] == 123456789) out[i] = 0;   /* reads one past the end */
    }
}
"""
    r = v.verify(spec, code, root / "oob", run_cbmc=False)
    assert not r.ok and r.stage == "sanitizer"
    assert "AddressSanitizer" in r.feedback


def test_wrong_answer_under_asan_still_reports_counterexample(env):
    """Regression: with LeakSanitizer on, an early exit used to lose the printed
    counterexample, so a wrong answer was reported as a vague sanitizer failure."""
    v, root = env
    spec = load_spec(KERNELS / "max_subarray")
    code = spec.reference.replace("int64_t best = a[0];", "int64_t best = 0;")
    assert code != spec.reference
    r = v.verify(spec, code, root / "wrong", run_cbmc=False)
    assert not r.ok and r.stage == "fuzz", (r.stage, r.feedback)
    assert "Counterexample" in r.feedback and "LeakSanitizer" not in r.feedback
