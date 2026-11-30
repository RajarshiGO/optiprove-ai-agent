"""End-to-end search loop with a scripted LLM (no API key needed).

The script plays all three roles: the analyst calls a profiling tool and submits a plan,
the optimizer writes a *buggy* Kadane, and the repairer fixes it after seeing the
verifier's counterexample. The loop must end with the fixed, verified, faster version.
"""

import json
from pathlib import Path

from test_verify import KADANE, KADANE_BUG

from optiprove.llm import LLMResponse, Meter, MeteredLLM, ScriptedLLM, ToolCall
from optiprove.orchestrator import KernelOptimizer, SearchConfig
from optiprove.sandbox import LocalRunner
from optiprove.spec import load_spec

KERNELS = Path(__file__).resolve().parents[1] / "bench" / "kernels"


def script(system, messages, tools):
    last = messages[-1]
    if tools:  # analyst
        if not any(m.role == "tool" for m in messages):
            return LLMResponse("", [ToolCall("scaling", {})], 100, 10)
        assert "n^" in str(messages[-1].tool_result)  # the tool result reached the model
        plan = {
            "hypotheses": [
                {
                    "title": "Kadane",
                    "idea": "O(n) dynamic programming",
                    "expected_speedup": 100,
                    "risk": "all-negative arrays",
                }
            ]
        }
        return LLMResponse("", [ToolCall("submit_plan", plan)], 100, 10)
    if "Verifier feedback" in last.text:  # repairer
        assert "Counterexample" in last.text
        return json.dumps({"notes": "start best at a[0]", "code": KADANE})
    return json.dumps({"notes": "kadane", "code": KADANE_BUG})  # optimizer


def test_search_repairs_bug_and_wins(tmp_path):
    spec = load_spec(KERNELS / "max_subarray")
    meter = Meter("scripted")
    llm = MeteredLLM(ScriptedLLM(script), meter)
    cfg = SearchConfig(rounds=1, width=1, repairs=2, patience=1)
    res = KernelOptimizer(llm, LocalRunner(), tmp_path, cfg, meter=meter).optimize(spec)

    assert res.speedup > 10
    assert res.level in ("fuzz", "fuzz+proof")
    assert "best = a[0]" in res.best_code
    steps = res.attempts[0].steps
    assert [s.kind for s in steps] == ["draft", "repair"]
    assert steps[0].verdict["stage"] == "fuzz" and steps[1].verdict["ok"]
    assert meter.calls == 4  # analyst x2, optimizer, repairer
    assert (tmp_path / "max_subarray" / "trace.jsonl").exists()
