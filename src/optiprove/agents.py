"""The LLM agents. Each has one job and a typed output.

* Analyst   - investigates with tools (remarks, assembly, scaling), then submits a plan of
              distinct optimization hypotheses. Runs a function-calling loop.
* Optimizer - turns one hypothesis into a complete candidate file.
* Repairer  - fixes a rejected candidate using the verifier's concrete feedback.

None of them decides correctness. That is the verifier's job.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLM, Message, ToolSpec
from .spec import KernelSpec

RULES = """\
Hard rules for every candidate (a static checker rejects violations):
- Portable C11 only. You may use `restrict`, `static inline` helpers, `static const` lookup
  tables, and GCC/Clang builtins such as __builtin_popcount / __builtin_ctz / __builtin_expect.
- No intrinsics headers (immintrin.h, arm_neon.h), no inline asm, no OpenMP or threads.
  Make loops easy for the compiler to vectorize instead.
- No mutable static or global state (results must not be cached between calls).
- No heap allocation, I/O, timers, randomness, or calls like exit/abort.
- Keep the exact signature. Do not write to `const` inputs.
- The function must be correct for EVERY input allowed by the contract, including n = 0, n = 1,
  sizes that are not multiples of your unroll/vector width, and extreme values in range.
- Do not special-case the benchmark size or input patterns."""


def contract(spec: KernelSpec) -> str:
    lines = [
        f"Kernel `{spec.name}`: {spec.description}",
        f"Signature: {spec.prototype};",
        "Arguments:",
    ]
    for a in spec.args:
        desc = f"  - {a.name}: {a.kind} {a.type}"
        if a.is_array:
            desc += f"[{a.length}]"
        if a.lo is not None:
            desc += f", values in [{a.lo}, {a.hi}]"
        if a.sorted:
            desc += ", sorted ascending (precondition)"
        if a.value is not None:
            desc += f" = {a.value}"
        lines.append(desc)
    if spec.compare == "exact":
        lines.append("Outputs must match the reference bit-for-bit.")
    else:
        lines.append(
            f"Floating-point outputs may differ by at most atol={spec.atol} + "
            f"rtol={spec.rtol} * |expected| (reassociation is allowed within this)."
        )
    lines.append(
        f"Benchmark: n = {spec.bench_size}, compiled with -O3 for the host CPU. "
        "The reference is compiled with the same flags."
    )
    return "\n".join(lines)


@dataclass
class Hypothesis:
    title: str
    idea: str
    expected_speedup: float = 1.0
    risk: str = ""

    def as_text(self) -> str:
        return (
            f"{self.title}: {self.idea} (expected ~{self.expected_speedup:g}x; risk: {self.risk})"
        )


@dataclass
class Draft:
    code: str
    notes: str
    llm_calls: int = 1


@dataclass
class AttemptRecord:
    """Short memory of what was tried, shown to later agents."""

    hypothesis: str
    outcome: str  # e.g. "verified 3.1x", "rejected: fuzz", "verified but slower 0.8x"


@dataclass
class AgentContext:
    spec: KernelSpec
    best_code: str
    best_speedup: float
    history: list[AttemptRecord] = field(default_factory=list)

    def history_text(self, limit: int = 12) -> str:
        if not self.history:
            return "(nothing tried yet)"
        return "\n".join(f"- {h.hypothesis} -> {h.outcome}" for h in self.history[-limit:])


# --------------------------------------------------------------------------- helpers
_CODE_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "string",
            "description": "2-4 sentences: what changed and why it is "
            "still correct for all allowed inputs.",
        },
        "code": {"type": "string", "description": "The complete C file defining `kernel`."},
    },
    "required": ["notes", "code"],
}


def _parse_code(text: str) -> Draft:
    try:
        d = json.loads(text)
        code, notes = d["code"], d.get("notes", "")
    except (json.JSONDecodeError, KeyError, TypeError):
        m = re.search(r"```(?:c|C)?\n(.*?)```", text, re.S)
        code, notes = (m.group(1) if m else text), ""
    code = re.sub(r"^```(?:c|C)?\n|```\s*$", "", code.strip())
    return Draft(code=code.strip() + "\n", notes=notes.strip())


# --------------------------------------------------------------------------- analyst
ANALYST_SYSTEM = f"""You are a senior performance engineer analysing a C function.
Investigate with the tools before you decide: look at the compiler's vectorization remarks,
the assembly, and how run time scales with n. Then call `submit_plan` with 2-{{width}} DISTINCT
hypotheses, best first. Prefer, in order: algorithmic improvements (lower complexity), memory
access order / cache blocking, removing loop-carried dependencies and enabling vectorization,
strength reduction, branch removal. Avoid ideas already tried (see history) unless you explain
what is different. Be concrete: name the loop transformation and why it is safe.

{RULES}"""

ANALYST_TOOLS = [
    ToolSpec(
        "compiler_remarks",
        "Clang/GCC optimization remarks at -O3 for the current best "
        "code: which loops were vectorized/unrolled and why others were not.",
        {"type": "object", "properties": {}},
    ),
    ToolSpec(
        "assembly",
        "The -O3 assembly of `kernel` for the host CPU, with a count of "
        "instructions using vector registers.",
        {"type": "object", "properties": {}},
    ),
    ToolSpec(
        "scaling",
        "Time the current best code at n/4, n/2, n and fit time ~ n^k.",
        {"type": "object", "properties": {}},
    ),
    ToolSpec(
        "submit_plan",
        "Submit the final list of hypotheses. Ends the analysis.",
        {
            "type": "object",
            "properties": {
                "hypotheses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "idea": {
                                "type": "string",
                                "description": "Concrete transformation, 1-3 sentences.",
                            },
                            "expected_speedup": {"type": "number"},
                            "risk": {
                                "type": "string",
                                "description": "What could break correctness.",
                            },
                        },
                        "required": ["title", "idea", "expected_speedup", "risk"],
                    },
                }
            },
            "required": ["hypotheses"],
        },
    ),
]


class Analyst:
    def __init__(
        self,
        llm: LLM,
        tools: dict[str, Callable[[], str]],
        width: int = 3,
        max_steps: int = 6,
        use_tools: bool = True,
        on_event=None,
    ):
        self.llm, self.tools, self.width = llm, tools, width
        self.max_steps, self.use_tools = max_steps, use_tools
        self.on_event = on_event or (lambda *a, **k: None)

    def plan(self, ctx: AgentContext) -> list[Hypothesis]:
        system = ANALYST_SYSTEM.replace("{width}", str(self.width))
        tools = ANALYST_TOOLS if self.use_tools else [ANALYST_TOOLS[-1]]
        msgs = [
            Message(
                "user",
                f"{contract(ctx.spec)}\n\nCurrent best code "
                f"({ctx.best_speedup:.2f}x vs reference):\n```c\n{ctx.best_code}```\n\n"
                f"History of attempts:\n{ctx.history_text()}",
            )
        ]
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            if force:
                msgs.append(Message("user", "Call submit_plan now."))
            r = self.llm.chat(system, msgs, tools=tools, temperature=0.4)
            self.on_event(
                "llm",
                agent="analyst",
                step=step,
                tokens_in=r.input_tokens,
                tokens_out=r.output_tokens,
                tool_calls=[c.name for c in r.tool_calls],
            )
            if not r.tool_calls:
                msgs.append(Message("model", r.text))
                msgs.append(Message("user", "Use the tools or call submit_plan."))
                continue
            msgs.append(Message("model", r.text, tool_calls=r.tool_calls))
            for call in r.tool_calls:
                if call.name == "submit_plan":
                    return self._hypotheses(call.args)
                fn = self.tools.get(call.name)
                result = fn() if fn else f"unknown tool {call.name}"
                self.on_event("tool", agent="analyst", tool=call.name, result=result[:2000])
                msgs.append(Message("tool", tool_name=call.name, tool_result={"result": result}))
        return [
            Hypothesis(
                "compiler-friendly rewrite",
                "Restructure loops so the compiler can "
                "vectorize them; remove loop-carried dependencies.",
                1.5,
                "tails",
            )
        ]

    def _hypotheses(self, args: dict) -> list[Hypothesis]:
        out = []
        for h in args.get("hypotheses", [])[: self.width]:
            try:
                out.append(
                    Hypothesis(
                        str(h["title"]),
                        str(h["idea"]),
                        float(h.get("expected_speedup", 1.0)),
                        str(h.get("risk", "")),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return out or [Hypothesis("vectorize", "Make the hot loop vectorizable.", 1.5, "tails")]


# --------------------------------------------------------------------------- optimizer
OPTIMIZER_SYSTEM = f"""You are an expert C performance engineer. Rewrite the given function
following ONE optimization hypothesis. Return JSON with `notes` and the complete `code` file.
The code must be a drop-in replacement: same behaviour on every allowed input, faster at the
benchmark size. Think through edge cases (n = 0, 1, tails, extreme values) before writing.

{RULES}"""


class Optimizer:
    def __init__(self, llm: LLM, on_event=None):
        self.llm = llm
        self.on_event = on_event or (lambda *a, **k: None)

    def draft(self, ctx: AgentContext, h: Hypothesis | None, sample: int = 0) -> Draft:
        hyp = h.as_text() if h else "Your choice: apply the most effective optimization you see."
        prompt = (
            f"{contract(ctx.spec)}\n\nReference implementation (ground truth):\n```c\n"
            f"{ctx.spec.reference}```\n\nCurrent best version ({ctx.best_speedup:.2f}x):\n"
            f"```c\n{ctx.best_code}```\n\nHypothesis to implement: {hyp}\n\n"
            f"Previous attempts:\n{ctx.history_text()}"
        )
        kw = {"sample": sample} if sample else {}
        r = self.llm.chat(
            OPTIMIZER_SYSTEM,
            [Message("user", prompt)],
            json_schema=_CODE_SCHEMA,
            temperature=0.7,
            **kw,
        )
        self.on_event(
            "llm", agent="optimizer", tokens_in=r.input_tokens, tokens_out=r.output_tokens
        )
        return _parse_code(r.text)


REPAIR_SYSTEM = f"""You fix C code that an automatic verifier rejected. You get the reference,
the rejected candidate and the verifier's exact feedback (compiler error, a concrete
counterexample, a sanitizer report, or a formal-verification trace). Find the root cause, fix
it, and keep the optimization if you can. Return JSON with `notes` (root cause + fix) and the
complete `code`.

{RULES}"""


class Repairer:
    def __init__(self, llm: LLM, on_event=None):
        self.llm = llm
        self.on_event = on_event or (lambda *a, **k: None)

    def repair(self, ctx: AgentContext, code: str, feedback: str, h: Hypothesis | None) -> Draft:
        prompt = (
            f"{contract(ctx.spec)}\n\nReference implementation:\n```c\n{ctx.spec.reference}"
            f"```\n\nRejected candidate (goal: {h.title if h else 'optimize'}):\n```c\n"
            f"{code}```\n\nVerifier feedback:\n{feedback}"
        )
        r = self.llm.chat(
            REPAIR_SYSTEM, [Message("user", prompt)], json_schema=_CODE_SCHEMA, temperature=0.3
        )
        self.on_event("llm", agent="repairer", tokens_in=r.input_tokens, tokens_out=r.output_tokens)
        return _parse_code(r.text)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
