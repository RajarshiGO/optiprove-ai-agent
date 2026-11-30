# OptiProve

**AI agents that make C code faster, and a verifier that proves they did not break it.**

[![CI](https://github.com/RajarshiGO/optiprove-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/RajarshiGO/optiprove-ai-agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![Agents: Gemini](https://img.shields.io/badge/agents-Gemini%20function%20calling-8e75b2)
![Verified: CBMC](https://img.shields.io/badge/verified-CBMC%20%2B%20ASan%20%2B%20fuzzing-1baf7a)
![MCP server](https://img.shields.io/badge/MCP-server-000000)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

Ask a large language model to speed up a piece of code and it will usually give you something
that looks faster. Whether that code is still *correct* is a different question, and the model
cannot answer it reliably. OptiProve is built around that gap. A small team of AI agents studies
the code, proposes optimizations, and writes new versions. A verifier, written as ordinary
deterministic code, decides which of those versions are allowed to count. The agents can be
creative, but they can only win by passing checks they cannot talk their way around.

## A real example

The suite contains a function that finds the largest sum of any run of consecutive numbers in an
array. The reference version tries every possible start and end point, so its running time grows
with the square of the array length. For 20,000 numbers it takes about 126 milliseconds.

The first agent, the **analyst**, does not guess what is wrong. It calls its tools. One of them
times the function at several input sizes and fits a curve, and it reported that time grows like
n². With that evidence the analyst proposed two different single-pass rewrites. Two **optimizer**
agents wrote one each, in parallel. This is the version that won:

```c
int64_t kernel(const int32_t * restrict a, int n) {
    if (n <= 0)
        return 0;

    int64_t best = a[0];
    int64_t prefix = 0;
    int64_t min_prefix = 0;

    for (int i = 0; i < n; i++) {
        prefix += a[i];
        int64_t sub = prefix - min_prefix;
        if (sub > best)
            best = sub;
        if (prefix < min_prefix)
            min_prefix = prefix;
    }

    return best;
}
```

Both versions passed every check, including a formal proof that they return exactly the same
answer as the original for every array of up to four elements with values between -1000 and
1000. The faster one runs in about 0.017 milliseconds, **7,298 times faster** than the reference.
The whole search took five calls to Gemini 3.5 Flash and cost about four US cents.

Not every answer is that clean. During the benchmark run below, an optimizer agent wrote a
faster matrix multiplication that passed every random test. CBMC still rejected it. To help the compiler, the code promised that every array starts on a 32-byte
boundary, and nothing in the function's contract guarantees that. Breaking such a promise is
undefined behaviour, but on most machines it does no visible harm, so tests cannot see it until a
compiler or a caller takes it at its word. The repairer received CBMC's report,
removed the promise, kept the faster loop order, and the fixed version passed at 11 times faster.

## Results

The full suite of 16 kernels was optimized in three ways, using the same small and inexpensive
Gemini Flash-Lite models:

* **One-shot:** ask the model once, the way most "AI optimizer" demos work.
* **Best-of-4:** ask four times independently and keep the fastest answer that passes the
  verifier. This gives the model more chances, but no feedback.
* **OptiProve agent:** the full loop, with up to 3 rounds, 3 ideas per round and 2 repairs per
  idea.

Only verified code counts. If a method's answer is rejected, that kernel keeps the original code
and scores 1x.

| | one-shot | best-of-4 | OptiProve agent |
|---|---:|---:|---:|
| geomean speedup | 16.6x | 25.5x | **28.6x** |
| kernels made at least 1.1x faster | 10 | 14 | 13 |
| results also proved by CBMC | 5 | 5 | 5 |
| model calls | 16 | 64 | 290 |
| cost at paid API prices | $0.004 | $0.014 | $0.08 |
| wall time | 1 min | 11 min | 68 min |

![Speedup per kernel for the three methods, on a log scale](docs/results.png)

The agent helped most where a good result needs several steps: understanding the memory access
pattern, trying a change, and fixing what broke. It reached 16.2x on `matmul_f64` against 10.9x
for best-of-4, 13.4x on `matmul_i32` against 8.0x, 7.1x on `dot_f32` against 4.0x, and 3,713x on
`softmax_f64` against 2,464x. For the algorithmic kernels the gap is small, because even a single
answer usually finds the better algorithm. The agent did worse on one kernel. On `transpose_f32`
its best version was only 4.7% faster, just under the 5% threshold it uses to ignore timing
noise, so it kept the original, while best-of-4 found a 1.5x version. No method found a verified speedup for
`crc32_bitwise` or `rgb_to_gray`.

The verifier earned its place in every mode. The two baselines produced five different answers that
were fast but wrong: four versions of `rgb_to_gray` that fell into the rounding trap and would
have been reported as about 1.5x faster, and one `matmul_i32` that would have been reported as
4.5x faster. All five were rejected. Inside the agent, 81 of 87 candidates ended up verified, and 11 of
those passed only after the repairer fixed a failure the verifier had reported.

One honest note about models. Both baselines ran on Gemini 3.5 Flash-Lite. Partway through the
agent run, the free daily quota for that model ran out, and the fallback chain moved the remaining
198 of the agent's 290 calls to the older Gemini 3.1 Flash-Lite. The run records this, and the
numbers above are exactly what it produced. The per-kernel report with every attempt is in
[`docs/report.html`](docs/report.html); download it and open it in a browser.

## Why you cannot just trust the model

There are three common ways an "AI optimizer" goes wrong, and OptiProve is designed against each
of them.

The first is that **plausible is not the same as correct**. A rewrite can pass the obvious tests
and still fail on an empty array, on an array where every number is negative, on a length that is
not a multiple of the unroll factor, or on one rare value. The benchmark suite contains traps of
exactly this kind. In `rgb_to_gray`, for example, the natural integer rewrite of a floating-point
formula rounds a few pixels differently.

The second is that **benchmarks can be gamed**. A model can remember results in a hidden `static`
variable, special-case the input size used for timing, or quietly write into an input it was
told not to touch. Static checks and the test harness block these tricks.

The third is that **speedups are easy to fake by accident**. OptiProve always compiles the
original code with the same aggressive compiler flags as the candidate (`-O3` for the local CPU),
times the two side by side in the same process, takes the median of many runs, and makes every
benchmark wait until no verification job is running.

## How it works

```mermaid
flowchart LR
    subgraph Agents [AI agents]
        A[Analyst<br/>uses tools, plans] -->|several ideas| O[Optimizers<br/>one per idea, in parallel]
        R[Repairer]
    end
    subgraph Tools [Analyst tools]
        T1[compiler reports]
        T2[assembly]
        T3[scaling test<br/>time ~ n^k]
    end
    A <--> Tools
    O -->|new code| V
    R -->|fixed code| V
    subgraph V [Verifier, inside a locked-down container]
        G[static checks] --> C[compile]
        C --> F[compare on many inputs<br/>with memory checkers on]
        F --> P[CBMC proof]
    end
    V -->|failing input| R
    V -->|pass| B[timing against<br/>the original]
    B --> S[(best verified<br/>version)]
    S -->|next round| A
```

Each round begins with the **analyst**. It looks at the current best code with real tools: the
compiler's own report on which loops it managed to vectorize, the machine code it produced, and
the scaling test described above. When it has seen enough, it submits a plan with a few distinct
ideas, such as "replace the quadratic scan with a single pass" or "swap the loops so memory is
read in order".

The **optimizers** then turn each idea into a complete new version of the function. They work in
parallel, one idea each, and answer in a fixed JSON format so their output can be read reliably.

Every new version goes to the **verifier**, which is plain code, not a model. It works like a
ladder, and a candidate must clear each rung before it reaches the next:

1. **Static checks** reject code that tries to cheat or escape: mutable hidden state, timers,
   random numbers, memory allocation, inline assembly, threads, and file or network access.
2. **Compilation** with strict warnings turned into errors catches changed signatures and
   missing declarations.
3. **Differential testing** runs the original and the candidate on the same inputs and compares
   the results. The inputs include random data and the awkward cases: empty arrays, single
   elements, minimum and maximum values, sorted and reversed data, and lengths that leave a
   remainder after unrolling. This step runs with AddressSanitizer and UBSan switched on. These
   are compiler modes that stop the program the moment it reads outside an array, overflows a
   signed integer, or does anything else the C standard leaves undefined.
4. **A bounded proof with [CBMC](https://www.cprover.org/cbmc/).** CBMC is a model checker. It
   turns both functions into one large logical formula and asks a solver whether *any* input up
   to a given size can make them disagree. If the answer is no, the two versions are proved
   equal for every one of those inputs, not just the ones we happened to try.

When a candidate fails, the verifier does not just say "wrong". It produces a concrete
counterexample: the input, the position where the outputs differ, the expected value and the
value the candidate returned, or the sanitizer's report. The **repairer** agent receives the
rejected code together with that evidence and tries to fix it, a few times at most.

Versions that pass are timed against the original, and the fastest one becomes the starting
point for the next round. Each new round also sees what earlier attempts tried and why they
failed, so the agents do not repeat the same mistake. The search stops when a round brings no
real improvement or when the spending limit is reached.

Before anything is reported, the winning version faces one last test on fresh random inputs that
the search never saw. If it fails there, OptiProve throws it away and keeps the original code.

The design rule behind all of this is simple: **deterministic code owns control flow and
correctness, and the language model only fills the creative slots.** A model that is confident
but wrong cannot win.

## What "verified" means

OptiProve reports one of two levels for every result.

**fuzz+proof** means the version passed the full differential tests with sanitizers *and* CBMC
proved it equal to the original for every input in range at each listed size. This is a bounded
proof. It covers all arrays of length 0 to 4, for example, not arrays of every length.

**fuzz** means the version passed the differential tests with sanitizers but was not proved.
This is used for floating-point code, where reordering additions changes the last few bits, so
results are compared within a tolerance written in the kernel's contract.

A version that fails any check is never reported as a speedup.

## What makes it agentic

OptiProve uses the patterns that real agent systems are built from, each for a concrete reason.
The analyst is a **tool-using agent**: it decides which measurements to take through Gemini
function calling and ends its turn by calling `submit_plan`. The analyst and optimizers form a
**planner and executor** pair. The repairer closes a **self-correction loop** driven by evidence
rather than by the model judging its own work. Rounds give the search **memory**, since each one
builds on the best verified result and the history of failed ideas. **Guardrails** sit on every
side: static checks, a sandbox with no network, and the final test on unseen inputs.

Around the agents there is the plumbing a production system needs. Every model call is metered
in tokens and dollars against a hard budget. Busy models hand requests to backup models
automatically. Every response can be cached and replayed, so a run can be reproduced exactly.
Every plan, tool call, verdict and timing is written to a trace file. And the verifier itself is
available as an **MCP server**, so other coding agents can use it to check their own work.

## The benchmark suite

The suite has 16 small C functions, or kernels, in `bench/kernels/`. Each one is a reference
`kernel.c` and a `spec.toml` contract that gives its signature, the allowed value ranges, any
preconditions (for example, "this array is sorted"), how outputs are compared, and the input
sizes for testing, proving and timing.

| kind of opportunity | kernels |
|---|---|
| a better algorithm (quadratic to linear) | `prefix_sum_quadratic`, `max_subarray`, `softmax_f64`, `lower_bound_batch` |
| memory and cache behaviour | `matmul_i32`, `matmul_f64`, `transpose_f32`, `jacobi2d_f64` |
| vectorization and dependency chains | `histogram_u8`, `conv1d_i16`, `dot_f32`, `rgb_to_gray` |
| bit tricks and cheaper arithmetic | `popcount_sum`, `crc32_bitwise`, `gcd_pairs`, `poly_eval_f64` |

To add your own kernel, copy any folder in `bench/kernels/` and edit the two files.

## Trying it yourself

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, and a Gemini API key. After
cloning the repository:

```bash
uv venv && uv pip install -e ".[dev,mcp]"
docker build -t optiprove-sandbox -f docker/Dockerfile .   # gcc 14 and CBMC 6.6
cp .env.example .env                                       # add your GEMINI_API_KEY
.venv/bin/optiprove doctor                                 # checks the toolchain and key
.venv/bin/optiprove optimize max_subarray --budget 0.25
```

The last command runs the whole agent loop on one kernel, prints each step as it happens, and
saves every candidate and trace under `runs/`. Other useful commands:

```bash
optiprove verify  max_subarray my_version.c      # run only the verifier; exit code 0 or 1
optiprove bench   max_subarray my_version.c      # time a version against the original
optiprove eval --mode agent                       # the whole suite (also: oneshot, bestofk)
optiprove eval --mode agent --no-cbmc --no-tools  # the same, with parts switched off
optiprove report runs/<run> ...                   # an HTML report from one or more runs
optiprove mcp                                     # serve the verifier as MCP tools
```

### Using the verifier from other agents

`optiprove mcp` serves four tools over stdio: `list_kernels`, `get_kernel`, `verify_candidate`
and `benchmark_candidate`. Add it to Claude Code, Cursor or Gemini CLI and those agents can check
their own edits with exactly the same rules:

```json
{ "mcpServers": { "optiprove": { "command": "/path/to/optiprove/.venv/bin/optiprove",
                                   "args": ["mcp"], "cwd": "/path/to/optiprove" } } }
```

## Engineering notes

Code written by a model is untrusted, so it is compiled and run inside a long-lived container
with no network, 2 GB of memory, one CPU, a process limit, no Linux capabilities, a non-root user,
and a hard kill on timeout. The run directory is the only thing mounted into it.

Cost and reliability are handled in the model layer. Tokens, including thinking tokens, are
counted for every call and priced per model, and a run stops cleanly at its `--budget`. The
models to fall back on are listed in `OPTIPROVE_FALLBACK_MODELS`; if one keeps returning
overload errors or times out, the request moves to the next, and every response records which
model answered. Responses are cached by a hash of the full request, so re-running an experiment
costs nothing, and `--replay` refuses to call the API at all.

The test suite runs without an API key. It covers the verifier on hand-written failure cases (the
all-negative bug, the rounding trap, hidden state, writes to a read-only input, signed overflow,
an infinite loop, an out-of-bounds read, and a rare-input bug that random testing misses but CBMC
catches) and runs the full agent loop end to end with a scripted fake model.

One small toolchain detail: on some early macOS 27 compilers AddressSanitizer hangs, so the local
runner checks whether it works and falls back to UBSan alone. The Docker sandbox always has both.

## Limitations

CBMC proofs are bounded to small input sizes and are used only for exact integer kernels.
Floating-point kernels are tested within a tolerance, not proved. Timings depend on the machine,
and on macOS the sandbox runs inside a virtual machine, so speedups are always measured against
the original on the same machine and in the same process. Finally, the generated code is
single-threaded portable C by design, with no SIMD intrinsics and no OpenMP. The results show
better algorithms and code the compiler can optimize well, not hand-written vector code.

## Project layout

```
src/optiprove/
  spec.py          kernel contract (spec.toml)
  harness.py       generates the test, timing and proof harnesses in C
  guards.py        static anti-cheating checks
  verify.py        the verification ladder and the benchmark
  sandbox.py       local and Docker runners
  profile.py       the analyst's tools
  llm.py           Gemini client, metering, fallback, record/replay cache, scripted fake
  agents.py        analyst, optimizer and repairer
  orchestrator.py  the search loop, final test and tracing
  evaluate.py      agent against one-shot and best-of-k baselines
  report.py        HTML report
  mcp_server.py    MCP tools
bench/kernels/     16 kernels (reference + contract)
tests/             verifier, sandbox and agent-loop tests
```

## License

MIT
