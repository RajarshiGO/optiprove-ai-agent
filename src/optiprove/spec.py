"""Kernel specifications.

A kernel lives in a folder with two files:

* ``kernel.c``  - the slow, obviously-correct reference implementation of ``kernel``.
* ``spec.toml`` - the signature, how to generate inputs, and how to compare outputs.

The spec is the *contract*. The verifier only accepts a candidate whose observable
behaviour (return value + every output array) matches the reference on the inputs the
spec allows.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ArgKind = Literal["in", "out", "inout", "size", "scalar"]
CompareMode = Literal["exact", "approx"]

INT_TYPES = {
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "int32_t",
    "uint32_t",
    "int64_t",
    "uint64_t",
    "int",
    "unsigned",
    "char",
    "long",
}
FLOAT_TYPES = {"float", "double"}


@dataclass(frozen=True)
class Arg:
    name: str
    kind: ArgKind
    type: str  # element type for arrays, value type for scalars
    length: str | None = None  # C expression in ``n`` (arrays only)
    lo: float | None = None  # value range used by the input generator
    hi: float | None = None
    value: str | None = None  # fixed value for ``scalar`` args (C expression in n)
    sorted: bool = False  # precondition: input array is sorted ascending

    @property
    def is_array(self) -> bool:
        return self.kind in ("in", "out", "inout")

    @property
    def is_float(self) -> bool:
        return self.type in FLOAT_TYPES

    def c_param(self) -> str:
        if self.kind == "in":
            return f"const {self.type} *{self.name}"
        if self.kind in ("out", "inout"):
            return f"{self.type} *{self.name}"
        return f"{self.type} {self.name}"


@dataclass(frozen=True)
class KernelSpec:
    name: str
    description: str
    returns: str  # "void" or a scalar type
    args: tuple[Arg, ...]
    fuzz_sizes: tuple[int, ...]
    bench_size: int
    cbmc_sizes: tuple[int, ...]
    compare: CompareMode = "exact"
    rtol: float = 1e-9
    atol: float = 1e-9
    fuzz_trials: int = 20
    tags: tuple[str, ...] = field(default_factory=tuple)
    reference: str = ""  # source of kernel.c
    path: Path | None = None

    # ---- derived helpers -------------------------------------------------
    @property
    def prototype(self) -> str:
        params = ", ".join(a.c_param() for a in self.args)
        return f"{self.returns} kernel({params})"

    @property
    def is_float(self) -> bool:
        return self.returns in FLOAT_TYPES or any(a.is_float for a in self.args if a.is_array)

    @property
    def cbmc_applicable(self) -> bool:
        """CBMC equivalence is exact, so it only makes sense for exact (integer) kernels."""
        return self.compare == "exact" and bool(self.cbmc_sizes)

    def max_len(self, n: int) -> int:
        """Largest array length at size n (used to pick CBMC's unwind bound)."""
        lens = [
            int(eval(a.length, {"__builtins__": {}}, {"n": n}))  # noqa: S307 - spec-owned
            for a in self.args
            if a.is_array
        ]
        return max(lens, default=0)

    def outputs(self) -> list[Arg]:
        return [a for a in self.args if a.kind in ("out", "inout")]


def _arg(d: dict) -> Arg:
    rng = d.get("range")
    return Arg(
        name=d["name"],
        kind=d["kind"],
        type=d["type"],
        length=d.get("len"),
        lo=rng[0] if rng else None,
        hi=rng[1] if rng else None,
        value=str(d["value"]) if "value" in d else None,
        sorted=bool(d.get("sorted", False)),
    )


def load_spec(folder: str | Path) -> KernelSpec:
    folder = Path(folder)
    raw = tomllib.loads((folder / "spec.toml").read_text())
    cmp = raw.get("compare", {})
    sizes = raw["sizes"]
    spec = KernelSpec(
        name=raw["name"],
        description=raw.get("description", "").strip(),
        returns=raw.get("returns", "void"),
        args=tuple(_arg(a) for a in raw["args"]),
        fuzz_sizes=tuple(sizes["fuzz"]),
        bench_size=int(sizes["bench"]),
        cbmc_sizes=tuple(sizes.get("cbmc", [])),
        compare=cmp.get("mode", "exact"),
        rtol=float(cmp.get("rtol", 1e-9)),
        atol=float(cmp.get("atol", 1e-9)),
        fuzz_trials=int(raw.get("fuzz_trials", 20)),
        tags=tuple(raw.get("tags", [])),
        reference=(folder / "kernel.c").read_text(),
        path=folder,
    )
    _validate(spec)
    return spec


def _validate(spec: KernelSpec) -> None:
    names = [a.name for a in spec.args]
    if len(set(names)) != len(names):
        raise ValueError(f"{spec.name}: duplicate argument names")
    if sum(a.kind == "size" for a in spec.args) > 1:
        raise ValueError(f"{spec.name}: at most one 'size' argument (named n) is supported")
    for a in spec.args:
        if a.is_array and not a.length:
            raise ValueError(f"{spec.name}: array {a.name} needs len")
        if a.kind == "scalar" and a.value is None and a.lo is None:
            raise ValueError(f"{spec.name}: scalar {a.name} needs value or range")
    if spec.compare == "exact" and spec.is_float:
        raise ValueError(f"{spec.name}: float kernels must use compare.mode = 'approx'")


def load_suite(root: str | Path, only: list[str] | None = None) -> list[KernelSpec]:
    root = Path(root)
    specs = [load_spec(p.parent) for p in sorted(root.glob("*/spec.toml"))]
    if only:
        specs = [s for s in specs if s.name in only]
    return specs
