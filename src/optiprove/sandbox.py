"""Where untrusted, LLM-written C code is compiled and executed.

Two backends share one interface:

* ``LocalRunner``  - runs on the host with timeouts. Fast for development.
* ``DockerRunner`` - one long-lived container per run, started with no network, a memory
  cap, a pids cap and dropped capabilities. The run directory is the only mount. This is
  the default for benchmarks and the only backend that ships CBMC.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

DOCKER_IMAGE = "optiprove-sandbox:latest"


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class Runner:
    name = "base"
    cc = "cc"
    has_cbmc = False
    sanitizers = "address,undefined"

    def run(self, cmd: list[str], cwd: Path, timeout: float = 60) -> RunResult:  # pragma: no cover
        raise NotImplementedError

    def native_flags(self) -> list[str]:
        return []

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _run(cmd: list[str], cwd: Path | None, timeout: float) -> RunResult:
    try:
        p = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, errors="replace"
        )
        return RunResult(p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return RunResult(-1, out, f"timeout after {timeout}s", timed_out=True)


class LocalRunner(Runner):
    name = "local"

    def __init__(self, cc: str | None = None):
        self.cc = cc or shutil.which("clang") or shutil.which("gcc") or "cc"
        self.has_cbmc = shutil.which("cbmc") is not None and shutil.which("goto-cc") is not None
        self.sanitizers = _probe_sanitizers(self.cc)

    def run(self, cmd: list[str], cwd: Path, timeout: float = 60) -> RunResult:
        return _run(cmd, cwd, timeout)

    def native_flags(self) -> list[str]:
        m = platform.machine().lower()
        return ["-mcpu=native"] if m in ("arm64", "aarch64") else ["-march=native"]


_SAN_CACHE: dict[str, str] = {}


def _probe_sanitizers(cc: str) -> str:
    """Some host toolchains ship a broken ASan runtime (e.g. it hangs at start-up on early
    macOS 27 builds). Probe once with an empty program and fall back to UBSan only."""
    if cc in _SAN_CACHE:
        return _SAN_CACHE[cc]
    import tempfile

    result = "undefined"
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "p.c", Path(d) / "p"
        src.write_text("int main(void){return 0;}\n")
        if (
            _run([cc, "-fsanitize=address,undefined", str(src), "-o", str(exe)], None, 60).ok
            and _run([str(exe)], None, 5).ok
        ):
            result = "address,undefined"
    _SAN_CACHE[cc] = result
    return result


def _same_user() -> list[str]:
    """On Linux, bind mounts keep host ownership, and pytest's temp dirs are mode 0700. Run as
    the host user so the container can write there. Docker Desktop (macOS) maps this itself."""
    if sys.platform != "linux":
        return []
    return ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]


class DockerRunner(Runner):
    """Executes commands inside a locked-down container. Paths under ``root`` map to /work."""

    name = "docker"
    cc = "gcc"
    has_cbmc = True

    def __init__(self, root: Path, image: str = DOCKER_IMAGE, memory: str = "2g", cpus: str = "1"):
        self.root = Path(root).resolve()
        self.image = image
        self.container = f"optiprove-{uuid.uuid4().hex[:10]}"
        r = _run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self.container,
                "--network",
                "none",
                "--memory",
                memory,
                "--cpus",
                cpus,
                "--pids-limit",
                "256",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                # ASan needs ptrace-free personality changes on some kernels; keep default seccomp.
                *_same_user(),
                "-v",
                f"{self.root}:/work",
                "-w",
                "/work",
                image,
                "sleep",
                "infinity",
            ],
            None,
            120,
        )
        if not r.ok:
            raise RuntimeError(f"could not start sandbox container: {r.stderr.strip()}")

    def _map(self, p: Path) -> str:
        rel = Path(p).resolve().relative_to(self.root)
        return str(Path("/work") / rel)

    def run(self, cmd: list[str], cwd: Path, timeout: float = 60) -> RunResult:
        # `timeout` inside the container kills the process tree even if docker exec hangs.
        inner = ["timeout", "-s", "KILL", str(int(timeout))] + cmd
        r = _run(
            ["docker", "exec", "-w", self._map(cwd), self.container] + inner, None, timeout + 15
        )
        if r.returncode in (124, 137) and not r.timed_out:
            r.timed_out = True
        return r

    def native_flags(self) -> list[str]:
        return (
            ["-mcpu=native"]
            if platform.machine().lower() in ("arm64", "aarch64")
            else ["-march=native"]
        )

    def close(self) -> None:
        _run(["docker", "rm", "-f", self.container], None, 30)


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    return _run(["docker", "image", "inspect", DOCKER_IMAGE], None, 20).ok


def make_runner(kind: str, root: Path) -> Runner:
    if kind == "docker":
        return DockerRunner(root)
    if kind == "local":
        return LocalRunner()
    if kind == "auto":
        return DockerRunner(root) if docker_available() else LocalRunner()
    raise ValueError(f"unknown sandbox {kind!r}")
