"""Pluggable isolation drivers. `DockerDriver` is the security boundary; `LocalDriver` is dev-only.

A Firecracker microVM driver is intentionally NOT shipped: it needs KVM, a guest kernel/rootfs and a
guest agent, none of which can be implemented or verified honestly here. Implement `IsolationDriver`
to add one.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field


class _Msg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunSpec(_Msg):
    command: list[str] = Field(min_length=1)
    workdir: str                          # host directory; mounted read-only at /work for Docker
    timeout_s: float = Field(gt=0, le=3600)
    memory_mb: int = Field(default=2048, ge=64)
    cpus: float = Field(default=2.0, gt=0)
    gpus: bool = False
    network: bool = False
    env: dict[str, str] = Field(default_factory=dict)


class RawRun(_Msg):
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    truncated: bool = False


class IsolationDriver(ABC):
    name: str
    is_security_boundary: bool

    @abstractmethod
    def run(self, spec: RunSpec) -> RawRun: ...

    @abstractmethod
    def available(self) -> bool: ...


class _Capture:
    """Reads a pipe into memory up to `cap` bytes, discarding (but draining) the rest."""

    def __init__(self, stream, cap: int) -> None:  # type: ignore[no-untyped-def]
        self.buf = bytearray()
        self.total = 0
        self.cap = cap
        self.t = threading.Thread(target=self._pump, args=(stream,), daemon=True)
        self.t.start()

    def _pump(self, stream) -> None:  # type: ignore[no-untyped-def]
        for chunk in iter(lambda: stream.read(65536), b""):
            self.total += len(chunk)
            room = self.cap - len(self.buf)
            if room > 0:
                self.buf += chunk[:room]

    def result(self) -> tuple[str, bool]:
        self.t.join(timeout=5)
        return self.buf.decode("utf-8", errors="replace"), self.total > self.cap


def _execute(argv: list[str], env: dict[str, str] | None, cwd: str | None, timeout_s: float,
             cap: int, on_timeout: Callable[[subprocess.Popen[bytes]], None]) -> RawRun:
    kwargs: dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    start = time.perf_counter()
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **kwargs)  # type: ignore[call-overload]
    out, err = _Capture(proc.stdout, cap), _Capture(proc.stderr, cap)
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        on_timeout(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    o, t1 = out.result()
    e, t2 = err.result()
    return RawRun(exit_code=None if timed_out else proc.returncode, stdout=o, stderr=e,
                  timed_out=timed_out, duration_s=time.perf_counter() - start, truncated=t1 or t2)


_ENV_WHITELIST = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
                  "LOCALAPPDATA", "APPDATA", "COMSPEC", "PATHEXT", "VIRTUAL_ENV", "LANG", "LC_ALL")


class LocalDriver(IsolationDriver):
    """Host subprocess with timeout, process-tree kill, output caps and a scrubbed environment.
    NO filesystem/network/memory isolation: only for trusted dev work and tests."""

    name = "local"
    is_security_boundary = False

    def __init__(self, max_output_bytes: int = 1 << 20) -> None:
        self.cap = max_output_bytes

    def available(self) -> bool:
        return True

    @staticmethod
    def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def run(self, spec: RunSpec) -> RawRun:
        env = {k: v for k, v in os.environ.items() if k in _ENV_WHITELIST}
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", **spec.env})
        argv = [sys.executable if spec.command[0] == "python" else spec.command[0], *spec.command[1:]]
        return _execute(argv, env, spec.workdir, spec.timeout_s, self.cap, self._kill_tree)


class DockerDriver(IsolationDriver):
    name = "docker"
    is_security_boundary = True

    def __init__(self, image: str = "akswarm-sandbox", docker_bin: list[str] | None = None,
                 max_output_bytes: int = 1 << 20) -> None:
        self.image, self.docker = image, docker_bin or ["docker"]
        self.cap = max_output_bytes

    def available(self) -> bool:
        if shutil.which(self.docker[0]) is None and len(self.docker) == 1:
            return False
        r = subprocess.run([*self.docker, "image", "inspect", self.image], capture_output=True, timeout=30)
        return r.returncode == 0

    def build_command(self, spec: RunSpec, name: str) -> list[str]:
        cmd = [
            *self.docker, "run", "--rm", "--name", name,
            "--network", "bridge" if spec.network else "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "--memory", f"{spec.memory_mb}m", "--memory-swap", f"{spec.memory_mb}m",
            "--cpus", str(spec.cpus), "--pids-limit", "256",
            # exec is required on /tmp for JIT compilers (Triton, torch.compile) on GPU runs only
            "--tmpfs", f"/tmp:rw,nosuid,size=512m{'' if spec.gpus else ',noexec'}",
            "-v", f"{spec.workdir}:/work:ro", "-w", "/work",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
        ]
        if spec.gpus:
            cmd += ["--gpus", "all"]
        for k, v in spec.env.items():
            cmd += ["-e", f"{k}={v}"]
        return [*cmd, self.image, *spec.command]

    def run(self, spec: RunSpec) -> RawRun:
        name = f"akswarm-{uuid.uuid4().hex[:16]}"

        def kill(proc: subprocess.Popen[bytes]) -> None:
            subprocess.run([*self.docker, "kill", name], capture_output=True, timeout=30)
            proc.kill()

        return _execute(self.build_command(spec, name), None, None, spec.timeout_s, self.cap, kill)
