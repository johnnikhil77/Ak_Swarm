"""Pluggable isolation drivers. `DockerDriver` is the security boundary; `LocalDriver` is dev-only.

A Firecracker microVM driver is intentionally NOT shipped: it needs KVM, a guest kernel/rootfs and a
guest agent, none of which can be implemented or verified honestly here. Implement `IsolationDriver`
to add one.
"""

from __future__ import annotations

import os
import shutil
import signal
import stat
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
    workdir: str  # host directory; mounted read-only at /work for Docker
    timeout_s: float = Field(gt=0, le=3600)
    memory_mb: int = Field(default=2048, ge=64)
    cpus: float = Field(default=2.0, gt=0)
    gpus: bool = False
    network: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    # Two-phase deadline. `timeout_s` applies until `phase_marker` first appears on stdout; from then on the
    # process gets max(timeout_s, phase_factor x time-to-marker) more, capped at MAX_PHASE_S. A trusted
    # harness prints the marker once its own setup is done, so the budget for the untrusted part scales with
    # how fast this host is right now, and a timeout before the marker is the host's fault, not the code's.
    phase_marker: str | None = Field(default=None, min_length=8)
    phase_factor: float = Field(default=4.0, gt=0, le=100)


class RawRun(_Msg):
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    truncated: bool = False
    phase_s: float | None = None  # seconds from start until `phase_marker` appeared, if it did


class IsolationDriver(ABC):
    name: str
    is_security_boundary: bool

    @abstractmethod
    def run(self, spec: RunSpec) -> RawRun: ...

    @abstractmethod
    def available(self) -> bool: ...


MAX_PHASE_S = 3600.0


class _Capture:
    """Reads a pipe into memory up to `cap` bytes, discarding (but draining) the rest. Records when
    `marker` first appears (perf_counter seconds), checked as chunks arrive."""

    def __init__(self, stream, cap: int, marker: bytes | None = None) -> None:  # type: ignore[no-untyped-def]
        self.buf = bytearray()
        self.total = 0
        self.cap = cap
        self.marker = marker
        self.marker_at: float | None = None
        self.t = threading.Thread(target=self._pump, args=(stream,), daemon=True)
        self.t.start()

    def _pump(self, stream) -> None:  # type: ignore[no-untyped-def]
        for chunk in iter(lambda: stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536), b""):
            self.total += len(chunk)
            room = self.cap - len(self.buf)
            if room > 0:
                old = len(self.buf)
                self.buf += chunk[:room]
                if self.marker is not None and self.marker_at is None:
                    if self.buf.find(self.marker, max(0, old - len(self.marker))) >= 0:
                        self.marker_at = time.perf_counter()

    def result(self) -> tuple[str, bool]:
        self.t.join(timeout=5)
        return self.buf.decode("utf-8", errors="replace"), self.total > self.cap


def _execute(
    argv: list[str],
    env: dict[str, str] | None,
    cwd: str | None,
    spec: RunSpec,
    cap: int,
    on_timeout: Callable[[subprocess.Popen[bytes]], None],
) -> RawRun:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":  # sys.platform, not os.name: mypy narrows only on sys.platform
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    start = time.perf_counter()
    proc = subprocess.Popen(
        argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs
    )  # type: ignore[call-overload]
    marker = spec.phase_marker.encode() if spec.phase_marker else None
    out, err = _Capture(proc.stdout, cap, marker), _Capture(proc.stderr, cap)
    deadline, extended, timed_out = start + spec.timeout_s, False, False
    while True:
        if not extended and out.marker_at is not None:
            extended = True
            budget = min(max(spec.timeout_s, spec.phase_factor * (out.marker_at - start)), MAX_PHASE_S)
            deadline = out.marker_at + budget
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            timed_out = True
            break
        try:
            proc.wait(timeout=min(remaining, 0.25) if marker is not None and not extended else remaining)
            break
        except subprocess.TimeoutExpired:
            continue
    if timed_out:
        on_timeout(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    o, t1 = out.result()
    e, t2 = err.result()
    return RawRun(
        exit_code=None if timed_out else proc.returncode,
        stdout=o,
        stderr=e,
        timed_out=timed_out,
        duration_s=time.perf_counter() - start,
        truncated=t1 or t2,
        phase_s=None if out.marker_at is None else out.marker_at - start,
    )


_ENV_WHITELIST = (
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "COMSPEC",
    "PATHEXT",
    "VIRTUAL_ENV",
    "LANG",
    "LC_ALL",
)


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
        return _execute(argv, env, spec.workdir, spec, self.cap, self._kill_tree)


_DIR_READ = stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
_FILE_READ = stat.S_IRGRP | stat.S_IROTH


def grant_container_read(root: str) -> None:
    """Let the container's fixed unprivileged user (65534) read a bind-mounted workdir. A kernel run mounts its
    tempfile staging dir, which POSIX creates 0700 for the host user, so uid 65534 could not even enter /work
    and the harness died at start-up with no result (seen on Linux CI; Docker Desktop on Windows does not apply
    host permissions to bind mounts). Only adds read (files) and read+traverse (dirs) for group and others; never
    removes a bit and never grants write: the mount is read-only anyway. The staged files (harness, task module,
    candidate source) are then readable by other host users while the evaluation runs."""

    def add(path: str, bits: int) -> None:
        mode = stat.S_IMODE(os.stat(path).st_mode)
        if mode | bits != mode:
            os.chmod(path, mode | bits)

    add(root, _DIR_READ)
    for d, dirs, files in os.walk(root):
        for x in dirs:
            add(os.path.join(d, x), _DIR_READ)
        for x in files:
            add(os.path.join(d, x), _FILE_READ)


class DockerDriver(IsolationDriver):
    name = "docker"
    is_security_boundary = True

    def __init__(
        self, image: str = "akswarm-sandbox", docker_bin: list[str] | None = None, max_output_bytes: int = 1 << 20
    ) -> None:
        self.image, self.docker = image, docker_bin or ["docker"]
        self.cap = max_output_bytes

    def available(self) -> bool:
        if shutil.which(self.docker[0]) is None and len(self.docker) == 1:
            return False
        r = subprocess.run([*self.docker, "image", "inspect", self.image], capture_output=True, timeout=30)
        return r.returncode == 0

    def build_command(self, spec: RunSpec, name: str) -> list[str]:
        cmd = [
            *self.docker,
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "bridge" if spec.network else "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--memory",
            f"{spec.memory_mb}m",
            "--memory-swap",
            f"{spec.memory_mb}m",
            "--cpus",
            str(spec.cpus),
            "--pids-limit",
            "256",
            # exec is required on /tmp for JIT compilers (Triton, torch.compile) on GPU runs only
            "--tmpfs",
            f"/tmp:rw,nosuid,size=512m{'' if spec.gpus else ',noexec'}",
            "-v",
            f"{spec.workdir}:/work:ro",
            "-w",
            "/work",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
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

        if spec.workdir:
            grant_container_read(spec.workdir)
        return _execute(self.build_command(spec, name), None, None, spec, self.cap, kill)
