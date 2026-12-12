"""Run untrusted Python in a locked-down, throwaway Docker container.

Code goes in over stdin (no bind mounts). Container flags: no network (default), read-only
rootfs with a small noexec tmpfs, all capabilities dropped, no-new-privileges, non-root user,
memory/CPU/PID limits. On timeout the named container is force-killed.
"""

from __future__ import annotations

import logging
import subprocess
import time
import uuid

from akswarm.config import SandboxConfig
from akswarm.observability import get_logger, log_event, metrics
from akswarm.types import ExecutionRequest, ExecutionResult

_log = get_logger("sandbox")


class DockerSandbox:
    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def build_command(self, name: str) -> list[str]:
        c = self.config
        return [
            *c.docker_bin, "run", "--rm", "-i", "--name", name,
            "--network", "bridge" if c.network else "none",
            "--memory", f"{c.memory_mb}m", "--memory-swap", f"{c.memory_mb}m",
            "--cpus", str(c.cpus), "--pids-limit", str(c.pids_limit),
            "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            c.image, "python", "-I", "-",
        ]  # fmt: skip

    def _kill(self, name: str) -> None:
        try:
            subprocess.run([*self.config.docker_bin, "kill", name], capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as exc:
            log_event(_log, "sandbox.kill_failed", logging.WARNING, container=name, error=repr(exc))

    def _clip(self, data: bytes) -> tuple[str, bool]:
        limit = self.config.max_output_bytes
        return data[:limit].decode("utf-8", errors="replace"), len(data) > limit

    def run(self, request: ExecutionRequest) -> ExecutionResult:
        name = f"akswarm-{uuid.uuid4().hex[:16]}"
        stdin = request.code + ("\n" if not request.code.endswith("\n") else "")
        start = time.perf_counter()
        proc = subprocess.Popen(
            self.build_command(name),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip
        timed_out = False
        try:
            out, err = proc.communicate(stdin.encode(), timeout=request.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill(name)
            proc.kill()
            out, err = proc.communicate()
        dur = time.perf_counter() - start
        o, t1 = self._clip(out)
        e, t2 = self._clip(err)
        result = ExecutionResult(
            stdout=o, stderr=e, exit_code=None if timed_out else proc.returncode,
            timed_out=timed_out, duration_s=dur, truncated=t1 or t2,
        )  # fmt: skip
        metrics.inc("sandbox.runs")
        metrics.inc("sandbox.timeouts" if timed_out else "sandbox.completed")
        metrics.observe("sandbox.duration_s", dur)
        log_event(_log, "sandbox.run", container=name, exit_code=result.exit_code,
                  timed_out=timed_out, duration_s=round(dur, 4))  # fmt: skip
        return result
