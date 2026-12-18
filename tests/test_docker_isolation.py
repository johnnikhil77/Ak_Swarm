"""Enforcement checks for the DockerDriver hardening flags, run in real containers.

Each test runs a small probe script inside the `akswarm-sandbox` image through `DockerDriver` and checks that a
configured control is actually in effect for code in the container: the kernel-visible setting (mount options,
cgroup limits, capability sets) and the behaviour it should cause (a failed write, a refused exec, an OOM kill).

These are probes of configured limits, not container-escape attempts. Passing them says nothing about kernel,
runtime or seccomp vulnerabilities. They run in CI (`docker-sandbox` job, marker `docker`) and are skipped when the
image is not built.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from swarm.sandbox.isolation import DockerDriver, RawRun, RunSpec

pytestmark = pytest.mark.docker

IMAGE = "akswarm-sandbox"


@pytest.fixture(scope="module")
def driver() -> DockerDriver:
    d = DockerDriver(IMAGE)
    if not d.available():
        pytest.skip(f"image {IMAGE} not built (docker build -f docker/Dockerfile.sandbox -t {IMAGE} .)")
    return d


def probe(driver: DockerDriver, workdir: Path, code: str, **spec: object) -> RawRun:
    (workdir / "probe.py").write_text(textwrap.dedent(code), encoding="utf-8")
    timeout = spec.pop("timeout_s", 120)
    return driver.run(RunSpec(command=["python", "probe.py"], workdir=str(workdir), timeout_s=timeout, **spec))  # type: ignore[arg-type]


def result(raw: RawRun) -> dict[str, object]:
    """The probe's last stdout line, parsed as JSON."""
    assert not raw.timed_out, raw
    lines = [ln for ln in raw.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"no probe output; exit={raw.exit_code} stderr={raw.stderr[-2000:]}"
    out = json.loads(lines[-1])
    assert isinstance(out, dict)
    return out


MOUNTS = """
def mount_opts(target):
    for line in open("/proc/mounts"):
        dev, mnt, fstype, opts, *_ = line.split()
        if mnt == target:
            return fstype, opts.split(",")
    return None, []
"""


def test_runs_as_unprivileged_user_with_no_capabilities(driver: DockerDriver, tmp_path: Path) -> None:
    out = result(
        probe(
            driver,
            tmp_path,
            """
        import json, os
        status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
        print(json.dumps({
            "uid": os.getuid(), "gid": os.getgid(), "euid": os.geteuid(),
            "cap_eff": status["CapEff"].strip(), "cap_prm": status["CapPrm"].strip(),
            "cap_bnd": status["CapBnd"].strip(), "no_new_privs": status["NoNewPrivs"].strip(),
        }))
    """,
        )
    )
    assert (out["uid"], out["gid"], out["euid"]) == (65534, 65534, 65534)
    assert int(str(out["cap_eff"]), 16) == 0 and int(str(out["cap_prm"]), 16) == 0
    assert int(str(out["cap_bnd"]), 16) == 0  # --cap-drop ALL empties the bounding set too
    assert out["no_new_privs"] == "1"  # --security-opt no-new-privileges


def test_no_network_access(driver: DockerDriver, tmp_path: Path) -> None:
    out = result(
        probe(
            driver,
            tmp_path,
            """
        import json, os, socket
        def attempt(fn):
            try:
                fn()
                return "ok"
            except OSError as e:
                return type(e).__name__
        tcp = attempt(lambda: socket.create_connection(("1.1.1.1", 53), timeout=3).close())
        dns = attempt(lambda: socket.getaddrinfo("example.com", 443))
        print(json.dumps({"tcp": tcp, "dns": dns, "ifaces": sorted(os.listdir("/sys/class/net"))}))
    """,
        )
    )
    assert out["tcp"] != "ok" and out["dns"] != "ok"
    assert out["ifaces"] == ["lo"]  # --network none: loopback only


def test_root_and_workdir_are_read_only(driver: DockerDriver, tmp_path: Path) -> None:
    out = result(
        probe(
            driver,
            tmp_path,
            MOUNTS
            + """
import errno, json
def write(path):
    try:
        with open(path, "w") as f:
            f.write("x")
        return "ok"
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e.errno))
print(json.dumps({
    "root_opts": mount_opts("/")[1], "work_opts": mount_opts("/work")[1],
    "writes": {p: write(p) for p in ["/work/x", "/usr/x", "/etc/x", "/x", "/tmp/x"]},
}))
""",
        )
    )
    assert "ro" in out["root_opts"] and "ro" in out["work_opts"]  # type: ignore[operator]
    writes = out["writes"]
    assert isinstance(writes, dict)
    assert writes["/tmp/x"] == "ok"
    assert all(v != "ok" for k, v in writes.items() if k != "/tmp/x"), writes
    assert writes["/work/x"] == "EROFS" and writes["/x"] == "EROFS", writes


def test_tmp_is_noexec_nosuid_and_size_capped(driver: DockerDriver, tmp_path: Path) -> None:
    out = result(
        probe(
            driver,
            tmp_path,
            MOUNTS
            + """
import errno, json, os, subprocess
script = "/tmp/run.sh"
with open(script, "w") as f:
    f.write("#!/bin/sh\\necho EXECUTED\\n")
os.chmod(script, 0o755)
try:
    ran = subprocess.run([script], capture_output=True, text=True, timeout=10).stdout.strip()
except OSError as e:
    ran = errno.errorcode.get(e.errno, str(e.errno))
written, err = 0, None
chunk = b"\\1" * (16 << 20)
try:
    with open("/tmp/fill", "wb") as f:
        while written < (700 << 20):
            f.write(chunk)
            f.flush()
            written += len(chunk)
except OSError as e:
    err = errno.errorcode.get(e.errno, str(e.errno))
os.remove("/tmp/fill")
print(json.dumps({"tmp_opts": mount_opts("/tmp")[1], "exec": ran, "fill_mb": written >> 20, "fill_err": err}))
""",
        )
    )
    assert {"noexec", "nosuid"} <= set(out["tmp_opts"])  # type: ignore[arg-type]
    assert out["exec"] == "EACCES"
    assert out["fill_err"] == "ENOSPC" and int(str(out["fill_mb"])) <= 512


def test_cgroup_limits_match_the_run_spec(driver: DockerDriver, tmp_path: Path) -> None:
    raw = probe(
        driver,
        tmp_path,
        """
        import json, os
        def read(name):
            p = os.path.join("/sys/fs/cgroup", name)
            return open(p).read().strip() if os.path.exists(p) else None
        print(json.dumps({"memory": read("memory.max"), "swap": read("memory.swap.max"),
                          "cpu": read("cpu.max"), "pids": read("pids.max")}))
    """,
        memory_mb=256,
        cpus=1.5,
    )
    out = result(raw)
    if out["memory"] is None:
        pytest.skip("host is not on cgroup v2")
    assert out["memory"] == str(256 << 20)
    assert out["swap"] in ("0", None)  # --memory-swap == --memory: no swap
    quota, period = str(out["cpu"]).split()
    assert int(quota) / int(period) == pytest.approx(1.5)
    assert out["pids"] == "256"


def test_memory_limit_is_enforced(driver: DockerDriver, tmp_path: Path) -> None:
    raw = probe(
        driver,
        tmp_path,
        """
        import sys
        held = []
        for i in range(1, 33):
            held.append(b"\\1" * (32 << 20))           # committed, non-zero pages
            print(f"ALLOC {i * 32}", flush=True)
        print("ALLOCATED ALL", flush=True)
    """,
        memory_mb=256,
        timeout_s=120,
    )
    assert not raw.timed_out
    assert "ALLOCATED ALL" not in raw.stdout
    allocated = [int(ln.split()[1]) for ln in raw.stdout.splitlines() if ln.startswith("ALLOC ")]
    assert max(allocated, default=0) <= 256
    assert raw.exit_code != 0  # OOM kill (137) or MemoryError (1)


def test_pid_limit_is_enforced(driver: DockerDriver, tmp_path: Path) -> None:
    out = result(
        probe(
            driver,
            tmp_path,
            """
        import json, subprocess
        procs, err = [], None
        try:
            for _ in range(400):
                procs.append(subprocess.Popen(["sleep", "60"]))
        except OSError as e:
            err = type(e).__name__
        started = len(procs)
        for p in procs:
            p.kill()
        for p in procs:
            p.wait()
        print(json.dumps({"started": started, "err": err}))
    """,
            timeout_s=120,
        )
    )
    assert out["err"] is not None
    assert int(str(out["started"])) < 256  # --pids-limit 256 (the probe itself uses some)


def test_host_environment_does_not_leak(driver: DockerDriver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AKSWARM_HOST_SECRET", "must-not-reach-the-container")
    out = result(
        probe(
            driver,
            tmp_path,
            """
        import json, os
        print(json.dumps({"env": sorted(os.environ)}))
    """,
            env={"OMP_NUM_THREADS": "1"},
        )
    )
    env = out["env"]
    assert isinstance(env, list)
    assert "AKSWARM_HOST_SECRET" not in env
    assert not [k for k in env if k.startswith(("GITHUB_", "RUNNER_", "ACTIONS_"))]
    assert "OMP_NUM_THREADS" in env  # only RunSpec.env is passed through


def test_timeout_kills_the_container(driver: DockerDriver, tmp_path: Path) -> None:
    raw = probe(
        driver,
        tmp_path,
        """
        print("STARTED", flush=True)
        while True:
            pass
    """,
        timeout_s=5,
    )
    assert raw.timed_out and raw.exit_code is None and "STARTED" in raw.stdout
    left = subprocess.run(
        ["docker", "ps", "-q", "--filter", f"ancestor={IMAGE}"], capture_output=True, text=True, timeout=30
    ).stdout.split()
    assert left == []
