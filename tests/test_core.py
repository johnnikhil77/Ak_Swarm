import io
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from akswarm.config import SandboxConfig, SwarmConfig
from akswarm.hardware import HardwareUnavailableError, detect_hardware, resolve_device
from akswarm.observability import configure_logging, get_logger, metrics, span
from akswarm.sandbox.docker import DockerSandbox
from akswarm.swarm import make_code_scorer
from akswarm.types import ExecutionRequest

STUB = str(Path(__file__).with_name("fake_docker.py"))


def test_config_defaults_and_validation(tmp_path):
    assert SwarmConfig().sandbox.network is False
    with pytest.raises(ValidationError):
        SandboxConfig(image="bad image; rm -rf /")
    with pytest.raises(ValidationError):
        SwarmConfig.model_validate({"nope": 1})
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"search": {"best_of_n": 3}}))
    assert SwarmConfig.from_file(p).search.best_of_n == 3


def test_request_validation():
    with pytest.raises(ValidationError):
        ExecutionRequest(code="")
    with pytest.raises(ValidationError):
        ExecutionRequest(code="x", timeout_s=0)


def test_hardware():
    info = detect_hardware()
    assert resolve_device("cpu").type == "cpu"
    if not info.cuda_available:
        assert resolve_device("auto").type == "cpu"
        with pytest.raises(HardwareUnavailableError):
            resolve_device("cuda")


def test_logging_and_metrics():
    buf = io.StringIO()
    configure_logging("INFO", buf)
    metrics.reset()
    with span("unit", get_logger("t"), k=1):
        pass
    with pytest.raises(RuntimeError), span("bad", get_logger("t")):
        raise RuntimeError("boom")
    lines = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert lines[0]["event"] == "unit.done" and lines[0]["k"] == 1
    assert lines[1]["event"] == "bad.failed" and lines[1]["level"] == "ERROR"
    snap = metrics.snapshot()
    assert snap["summaries"]["span.unit.duration_s"]["count"] == 1
    assert snap["counters"]["span.bad.errors"] == 1


def test_docker_command_hardening():
    cmd = DockerSandbox().build_command("n")
    s = " ".join(cmd)
    for flag in [
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "no-new-privileges",
        "--pids-limit",
        "--memory 256m",
        "--user 65534:65534",
        "--rm",
    ]:
        assert flag in s
    assert cmd[-3:] == ["python", "-I", "-"]
    assert "bridge" in " ".join(DockerSandbox(SandboxConfig(network=True)).build_command("n"))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(tmp_path / "kills.log"))
    return DockerSandbox(SandboxConfig(docker_bin=[sys.executable, STUB], max_output_bytes=2048))


def test_runner_logic_with_stubbed_docker(sandbox):
    r = sandbox.run(ExecutionRequest(code="print('hi')"))
    assert r.ok and r.stdout.strip() == "hi"
    r = sandbox.run(ExecutionRequest(code="import sys; sys.exit(3)"))
    assert r.exit_code == 3 and not r.ok
    r = sandbox.run(ExecutionRequest(code="print('x'*5000)"))
    assert r.truncated and len(r.stdout) == 2048


def test_timeout_kills_container(sandbox, tmp_path):
    r = sandbox.run(ExecutionRequest(code="import time; time.sleep(4)", timeout_s=1))
    assert r.timed_out and r.exit_code is None and not r.ok
    assert (tmp_path / "kills.log").read_text().strip().startswith("akswarm-")


def test_code_scorer(sandbox):
    score = make_code_scorer(sandbox, "assert f(2) == 4")
    assert score("def f(x): return x*2") == 1.0
    assert score("def f(x): return x+3") == 0.0


@pytest.mark.docker
def test_real_docker_isolation():
    import subprocess

    sb = DockerSandbox()
    have = subprocess.run(["docker", "image", "inspect", sb.config.image], capture_output=True).returncode == 0
    if not have:
        pytest.skip(f"image {sb.config.image} not present locally")
    r = sb.run(
        ExecutionRequest(
            code="import socket\ntry:\n socket.create_connection(('1.1.1.1',53),2)\n print('NET')\nexcept OSError: print('NONET')",
            timeout_s=30,
        )
    )
    assert r.stdout.strip() == "NONET"
