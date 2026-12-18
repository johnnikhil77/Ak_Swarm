"""Stand-in for the docker CLI: `run ... python -I -` executes stdin locally; `kill` logs."""

import os
import subprocess
import sys

cmd = sys.argv[1]
if cmd == "kill":
    with open(os.environ["FAKE_DOCKER_LOG"], "a") as f:
        f.write(sys.argv[2] + "\n")
    sys.exit(0)
code = sys.stdin.read()
sys.exit(subprocess.run([sys.executable, "-I", "-c", code]).returncode)
