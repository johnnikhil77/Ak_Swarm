"""Start the telemetry dashboard (FastAPI + WebSocket). Binds to localhost: it exposes model output and code.

python scripts/launch_dashboard.py --db telemetry.db --port 8080
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # this repo wins over any other editable install of `swarm`

import argparse

import uvicorn

from swarm.telemetry.api import create_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="telemetry.db")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    uvicorn.run(create_app(a.db), host=a.host, port=a.port, log_level="info")
