import pytest

from swarm.core.schemas import EvalStatus
from swarm.core.tasks import load_all_tasks
from swarm.sandbox.ray_pool import DriverConfig, EvalPool, EvalRequest

pytestmark = pytest.mark.ray
GOOD = "import torch\ndef kernel(x):\n    return torch.softmax(x, dim=-1)\n"


def test_pool_parallel_order_and_isolation():
    t = {x.id: x for x in load_all_tasks()}
    reqs = [
        EvalRequest(task=t["kernel-fused-softmax"], payload=GOOD),
        EvalRequest(task=t["kernel-fused-softmax"], payload="import os\ndef kernel(x): return x"),
        EvalRequest(task=t["kernel-fused-softmax"], payload="import torch\ndef kernel(x): return torch.exp(x)"),
        EvalRequest(task=t["swe-clamp-high"], payload="garbage"),
    ]
    pool = EvalPool(DriverConfig(kind="local", use_gpu=False), num_actors=2)
    try:
        res = pool.evaluate_many(reqs, batch_timeout_s=240)
    finally:
        pool.shutdown()
    assert [r.status for r in res] == [
        EvalStatus.OK,
        EvalStatus.REJECTED,
        EvalStatus.WRONG_ANSWER,
        EvalStatus.COMPILE_ERROR,
    ]
