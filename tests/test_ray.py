import pytest

from akswarm.config import RayConfig
from akswarm.distributed.ray_runtime import RayPool
from akswarm.search.best_of_n import best_of_n

pytestmark = pytest.mark.ray


def test_ray_map_order_and_best_of_n():
    with RayPool(RayConfig(num_cpus=2)) as pool:
        assert pool.map(lambda x: x * x, range(6)) == [0, 1, 4, 9, 16, 25]
        r = best_of_n(lambda i: i, lambda c: -abs(c - 3), 6, map_fn=pool.map)
        assert r.best.item == 3
        with pytest.raises(Exception, match="boom"):
            pool.map(lambda x: (_ for _ in ()).throw(ValueError("boom")), [1])


def test_map_requires_init():
    with pytest.raises(RuntimeError):
        RayPool().map(abs, [1])
