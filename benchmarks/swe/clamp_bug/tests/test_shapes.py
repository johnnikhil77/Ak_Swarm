import pytest
from geom import clamp, rect_area


def test_clamp_inside():
    assert clamp(5, 0, 10) == 5


def test_clamp_low():
    assert clamp(-1, 0, 10) == 0


def test_clamp_high():
    assert clamp(11, 0, 10) == 10


def test_clamp_invalid_bounds():
    with pytest.raises(ValueError):
        clamp(1, 5, 0)


def test_area():
    assert rect_area(2, 3) == 6
    with pytest.raises(ValueError):
        rect_area(-1, 3)
