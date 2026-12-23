"""Shape rules: what the first full redesign got wrong must fail, what it is now must pass."""
from types import SimpleNamespace as NS
import pytest
from build123d import Align, Cylinder, Plane, Vector
from agent_cad.bike import rider, shape
from agent_cad.bike.assembly import build_bike, config_for
from agent_cad.parts import handlebar as hb


@pytest.fixture(scope="module")
def bike():
    return build_bike(config_for())


def test_shape_rules_pass(bike):
    bad = [r for r in shape.checks(bike) if not r["pass"]]
    assert not bad, bad


def test_through_finds_a_tube_sticking_out():
    k = NS(s=Vector(0, 0, 1))
    al = (Align.CENTER, Align.CENTER, Align.MIN)
    post = Cylinder(15.9, 100, align=(Align.CENTER,) * 3)
    stay = lambda end: Plane(origin=(-80, 11, 0), z_dir=(1, 0, 0)) * Cylinder(6, 80 + end, align=al)
    at = Vector(0, 0, 0)
    assert shape.through(post + stay(0), k, 31.8, at, +1) < 1.0
    assert shape.through(post + stay(20), k, 31.8, at, +1) > 100.0


def test_round_bar_keeps_the_hood_where_it_was():
    old, new = hb.HandlebarParams(width=400), rider.road_bar(width=400)
    (a, ya), (b, yb) = rider.hood_offset(old), rider.hood_offset(new)
    assert a == pytest.approx(b, abs=1e-6) and ya == pytest.approx(yb, abs=1e-6)
    segs = hb.path(new)
    assert -segs[-1].end()[0][2] == pytest.approx(125.0, abs=1e-6)          # drop
    assert segs[-1].t0[2] < 0 and segs[-1].t0[0] < 0                       # ends fall to the rear
    assert hb.path(old)[-1].t0[2] == pytest.approx(0.0, abs=1e-9)          # AC-1301 unchanged
