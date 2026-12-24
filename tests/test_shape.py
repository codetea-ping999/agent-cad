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


def test_ergonomic_bar_keeps_the_hood_where_it_was():
    old, new = hb.HandlebarParams(width=400), rider.road_bar(400.0)
    grip, y = rider.hood_offset(new)
    assert grip == pytest.approx((76.8, 15.8), abs=2.0) and y == pytest.approx(200.0, abs=2.0)    # the frame was fitted to this
    segs = hb.path(new)
    assert -segs[-1].end()[0][2] == pytest.approx(125.0, abs=1e-3)          # drop
    assert segs[-1].t0[2] < 0 and segs[-1].t0[0] < 0                        # ends fall to the rear
    assert hb.path(old)[-1].t0[2] == pytest.approx(0.0, abs=1e-9)           # AC-1301 unchanged


def test_released_stem_and_frame_reach_are_kept():
    g = config_for().design.geometry
    assert g.stem_length == 90.0 and g.reach == pytest.approx(383.2, abs=1.0)
    assert g.stack == pytest.approx(526.9, abs=2.0)


def test_hoods_toe_in():
    segs = hb.path(rider.road_bar(400.0), 1)
    t = Vector(*[s for s in segs if s.name == "B2"][0].point(rider.LEVER_S)[1])
    assert t.Y < 0                                                          # +Y half points inward
