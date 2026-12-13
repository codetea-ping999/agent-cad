"""Complete-bicycle tests: skeleton, mating rules, BOM and the assembled bike.
The full interference sweep (~3 min) runs in scripts.make_bike; here a build plus the
cheap rules."""
import math
import pytest
from build123d import Location
from agent_cad.bike.geometry import FrameGeometry, solve
from agent_cad.bike.core import Component, Bom, Port, mate, MateError
from agent_cad.bike import checks


def test_skeleton_default_size():
    k = solve()
    r = k.report()
    assert 140 < r["head_tube_len"] < 160
    assert 50 < r["trail"] < 65
    assert 970 < r["wheelbase"] < 1000
    # stack / reach are what was asked for
    assert math.isclose(k.head_top.Z, 555.0) and math.isclose(k.head_top.X, 383.0)
    # both axles at the BB-drop height
    assert math.isclose(k.front_axle.Z, 70.0, abs_tol=1e-9) and math.isclose(k.rear_axle.Z, 70.0)
    assert math.isclose(math.hypot(k.rear_axle.X, k.rear_axle.Z), 410.0)


def test_skeleton_rejects_impossible_head_tube():
    with pytest.raises(ValueError):
        solve(FrameGeometry(stack=470.0, fork_a2c=400.0))


def test_mate_checks_interface_standard():
    from build123d import Box
    a = Component("a", Box(1, 1, 1), Bom("", "a", True), {"p": Port(Location(), "axle_12x100", 100.0)})
    b = Component("b", Box(1, 1, 1), Bom("", "b", True), {"p": Port(Location((5, 0, 0)), "axle_12x142", 142.0)})
    with pytest.raises(MateError):
        mate(a, "p", b, "p")
    b.ports["p"] = Port(Location((5, 0, 0)), "axle_12x100", 100.0)
    mate(a, "p", b, "p")
    assert a.loc.position.X == pytest.approx(5.0)


def test_joined_pairs():
    assert checks.joined("front_spoke_03", "front_spoke_07")
    assert not checks.joined("front_spoke_03", "rear_spoke_07")
    assert checks.joined("chain_010", "cog_17")
    assert not checks.joined("front_tyre", "fork")


@pytest.fixture(scope="module")
def bike():
    from agent_cad.bike.assembly import build_bike
    return build_bike()


def test_bike_builds_valid(bike):
    assert len(bike.components) > 200
    bad = [c.name for c in bike.components if not c.shape.is_valid]
    assert not bad
    assert 7.5 < bike.mass_g() / 1000 < 10.0


def test_bike_bom(bike):
    rows = bike.bom()
    nums = {r["number"] for r in rows}
    for n in ("AC-2100", "AC-2200", "AC-1001", "AC-1002", "AC-1301", "AC-2401", "AC-2501", "AC-2701"):
        assert n in nums
    spokes = [r for r in rows if r["name"].startswith("スポーク")]
    assert sum(r["qty"] for r in spokes) == 48
    rims = [r for r in rows if r["number"] == "AC-2401"][0]
    assert rims["qty"] == 2


def test_bike_fit_rules(bike):
    f = {c["rule"]: c for c in checks.fit_checks(bike)}
    assert f["drive.chain_pitch"]["pass"] and f["drive.chain_pitch"]["links"] % 2 == 0
    assert f["fit.seatpost_insertion"]["pass"]
    assert f["geometry.trail"]["pass"]


def test_bike_key_clearances(bike):
    placed = {c.name: c.placed() for c in bike.components}
    assert checks.distance(placed["rear_tyre"], placed["frame"]) >= 4.0
    assert checks.distance(placed["front_tyre"], placed["fork"]) >= 4.0
    assert checks.distance(placed["rear_rotor"], placed["frame"]) >= 2.0
    assert checks.common_volume(placed["fork"], placed["frame"]) <= 0.5
