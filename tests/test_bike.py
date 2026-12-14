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
    """The bike designed around the AIST 2003 male 50th-percentile rider."""
    from agent_cad.bike.assembly import build_bike, config_for
    return build_bike(config_for())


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
    assert checks.distance(placed["brake_blade_right"], placed["handlebar"]) >= 10.0


# ------------------------------------------------------------------------------ rider / ergonomics
from agent_cad.bike.rider import Rider, FitTargets, solve_fit, design


def test_rider_scaling_keeps_proportions():
    m50, m95 = Rider.aist("male", 50), Rider.aist("male", 95)
    assert m50.stature == 1695.0 and m95.stature == 1792.6
    assert m95.crotch_h / m95.stature == pytest.approx(m50.crotch_h / m50.stature)
    assert 380 < m50.thigh < 400 and 480 < m50.torso < 520


def test_fit_hits_targets_and_literature():
    f = solve_fit(Rider.aist("male", 50))
    rep = f.report()
    assert f.crank == 165.0 and f.bar_width == 400.0           # 20 % of leg / shoulder breadth
    # saddle-to-pedal vs Hamley (109 % inseam) and Holliday & Swart (97.1 +- 2.2 % of leg)
    cc = rep["cross_check"]
    assert abs(cc["this_saddle_to_pedal"] - cc["Hamley_1.09xinseam_saddle_to_pedal"]) < 15
    assert 94.9 <= cc["Holliday_saddle_to_pedal_pct_leg(97.1±2.2)"] <= 99.3


def test_small_rider_gets_650b():
    d = design(Rider.aist("female", 50))
    assert d.std.wheel.bsd == 584.0 and any("650B" in n for n in d.notes)


def test_ergonomics_on_built_bike(bike):
    res = checks.run(bike, geometry_only=True)
    er = {r["rule"]: r for r in res["ergonomics"]["rules"]}
    assert res["ergonomics"]["pass"], [r for r in er.values() if not r["pass"]]
    assert er["ergo.knee_bdc"]["value"] == pytest.approx(30.0, abs=0.5)
    assert er["ergo.torso"]["value"] == pytest.approx(45.0, abs=0.5)
    assert abs(er["ergo.kops"]["value"]) < 1.0
    assert res["pass"]
