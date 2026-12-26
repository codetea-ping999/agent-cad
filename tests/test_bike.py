"""Complete-bicycle tests: skeleton, mating rules, BOM and the assembled bike.
The full interference sweep (~3 min) runs in scripts.make_bike; here a build plus the
cheap rules."""
import math
import pytest
from build123d import Location, Vector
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
    for n in ("AC-2100", "AC-2200", "AC-1001", "AC-1002", "AC-1303", "AC-2401", "AC-2501", "AC-2701"):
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


def test_flat_mounts_take_bought_brakes(bike):
    """Threads and holes where SRAM's frame-fit drawing puts them: fork 70 mm apart, 23.5 mm from the axle, face
    11 mm behind it; stay 34 mm apart, 36.5 mm from the axle, face 16 mm above it. The first design had 25 mm."""
    import numpy as np
    from build123d import GeomType
    b = bike.cfg.std.brake
    for part, port, (face, first), pitch, r in (("fork", "front_axle", (11.0, 23.5), 70.0, 2.1),
                                                 ("frame", "rear_axle", (16.0, 36.5), 34.0, 3.6)):
        c = bike[part]
        m = c.ports["flat_mount_front" if part == "fork" else "flat_mount_rear"].loc
        ax, x, z = c.ports[port].loc.position, m.x_axis.direction, m.z_axis.direction
        assert (m.position - ax).dot(z) == pytest.approx(face, abs=0.01)
        # the shape is mirrored to right-hand drive (y -> -y); the ports keep the build side
        s = set()
        for f in c.shape.faces().filter_by(GeomType.CYLINDER):
            d = f.axis_of_rotation
            if d is not None and f.radius and abs(f.radius - r) < 0.01 and abs(abs(d.direction.dot(z)) - 1) < 1e-3:
                p = d.position
                a = (Vector(p.X, ax.Y, p.Z) - ax).dot(x)
                if 0 < a < 120:
                    s.add(round(a * 2) / 2)
                    assert abs(p.Y) == pytest.approx(abs(m.position.Y), abs=0.9)
        assert max(s) - min(s) == pytest.approx(pitch, abs=0.5) and min(s) == pytest.approx(first, abs=0.5), (part, s)
    assert (b.fm_pitch_front, b.fm_pitch_rear) == (70.0, 34.0)


def test_brake_hoses_have_room(bike):
    bad = [c for c in checks.hose_checks(bike) + checks.fit_checks(bike) if not c["pass"]]
    assert not bad, bad


def test_joined_parts_really_fit(bike):
    """Every part hangs on the bike by contact, and joined parts do not run into each other."""
    r = checks.joints(bike)
    assert not r["floating"], r["floating"]
    assert not r["overlap"], r["overlap"]


def test_joint_check_catches_the_first_designs_faults():
    """The gaps the earlier check could not see: a loose seat post and a ring that touches nothing."""
    from types import SimpleNamespace
    from build123d import Cylinder, Pos, Align
    def part(n, s):
        return Component(n, s, Bom("", n, True))
    seat_tube = Cylinder(16, 100) - Cylinder(14.7, 100)
    ok = SimpleNamespace(components=[part("frame", seat_tube), part("seatpost", Cylinder(14.65, 100))])
    loose = SimpleNamespace(components=[part("frame", seat_tube), part("seatpost", Cylinder(13.6, 100))])
    tight = SimpleNamespace(components=[part("frame", seat_tube), part("seatpost", Cylinder(15.2, 100))])
    assert checks.joints(ok)["pass"]
    assert checks.joints(loose)["floating"] == ["seatpost"]
    assert checks.joints(tight)["overlap"]


def test_gap_equals_distance_within_reach():
    from build123d import Box, Pos, Cylinder
    a, b = Box(100, 10, 10), Pos(30, 12, 3) * Cylinder(3, 20)
    assert checks.gap(a, b, 15.0) == pytest.approx(checks.distance(a, b), abs=1e-6)
    assert checks.gap(a, Pos(0, 200, 0) * b, 15.0) == math.inf


# ------------------------------------------------------------------------------ made parts
def test_rim_and_wheel_sums():
    from agent_cad.bike import wheels as W
    from agent_cad.bike.standards import ROAD_DISC as S
    from build123d import GeomType
    r = W.rim(S.wheel, S.wheel.spokes, 3.0)
    holes = [f for f in r.faces() if f.geom_type == GeomType.CYLINDER and f.radius < 4]
    assert len(holes) >= S.wheel.spokes + 2                 # 24 nipples, the valve through both walls
    assert r.volume * 2.7e-3 < 600
    for h in (W.FRONT_HUB, W.REAR_HUB):
        assert W.rim_checks(S.wheel, h)["pass"]
    # the offset bed evens out the tension: rear, against a centred bed
    from dataclasses import replace
    assert W.spoke_tension(S.wheel, W.REAR_HUB)["ratio"] > W.spoke_tension(S.wheel, replace(W.REAR_HUB, rim_offset=0.0))["ratio"] + 0.1
    assert W.rotor_checks(160)["pass"] and W.rotor_checks(140, share=0.35)["pass"]


def test_rings_reach_the_spider_bolts():
    from agent_cad.bike.drivetrain import chainring
    from build123d import Pos, Cylinder
    for n in (50, 34):
        ring = chainring(n)
        for a in (45, 135, 225, 315):
            q = Pos(55 * math.cos(math.radians(a)), 55 * math.sin(math.radians(a)), 0) * (Cylinder(6.5, 1) - Cylinder(5.2, 1))
            assert checks.common_volume(ring, q) > 0.99 * q.volume


def test_bom_mass_adds_up(bike):
    assert sum(r["mass_g"] for r in bike.bom()) == pytest.approx(bike.mass_g(), abs=5.0)


def test_seatpost_strength():
    from agent_cad.bike import fittings, strength
    r = strength.seatpost(fittings.seatpost(27.2, 250.0, 20.0), 27.2, 170.0, fittings.trough_x(20.0), 250.0, h=5.0)
    assert r["pass"]


# ------------------------------------------------------------------------------ rider / ergonomics
from agent_cad.bike.rider import Rider, solve_fit, design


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
    # Hamley's 109 % is a rule of thumb: within 2.5 % (the pelvis now tilts as measured, Muyor 2022)
    assert abs(cc["this_saddle_to_pedal"] - cc["Hamley_1.09xinseam_saddle_to_pedal"]) < 0.025 * cc["Hamley_1.09xinseam_saddle_to_pedal"]
    assert 94.9 <= cc["Holliday_saddle_to_pedal_pct_leg(97.1±2.2)"] <= 99.3


def test_small_rider_gets_650b():
    # the old fixed-geometry solver needed 650B for the smallest rider
    d = design(Rider.aist("female", 5), proportional=False)
    assert d.std.wheel.bsd == 584.0 and any("650B" in n for n in d.notes)


def test_size_proportional_design():
    """Makers' practice: 700C on every size, trail kept by head angle + offset, reach on the
    makers' stack-reach line and the rider fitted with the stem (benchmark.py)."""
    from agent_cad.bike.benchmark import reach_at_stack
    out = {}
    for sex, pct in (("male", 5), ("male", 50), ("male", 95), ("female", 50)):
        d = design(Rider.aist(sex, pct))
        g = d.geometry
        assert d.std.wheel.bsd == 622.0, (sex, pct, d.notes)
        r = d.std.wheel.tyre_od / 2
        a = math.radians(g.head_angle)
        assert abs((r * math.cos(a) - g.fork_offset) / math.sin(a) - 57.0) < 2.5
        out[(sex, pct)] = g
    for k in (("male", 5), ("male", 50), ("male", 95)):
        assert abs(out[k].reach - reach_at_stack(out[k].stack)[0]) < 10.0, k
    assert out[("male", 5)].head_angle < out[("male", 50)].head_angle < out[("male", 95)].head_angle
    assert out[("male", 5)].stem_length < out[("male", 50)].stem_length < out[("male", 95)].stem_length


def test_ergonomics_on_built_bike(bike):
    res = checks.run(bike, geometry_only=True)
    er = {r["rule"]: r for r in res["ergonomics"]["rules"]}
    assert res["ergonomics"]["pass"], [r for r in er.values() if not r["pass"]]
    assert er["ergo.knee_bdc"]["value"] == pytest.approx(30.0, abs=0.5)
    assert er["ergo.torso"]["value"] == pytest.approx(50.0, abs=0.5)
    assert abs(er["ergo.kops"]["value"]) < 1.0
    assert res["pass"]


# ------------------------------------------------------------------ handedness, postures, anatomy
def test_drivetrain_on_riders_right(bike):
    """X forward, Z up: the rider's right is -Y. Chain and cranks right, disc rotors left."""
    def ys(key):
        return [c.placed().bounding_box().center().Y for c in bike.components if key in c.name]
    assert ys("chainring_") and max(ys("chainring_")) < 0
    assert max(ys("crank_right")) < 0 < min(ys("crank_left"))
    assert max(ys("pedal_right")) < 0 < min(ys("pedal_left"))
    assert ys("rotor") and min(ys("rotor")) > 0
    assert bike.hand_points["hoods"]["right"][0].Y < 0


from agent_cad.bike import posture as posture3d


def test_postures_order_and_range_of_motion(bike):
    r, t = bike.cfg.rider, bike.cfg.design.fit.targets
    rules, poses = posture3d.rules(bike, r, t)
    assert all(x["pass"] for x in rules), [x for x in rules if not x["pass"]]
    tor = {n: p.angles["torso_deg"] for n, p in poses.items()}
    assert tor["aero"] < tor["drops"] < tor["hoods"] < tor["tops"]
    assert poses["hoods"].angles["torso_deg"] == pytest.approx(50.0, abs=1.0)
    assert poses["aero"].angles["forearm_slope_deg"] < 15.0
    for p in poses.values():
        assert p.joints["knee_right"].Y < 0 < p.joints["knee_left"].Y
        assert p.angles["hip_flex_max_deg"] <= posture3d.ROM["hip_flex"]


def test_anatomy_layers(bike):
    from agent_cad.bike import anatomy
    r = bike.cfg.rider
    pose = posture3d.solve(bike, r, bike.cfg.design.fit.targets, "hoods")
    parts = anatomy.Anatomy(pose, r).build()
    n = {L: sum(len(s.solids()) for _, s, _ in items) for L, items in parts.items()}
    assert n["skeleton"] >= 150 and n["muscle"] >= 50 and n["skin"] >= 15
    for items in parts.values():
        for name, s, _ in items:
            assert s.is_valid, name
    # the sit bones are on the saddle: ischial tuberosities at the sit point, +-0.034 x stature apart
    from build123d import Vector
    pel = [s for nm, s, _ in parts["skeleton"] if nm == "pelvis"][0]
    sit = pose.joints["sit"]
    for side in (-1, 1):
        p = Vector(sit.X, side * 0.034 * r.stature, sit.Z)
        assert min(sld.distance_to(p) for sld in pel.solids()) < 10.0
    # the skin layer's volume matches the rider's mass (whole-body density 1.06 g/cm3) within 20 %
    v = anatomy.check_volume(pose, r)
    assert v["mass_from_volume_kg"] == pytest.approx(r.mass_kg, rel=0.20), v


def test_spine_follows_cycling_data(bike):
    """On the bike the lumbar spine flexes (lordosis -27 -> kyphotic) and the pelvis tilts
    forward (Muyor et al. 2022); the head sits ahead of the shoulders."""
    r, t = bike.cfg.rider, bike.cfg.design.fit.targets
    p = posture3d.solve(bike, r, t, "hoods")
    a = p.angles
    assert 0.0 < a["lumbar_curve_deg"] < 35.0
    assert 25.0 < a["thoracic_curve_deg"] <= 38.0
    assert 5.0 < a["pelvis_tilt_deg"] < 20.0
    assert p.joints["head_c"].X > p.joints["shoulder_c"].X
    assert len(p.spine) == 24


def test_levels_lower_the_torso():
    from agent_cad.bike.rider import FitTargets, Rider, design
    r = Rider.aist("male", 50)
    tor = {lv: design(r, FitTargets.for_level(lv)).fit.targets.torso for lv in ("hobby", "amateur", "pro")}
    d = {lv: design(r, FitTargets.for_level(lv)) for lv in ("hobby", "amateur", "pro")}
    drop = {lv: d[lv].fit.report()["saddle_to_hood_drop"] for lv in d}
    assert drop["hobby"] < drop["amateur"] < drop["pro"], drop
    assert all(x.std.wheel.bsd == 622.0 for x in d.values())
    assert tor["hobby"] == 50.0


def test_tube_set_scales_with_size():
    """Cannondale-style proportional tube set: large frames grow for stiffness, small frames
    are held near the reference by the size-independent ISO loads."""
    from agent_cad.bike.assembly import config_for
    from agent_cad.bike.frame import FrameParams
    ref = FrameParams()
    od = {k: config_for(Rider.aist(*k)).frame for k in (("male", 5), ("male", 50), ("male", 95))}
    assert od[("male", 50)].dt_od == pytest.approx(ref.dt_od, abs=0.2)
    assert od[("male", 5)].dt_od < od[("male", 50)].dt_od < od[("male", 95)].dt_od
    assert od[("male", 5)].dt_od > 0.95 * ref.dt_od          # strength floor


def test_loads_hands_braking_sight(bike):
    """Hand load, braking pitch-over and sight line (aero-position coaching checks)."""
    from agent_cad.bike import posture, loads
    from agent_cad.bike.rider import FitTargets
    r = bike.cfg.rider
    poses = {nm: posture.solve(bike, r, FitTargets(), nm) for nm in ("hoods", "drops", "aero")}
    segs = loads.segments(poses["hoods"], r)
    assert abs(sum(m for _, m, _ in segs) - r.mass_kg) < 0.05 * r.mass_kg    # de Leva fractions ~100 %
    h = {nm: loads.hand_load(p, r) for nm, p in poses.items()}
    assert 10 < h["hoods"]["hands_pct_bw"] < 30
    assert h["aero"]["hip_torque_Nm"] > h["hoods"]["hip_torque_Nm"]           # lower trunk -> more torque
    b = loads.braking(bike, poses["hoods"], r)
    assert 55 < b["rear_static_pct"] < 65                                     # road bikes ~40/60
    assert 0.5 < b["lift_decel_g"] < 0.8 and b["limited_by"] == "pitch-over"
    s = loads.sight(bike, poses["aero"])
    assert s["upgaze_need_deg"]["horizon"] >= s["upgaze_need_deg"]["road_10m"]
    assert s["margin_deg"]["horizon_vs_helmet"] > 0
    a = poses["hoods"].angles                                                  # wrist seen from above
    assert abs(a["wrist_ext_deg"]) < 15 and abs(a["hood_yaw_neutral_deg"] - a["wrist_ext_deg"]) < 1e-9


def test_standing_pose_and_rocking(bike):
    """Dancing: hips off the saddle meet the knee and balance conditions; the bike's rocking
    is mirror-symmetric over a revolution; wider hands need less push-pull to hold it."""
    from agent_cad.bike import dancing
    from agent_cad.bike.rider import FitTargets
    r, t = bike.cfg.rider, FitTargets()
    L = bike.skeleton.std.drive.crank_l
    cyc = {}
    for hands in ("tops", "drops"):
        p = dancing.solve(bike, r, t, hands)
        a = p.angles
        assert abs(a["knee_bdc_deg"] - dancing.KNEE_MIN_STAND) < 0.5
        assert abs(a["rider_com_x_mm"] - L / 2) < 1.0
        assert a["sit_forward_mm"] > 50 and a["sit_rise_mm"] > 0
        c = dancing.cycle(bike, r, t, p, hands)
        rows = {q["crank_deg"]: q for q in c["rows"]}
        assert rows[0.0]["lean_deg"] > 0 and rows[0.0]["lean_deg"] == pytest.approx(-rows[180.0]["lean_deg"], abs=0.2)
        assert abs(rows[90.0]["lean_deg"]) < 0.1
        assert rows[0.0]["right_pedal_N"] > r.mass_kg * 9.81 * 0.9        # peak pedal force ~ body weight or more
        cyc[hands] = rows[0.0]["upright_hand_force_N"]
    assert cyc["drops"] < cyc["tops"]


def test_hood_inward_angle_straightens_wrist():
    from agent_cad.bike import fittings
    from build123d import Vector
    t0, _ = fittings._hood_axes(Vector(1, 0, -0.1), side=1)
    t4, up = fittings._hood_axes(Vector(1, 0, -0.1), side=1, yaw_deg=4.0)
    assert t4.Y < 0 and abs(t0.Y) < 1e-9                 # nose turned toward the centre (+Y side -> -Y)
    assert abs(math.degrees(math.acos(min(1.0, t0.dot(t4)))) - 4.0) < 1e-6
    assert abs(t4.dot(up)) < 1e-9
