"""The complete bicycle: every part placed by mating ports on the skeleton.

    bike = build_bike()                 # default size M road disc bike
    bike.bom(), bike.mass_g()
    write(bike, "out/bike")             # STEP AP242 assembly, BOM (CSV/JSON), renders

The stem is the released part (AC-1001/1002, case stem90_6061). The drop bar is AC-1303: the
AC-1303 ergonomic family (rider.road_bar), built by agent_cad.parts.handlebar.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field, replace
from build123d import Location, Vector, Rot, Pos, Plane
from .core import Assembly, Component, Bom, Port, compatible, MateError
from .geometry import FrameGeometry, solve
from .rider import HOOD_GRIP_UP, LEVER_S, road_bar
from .standards import ROAD_DISC
from . import frame as frame_mod, fork as fork_mod, headset, wheels, drivetrain as dt, fittings
from ..parts import stem as stem_mod, handlebar as hb_mod
from ..parts.stem import StemParams
from ..parts.handlebar import HandlebarParams


@dataclass
class BikeConfig:
    geometry: FrameGeometry = field(default_factory=FrameGeometry)
    frame: frame_mod.FrameParams = field(default_factory=frame_mod.FrameParams)
    fork: fork_mod.ForkParams = field(default_factory=fork_mod.ForkParams)
    stem: StemParams = field(default_factory=StemParams)            # = released case stem90_6061 (AC-1001)
    bar: HandlebarParams = field(default_factory=road_bar)      # AC-1303: ergonomic bar
    drive: dt.DriveState = field(default_factory=dt.DriveState)
    steer_deg: float = 0.0
    bar_roll_deg: float = 0.0          # bar rotated about its axis (+ = drops' ends up)
    seatpost_len: float = 350.0
    seatpost_setback: float = 20.0
    std: object = ROAD_DISC            # RoadStandards (wheel size and crank length can follow the rider)
    rider: object = None               # rider.Rider the bike was designed for
    design: object = None              # rider.Design: the fit and the frame solved from it
    lever_reach: float = 40.0          # drop centreline -> brake blade rear face at mid drop, mm (reach screw 30-45)
    hood_yaw_deg: float = 0.0          # hood nose turned toward the centre (inward-angled hoods), deg


def config_for(r=None, targets=None, proportional=True, **kw) -> BikeConfig:
    """BikeConfig designed around rider r (default: AIST 2003 male 50th percentile).
    proportional=False reproduces the earlier single-rule design (rider.design)."""
    from .rider import Rider, FitTargets, design as solve_design
    r = r or Rider.aist("male", 50)
    t = targets or FitTargets()
    d = solve_design(r, t, proportional=proportional)
    std = replace(d.std, drive=replace(d.std.drive, crank_l=d.crank))
    kw.setdefault("stem", d.stem)
    if "frame" not in kw:          # tube set per size (frame.proportional_params)
        k = solve(replace(d.geometry, stem_length=d.stem.length, stem_angle=d.stem.angle_deg), std)
        kw["frame"] = frame_mod.proportional_params(k, r.mass_kg)
    # finger span = reach + bar radius 11.9 + the blade must stay within the hand's reach (4 mm spare)
    reach = max(30.0, min(45.0, d.fit.lever_reach_max - 11.9 - fittings.BLADE_T - 4.0))
    return BikeConfig(geometry=d.geometry, bar=d.bar, std=std, rider=r, design=d,
                      seatpost_setback=d.post_setback, lever_reach=reach, **kw)


def build_bike(cfg: BikeConfig = BikeConfig()) -> Assembly:
    std = cfg.std
    g = replace(cfg.geometry, stem_length=cfg.stem.length, stem_angle=cfg.stem.angle_deg)
    k = solve(g, std)
    A = Assembly("AC-2000_ROAD_BIKE")
    A.skeleton = k
    A.cfg = cfg
    # ---------------------------------------------------------------- frame and steering
    fr = A.add(frame_mod.build(k, cfg.frame), "frame")
    hs = {c.name: c for c in headset.build(k, std.headset.steerer_upper_d - 2 * cfg.fork.steerer_wall)}
    for c in hs.values():
        A.add(c, "headset")
    A.mate("lower_bearing", "seat", "frame", "head_bottom")
    A.mate("upper_bearing", "seat", "frame", "head_top", Location((0, 0, -std.headset.upper_bearing_h)))
    A.mate("top_cover", "seat", "upper_bearing", "top")
    steer = Rot(0, 0, cfg.steer_deg)
    fk = A.add(fork_mod.build(k, cfg.fork, cfg.stem.stack_h), "frame")
    fk.ports["crown_race"] = Port(fk.ports["crown_race"].loc, "IS52_seat", std.headset.lower_bearing_od)
    A.mate("fork", "crown_race", "frame", "head_bottom", Location((0, 0, -std.headset.lower_stack)) * steer)
    A.mate("crown_race", "seat", "fork", "crown_race")
    if "spacer" in hs:
        A.mate("spacer", "seat", "top_cover", "top")
        below_stem = "spacer"
    else:
        below_stem = "top_cover"
    # ---------------------------------------------------------------- cockpit
    sp = cfg.stem
    body, faceplate = stem_mod.build(sp)
    h = sp.stack_h
    flip = (Pos(0, 0, h / 2) * Rot(180, 0, 0) * Pos(0, 0, -h / 2)) if g.stem_flip else Location()
    _, _, _, B = stem_mod.frame(sp)
    bar_pt_local = flip * Location(B)
    rho = stem_mod.density(sp)
    stem_ports = {"seat": Port(Location(), "spacer_28.6", std.headset.steerer_upper_d),
                  "top": Port(Location((0, 0, h)), "steerer_cap", std.headset.steerer_upper_d),
                  "bar": Port(Location(bar_pt_local.position), "bar_clamp", sp.bar_d)}
    st_body = A.add(Component("stem_body", flip * body, Bom("AC-1001", "ステム 本体（既存）", True, sp.material,
                                                            "鍛造＋機械加工", "28.6 / 31.8", density_g_cm3=rho),
                              dict(stem_ports), (0.6, 0.64, 0.69)), "cockpit")
    A.add(Component("stem_faceplate", flip * faceplate, Bom("AC-1002", "ステム フェイスプレート（既存）", True,
                                                                    sp.material, "鍛造＋機械加工", "31.8",
                                                                    density_g_cm3=rho),
                            dict(stem_ports), (0.52, 0.56, 0.61)), "cockpit")
    A.mate("stem_body", "seat", below_stem, "top", steer)
    A.mate("stem_faceplate", "seat", below_stem, "top", steer)
    A.mate("top_cap", "seat", "stem_body", "top")
    bp = cfg.bar
    bar = hb_mod.build(bp)
    bar_port = Port(Location(), "bar_clamp", bp.clamp_d)
    if not compatible(bar_port, st_body.ports["bar"]):
        raise MateError(f"handlebar clamp {bp.clamp_d} does not fit the stem {sp.bar_d}")
    bar_world = st_body.port_world("bar").position
    # steering turns the bar with the stem about the steering axis; the bar is otherwise level
    steer_world = _steer_about_axis(k, cfg.steer_deg)
    bar_unsteered = (steer_world.inverse() * Location(bar_world)).position
    bar_loc = steer_world * Location(bar_unsteered) * Rot(0, -cfg.bar_roll_deg, 0)
    hbc = A.add(Component("handlebar", bar, Bom("AC-1303", "ドロップハンドル（エルゴノミック）", True, bp.material,
                                                 "スエージ＋回転引き曲げ＋T6", "31.8 / 23.8",
                                                 density_g_cm3=hb_mod.density(bp)),
                          {"clamp": bar_port}, (0.12, 0.12, 0.13)), "cockpit")
    hbc.loc = bar_loc
    A.hood_points, A.levers, A.hand_points = {}, {}, {}
    for side in (1, -1):
        segs = hb_mod.path(bp, side)
        b2 = [s for s in segs if s.name == "B2"][0]
        l2 = [s for s in segs if s.name == "L2"][0]
        p_, t_ = b2.point(LEVER_S)
        pw = bar_loc * Location(Vector(*p_))
        tw = bar_loc * Location(Vector(*p_) + Vector(*t_))
        tang = tw.position - pw.position
        nm = "right" if side > 0 else "left"
        lv = fittings.lever(pw.position, tang, side, cfg.hood_yaw_deg)
        # brake blade: lever_reach (+ half its thickness) ahead of the drop at its foremost point
        drop_front = bar_loc * Location(Vector(*l2.point(l2.length / 2)[0]))
        half = fittings.BLADE_T / 2
        line = fittings.blade_line(pw.position, tang, drop_front.position + Vector(cfg.lever_reach + half, 0, 0), side,
                                   cfg.hood_yaw_deg)
        blade = fittings.lever_blade(line)
        lv = max((lv - blade - bar_loc * bar).solids(), key=lambda q: q.volume)     # hood seated on the bar, blade in its slot
        A.add(Component(f"lever_{nm}", lv,
                        Bom("", "STIレバー（油圧ディスク・12速）", False, standard="23.8 bar / hydraulic", mass_g=280.0),
                        {}, (0.1, 0.1, 0.11)), "cockpit")
        A.add(Component(f"brake_blade_{nm}", blade,
                        Bom("", "STIレバー ブレーキブレード", False, standard="(レバーに含む)", mass_g=0.0),
                        {}, (0.15, 0.15, 0.16)), "cockpit")
        tape, _ = fittings.bar_tape(bp, side)
        tape = (bar_loc * tape) - lv
        A.add(Component(f"bar_tape_{nm}", max(tape.solids(), key=lambda q: q.volume) if len(tape.solids()) == 1 else tape,
                        Bom("", "バーテープ 2.2 mm", False, standard="EVA/PU", density_g_cm3=0.45), {},
                        (0.11, 0.11, 0.12)), "cockpit")
        A.add(Component(f"bar_plug_{nm}", bar_loc * fittings.bar_plug(bp, side),
                        Bom("", "バーエンドプラグ", False, standard="23.8", density_g_cm3=0.95), {}, (0.05, 0.05, 0.05)), "cockpit")
        t_h, up_h = fittings._hood_axes(tang, side, cfg.hood_yaw_deg)
        A.hood_points[nm] = pw.position + t_h * 25.0 + up_h * HOOD_GRIP_UP
        # hand positions of the other postures (centre of the grip = on the bar axis)
        l0 = [s for s in segs if s.name == "L0"][0]
        l3 = [s for s in segs if s.name == "L3"][0]
        q_tops, tg_tops = l0.point(min(l0.length - 5.0, bp.clamp_zone_w / 2 + 40.0))
        q_drop, tg_drop = l3.point(25.0)
        A.hand_points.setdefault("tops", {})[nm] = ((bar_loc * Location(Vector(*q_tops))).position, Vector(*tg_tops))
        A.hand_points.setdefault("drops", {})[nm] = ((bar_loc * Location(Vector(*q_drop))).position, Vector(*tg_drop))
        A.hand_points.setdefault("hoods", {})[nm] = (A.hood_points[nm], t_h)
        # lever reach as built: drop centreline -> blade rear face, horizontal, at the drop's foremost point
        xb = min((line.position_at(i / 400) for i in range(401)), key=lambda q: abs(q.Z - drop_front.position.Z)).X
        A.levers[nm] = {"reach_mm": round(xb - half - drop_front.position.X, 1)}
    # ---------------------------------------------------------------- wheels
    for which, parent, port in (("front", "fork", "front_axle"), ("rear", "frame", "rear_axle")):
        for c in wheels.build(k, which):
            A.add(c)
            A.mate(c.name, "axle", parent, port)
    # ---------------------------------------------------------------- drivetrain
    for c in dt.crankset(k, cfg.drive):
        A.add(c)
        A.mate(c.name, "bb", "frame", "bb")
    for c in dt.pedals(k, cfg.drive, None):
        A.add(c)
        A.mate(c.name, "bb", "frame", "bb")
    for c in dt.cassette(k):
        A.add(c)
        A.mate(c.name, "axle", "frame", "rear_axle")
    _drivetrain_world(A, k, cfg)
    # ---------------------------------------------------------------- brakes
    b = k.std.brake
    for which, mount_owner, mport in (("front", "fork", "flat_mount_front"), ("rear", "frame", "flat_mount_rear")):
        rot = A[f"{which}_rotor"]
        m = A[mount_owner].port_world(mport)
        rp = rot.port_world("rotor_plane")
        axle = A[f"{which}_hub"].port_world("axle").position
        rr = rot.ports["rotor_plane"].size / 2
        half = fittings.FM_CALIPER_PITCH / 2
        if which == "front":                                 # caliper on the 160 bracket, which is on the fork
            shift = b.fm_caliper_front[1] + half - (b.fm_front[1] + b.fm_pitch_front / 2)
            A.add(Component("caliper_front_bracket", m * fittings.front_bracket(b.fm_pitch_front, shift),
                            Bom("", "フラットマウント 前ブラケット 160", False, "A6061-T6", standard="flat mount front 140/160",
                                density_g_cm3=2.70), {}, (0.16, 0.16, 0.17)), "brakes")
            for i, sg in enumerate((1, -1)):
                bolt = m * Pos(sg * b.fm_pitch_front / 2, 0, fittings.BRACKET_END_T) * Rot(180, 0, 0) * fittings.m5(11.0, 3.0)
                A.add(Component(f"caliper_front_bracket_bolt_{i}", bolt, _m5_bom("ブラケット固定ボルト M5x11")), "brakes")
            m = m * Pos(shift, 0, b.fm_caliper_front[0] - b.fm_front[0])
            seat, bolt, bom = -fittings.BRACKET_T + 3.0, fittings.m5(13.0, 2.8, 8.5), "キャリパー固定ボルト（前） M5x13 皿"
        else:
            seat, bolt, bom = -b.fm_stay_t, fittings.m5(b.fm_stay_t + 6.5, 4.5, 8.5, 13.0), "キャリパー固定ボルト（後） M5 固定厚25用"
        cal, pads = fittings.caliper(m, axle, rp.position.Y, rr)
        for i, sg in enumerate((1, -1)):
            A.add(Component(f"caliper_{which}_bolt_{i}", m * Pos(sg * half, 0, seat) * bolt, _m5_bom(bom)), "brakes")
        for i, pad in enumerate(pads):
            A.add(Component(f"caliper_{which}_pad_{i}", pad, Bom("", "ブレーキパッド", False, standard="flat mount 2-piston",
                                                                  mass_g=9.0), {}, (0.45, 0.32, 0.2)), "brakes")
        A.add(Component(f"caliper_{which}", cal, Bom("", "油圧ディスクキャリパー フラットマウント", False,
                                                    standard=f"flat mount / {int(2 * rr)} mm", mass_g=110.0),
                        {}, (0.1, 0.1, 0.11)), "brakes")
    _hoses(A, k, cfg, bar_world)
    # ---------------------------------------------------------------- seat
    s = k.s
    xdir = Vector(s.Z, 0, -s.X)                              # perpendicular to the seat tube, forward
    if cfg.design is not None:
        # the fit fixes the saddle: rail-clamp point = saddle frame origin; post coaxial below it
        C = Vector(cfg.design.clamp[0], 0, cfg.design.clamp[1])
        rail_z = C.Z + 4.0
        sad_origin = C
    else:
        clamp_pt = k.saddle_top - Vector(0, 0, 42)          # rail-clamp centre ~42 mm under the saddle top
        rail_z = clamp_pt.Z + 4.0
        sad_origin = None
    # the cradle rocks about the trough axis; with the rails level their centre is CRADLE_H above it
    sta = math.degrees(math.atan2(s.Z, -s.X))
    cx = fittings.trough_x(cfg.seatpost_setback, sta)
    t_ = (rail_z - fittings.CRADLE_H + cx * xdir.Z) / s.Z
    head = s * t_
    post_len = cfg.seatpost_len
    if cfg.design is not None:
        # longest standard post whose end stays inside the seat tube's reamed bore (220 mm)
        room = t_ - (k.g.seat_tube_c_top - 215.0)
        post_len = max([L for L in (250.0, 300.0, 350.0, 400.0) if L <= room] or [250.0])
    pst = fittings.seatpost(std.seatpost.d, post_len, cfg.seatpost_setback, sta)
    post_loc = Location(Plane(origin=head, x_dir=xdir, z_dir=s))
    pc = A.add(Component("seatpost", pst, Bom("AC-2701", f"シートポスト Ø27.2 2ボルト 後退{cfg.seatpost_setback:g}",
                                               True, "A7075-T6",
                                               "ヘッド一体鍛造＋深穴加工＋T6", "27.2",
                                               density_g_cm3=2.81), {"post": Port(Location(), "seatpost",
                                                                                 std.seatpost.d)}, (0.1, 0.1, 0.11)),
                 "seat")
    if not compatible(pc.ports["post"], fr.ports["seat_top"]):
        raise MateError("seat post does not fit the seat tube")
    pc.loc = post_loc
    A.seatpost = {"length": post_len, "insertion": round(k.g.seat_tube_c_top - (t_ - post_len), 1),
                  "min_insertion": std.seatpost.min_insert,
                  "bottom_above_bore_end": round((t_ - post_len) - (k.g.seat_tube_c_top - 220), 1)}
    cradle = (post_loc * Location((-cx, 0, 0))).position + Vector(0, 0, fittings.CRADLE_H - 4.0)   # saddle frame origin there
    if sad_origin is None:
        sad_origin = cradle
    A.seatpost["rail_offset"] = round((sad_origin - cradle).X, 1)     # saddle ahead of the post cradle
    low, up, bolts = fittings.post_clamp(cfg.seatpost_setback, sta)
    for nm_, sh, bom in (("post_cradle", low, Bom("AC-2702", "シートポスト 下クレードル", True, "A6061-T6", "押出＋機械加工", "7 mm rails", density_g_cm3=2.7)),
                         ("post_clamp", up, Bom("AC-2703", "シートポスト 上クランプ", True, "A6061-T6", "押出＋機械加工", "7 mm rails", density_g_cm3=2.7)),
                         ("post_bolt_front", bolts[0], Bom("", "M5 ボルト＋バレルナット", False, "SCM435", standard="M5x40", density_g_cm3=7.85)),
                         ("post_bolt_rear", bolts[1], Bom("", "M5 ボルト＋バレルナット", False, "SCM435", standard="M5x40", density_g_cm3=7.85))):
        A.add(Component(nm_, sh, bom, {}, (0.15, 0.15, 0.16)), "seat").loc = post_loc
    shell, rails = fittings.saddle()
    sad_loc = Location(Plane(origin=sad_origin, x_dir=(1, 0, 0), z_dir=(0, 0, 1)))
    A.add(Component("saddle", shell, Bom("", "サドル（ショートノーズ・溝付き）", False, standard="7 mm rails",
                                         mass_g=170.0), {}, (0.12, 0.12, 0.12)), "seat").loc = sad_loc
    A.add(Component("saddle_rails", rails, Bom("", "サドルレール Ø7（サドルに含む）", False, "Ti/CrMo 管", standard="7 mm rails",
                                               mass_g=50.0), {}, STEEL_), "seat").loc = sad_loc
    collar, cbolt = fittings.seat_clamp(k, cfg.frame.st_od)
    cl_loc = Location(Plane(origin=k.seat_top - s * 14, x_dir=Vector(s.Z, 0, -s.X), z_dir=s))
    A.add(Component("seat_clamp", collar, Bom("AC-2110", "シートクランプ", True, "A6061-T6", "機械加工＋アルマイト",
                                              "31.8 / M5", density_g_cm3=2.7), {}, (0.1, 0.1, 0.11)), "seat").loc = cl_loc
    A.add(Component("seat_clamp_bolt", cbolt, Bom("", "シートクランプボルト M5", False, "SUS304", standard="M5x13",
                                                  density_g_cm3=7.9), {}, STEEL_), "seat").loc = cl_loc
    _to_right_hand_drive(A)
    return A


STEEL_ = (0.62, 0.64, 0.66)


def _m5_bom(name):
    return Bom("", name, False, "SCM435", standard="M5x0.8", density_g_cm3=7.85)


def hose_paths(k, cfg, bar, fork_loc, y0):
    """(front path in the fork's frame, rear path): from the inner ends of the bar tape (|y| = y0) to the calipers;
    right lever = front, as in Japan. bar = bar-clamp centre, straight ahead."""
    from . import hoses
    V = Vector
    r = cfg.bar.clamp_d / 2 + hoses.OD / 2 + 0.2
    c, s = math.cos(math.radians(35)), math.sin(math.radians(35))
    start = lambda sg: V(bar.X + r * c, sg * y0, bar.Z - r * s)
    hb = k.head_bottom
    T = fork_loc.inverse()
    loc = lambda q: (T * Location(q)).position
    p0, p1 = start(1), start(-1)
    # Way points measured from the bar and the head tube; they keep the radius above 30 mm, 4 mm clear of the bar,
    # and the rear hose 40 mm longer than the bar needs to turn. Small frames leave less height between
    # bar and fork: there the loop is pushed forward or down until the bend fits.
    def best(make, good=33.0):
        found = (0.0, None)
        for dx, dz in ((0, 0), (0, -10), (8, 0), (8, -10), (16, 0), (16, -12), (-6, 0), (-6, -8), (0, 10), (10, 10), (24, 0), (24, -14)):
            path = make(dx, dz)
            r_ = hoses.min_radius(path)
            if r_ > found[0]:
                found = (r_, path)
            if r_ >= good:
                break
        return found[1]
    front = best(lambda dx, dz: fork_mod.hose_path(k, cfg.fork, (
        [loc(q) for q in (p0, V(bar.X + 14.5 + dx / 2, 15, bar.Z - 49 + dz), V(hb.X + 32 + dx, -44, hb.Z + 29 + dz))],
        loc(p0 + V(0.3, -1, -1.47)) - loc(p0))))
    rear = best(lambda dx, dz: frame_mod.hose_path(k, cfg.frame, start=(
        [p1, V(bar.X + 35.5 + dx, -26.5, bar.Z - 54.5 + dz), V(hb.X + 22 + dx, -51, hb.Z + 39 + dz)], V(0.62, 1, -1.08))))
    return front, rear


def _hoses(A, k, cfg, bar):
    """Brake hoses and the guide under the BB. Under the bar tape they are part of the lever's envelope."""
    from . import hoses
    y0 = min(abs(A["bar_tape_left"].placed().bounding_box().max.Y), abs(A["bar_tape_right"].placed().bounding_box().min.Y)) - 0.1
    front, rear = hose_paths(k, cfg, bar, A["fork"].loc, y0)
    A.hoses = {}
    for nm, path, where in (("front", front, A["fork"].loc), ("rear", rear, Location())):
        pts = [tuple((where * Location(path.position_at(i / 600))).position) for i in range(601)]
        A.hoses[nm] = {"length_mm": round(path.length), "min_radius_mm": round(hoses.min_radius(path), 1), "centre_line": pts}
        h = where * hoses.solid(path)
        A.add(Component(f"hose_{nm}", h, Bom("", f"油圧ブレーキホース {'前' if nm == 'front' else '後'}", False,
                                             standard="φ5.0", density_g_cm3=1.2), {}, (0.05, 0.05, 0.05)), "brakes")
    p = cfg.frame
    g = fittings.hose_guide(p.hose_y_bb - 6.0, p.hose_z_bb, p.bb_od / 2, A["hose_rear"].shape)
    A.add(Component("hose_guide", g, Bom("", "ホースガイド（BB下）", False, "PA66", standard="M5", density_g_cm3=1.14), {},
                    (0.08, 0.08, 0.09)), "brakes")
    A.add(Component("hose_guide_bolt", Pos(0, p.hose_y_bb + 5.0, -p.hose_z_bb - 5.0) * fittings.m5(p.hose_z_bb + 5.0 - k.std.bb.shell_id / 2 - 0.5, 2.5),
                    _m5_bom("ホースガイドボルト M5x15")), "brakes")


def _to_right_hand_drive(A):
    """Mirror the assembly through the bike's mid plane (XZ).

    The parts are built with the drivetrain at +Y. With X forward and Z up, +Y is the
    rider's LEFT, so as built the chain was on the left and the rotors on the right: a
    mirror image of a real bike. Each distinct shape is mirrored once and every location is
    conjugated by the mirror (M L M is a proper rigid motion), so shared shapes stay shared
    and the STEP keeps its instances. After this the drivetrain is on the rider's right (-Y)
    and the disc rotors on the left (+Y), as on road bikes."""
    from build123d import mirror, Plane, Location
    from OCP.gp import gp_Trsf, gp_Ax2, gp_Pnt, gp_Dir
    from OCP.TopLoc import TopLoc_Location
    M = gp_Trsf()
    M.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
    done = []                                   # (original, mirrored): shared B-rep stays shared
    for c in A.components:
        for orig, mir in done:
            if orig.wrapped.IsSame(c.shape.wrapped):
                break
        else:
            orig, mir = c.shape, mirror(c.shape, Plane.XZ)
            done.append((orig, mir))
        c.shape = mir
        T = c.loc.wrapped.Transformation()
        c.loc = Location(TopLoc_Location(M.Multiplied(T).Multiplied(M)))
    from build123d import Vector as V_
    for k_, v in list(getattr(A, "hood_points", {}).items()):
        A.hood_points[k_] = V_(v.X, -v.Y, v.Z)
    for post, sides in getattr(A, "hand_points", {}).items():
        for k_, (p_, t_) in list(sides.items()):
            sides[k_] = (V_(p_.X, -p_.Y, p_.Z), V_(t_.X, -t_.Y, t_.Z))
    for h in getattr(A, "hoses", {}).values():
        h["centre_line"] = [(x, -y, z) for x, y, z in h["centre_line"]]
    # rider side names follow the rider: the "right" lever/pedal are now on -Y
    A.mirrored = True


def _steer_about_axis(k, deg) -> Location:
    """Rotation by deg about the steering axis (through the head-tube top), as a Location."""
    if not deg:
        return Location()
    ht = Location(Plane(origin=k.head_top, x_dir=k.n, z_dir=k.u))
    return ht * Rot(0, 0, deg) * ht.inverse()


def _drivetrain_world(A: Assembly, k, cfg: BikeConfig):
    d, st = k.std.drive, cfg.drive
    ax = k.rear_axle
    yd_out = k.std.rear_axle.old / 2 + cfg.frame.dropout_t
    hplate, hboss = dt.hanger(k, ax, yd_out)
    A.add(Component("rd_hanger", hplate, Bom("AC-2109", "リアディレイラーハンガー", True, "A6061-T6", "機械加工",
                                             "M10x1", density_g_cm3=2.7), {}, (0.1, 0.1, 0.11)), "drivetrain")
    rr = dt.pitch_r(d.rings[st.ring])
    rc = dt.pitch_r(d.cogs[st.cog])
    yr, yc = dt.ring_z(d, st.ring), dt.cog_z(d, st.cog)

    def path_for(cage_deg):
        # chain: cog (cw) -> ring (cw) on the top run, ring -> lower pulley (cw), upper pulley (ccw)
        up, lo, pr, y = dt.rd_pulleys(k, ax, d, st, cage_deg)
        nodes = [((ax.X, ax.Z), rc, -1, yc), ((0.0, 0.0), rr, -1, yr), ((lo.X, lo.Z), pr, -1, y),
                 ((up.X, up.Z), pr, 1, y)]
        pts = dt.chain_path(nodes)
        L = sum((Vector(*pts[i + 1]) - Vector(*pts[i])).length for i in range(len(pts) - 1)) + \
            (Vector(*pts[0]) - Vector(*pts[-1])).length
        return pts, L

    # the cage spring takes up slack: solve the cage angle so an even number of links fits at 1/2" pitch
    cage = -70.0
    _, L0 = path_for(cage)
    n = int(round(L0 / d.chain_pitch / 2)) * 2
    c0, c1 = cage, cage + 5.0
    f0 = path_for(c0)[1] - n * d.chain_pitch
    for _ in range(30):
        f1 = path_for(c1)[1] - n * d.chain_pitch
        if abs(f1) < 1e-3 or f1 == f0:
            break
        c0, c1, f0 = c1, c1 - f1 * (c1 - c0) / (f1 - f0), f1
    cage = c1
    pts, _ = path_for(cage)
    body, cage_shape, pulleys, _ = dt.rear_derailleur(k, ax, d, st, hboss, cage_deg=cage)
    A.add(Component("rd_body", body, Bom("", "リアディレイラー 12速（本体）", False, standard="12s road",
                                         mass_g=240.0), {}, (0.2, 0.2, 0.22)), "drivetrain")
    A.add(Component("rd_cage", cage_shape, Bom("", "リアディレイラー ケージ", False, standard="12s road",
                                               mass_g=0.0), {}, (0.2, 0.2, 0.22)), "drivetrain")
    for i, pshape in enumerate(pulleys):
        A.add(Component(f"rd_pulley_{i}", pshape, Bom("", "プーリー 12T", False, standard="12s", mass_g=0.0),
                        {}, (0.1, 0.1, 0.11)), "drivetrain")
    from .drivetrain import _resample
    P, L = _resample(pts, n)
    A.chain = {"links": n, "path_mm": round(L, 1), "pitch_mm": round(L / n, 3), "cage_deg": round(cage, 2)}
    shapes = (dt.link_shape(True, d), dt.link_shape(False, d))
    Y = Vector(0, 1, 0)
    for j in range(n):
        a, b = P[j], P[(j + 1) % n]
        x = (b - a).normalized()
        loc = Location(Plane(origin=a, x_dir=x, z_dir=x.cross(Y)))
        c = Component(f"chain_{j:03d}", shapes[j % 2], Bom("", f"チェーン 12速 {n}リンク", False,
                                                           standard="1/2\" x 12s", mass_g=250.0 / n),
                      {}, (0.35, 0.36, 0.38), group="drivetrain")
        c.loc = loc
        A.add(c)
    # front derailleur on the braze-on tab
    fdm = A["frame"].port_world("fd_mount")
    fd = dt.front_derailleur(k, d, fdm, Vector(0, 0, 0), st)
    A.add(Component("fd", fd, Bom("", "フロントディレイラー 直付け 12速", False, standard="braze-on",
                                  mass_g=95.0), {}, (0.2, 0.2, 0.22)), "drivetrain")
