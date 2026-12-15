"""TIG-welded aluminium road frame (A6061-T6) built on the skeleton.

Every tube end point comes from the skeleton; tube sizes and wall thicknesses are
parameters. Tubes are modelled as mitred round tubes whose bores open into each other
(as a welded frame is), the head tube and BB shell keep their walls intact, and the
bearing seats, BB thread bore and seat-post bore are cut last. Weld beads are not
modelled (they are in the welding-jig / process step).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from build123d import (Plane, Cylinder, Cone, Circle, Spline, Vector, Location, Box, Pos, Align, sweep, extrude,
                       make_hull, Solid)
from .core import Component, Bom, Port
from .geometry import Skeleton

C3 = (Align.CENTER, Align.CENTER, Align.MIN)


@dataclass(frozen=True)
class FrameParams:
    ht_od_top: float = 48.0       # head tube (tapered), IS42 / IS52 integrated bearing seats
    ht_od_bot: float = 58.0
    tt_od: float = 34.9
    tt_wall: float = 1.2
    dt_od: float = 44.5
    dt_wall: float = 1.3
    st_od: float = 31.8           # seat tube; bore = seat post diameter (wall = (od - post)/2)
    st_wall: float = 1.2          # below the seat-post insertion zone
    cs_od: float = 19.0
    cs_wall: float = 1.0
    cs_straight: float = 85.0
    ss_od: float = 16.0
    ss_wall: float = 0.9
    cs_bb_y: float = 24.0         # chainstay axis at the BB shell (|y|)
    cs_mid_y: float = 35.0        # |y| 140 mm behind the BB (passes inside the chainrings)
    ss_st_y: float = 14.0         # seat stays at the seat tube (|y|), wishbone-free twin stays
    ss_below_tt: float = 18.0
    ss_straight: float = 110.0    # seat stays keep the dropout width this far from the axle (rotor/caliper room)     # seat-stay junction below the top-tube junction on the seat tube
    dropout_t: float = 7.0
    st_slot: float = 12.0         # seat-clamp slot length at the back of the seat tube
    material: str = "A6061-T6"
    density_g_cm3: float = 2.70


# ------------------------------------------------------------------ size-proportional tube set
# Cannondale "Proportional Response": in aluminium the tube diameters, butting and wall thickness
# change with frame size; Cannondale also reports head-tube stiffness rising with size while BB
# stiffness stays about the same (SYSTEMSIX, cyclowired 2018). The rule here, per main tube
# (down tube, top tube), relative to the reference size (AIST male p50, 63.6 kg):
#   stiffness: same deflection per length under a load ~ rider mass -> E*I ~ m * L^2
#   strength:  ISO 4210-6 loads do not depend on size -> bending stress ~ L / (D^2 t) kept -> D^2 ~ L
# With the wall kept (weldability), I ~ D^3 t, so D = D_ref * max((m/m_ref * (L/L_ref)^2)^(1/3),
# (L/L_ref)^(1/2)). Small frames are held by strength (they cannot lose much), large frames
# grow for stiffness. Chainstays / seat stays stay: BB stiffness the same on every size.
# The rule is a first sizing: the frame FEA (ISO 4210-6) is still open.
REF_RIDER_KG = 63.6
REF_LEN = {"dt": 605.0, "tt": 528.7}         # BB -> down-tube/head junction; top-tube axis, p50
TUBE_OD_RANGE = {"dt": (38.1, 50.8), "tt": (31.8, 38.1)}


def proportional_params(k: Skeleton, rider_kg: float, base: FrameParams = FrameParams()) -> FrameParams:
    L = {"dt": k.dt_head.length, "tt": (k.tt_head - k.tt_seat).length}
    ref = {"dt": base.dt_od, "tt": base.tt_od}
    od = {}
    for t in ("dt", "tt"):
        r = L[t] / REF_LEN[t]
        f = max((rider_kg / REF_RIDER_KG * r ** 2) ** (1 / 3), r ** 0.5)
        lo, hi = TUBE_OD_RANGE[t]
        od[t] = round(min(max(ref[t] * f, lo), hi), 1)
    from dataclasses import replace as _r
    return _r(base, dt_od=od["dt"], tt_od=od["tt"])


def _tube(p0: Vector, p1: Vector, d: float, ext0=0.0, ext1=0.0) -> Solid:
    v = p1 - p0
    L = v.length
    dirn = v / L
    return Plane(origin=p0 - dirn * ext0, z_dir=dirn) * Cylinder(d / 2, L + ext0 + ext1, align=C3)


def _swept(pts, d: float) -> Solid:
    # end tangents along the first / last chord: no overshoot of the interpolating spline
    path = Spline(*pts, tangents=[(pts[1] - pts[0]).normalized(), (pts[-1] - pts[-2]).normalized()])
    return sweep(Plane(origin=pts[0], z_dir=path.tangent_at(0)) * Circle(d / 2), path)


def _y(v: Vector, y: float) -> Vector:
    return Vector(v.X, y, v.Z)


def build(k: Skeleton, p: FrameParams = FrameParams()):
    hs, bb, ra = k.std.headset, k.std.bb, k.std.rear_axle
    u, s = k.u, k.s
    L = k.head_tube_len
    # --- head tube: cone outside, bearing seats inside (built on the steering axis)
    ht_pl = Plane(origin=k.head_bottom, x_dir=k.n, z_dir=u)
    ht_out = ht_pl * Cone(p.ht_od_bot / 2, p.ht_od_top / 2, L, align=C3)
    ht_in = (ht_pl * Pos(0, 0, -1) * Cylinder(hs.lower_bearing_od / 2 + 0.05, hs.lower_bearing_h + 2, align=C3)
             + ht_pl * Cylinder(hs.steerer_lower_d / 2 + 3.0, L, align=C3)
             + ht_pl * Pos(0, 0, L - hs.upper_bearing_h - 1) * Cylinder(hs.upper_bearing_od / 2 + 0.05,
                                                                       hs.upper_bearing_h + 2, align=C3))
    # --- BB shell: axis Y
    bb_pl = Plane(origin=(0, -bb.shell_w / 2, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
    bb_out = bb_pl * Cylinder(bb.shell_od / 2, bb.shell_w, align=C3)
    bb_in = bb_pl * Pos(0, 0, -1) * Cylinder(bb.shell_id / 2, bb.shell_w + 2, align=C3)
    O = Vector(0, 0, 0)
    # --- main tubes (outer, inner)
    st_top = k.seat_top
    dt_end, tt0, tt1 = k.dt_head, k.tt_seat, k.tt_head
    tubes = {
        "dt": (_tube(O, dt_end, p.dt_od, 0, 15), _tube(O, dt_end, p.dt_od - 2 * p.dt_wall, 0, 15)),
        "st": (_tube(O, st_top, p.st_od), _tube(O, st_top, p.st_od - 2 * p.st_wall)),
        "tt": (_tube(tt0, tt1, p.tt_od, 10, 15), _tube(tt0, tt1, p.tt_od - 2 * p.tt_wall, 10, 15)),
    }
    # --- stays: chainstays swept on a spline that stays inside the chainrings, seat stays straight
    ax = k.rear_axle
    yd = ra.old / 2 + p.dropout_t / 2                  # dropout mid-plane
    cs_dir = (Vector(0, 0, 0) - ax).normalized()
    cs_end = ax + cs_dir * 30                          # stays end inside the dropout plate
    ss_top = k.tt_seat - s * p.ss_below_tt
    ss_dir = (ss_top - ax).normalized()
    ss_end = ax + ss_dir * 26
    for side in (1, -1):
        # stays reach the dropout width p.cs_straight ahead of the axle (outside the rotor's reach)
        csp = [Vector(-12, side * p.cs_bb_y, 2), Vector(-140, side * p.cs_mid_y, 24),
               _y(ax + cs_dir * p.cs_straight, side * (yd - 1.5)), _y(cs_end, side * yd)]
        tubes[f"cs{side}"] = (_swept(csp, p.cs_od), _swept(csp, p.cs_od - 2 * p.cs_wall))
        # seat stays stay at the dropout width past the rotor's reach, then converge on the seat tube
        a = _y(ss_end, side * yd)
        b = _y(ss_top + Vector(8 * math.cos(math.radians(k.g.seat_angle)), 0, 0), side * p.ss_st_y)
        m = _y(ax + ss_dir * p.ss_straight, side * (yd - 1.5))
        ssp = [a, m, b + (b - m).normalized() * 4]
        tubes[f"ss{side}"] = (_swept(ssp, p.ss_od), _swept(ssp, p.ss_od - 2 * p.ss_wall))
    # --- dropouts: plates on each side, hull of bosses round the axle and the stay ends
    drops = []
    for side in (1, -1):
        y0 = side * ra.old / 2
        pts2 = [ax, cs_end + cs_dir * 6, ss_end + ss_dir * 4]
        prof = Plane.XZ * make_hull([e for c, r in zip(pts2, (13, 10.5, 9.0))
                                     for e in (Pos(c.X, c.Z) * Circle(r)).edges()])
        # Plane.XZ: local (x, y) -> world (X, Z) but its normal is -Y; extrude toward the frame's outside
        drop = extrude(Pos(0, y0, 0) * prof, p.dropout_t * side * -1)   # -Y normal: negative grows toward +Y*side
        drops.append(drop)
    # rear flat-mount pad on the non-drive chainstay, near the dropout (caliper above the stay)
    fm = _flat_mount_rear(k, p, cs_dir, yd)
    # --- seat-tube collar band (thicker wall at the clamp), FD braze-on tab
    outer = ht_out + bb_out
    for o, _ in tubes.values():
        outer = outer + o
    for d in drops:
        outer = outer + d
    outer = outer + fm
    fd = _fd_tab(k, p)
    outer = outer + fd
    # --- hollow: each tube's bore, kept out of the head tube / BB shell / seat tube walls and the dropouts
    keep_big = ht_out + bb_out
    for name, (o, i) in tubes.items():
        keep = keep_big if name in ("dt", "tt", "st") else keep_big + tubes["st"][0]
        for d in drops:
            keep = keep + d
        outer = outer - (i - keep)
    st_bore = _tube(O, st_top, k.std.seatpost.d + 0.1, 0, 2) - _tube(O, O + s * (k.g.seat_tube_c_top - 220), 60)
    outer = outer - st_bore
    outer = outer - ht_in - bb_in
    # seat clamp slot (rear of the seat tube, top)
    slot = Plane(origin=st_top - s * p.st_slot, x_dir=(0, 1, 0), z_dir=s) * Pos(0, -p.st_od / 2, 0) * Box(
        2.0, p.st_od, p.st_slot + 2, align=C3)
    outer = outer - slot
    # thru-axle holes (12.2 clearance; drive side threaded M12x1.0 -> tap drill 11.0, cut as 11.0)
    for side, dia in ((1, 11.0), (-1, 12.2)):
        outer = outer - (Plane(origin=(ax.X, side * (ra.old / 2 - 1), ax.Z), z_dir=(0, side, 0))
                         * Cylinder(dia / 2, p.dropout_t + 4, align=C3))
    outer = _main_solid(outer, "frame")
    comp = Component("frame", outer, Bom("AC-2100", "フレーム 溶接組立", True, p.material,
                                         "A6061 引抜管 TIG溶接 + T6 熱処理", "BSA68 / IS42-IS52 / 12x142 / FM140",
                                         density_g_cm3=p.density_g_cm3), color=(0.16, 0.36, 0.55))
    comp.ports = frame_ports(k, p)
    return comp


def _main_solid(shape, what, max_lost=0.002):
    """The boolean chain can leave a detached sliver (a fragment of a tube wall inside a
    shell bore). Keep the main solid; fail if anything of real size would be dropped."""
    sols = sorted(shape.solids(), key=lambda x: -x.volume)
    lost = sum(x.volume for x in sols[1:])
    if lost > max_lost * sols[0].volume:
        raise ValueError(f"{what}: {len(sols)} disconnected solids, {lost:.0f} mm3 outside the main body")
    main = sols[0].clean()
    if not main.is_valid:
        raise ValueError(f"{what}: invalid B-rep")
    return main


def _flat_mount_rear(k: Skeleton, p: FrameParams, cs_dir: Vector, yd: float):
    """Flat-mount pad: a block on top of the non-drive chainstay whose top face takes
    the caliper (two M5 bolts from below, 25 mm apart along the stay)."""
    ax = k.rear_axle
    c = ax + cs_dir * 52 + Vector(0, 0, 0)
    up = Vector(-cs_dir.Z, 0, cs_dir.X)               # normal to the stay, upward
    pad_y = -(k.std.rear_axle.old / 2 + p.dropout_t / 2 - 4)
    pl = Plane(origin=Vector(c.X, pad_y, c.Z) + up * 2, x_dir=cs_dir, z_dir=up)
    pad = pl * Box(40, 16, 12, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for t in (-12.5, 12.5):
        pad = pad - Plane(origin=pl.from_local_coords((t, 0, -5)), z_dir=up) * Cylinder(2.75, 30, align=C3)
    return pad


def _fd_tab(k: Skeleton, p: FrameParams):
    """Braze-on front-derailleur tab on the drive side of the seat tube."""
    big = k.std.drive.rings[0]
    r_ring = k.std.drive.chain_pitch / (2 * math.sin(math.pi / big))
    h = r_ring + 22                                         # tab centre height along the seat tube
    c = k.s * h
    pl = Plane(origin=c + Vector(0, p.st_od / 2 - 3, 0), x_dir=k.s, z_dir=(0, 1, 0))
    tab = pl * Box(28, 12, 6, align=C3)
    tab = tab - pl * Pos(-6, 0, 0) * Cylinder(2.5, 20, align=(Align.CENTER, Align.CENTER, Align.CENTER))
    return tab


def frame_ports(k: Skeleton, p: FrameParams):
    hs, sp = k.std.headset, k.std.seatpost
    ax = k.rear_axle
    ports = {
        "bb": Port(k.bb, "BSA68", k.std.bb.shell_w),
        "rear_axle": Port(k._axis_y(ax), "axle_12x142", 142.0),
        # head tube top: upper bearing seat top face, Z up the steering axis
        "head_top": Port(k.steer_frame(0), "IS42_seat", hs.upper_bearing_od),
        "head_bottom": Port(Location(Plane(origin=k.head_bottom, x_dir=k.n, z_dir=k.u)), "IS52_seat",
                            hs.lower_bearing_od),
        # seat tube top, Z up the seat tube
        "seat_top": Port(Location(Plane(origin=k.seat_top, x_dir=Vector(k.s.Z, 0, -k.s.X), z_dir=k.s)),
                         "seatpost", sp.d),
    }
    # rear flat mount: centre of the pad's top face, X along the stay toward the BB, Z up
    cs_dir = (Vector(0, 0, 0) - ax).normalized()
    up = Vector(-cs_dir.Z, 0, cs_dir.X)
    c = ax + cs_dir * 52 + up * 14
    pad_y = -(k.std.rear_axle.old / 2 + p.dropout_t / 2 - 4)
    ports["flat_mount_rear"] = Port(Location(Plane(origin=Vector(c.X, pad_y, c.Z), x_dir=cs_dir, z_dir=up)),
                                    "flat_mount", 25.0)
    # FD braze-on: tab outer face
    big = k.std.drive.rings[0]
    r_ring = k.std.drive.chain_pitch / (2 * math.sin(math.pi / big))
    c = k.s * (r_ring + 22)
    ports["fd_mount"] = Port(Location(Plane(origin=c + Vector(0, p.st_od / 2 + 3, 0), x_dir=k.s, z_dir=(0, 1, 0))),
                             "fd_braze_on", 0)
    return ports
