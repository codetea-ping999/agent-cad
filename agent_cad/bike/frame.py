"""TIG-welded aluminium road frame (A6061-T6) built on the skeleton.

Every tube end point comes from the skeleton; sections and wall thicknesses are parameters.
Main tubes and stays are shaped (hydroformed): lofts of rounded-rectangle sections along the
tube, double-butted (thick ends, thin middle). They are mitred, their bores open into each
other as in a welded frame; the head tube and BB shell keep their walls, and the bearing
seats, BB bore and seat-post bore are cut last. Weld beads are not modelled.

The sections come from the ISO 4210-6 fatigue cases (strength.frame), not from looks:
  * chainstays tall at the BB (pedalling loads bend them vertically and twist the BB), as wide
    as the gap between tyre and inner chainring allows;
  * down tube wide at the BB (68 mm shell), tall at the head tube (horizontal fork loads);
  * seat stays thin and joined 60 mm below the top tube, so the seat tube can flex rearward.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from build123d import (Plane, Cylinder, Cone, Circle, Spline, Vector, Location, Box, Pos, Align, extrude,
                       make_hull, Solid, Ellipse, RectangleRounded, loft, SlotOverall, Rot)
from .core import Component, Bom, Port
from .geometry import Skeleton
from . import hoses

C3 = (Align.CENTER, Align.CENTER, Align.MIN)


@dataclass(frozen=True)
class FrameParams:
    ht_od_top: float = 48.0       # head tube (tapered), IS42 / IS52 integrated bearing seats
    ht_od_bot: float = 60.0
    # main tubes: (width across Y, depth in the side view) at the two ends; corner radius as a
    # fraction of the smaller side; wall at the ends / in the middle, butt length
    tt_od: float = 34.9           # nominal size of the size-proportional rule; scales the sections
    tt_head: tuple = (36.0, 42.0)
    tt_seat: tuple = (29.0, 30.0)
    tt_wall: tuple = (1.3, 0.8)
    dt_od: float = 44.5
    dt_head: tuple = (49.0, 54.0)
    dt_bb: tuple = (58.0, 43.0)
    dt_wall: tuple = (2.7, 1.4, 3.0)    # BB end carries the hose slot; middle set by the bottle-boss holes; BB end / middle / head end (triple-butted)
    butt: float = 85.0            # butted end length, then 40 mm of transition
    st_od: float = 31.8           # seat tube round part; bore = seat post diameter
    st_bb: tuple = (46.0, 34.0)   # seat tube flared at the BB (across Y, fore-aft)
    st_wall: float = 1.8          # below the seat-post insertion zone
    st_flare: float = 150.0       # length of the flare
    st_wall_bb: float = 2.2       # flared bottom end
    st_bore_len: float = 220.0    # reamed 27.2 bore from the top
    # chainstays: sections (width, height) at the BB, behind the chainrings, at the dropout
    cs_bb: tuple = (17.0, 34.0)
    cs_mid: tuple = (17.0, 28.0)
    cs_do: tuple = (15.0, 19.0)
    cs_wall: tuple = (1.8, 1.2)   # at the BB end / rear
    cs_wall_left: tuple = (2.9, 2.1)   # left stay: carries the hose slots
    cs_straight: float = 85.0
    cs_bb_y: float = 25.0         # chainstay axis at the BB shell (|y|)
    cs_ring_y: float = 28.0       # 72 mm behind the BB: between the tyre and the inner ring
    cs_mid_y: float = 35.0        # |y| 140 mm behind the BB (passes inside the chainrings)
    ss_sec: tuple = (12.0, 16.0)  # seat stays (across, in-plane)
    ss_wall: float = 1.1
    ss_top: tuple = (8.5, 17.0)   # seat stays at the seat tube: flattened, so they end flush with its sides
    ss_st_y: float = 11.4         # seat stays at the seat tube (|y|), wishbone-free twin stays
    ss_below_tt: float = 60.0     # seat-stay junction below the top-tube junction (dropped stays)
    ss_straight: float = 110.0    # seat stays keep the dropout width this far from the axle (rotor/caliper room)
    dropout_t: float = 7.0
    st_slot: float = 14.0         # seat-clamp slot length at the back of the seat tube
    bb_od: float = 42.0           # BB shell outside diameter
    fm_tail: float = 26.0         # the rear brake block runs out along the stay over this length
    hose_y_bb: float = -12.0      # rear hose under the BB shell: across (left = -y) and below its centre
    hose_z_bb: float = 33.0
    hose_port_deg: float = 46.0   # slant of the hose through the down-tube port and round the BB: steep = short slots
    hose_bb_deg: float = 42.0
    hose_out: float = 140.0       # exit this far ahead of the axle, slant to the wall, and the fitting at the
    hose_out_deg: float = 34.0    # caliper: slopes outboard and down, shift inboard
    hose_cal: tuple = (0.5, -0.5, 6.0)
    hose_dt: float = 72.0         # slots this far from the BB, in the down tube and in the chainstay
    hose_cs: float = 58.0
    bosses: bool = True           # bottle bosses, hose ports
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
# dt_od / tt_od scale the shaped sections; strength.frame checks the result (ISO 4210-6).
REF_RIDER_KG = 63.6
REF_LEN = {"dt": 608.5, "tt": 528.7}         # BB -> down-tube/head junction; top-tube axis, p50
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


def _sec(pl: Plane, w, h, rf=0.42):
    """Rounded rectangle w (local x) by h (local y); every section has the same edge layout,
    so lofts between them stay clean."""
    return pl * RectangleRounded(w, h, max(min(w, h) * rf, 0.8))


def _shaped(stations, xdir=Vector(0, 1, 0), straight=False):
    """Loft through [(point, tangent, w, h, wall)]: (outer, inner). w is across `xdir`.
    straight: the outside is one ruled taper and the bore is ruled between the butting
    stations (a spline through uneven stations would wave and thin the wall)."""
    def solid(cut):
        faces = []
        use = [stations[0], stations[-1]] if straight and not cut else stations
        for q, tg, w, h, t in use:
            z = tg.normalized()
            x = (xdir - z * xdir.dot(z)).normalized()
            c = t if cut else 0.0
            faces.append(_sec(Plane(origin=q, x_dir=x, z_dir=z), w - 2 * c, h - 2 * c))
        r = loft(faces, ruled=straight).solids()[0]
        return r if r.volume > 0 else Solid(r.wrapped.Reversed())     # OCCT can return it inside out
    return solid(False), solid(True)


def _butted(p0, p1, s0, s1, wall, butt, ext0=0.0, ext1=0.0, trans=40.0):
    """Straight shaped tube from p0 to p1, section s0 -> s1, double-butted."""
    v = p1 - p0
    L, d = v.length, (p1 - p0).normalized()
    ta, tm, tb = wall if len(wall) == 3 else (wall[0], wall[1], wall[0])       # start / middle / end
    out = []
    for a, t in ((-ext0, ta), (butt, ta), (butt + trans, tm), (L - butt - trans, tm), (L - butt, tb), (L + ext1, tb)):
        f = a / L
        out.append((p0 + d * a, d, s0[0] + (s1[0] - s0[0]) * f, s0[1] + (s1[1] - s0[1]) * f, t))
    return _shaped(out, straight=True)


def _stay(pts, secs, walls):
    """Shaped stay through points (spline path), one section and wall per point."""
    path = Spline(*pts, tangents=[(pts[1] - pts[0]).normalized(), (pts[-1] - pts[-2]).normalized()])
    st = []
    for q, (w, h), t in zip(pts, secs, walls):
        st.append((q, path.tangent_at(path.param_at_point(q)), w, h, t))
    return _shaped(st)


def _cs_points(k, p, side):
    """Points of a chainstay's centre line, BB to dropout. The stays reach the dropout width p.cs_straight
    ahead of the axle (outside the rotor's reach)."""
    ax, yd = k.rear_axle, k.std.rear_axle.old / 2 + p.dropout_t / 2
    cs_dir = (Vector(0, 0, 0) - ax).normalized()
    on = lambda d: ax * (d / k.g.chainstay)             # point on the BB-axle line, d behind the BB
    return [_y(on(8.0), side * p.cs_bb_y), _y(on(72.0), side * p.cs_ring_y), _y(on(140.0), side * p.cs_mid_y),
            _y(on(235.0), side * (0.45 * p.cs_mid_y + 0.55 * yd)),
            _y(ax + cs_dir * p.cs_straight, side * (yd - 1.5)), _y(ax + cs_dir * 30, side * yd)]


def _cs_at(k, p, ahead):
    """(point, tangent) of the left chainstay's centre line, `ahead` mm in front of the axle."""
    q = _cs_points(k, p, -1)
    line = Spline(*q, tangents=[(q[1] - q[0]).normalized(), (q[-1] - q[-2]).normalized()])
    at = k.rear_axle * (1 - ahead / k.g.chainstay)
    r = k.rear_axle.normalized()
    return min(((line.position_at(i / 400), line.tangent_at(i / 400)) for i in range(401)), key=lambda v: abs((v[0] - at).dot(r)))


def _exit_point(k, p):
    """(point, normal) on the left chainstay's inner face where the rear hose comes out: on the neutral axis
    of the bending the caliper puts into the stay (a slot in its top face was far over the limit)."""
    c, t = _cs_at(k, p, p.hose_out)
    n = (Vector(0, 1, 0) - t * t.Y).normalized()
    w = p.cs_do[0] + (p.cs_mid[0] - p.cs_do[0]) * 0.5       # its width there (mid-section of the loft)
    return c + n * (w / 2), n, t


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
    bb_out = bb_pl * Cylinder(p.bb_od / 2, bb.shell_w, align=C3)
    bb_in = bb_pl * Pos(0, 0, -1) * Cylinder(bb.shell_id / 2, bb.shell_w + 2, align=C3)
    O = Vector(0, 0, 0)
    # --- main tubes (outer, inner)
    st_top = k.seat_top
    dt_end, tt0, tt1 = k.dt_head, k.tt_seat, k.tt_head
    ft, fd_ = p.tt_od / 34.9, p.dt_od / 44.5             # size-proportional scale of the sections
    sc = lambda sec, f: (sec[0] * f, sec[1] * f)
    dtb = (min(p.dt_bb[0] * fd_, bb.shell_w - 5.0), p.dt_bb[1] * fd_)
    z_ream = k.g.seat_tube_c_top - p.st_bore_len         # below: thin wall; above: 27.2 bore
    # seat tube: elliptical flare at the BB blending into the round tube at z_f
    z_f = p.st_flare
    def flare(t):
        ell = lambda a, w, h: Plane(origin=s * a, x_dir=(0, 1, 0), z_dir=s) * Ellipse(w / 2 - t, h / 2 - t)
        d = p.st_od
        return loft([ell(0.0, *p.st_bb), ell(0.35 * z_f, *(x + (d - x) * 0.12 for x in p.st_bb)),
                     ell(0.75 * z_f, *(x + (d - x) * 0.88 for x in p.st_bb)),
                     Plane(origin=s * z_f, x_dir=(0, 1, 0), z_dir=s) * Circle(d / 2 - t)]).solids()[0]
    st_lo = flare(0.0), flare(p.st_wall_bb)
    st_up = _tube(s * z_f, st_top, p.st_od)
    st_in = _tube(s * (z_f - 1.0), s * (z_ream + 5.0), p.st_od - 2 * p.st_wall)
    tubes = {
        "dt": _butted(O, dt_end, dtb, sc(p.dt_head, fd_), p.dt_wall, p.butt, 0, 15),
        "st": (st_lo[0] + st_up, st_lo[1] + st_in),
        "tt": _butted(tt0, tt1, sc(p.tt_seat, ft), sc(p.tt_head, ft), p.tt_wall, p.butt * 0.8, 10, 15),
    }
    # down and top tube end at the head tube's axis: past it their corners would break through its front
    ahead = Plane(origin=k.head_bottom - k.u * 100, x_dir=k.n, z_dir=k.u) * Box(
        200, 200, 500, align=(Align.MIN, Align.CENTER, Align.MIN))
    for n_ in ("dt", "tt"):
        tubes[n_] = (tubes[n_][0] - ahead, tubes[n_][1])
    # --- stays: chainstays pass between tyre and chainrings, seat stays straight
    ax = k.rear_axle
    yd = ra.old / 2 + p.dropout_t / 2                  # dropout mid-plane
    cs_dir = (Vector(0, 0, 0) - ax).normalized()
    cs_end = ax + cs_dir * 30                          # stays end inside the dropout plate
    ss_top = k.tt_seat - s * p.ss_below_tt
    ss_dir = (ss_top - ax).normalized()
    ss_end = ax + ss_dir * 26
    for side in (1, -1):
        csp = _cs_points(k, p, side)
        mid2 = tuple((a + b) / 2 for a, b in zip(p.cs_mid, p.cs_do))
        t0, t1 = p.cs_wall if side > 0 else p.cs_wall_left
        tubes[f"cs{side}"] = _stay(csp, [p.cs_bb, p.cs_bb, p.cs_mid, mid2, p.cs_do, p.cs_do],
                                   [t0, t0, (t0 + t1) / 2, t1, t1, t1])
        # seat stays stay at the dropout width past the rotor's reach, then converge on the seat tube
        a = _y(ss_end, side * yd)
        b = _y(ss_top + Vector(8 * math.cos(math.radians(k.g.seat_angle)), 0, 0), side * p.ss_st_y)
        m = _y(ax + ss_dir * p.ss_straight, side * (yd - 1.5))
        n_ = m + (b - m) * 0.5
        tubes[f"ss{side}"] = _stay([a, m, n_, b + (b - m).normalized() * 4], [p.ss_sec, p.ss_sec, tuple((a + b) / 2 for a, b in zip(p.ss_sec, p.ss_top)), p.ss_top], [p.ss_wall] * 4)
    # the seat stays and the top tube end inside the seat tube: past its axis they would show on its far side
    fwd = Vector(s.Z, 0, -s.X)
    halves = {n_: Plane(origin=s * -100, x_dir=fwd * sg, z_dir=s) * Box(200, 200, 900, align=(Align.MIN, Align.CENTER, Align.MIN))
              for n_, sg in (("ss1", 1), ("ss-1", 1), ("tt", -1))}
    for n_, far in halves.items():
        tubes[n_] = (tubes[n_][0] - far, tubes[n_][1])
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
    fm = _flat_mount_rear(k, p, cs_dir)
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
    for name, (o, i) in sorted(tubes.items(), key=lambda t: t[0] not in ("st", "dt")):
        # mitred joints: a tube butted against another does not open its wall (seat tube first,
        # then down and top tube against it, stays last)
        keep = keep_big
        if name != "st":
            keep = keep + tubes["st"][0]
        if name not in ("st", "dt"):
            keep = keep + tubes["dt"][0]
        for d in drops:
            keep = keep + d
        if name.startswith("cs"):                          # the caliper's block stays solid
            keep = keep + fm
        outer = outer - (i - keep)
    st_bore = _tube(s * z_ream, st_top, k.std.seatpost.d + 0.1, 0, 2)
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
    # the lower bearing bore runs on below the head tube's end, through the down tube's edge (crown race clearance)
    outer = outer - Plane(origin=k.head_bottom, z_dir=k.u * -1) * Cylinder(23.0, 12, align=C3)
    for c in _flat_mount_cuts(k, p, cs_dir):
        outer = outer - c
    if p.bosses:
        for c in _holes(k, p, dtb, fd_):
            outer = outer - c
    outer = _main_solid(outer, "frame")
    comp = Component("frame", outer, Bom("AC-2100", "フレーム 溶接組立", True, p.material,
                                         "A6061 引抜管 TIG溶接 + T6 熱処理", "BSA68 / IS42-IS52 / 12x142 / FM140",
                                         density_g_cm3=p.density_g_cm3), color=(0.16, 0.36, 0.55))
    comp.ports = frame_ports(k, p)
    comp.slots = [(pl, L_, hoses.SLOT_W) for pl, L_, _ in _hose_slots(k, p, dtb, fd_)] if p.bosses else []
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


BOTTLE_PITCH = 64.0               # two M5 inserts 64 mm apart (open de-facto standard)


def _boss_spots(k, p, dtb, fd_):
    """(point on the tube axis, outward direction, distance to the surface) of the bottle bosses."""
    d = k.dt_head.normalized()
    nd = Vector(-d.Z, 0, d.X)                             # up side of the down tube
    L = k.dt_head.length
    out = []
    for a in (0.36 * L, 0.36 * L + BOTTLE_PITCH):
        h = dtb[1] + (p.dt_head[1] * fd_ - dtb[1]) * a / L
        out.append((d * a, nd, h / 2))
    ns = Vector(k.s.Z, 0, -k.s.X)                        # front of the seat tube
    for a in (165.0, 165.0 + BOTTLE_PITCH):
        out.append((k.s * a, ns, p.st_od / 2))
    return out


def _port(k, p, dtb, fd_, before_head=54.0):
    """Hose entry on the left side of the down tube: point on the tube axis, half width there."""
    L = k.dt_head.length
    a = L - before_head
    return k.dt_head.normalized() * a, (dtb[0] + (p.dt_head[0] * fd_ - dtb[0]) * a / L) / 2


def _holes(k, p, dtb, fd_):
    """Holes for the M5 rivet nuts of two bottle cages (6.9 mm, not welded), the hose entry on the left side of the down tube (on the
    neutral axis of its in-plane bending) and its slots round the BB shell and out of the left chainstay."""
    out = [Plane(origin=q + n * (r - 6), z_dir=n) * Cylinder(3.45, 12, align=C3)
           for q, n, r in _boss_spots(k, p, dtb, fd_)]
    # hose: out of the down tube's underside, under the BB shell, into the left chainstay and out of its inner side
    out += [q for _, _, q in _hose_slots(k, p, dtb, fd_)]
    out.append(Plane(origin=(0, p.hose_y_bb + 5.0, 0), z_dir=(0, 0, -1)) * Pos(0, 0, k.std.bb.shell_id / 2 - 1) * Cylinder(2.1, 12, align=C3))
    return out


def bolt_line_y(k: Skeleton):
    from .wheels import REAR_HUB
    b = k.std.brake
    return abs(REAR_HUB.rotor_z) - b.rotor_t / 2 + b.fm_from_rotor


def _fm_plane(k: Skeleton, cs_dir: Vector):
    """Rear flat-mount face: origin level with the axle on the bolt line, x along the stay toward the BB, z up."""
    up = Vector(-cs_dir.Z, 0, cs_dir.X)
    return Plane(origin=k.rear_axle + up * k.std.brake.fm_rear[0] + Vector(0, -bolt_line_y(k), 0), x_dir=cs_dir, z_dir=up)


def _flat_mount_rear(k: Skeleton, p: FrameParams, cs_dir: Vector):
    """Flat-mount block on the inner side of the left chainstay: its top face takes the caliper, two M5
    bolts come from below, 34 mm apart. Bosses of 14 mm, a slimmer bar between them, and a tail
    that runs out along the stay."""
    b = k.std.brake
    x0, x1 = b.fm_rear[1], b.fm_rear[1] + b.fm_pitch_rear
    r = b.fm_boss_d / 2
    prof = make_hull([e for x, y, q in ((x0, 0, r), (x1, 0, r), (x0, -5.0, r), (x1 + p.fm_tail, -7.0, 2.0))
                      for e in (Pos(x, y) * Circle(q)).edges()])
    # local y of the plane is z x x: check its sense so that the tail leans toward the stay (away from the wheel)
    pl = _fm_plane(k, cs_dir)
    if pl.y_dir.Y > 0:
        pass
    else:
        prof = Rot(180, 0, 0) * prof
    return extrude(pl * Pos(0, 0, -b.fm_stay_t) * prof, b.fm_stay_t, dir=pl.z_dir)


def _flat_mount_cuts(k: Skeleton, p: FrameParams, cs_dir: Vector):
    """Bolt slots (7.2 x 8.7: the caliper is set sideways to the rotor), spot faces under the bolt heads,
    and room above the face for the caliper's foot."""
    b = k.std.brake
    pl = _fm_plane(k, cs_dir)
    x0, x1 = b.fm_rear[1], b.fm_rear[1] + b.fm_pitch_rear
    w, l = b.fm_slot
    out = [pl * Pos(x, 0, -45) * extrude(Rot(0, 0, 90) * SlotOverall(l, w), 60) for x in (x0, x1)]
    out += [pl * Pos(x, 0, -b.fm_stay_t - 12) * Cylinder(7.2, 12, align=C3) for x in (x0, x1)]
    return out + [pl * Pos((x0 + x1) / 2, 0, 0) * extrude(RectangleRounded(50, 15, 4), 9.0)]


def hose_path(k: Skeleton, p: FrameParams, dtb=None, fd_=None, start=None):
    """Rear hose in build coordinates, from the down-tube port (or `start`: points, direction) to the caliper."""
    fd_ = fd_ or p.dt_od / 44.5
    dtb = dtb or (min(p.dt_bb[0] * fd_, k.std.bb.shell_w - 5.0), p.dt_bb[1] * fd_)
    from .wheels import REAR_HUB
    d = k.dt_head.normalized()
    nd = Vector(d.Z, 0, -d.X)                              # underside of the down tube
    q, half = _port(k, p, dtb, fd_)
    r = k.rear_axle.normalized()                           # along the chainstays, backward
    dn = Vector(r.Z, 0, -r.X)                              # normal to the stays
    dn = dn if dn.Z < 0 else dn * -1
    cs_dir = r * -1
    pl = _fm_plane(k, cs_dir)
    b = k.std.brake
    y = bolt_line_y(k) - abs(REAR_HUB.rotor_z) - hoses.CAL_Y + p.hose_cal[2]
    sy = 1 if pl.y_dir.Y > 0 else -1
    end = pl.from_local_coords((b.fm_rear[1] + b.fm_pitch_rear / 2 + hoses.CAL_X, sy * y, hoses.CAL_Z))
    Y = lambda v: Vector(0, v, 0)
    m = (nd + dn).normalized()                             # past the BB shell
    on = lambda s, y_, o: r * s + Y(y_) + dn * o           # s behind the BB, o below the stay's axis
    L = k.g.chainstay
    ca, sa = math.cos(math.radians(p.hose_port_deg)), math.sin(math.radians(p.hose_port_deg))
    cb, sb = math.cos(math.radians(p.hose_bb_deg)), math.sin(math.radians(p.hose_bb_deg))
    ce, ne, te = _exit_point(k, p)                         # out of the chainstay's inner face
    a4 = math.radians(p.hose_out_deg)
    t4 = te * math.cos(a4) + ne * math.sin(a4)
    i1 = q + Y(-half)
    t1 = d * -ca + Y(sa)               # through the port, slanting inward
    h2 = _dt_half(k, p, dtb, fd_, p.hose_dt)
    i2, t2 = d * p.hose_dt + nd * h2 + Y(p.hose_y_bb), d * -cb + nd * sb             # out of the underside
    i3, t3 = on(p.hose_cs, -27.5, p.cs_bb[1] / 2), r * cb + dn * -sb                 # into the chainstay
    pts = [i1 - t1 * 26.0, i1 - t1 * 9.0, i1 + t1 * 7.0,
           d * (0.62 * k.dt_head.length) + Y(-7.0), d * (p.hose_dt + 75.0) + Y(p.hose_y_bb),
           i2 - t2 * 7.0, i2 + t2 * 5.0, m * p.hose_z_bb + Y(p.hose_y_bb - 7.0), i3 - t3 * 5.0, i3 + t3 * 6.0,
           _cs_at(k, p, L - 135.0)[0], _cs_at(k, p, p.hose_out + 58.0)[0], ce - t4 * 8.0, ce, end]
    t0 = t1
    te_ = r + Y(-p.hose_cal[0]) + pl.z_dir * -p.hose_cal[1]
    if start is not None:
        pts, t0 = [*start[0], *pts[1:]], start[1]
    return hoses.spline(pts, t0, te_)


def _hose_slots(k, p, dtb, fd_):
    """(plane, length, solid) of the slots in the down tube's left side and underside, the chainstay's underside and inner side."""
    path = hose_path(k, p, dtb, fd_)
    d = k.dt_head.normalized()
    nd = Vector(d.Z, 0, -d.X)
    r = k.rear_axle.normalized()
    dn = Vector(r.Z, 0, -r.X)
    dn = dn if dn.Z < 0 else dn * -1
    L, a, h = k.dt_head.length, p.hose_dt, _dt_half(k, p, dtb, fd_, p.hose_dt)
    q, half = _port(k, p, dtb, fd_)
    side = Vector(0, -1, 0)
    return [hoses.slot(path, q + side * half, side, p.dt_wall[2], 24.0),
            hoses.slot(path, d * a + nd * h + Vector(0, p.hose_y_bb, 0), nd, p.dt_wall[0]),
            hoses.slot(path, r * p.hose_cs + dn * (p.cs_bb[1] / 2) + Vector(0, -27.5, 0), dn, p.cs_wall_left[0]),
            hoses.slot(path, *_exit_point(k, p)[:2], p.cs_wall_left[1])]


def _dt_half(k, p, dtb, fd_, a):
    """Half depth of the down tube, a mm from the BB."""
    return (dtb[1] + (p.dt_head[1] * fd_ - dtb[1]) * a / k.dt_head.length) / 2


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
    cs_dir = (Vector(0, 0, 0) - ax).normalized()
    b = k.std.brake
    ports["flat_mount_rear"] = Port(Location(_fm_plane(k, cs_dir) * Pos(b.fm_rear[1] + b.fm_pitch_rear / 2, 0, 0)),
                                    "flat_mount_stay", b.fm_pitch_rear)
    # FD braze-on: tab outer face
    big = k.std.drive.rings[0]
    r_ring = k.std.drive.chain_pitch / (2 * math.sin(math.pi / big))
    c = k.s * (r_ring + 22)
    ports["fd_mount"] = Port(Location(Plane(origin=c + Vector(0, p.st_od / 2 + 3, 0), x_dir=k.s, z_dir=(0, 1, 0))),
                             "fd_braze_on", 0)
    return ports
