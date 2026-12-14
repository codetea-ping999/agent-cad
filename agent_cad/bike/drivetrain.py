"""Drivetrain: crankset (forged arms, machined rings), BSA cups, 12-speed cassette, chain,
rear derailleur on the hanger, braze-on front derailleur, pedals.

Chainrings, cassette cogs and derailleur pulleys use bd_warehouse.sprocket (Apache-2.0,
parametric roller-chain sprocket profile). The crankset and cassette are built in the
BB / rear-axle frames (Z along +Y of the bicycle) and mated; the chain path is solved
from the placed ring, cog and pulleys (tangent lines and wrap arcs, an even number of
links).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from build123d import (Plane, Cylinder, Box, Pos, Rot, Align, Location, Vector, RectangleRounded, Circle, loft,
                       extrude, Sketch, Rectangle, PolarLocations, SlotCenterToCenter)
from bd_warehouse.sprocket import Sprocket
from .core import Component, Bom, Port

C3 = (Align.CENTER, Align.CENTER, Align.MIN)
CC = (Align.CENTER, Align.CENTER, Align.CENTER)
ALU, BLACK, STEEL, DARK = (0.78, 0.79, 0.8), (0.09, 0.09, 0.1), (0.62, 0.64, 0.66), (0.25, 0.26, 0.28)


def pitch_r(teeth, pitch=12.7):
    return pitch / (2 * math.sin(math.pi / teeth))


@dataclass(frozen=True)
class DriveState:
    ring: int = 0                 # index into rings (0 = big)
    cog: int = 6                  # index into cogs (0 = 11T)
    crank_deg: float = 20.0       # right crank angle from forward-horizontal, + = pedalling forward


def ring_z(d, i):
    return d.chainline + d.ring_spacing / 2 - i * d.ring_spacing


def cog_z(d, i, n=None):
    n = n or len(d.cogs)
    return d.chainline + (n - 1) / 2 * d.cog_pitch - i * d.cog_pitch


_SPROCKETS = {}


def sprocket(teeth, thickness, bore):
    key = (teeth, thickness, bore)
    if key not in _SPROCKETS:
        _SPROCKETS[key] = Sprocket(teeth, 12.7, 7.75, clearance=0.1, thickness=thickness, bore_diameter=bore)
    return _SPROCKETS[key]


# ------------------------------------------------------------------------------ crankset
def crank_arm(L, side, z_in, t=14.0):
    """Forged arm in the BB frame (Z = +Y bike): spindle boss at the origin, pedal boss at
    x = L, inner face at |z| = z_in. Tapered rounded-rectangle section (I-beam simplified)."""
    s = 1 if side > 0 else -1
    pl0 = Plane(origin=(14, 0, s * (z_in + t / 2)), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    arm = loft([pl0 * RectangleRounded(22, t, 4), pl0.offset(L - 26) * RectangleRounded(16, t - 2, 4)])
    boss = Pos(0, 0, s * z_in) * Cylinder(18, t, align=C3 if s > 0 else (Align.CENTER, Align.CENTER, Align.MAX))
    pboss = Pos(L, 0, s * z_in) * Cylinder(10, t - 2, align=C3 if s > 0 else (Align.CENTER, Align.CENTER, Align.MAX))
    arm = arm + boss + pboss
    arm = arm - Cylinder(12.05, 200, align=CC)                        # 24 mm spindle bore
    arm = arm - Pos(L, 0, 0) * Cylinder(7.0, 400, align=CC)            # 9/16" pedal thread (tap ~14)
    return arm


def spider(z, bcd=110.0):
    sk = Circle(30) + (Sketch() + [loc * Rectangle(bcd / 2, 12, align=(Align.MIN, Align.CENTER))
                                   for loc in PolarLocations(0, 4, start_angle=45)])
    sk = sk + (Sketch() + [loc * Circle(7) for loc in PolarLocations(bcd / 2, 4, start_angle=45)])
    sk = sk - Circle(12.05) - (Sketch() + [loc * Circle(5.1) for loc in PolarLocations(bcd / 2, 4, start_angle=45)])
    return Pos(0, 0, z) * extrude(sk, 6.0, both=True)


def crankset(k, st: DriveState):
    d, bb = k.std.drive, k.std.bb
    rot = Rot(0, 0, st.crank_deg)
    comps = []
    d.q_factor_ref / 2 if hasattr(d, "q_factor_ref") else 73.0
    z_in = ring_z(d, 0) + 5.0
    right = rot * (crank_arm(d.crank_l, 1, z_in) + spider(ring_z(d, 0) + 4.4))
    left = rot * Rot(0, 0, 180) * crank_arm(d.crank_l, -1, z_in)
    spindle = Pos(0, 0, -(z_in + 14)) * Cylinder(12.0, 2 * (z_in + 14), align=C3) - Cylinder(9.0, 400, align=CC)
    port = {"bb": Port(Location(), "BSA68", bb.shell_w)}

    def add(name, shape, bom, col):
        c = Component(name, shape, bom, dict(port), col, group="drivetrain")
        comps.append(c)

    add("crank_right", right, Bom("AC-2501", f"クランク 右（スパイダー一体）{d.crank_l:g}", True, "A6061-T6",
                                  "熱間型鍛造＋機械加工＋T6", "24 mm spindle / 4-arm 110 BCD", density_g_cm3=2.7), DARK)
    add("crank_left", left, Bom("AC-2501", f"クランク 左 {d.crank_l:g}", True, "A6061-T6", "熱間型鍛造＋機械加工＋T6",
                                "24 mm spindle", density_g_cm3=2.7), DARK)
    add("crank_spindle", spindle, Bom("", "クランク軸 24 mm（右クランク圧入）", False, "SCM435",
                                      standard="24 mm", density_g_cm3=7.85), STEEL)
    for i, (n, num) in enumerate(zip(d.rings, ("AC-2502", "AC-2503"))):
        sp = rot * Pos(0, 0, ring_z(d, i)) * sprocket(n, 1.8, 2 * pitch_r(n) - 52 if n > 40 else 2 * pitch_r(n) - 30)
        add(f"chainring_{n}", sp, Bom(num, f"チェーンリング {n}T 12速", True, "A7075-T6", "機械加工＋硬質アルマイト",
                                      "110 BCD 4-arm", density_g_cm3=2.81), (0.15, 0.15, 0.16))
    # BSA cups: outboard bearings, 41 mm, flange on the shell faces
    for s in (1, -1):
        cup = Pos(0, 0, s * bb.shell_w / 2) * (Cylinder(20.5, 14 * 1, align=C3 if s > 0 else
                                                        (Align.CENTER, Align.CENTER, Align.MAX))
                                                - Cylinder(12.1, 100, align=CC))
        add("bb_cup_right" if s > 0 else "bb_cup_left", cup,
            Bom("", "BBカップ BSA 68（外付けベアリング）", False, "A6061", standard="BSA 1.37x24 / 24 mm",
                density_g_cm3=4.0), BLACK)
    return comps


def pedal(k, side):
    """Road pedal envelope on a 9/16" spindle (platform 70 x 62 x 12)."""
    s = 1 if side > 0 else -1
    body = Pos(0, 0, s * 30) * Box(70, 62, 12, align=CC)
    body = body + Pos(0, 0, 0) * Cylinder(7, s * 20 if s > 0 else 20, align=C3 if s > 0 else
                                          (Align.CENTER, Align.CENTER, Align.MAX))
    body = body + Pos(0, 0, s * 12) * Cylinder(9, 36, align=C3 if s > 0 else (Align.CENTER, Align.CENTER, Align.MAX))
    return body


def pedals(k, st: DriveState, cranks):
    d = k.std.drive
    out = []
    z_in = ring_z(d, 0) + 5.0
    for s, ang in ((1, st.crank_deg), (-1, st.crank_deg + 180)):
        a = math.radians(ang)
        # crank frame: local y = bike -Z, so a positive angle moves the pedal from forward toward down
        x, ylocal = d.crank_l * math.cos(a), d.crank_l * math.sin(a)
        z_face = s * (z_in + 14)
        loc = Location((x, ylocal, z_face))
        c = Component("pedal_right" if s > 0 else "pedal_left", Location((0, 0, 0)) * pedal(k, s),
                      Bom("", "ペダル（ビンディング）", False, standard="9/16\"x20 UNF", mass_g=125.0),
                      {"bb": Port(loc.inverse(), "BSA68", k.std.bb.shell_w)}, BLACK, group="drivetrain")
        out.append(c)
    return out


# ------------------------------------------------------------------------------ cassette
def cassette(k):
    d = k.std.drive
    out = []
    for i, n in enumerate(d.cogs):
        bore = 34.9 if n < 16 else max(34.9, 2 * pitch_r(n) - 30)
        bore = 34.9 + 0.2 if n < 16 else bore
        sp = Pos(0, 0, cog_z(d, i)) * sprocket(n, 1.6, bore)
        c = Component(f"cog_{n:02d}", sp, Bom("", f"カセット {d.cogs[0]}-{d.cogs[-1]}T 12速", False, "SCM",
                                              standard="12s road freehub", mass_g=None, density_g_cm3=7.85),
                      {"axle": Port(Location(), "axle_12x142", 142.0)}, STEEL, group="drivetrain")
        out.append(c)
    # spider carriers for the large cogs (aluminium, simplified ring)
    return out


# ------------------------------------------------------------------------------ chain path
def _arc_pts(c, r, a0, a1, cw, n=None):
    """Points on an arc from angle a0 to a1 going clockwise (cw=True) or counter-clockwise."""
    if cw:
        while a1 > a0:
            a1 -= 2 * math.pi
    else:
        while a1 < a0:
            a1 += 2 * math.pi
    n = n or max(2, int(abs(a1 - a0) * r / 2.0))
    return [(c[0] + r * math.cos(a0 + (a1 - a0) * i / n), c[1] + r * math.sin(a0 + (a1 - a0) * i / n))
            for i in range(n + 1)]


def _tangent(c1, r1, w1, c2, r2, w2):
    """Tangent line from circle 1 to circle 2 for a belt that wraps circle i with sense w_i
    (+1 = counter-clockwise, -1 = clockwise, in the (x, z) side view seen from +Y...)."""
    # use the general formula: find unit normal n such that (c2 - c1).n = s1 r1 - s2 r2 where the
    # contact points are c_i + s_i r_i n; belt direction tangent t = rot(n)
    dx, dz = c2[0] - c1[0], c2[1] - c1[1]
    D = math.hypot(dx, dz)
    s1, s2 = -w1, -w2
    k_ = (s1 * r1 - s2 * r2) / D
    a = math.atan2(dz, dx)
    best = None
    for sgn in (1, -1):
        phi = a + sgn * math.acos(max(-1.0, min(1.0, k_)))
        n = (math.cos(phi), math.sin(phi))
        p1 = (c1[0] + s1 * r1 * n[0], c1[1] + s1 * r1 * n[1])
        p2 = (c2[0] + s2 * r2 * n[0], c2[1] + s2 * r2 * n[1])
        # travel direction p1 -> p2 must match wrap sense on circle 1: cross(r1vec, dir) sign = w1
        rv = (p1[0] - c1[0], p1[1] - c1[1])
        dv = (p2[0] - p1[0], p2[1] - p1[1])
        cr = rv[0] * dv[1] - rv[1] * dv[0]
        if cr * w1 > 0:
            best = (p1, p2)
    return best


def chain_path(nodes):
    """nodes: [(centre(x,z), r, wrap, y)] in travel order (closed). Returns [(x, y, z)] polyline."""
    pts = []
    m = len(nodes)
    tans = [_tangent(nodes[i][0], nodes[i][1], nodes[i][2], nodes[(i + 1) % m][0], nodes[(i + 1) % m][1],
                     nodes[(i + 1) % m][2]) for i in range(m)]
    for i in range(m):
        c, r, w, y = nodes[i]
        p_in = tans[i - 1][1]
        p_out = tans[i][0]
        a0 = math.atan2(p_in[1] - c[1], p_in[0] - c[0])
        a1 = math.atan2(p_out[1] - c[1], p_out[0] - c[0])
        arc = _arc_pts(c, r, a0, a1, cw=(w < 0))
        pts += [(x, y, z) for x, z in arc]
        # straight run to the next node: y interpolates
        yn = nodes[(i + 1) % m][3]
        pts.append((tans[i][1][0], yn, tans[i][1][1]))
    return pts


def _resample(pts, n):
    P = [Vector(*p) for p in pts] + [Vector(*pts[0])]
    seg = [(P[i + 1] - P[i]).length for i in range(len(P) - 1)]
    L = sum(seg)
    step = L / n
    out, acc, i = [], 0.0, 0
    for j in range(n):
        s = j * step
        while acc + seg[i] < s and i < len(seg) - 1:
            acc += seg[i]
            i += 1
        t = (s - acc) / seg[i] if seg[i] else 0
        out.append(P[i] + (P[i + 1] - P[i]) * t)
    return out, L


def link_shape(inner: bool, d):
    """One chain link between rollers 0 and pitch along X, plates normal to Y (bike frame):
    two plates + roller/pin at the start."""
    p = d.chain_pitch
    gap = d.chain_inner_w if inner else d.chain_inner_w + 2 * 0.75
    t = 0.75
    plate = extrude(Plane.XZ * SlotCenterToCenter(p, 7.2 if inner else 6.6), t / 2, both=True)
    plate = Pos(p / 2, 0, 0) * plate
    shp = Pos(0, gap / 2 + t / 2, 0) * plate + Pos(0, -(gap / 2 + t / 2), 0) * plate
    roller = Plane(origin=(0, -gap / 2, 0), z_dir=(0, 1, 0)) * Cylinder(d.roller_d / 2, gap, align=C3)
    pin = Plane(origin=(0, -(d.chain_outer_w / 2), 0), z_dir=(0, 1, 0)) * Cylinder(1.8, d.chain_outer_w, align=C3)
    return shp + roller + pin if inner else shp + pin


# ------------------------------------------------------------------------------ derailleurs
def rd_pulleys(k, axle: Vector, d, st: DriveState, cage_deg=-70.0, cage_len=72.0):
    """Pulley centres of the rear derailleur for a cage angle: (upper, lower, pitch r, y)."""
    rc = pitch_r(d.cogs[st.cog])
    y = cog_z(d, st.cog)
    pr = pitch_r(12)
    up = Vector(axle.X + 6, y, axle.Z - (rc + pr + 10))     # B-gap: 10 mm between pitch circles
    cage_dir = Vector(math.cos(math.radians(cage_deg)), 0, math.sin(math.radians(cage_deg)))
    return up, up + cage_dir * cage_len, pr, y


def rear_derailleur(k, axle: Vector, d, st: DriveState, hanger_pt: Vector, cage_len=72.0, cage_deg=-70.0):
    """Simplified rear derailleur: B-knuckle on the hanger, parallelogram link out and down to
    the cage pivot, cage with two 12T pulleys in the chain plane of the selected cog.
    Returns (body, cage, [pulleys], (upper centre, lower centre, pulley pitch radius, y))."""
    up, lo, pr, y = rd_pulleys(k, axle, d, st, cage_deg, cage_len)
    cage_dir = (lo - up).normalized()
    pulleys = [Plane(origin=(c.X, y, c.Z), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * sprocket(12, 2.0, 5.0)
               for c in (up, lo)]
    cage = None
    for side in (1, -1):
        pl = Plane(origin=(up.X, y + side * 4.2, up.Z), x_dir=cage_dir, z_dir=(0, 1, 0))
        plate = pl * extrude(Pos(cage_len / 2, 0) * SlotCenterToCenter(cage_len, 2 * pr + 4), 0.5, both=True)
        cage = plate if cage is None else cage + plate
    for c in (up, lo):                                      # pulley bolts join the plates
        cage = cage + Plane(origin=(c.X, y - 4.2, c.Z), z_dir=(0, 1, 0)) * Cylinder(3.0, 8.4, align=C3)
    knuckle = Plane(origin=hanger_pt, z_dir=(0, 1, 0)) * Cylinder(9, 14, align=C3)
    pk = Vector(hanger_pt.X, hanger_pt.Y + 10, hanger_pt.Z)
    pp = Vector(up.X + 8, max(y + 12, d.chainline + (len(d.cogs) - 1) / 2 * d.cog_pitch + 8), up.Z + 6)
    v = pp - pk
    body = knuckle + Plane(origin=pk, z_dir=v.normalized()) * Box(20, 12, v.length, align=C3)
    body = body + Plane(origin=(up.X, y + 4.7, up.Z), z_dir=(0, 1, 0)) * Cylinder(10, pp.Y + 6 - (y + 4.7), align=C3)
    return body, cage, pulleys, (up, lo, pr, y)


def hanger(k, ax: Vector, yd_out: float):
    """Derailleur hanger (AC-2109): 6 mm plate on the outside of the drive dropout, round
    the axle, with an M10x1 boss 28 mm below the axle. Returns (shape, RD mount point)."""
    pl = Plane(origin=(ax.X, yd_out, ax.Z), x_dir=(1, 0, 0), z_dir=(0, 1, 0))   # local y = bike -Z
    sk = Pos(-3, 14) * SlotCenterToCenter(28, 20, rotation=90) + Circle(11)
    plate = pl * extrude(sk, 6.0)
    plate = plate - pl * Cylinder(6.1, 20, align=CC)
    boss = Vector(ax.X - 3, yd_out + 6, ax.Z - 28)
    plate = plate - Plane(origin=boss, z_dir=(0, 1, 0)) * Cylinder(4.25, 30, align=CC)
    return plate, boss


def front_derailleur(k, d, mount: Location, ring_c: Vector, st: DriveState):
    """Braze-on FD envelope: clamp body on the seat-tube tab, cage plates straddling the
    chain 3 mm above the big ring's teeth, behind the seat tube's line."""
    rr = pitch_r(d.rings[0])
    zc = ring_z(d, st.ring)
    a = math.radians(102.0)
    cx, cz = ring_c.X + (rr + 12) * math.cos(a), ring_c.Z + (rr + 12) * math.sin(a)
    body = None
    for dy in (-4.6, 5.4):
        pl = Plane(origin=(cx, zc + dy, cz), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
        plate = pl * Rot(0, 0, -12) * extrude(SlotCenterToCenter(56, 14), 0.5, both=True)
        body = plate if body is None else body + plate
    m = mount.position
    y0 = m.Y
    clamp = Plane(origin=(m.X, y0, m.Z), z_dir=(0, 1, 0)) * Box(22, 16, 10, align=C3)
    Vector(cx, 0, cz + 9)
    arm_len = (zc + 5.9) - y0
    link = Plane(origin=(cx, y0, cz + 9), z_dir=(0, 1, 0)) * Box(22, 10, arm_len, align=C3)
    v = Vector(m.X - cx, 0, m.Z - (cz + 9))
    web = Plane(origin=(cx, y0 + 5, cz + 9), x_dir=v.normalized(), z_dir=(0, 1, 0)) * \
        Pos(v.length / 2, 0, 0) * Box(v.length + 10, 10, 10, align=CC)
    return body + clamp + link + web
