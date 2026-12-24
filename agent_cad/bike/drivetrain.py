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
                       extrude, Sketch, Rectangle, PolarLocations, SlotCenterToCenter, Polyline, make_face)
from bd_warehouse.sprocket import Sprocket
from .core import Component, Bom, Port
from ..materials import MATERIALS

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
@dataclass(frozen=True)
class CrankParams:
    """Forged A7075-T6 arm. The ISO 4210-8 load (1800 N, 65 mm outboard of the pedal face, arm at
    45 deg) bends the arm in both planes and twists it with the same 92 N m all along, so the
    section stays wide to the pedal end (strength.crank)."""
    root: tuple = (33.0, 14.5)     # section at the spindle end (in the crank plane, across)
    mid: tuple = (29.5, 14.0)
    tip: tuple = (25.5, 14.0)
    boss_r: float = 21.0
    boss_t: float = 17.0
    pedal_r: float = 13.5
    q: float = 146.0               # pedal face to pedal face
    material: str = "A7075-T6"


CRANK = CrankParams()
RING_T = 2.0


def crank_faces(d, p: CrankParams = CRANK):
    """(inner face of the spindle boss, outer (pedal) face at the tip), both |z| from the mid plane."""
    return ring_z(d, 0) + 5.0, p.q / 2


def crank_arm(L, side, z_in, p: CrankParams = CRANK):
    """Forged arm in the BB frame (Z = +Y bike as built): spindle boss at the origin, pedal boss
    at x = L. The arm flares outward from the boss to the pedal face (Q factor)."""
    s = 1 if side > 0 else -1
    z_out = p.q / 2
    zr, zt = z_in + p.boss_t / 2, z_out - p.tip[1] / 2
    secs = []
    for f, sec in ((0.0, p.root), (0.5, p.mid), (1.0, p.tip)):
        x = 6.0 + (L - 6.0) * f
        z = zr + (zt - zr) * (3 * f ** 2 - 2 * f ** 3)
        secs.append(Plane(origin=(x, 0, s * z), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) *
                    RectangleRounded(sec[0], sec[1], min(sec) * 0.33))
    arm = loft(secs)
    cyl = lambda r, a, b: Pos(0, 0, min(s * a, s * b)) * Cylinder(r, abs(b - a), align=C3)
    arm = arm + cyl(p.boss_r, z_in, z_in + p.boss_t) + Pos(L, 0, 0) * cyl(p.pedal_r, z_out - p.tip[1], z_out)
    arm = arm - Cylinder(12.05, 200, align=CC)                         # 24 mm spindle bore
    arm = arm - Pos(L, 0, 0) * Cylinder(7.0, 400, align=CC)            # 9/16" pedal thread (tap ~14)
    return arm.solids()[0]


def pinch(arm, z_in, p: CrankParams = CRANK):
    """Left arm: clamp slot opposite the arm and two M5 pinch bolts across it."""
    z0 = -(z_in + p.boss_t)
    ear = Pos(-p.boss_r - 1.5, 0, z0) * Box(13, 24, p.boss_t, align=C3)
    arm = arm + (ear - Cylinder(12.05, 400, align=CC))
    arm = arm - Pos(-p.boss_r - 2, 0, z0 - 1) * Box(24, 2.0, p.boss_t + 2, align=C3)
    for z in (z0 + 4.6, z0 + p.boss_t - 4.6):
        arm = arm - Plane(origin=(-p.boss_r - 2.6, -20, z), z_dir=(0, 1, 0)) * Cylinder(2.1, 20, align=C3)
        arm = arm - Plane(origin=(-p.boss_r - 2.6, 0, z), z_dir=(0, 1, 0)) * Cylinder(2.75, 20, align=C3)
        arm = arm - Plane(origin=(-p.boss_r - 2.6, 8.5, z), z_dir=(0, 1, 0)) * Cylinder(4.6, 20, align=C3)
    return arm.solids()[0]


def spider(z, z_cup, z_top, bcd=110.0, t=5.0):
    """Four-arm spider. The rings bolt to the two faces of its outer pads (plane z, thickness t);
    inboard of r = 34 the arms step outboard of z_cup so that they pass over the BB cup."""
    pts = PolarLocations(bcd / 2, 4, start_angle=45)

    def arms(r0, r1, w0, w1, core=None):
        sk = Circle(core) if core else Sketch()
        for a in (45, 135, 225, 315):
            sk = sk + Rot(0, 0, a) * make_face(Polyline((r0, -w0), (r1, -w1), (r1, w1), (r0, w0), close=True))
        return sk
    pads = arms(36.0, bcd / 2 - 3, 8.2, 6.5) + (Sketch() + [loc * Circle(7.5) for loc in pts])
    s = Pos(0, 0, z - t / 2) * extrude(pads - (Sketch() + [loc * Circle(5.05) for loc in pts]), t)
    s = s + Pos(0, 0, z - t / 2) * extrude(arms(36.0, 44.0, 8.2, 7.6), z_top - z + t / 2)
    return s + Pos(0, 0, z_cup) * extrude(arms(14.0, 44.0, 10.5, 7.6, 24.0) - Circle(12.05), z_top - z_cup)


def chainring(teeth, bcd=110.0, t=RING_T):
    """Machined chainring with tabs down to the 110 mm bolt circle (the first design's 50T ring
    was cut to an inner radius of 75 mm and never reached the bolts at 55 mm)."""
    pr = pitch_r(teeth)
    rim_in = pr - 13.5                              # rim under the teeth
    blank = sprocket(teeth, t, 60.0)
    bolts = PolarLocations(bcd / 2, 4, start_angle=45)
    if rim_in < bcd / 2 + 4:                         # small ring: plain ring round the bolts
        inner = Circle(bcd / 2 - 7.5)
        cut = inner
    else:
        keep = Sketch() + [loc * Circle(8.0) for loc in bolts]
        for a in (45, 135, 225, 315):               # splayed legs, one pair per bolt
            for da in (-15.0, 15.0):
                b0, r1 = math.radians(a), rim_in + 3
                b1 = math.radians(a + da)
                p0 = Vector(bcd / 2 * math.cos(b0), bcd / 2 * math.sin(b0))
                p1 = Vector(r1 * math.cos(b1), r1 * math.sin(b1))
                v = p1 - p0
                keep = keep + Pos((p0.X + p1.X) / 2, (p0.Y + p1.Y) / 2) * \
                    Rot(0, 0, math.degrees(math.atan2(v.Y, v.X))) * Rectangle(v.length + 2, 7.0)
        cut = Circle(rim_in) - keep
    ring = blank - extrude(cut, 5, both=True)
    ring = ring - extrude(Sketch() + [loc * Circle(5.05) for loc in bolts], 5, both=True)
    return ring.solids()[0]


def crankset(k, st: DriveState, p: CrankParams = CRANK):
    d, bb = k.std.drive, k.std.bb
    rot = Rot(0, 0, st.crank_deg)
    comps = []
    z_in, _ = crank_faces(d, p)
    z_sp = (ring_z(d, 0) + ring_z(d, 1)) / 2          # spider between the rings, joined to the arm's boss
    t_sp = d.ring_spacing - RING_T
    z_cup = bb.shell_w / 2 + 11.5 + 0.7               # clear of the outboard bearing cup
    right = rot * (crank_arm(d.crank_l, 1, z_in, p) + spider(z_sp, z_cup, z_in + 1.0, t=t_sp)).solids()[0]
    left = rot * Rot(0, 0, 180) * pinch(crank_arm(d.crank_l, -1, z_in, p), z_in, p)
    zs = z_in + p.boss_t
    spindle = Pos(0, 0, -zs) * Cylinder(12.0, 2 * zs, align=C3) - Cylinder(9.5, 400, align=CC)
    port = {"bb": Port(Location(), "BSA68", bb.shell_w)}
    rho = MATERIALS[p.material].density_g_cm3

    def add(name, shape, bom, col):
        c = Component(name, shape, bom, dict(port), col, group="drivetrain")
        comps.append(c)

    add("crank_right", right, Bom("AC-2501", f"クランク 右（スパイダー一体）{d.crank_l:g}", True, p.material,
                                  "熱間型鍛造＋機械加工＋T6", "24 mm spindle / 4-arm 110 BCD", density_g_cm3=rho), DARK)
    add("crank_left", left, Bom("AC-2504", f"クランク 左 {d.crank_l:g}", True, p.material, "熱間型鍛造＋機械加工＋T6",
                                "24 mm spindle / 2xM5 pinch", density_g_cm3=rho), DARK)
    add("crank_spindle", spindle, Bom("", "クランク軸 24 mm（右クランク圧入）", False, "SCM435",
                                      standard="24 mm", density_g_cm3=7.85), STEEL)
    pre = Pos(0, 0, -z_in) * (Cylinder(16.0, z_in - bb.shell_w / 2 - 11.5, align=C3) - Cylinder(12.05, 100, align=CC))
    add("crank_preload_ring", pre, Bom("", "クランク予圧リング（左）", False, "A6061", standard="24 mm", density_g_cm3=2.7), BLACK)
    for i, (n, num) in enumerate(zip(d.rings, ("AC-2502", "AC-2503"))):
        add(f"chainring_{n}", rot * Pos(0, 0, ring_z(d, i)) * chainring(n),
            Bom(num, f"チェーンリング {n}T 12速", True, "A7075-T6", "機械加工＋硬質アルマイト",
                "110 BCD 4-arm", density_g_cm3=2.81), (0.15, 0.15, 0.16))
    zb = ring_z(d, 0) + RING_T / 2
    for j, loc in enumerate(PolarLocations(55.0, 4, start_angle=45)):
        L_ = d.ring_spacing + RING_T
        bolt = Cylinder(5.0, L_, align=C3) - Pos(0, 0, -1) * Cylinder(3.0, L_ + 2, align=C3) + \
            Pos(0, 0, L_) * Cylinder(6.6, 1.6, align=C3) + Pos(0, 0, -1.6) * Cylinder(6.6, 1.6, align=C3)
        add(f"ring_bolt_{j}", rot * loc * Pos(0, 0, zb - L_) * bolt,
            Bom("", "チェーンリングボルト M8", False, "A7075", standard="M8x0.75", density_g_cm3=2.81), BLACK)
    # BSA cups: outboard bearings, 41 mm, flange on the shell faces
    for s in (1, -1):
        cup = Pos(0, 0, s * bb.shell_w / 2) * (Cylinder(20.5, 11.5, align=C3 if s > 0 else
                                                        (Align.CENTER, Align.CENTER, Align.MAX))
                                                - Cylinder(12.05, 100, align=CC))
        thread = Pos(0, 0, s * (bb.shell_w / 2 - 14)) * Cylinder(bb.shell_id / 2, 14, align=C3 if s > 0 else
                                                               (Align.CENTER, Align.CENTER, Align.MAX))
        thread = thread - Cylinder(bb.shell_id / 2 - 2.0, 200, align=CC)
        add("bb_cup_right" if s > 0 else "bb_cup_left", cup + thread,
            Bom("", "BBカップ BSA 68（外付けベアリング）", False, "A6061", standard="BSA 1.37x24 / 24 mm",
                density_g_cm3=3.2), BLACK)
    return comps


PEDAL_STANCE = 53.0          # crank face to the middle of the platform (cleat centre), mm


def pedal(k, side):
    """Clipless road pedal envelope: 9/16" spindle screwed into the arm, bearing barrel, platform
    62 mm wide whose middle is PEDAL_STANCE out from the crank face."""
    s = 1 if side > 0 else -1
    al = C3 if s > 0 else (Align.CENTER, Align.CENTER, Align.MAX)
    pl = lambda z: Pos(0, 0, s * z)
    prof = make_face(Polyline((-36, 2), (-30, 8), (14, 7), (38, 1), (38, -5), (10, -8), (-26, -9), (-36, -4), close=True))
    prof = Rot(180, 0, 0) * prof if s < 0 else prof
    body = pl(PEDAL_STANCE - 31) * extrude(prof, 62.0)          # turned over, the face looks outward
    # seen from above: round toe, waisted sides, narrower heel (cleat hook)
    zc = s * PEDAL_STANCE
    plan = make_face(Polyline((39, zc - 15), (39, zc + 15), (30, zc + 26), (8, zc + 31), (-20, zc + 28), (-36, zc + 21),
                              (-36, zc - 21), (-20, zc - 28), (8, zc - 31), (30, zc - 26), close=True))
    body = body & (Plane(origin=(0, 0, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * extrude(plan, 40.0, both=True))
    body = body - pl(PEDAL_STANCE - 31 + 44) * extrude(SlotCenterToCenter(20, 9), 30, both=True)
    body = body + pl(6) * Cylinder(8.5, PEDAL_STANCE + 31 - 6, align=al)
    return body + pl(0) * Cylinder(9.0, 6.0, align=al) + pl(-13) * Cylinder(7.0, 13.0, align=al)


def pedals(k, st: DriveState, cranks):
    d = k.std.drive
    out = []
    _, z_ped = crank_faces(d)
    for s, ang in ((1, st.crank_deg), (-1, st.crank_deg + 180)):
        a = math.radians(ang)
        # crank frame: local y = bike -Z, so a positive angle moves the pedal from forward toward down
        x, ylocal = d.crank_l * math.cos(a), d.crank_l * math.sin(a)
        z_face = s * z_ped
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
    port = lambda: {"axle": Port(Location(), "axle_12x142", 142.0)}
    r_fh, t = 34.9 / 2, 1.6
    nm = f"カセット {d.cogs[0]}-{d.cogs[-1]}T 12速"
    bores = [2 * r_fh if n < 17 else 2 * pitch_r(n) - 24.0 for n in d.cogs]
    for i, n in enumerate(d.cogs):
        sp = Pos(0, 0, cog_z(d, i)) * sprocket(n, t, bores[i])
        out.append(Component(f"cog_{n:02d}", sp, Bom("", nm, False, "SCM", standard="12s road freehub",
                                                    mass_g=None, density_g_cm3=7.85), port(), STEEL, group="drivetrain"))
    ring = lambda r1, r0, z0, h: Pos(0, 0, z0) * (Cylinder(r1, h, align=C3) - Cylinder(r0, h, align=C3))
    # small cogs sit on the freehub with spacers between; the large ones are riveted to an aluminium carrier
    n_small = sum(1 for b_ in bores if b_ < 2 * r_fh + 0.1)
    for i in range(n_small):
        z0 = cog_z(d, i + 1) + t / 2
        out.append(Component(f"cog_spacer_{i}", ring(20.0 if d.cogs[i] < 13 else 21.5, r_fh, z0, d.cog_pitch - t),
                             Bom("", nm, False, "A6061", standard="12s road freehub", density_g_cm3=2.7), port(), ALU,
                             group="drivetrain"))
    big = list(range(n_small, len(d.cogs)))
    car = None
    for i in big:
        z = cog_z(d, i)
        lay = ring(bores[i] / 2, r_fh, z - t / 2, t)
        if i != big[-1]:                              # up to the next larger cog: a step it is riveted against
            lay = lay + ring(bores[i] / 2 + 2.5, r_fh, z - t / 2 - (d.cog_pitch - t), d.cog_pitch - t)
        car = lay if car is None else car + lay
    z0, z1 = cog_z(d, big[-1]) - 5, cog_z(d, big[0]) + 5
    for loc in PolarLocations(1.0, 6, rotate=True):   # six windows leave six arms
        for i in big:
            ro, ri_ = bores[i] / 2 - 4.0, r_fh + 4.0
            if ro - ri_ > 6:
                w = Rectangle(ro - ri_, 1.05 * ri_ * 0.9, align=(Align.MIN, Align.CENTER))
                car = car - loc * Pos(ri_ - 1.0, 0, cog_z(d, i) - t / 2 - d.cog_pitch + t) * extrude(w, d.cog_pitch)
    out.append(Component("cog_carrier", car.solids()[0], Bom("", nm, False, "A7075", standard="12s road freehub",
                                                           density_g_cm3=2.81), port(), DARK, group="drivetrain"))
    zt = cog_z(d, 0) + t / 2
    ze = 66.5
    lock = ring(18.0, r_fh, zt, ze - zt) + ring(18.0, 12.0, ze, 1.6)
    out.append(Component("cog_lockring", lock, Bom("", nm, False, "A7075", standard="12s road freehub",
                                                   density_g_cm3=2.81), port(), BLACK, group="drivetrain"))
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
        plate = pl * extrude(Pos(cage_len / 2, 0) * (SlotCenterToCenter(cage_len, 19) - SlotCenterToCenter(cage_len - 34, 8)), 0.5, both=True)
        cage = plate if cage is None else cage + plate
    for c in (up, lo):                                      # pulley bolts join the plates
        cage = cage + Plane(origin=(c.X, y - 4.2, c.Z), z_dir=(0, 1, 0)) * Cylinder(3.0, 8.4, align=C3)
    knuckle = Plane(origin=hanger_pt, z_dir=(0, 1, 0)) * Cylinder(9, 14, align=C3)
    pk = Vector(hanger_pt.X, hanger_pt.Y + 10, hanger_pt.Z)
    pp = Vector(up.X + 8, max(y + 12, d.chainline + (len(d.cogs) - 1) / 2 * d.cog_pitch + 8), up.Z + 6)
    v = pp - pk
    lk = Plane(origin=pk, z_dir=v.normalized())
    body = knuckle + loft([lk * RectangleRounded(17, 12, 4), lk * Pos(0, 0, v.length * 0.5) * RectangleRounded(24, 12, 4),
                           lk * Pos(0, 0, v.length) * RectangleRounded(17, 12, 4)])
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
    # cage plates follow the big ring: an arc 4..18 mm outside its pitch circle, longer behind
    body = None
    for dy in (-4.6, 5.4):
        pts = [(ring_c.X + (rr + q) * math.cos(math.radians(w)), -(ring_c.Z + (rr + q) * math.sin(math.radians(w))))
               for q, ws in ((4.0, range(84, 119, 3)), (18.0, range(116, 85, -3))) for w in ws]
        plate = Plane(origin=(0, zc + dy, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * extrude(make_face(Polyline(*pts, close=True)), 0.5, both=True)
        body = plate if body is None else body + plate
    m = mount.position
    y0 = m.Y
    clamp = Plane(origin=(m.X, y0, m.Z), z_dir=(0, 1, 0)) * Box(22, 16, 10, align=C3)
    arm_len = (zc + 5.9) - y0
    link = Plane(origin=(cx, y0, cz + 9), z_dir=(0, 1, 0)) * Box(22, 10, arm_len, align=C3)
    v = Vector(m.X - cx, 0, m.Z - (cz + 9))
    web = Plane(origin=(cx, y0 + 5, cz + 9), x_dir=v.normalized(), z_dir=(0, 1, 0)) * \
        Pos(v.length / 2, 0, 0) * Box(v.length + 10, 10, 10, align=CC)
    return body + clamp + link + web
