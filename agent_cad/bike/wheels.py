"""Wheels: extruded-and-welded aluminium rim with an offset spoke bed, machined hub shells on
cartridge bearings (front 12x100, rear 12x142 with a road freehub), 2-cross butted spokes,
tyre, fine-blanked steel disc rotors, thru-axles.

Each wheel part is modelled in the wheel frame: origin at the hub centre, Z along the
axle toward the drive side (+Y of the bicycle), X forward. The skeleton's axle frame
has the same orientation, so a wheel is placed with one mate.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from build123d import (Plane, Polyline, make_face, revolve, Axis, Location, Cylinder, Pos, Rot, Align, Circle,
                       Rectangle, extrude, Sketch, Vector, PolarLocations)
from .core import Component, Bom, Port

C3 = (Align.CENTER, Align.CENTER, Align.MIN)
CC = (Align.CENTER, Align.CENTER, Align.CENTER)
ALU, BLACK, STEEL, RUBBER = (0.78, 0.79, 0.8), (0.09, 0.09, 0.1), (0.62, 0.64, 0.66), (0.13, 0.13, 0.13)


def _rev(pts):
    """Revolve a closed (r, z) polyline about Z (r = local x)."""
    return revolve(Plane.XZ * make_face(Polyline(*pts, close=True)), Axis.Z)


@dataclass(frozen=True)
class HubSpec:
    old: float
    flange_d_l: float           # flange hole circle diameters, left / right
    flange_d_r: float
    flange_z_l: float           # flange centre to hub centre, signed (left negative)
    flange_z_r: float
    rotor_z: float              # rotor mid-plane (negative = left / non-drive)
    freehub: tuple | None = None   # (z0, z1, d) for the rear
    rim_offset: float = 0.0     # spoke bed shifted along Z: away from the flange that sits further in


# Rotor's inner face 39.5 (100 mm hub) and 52.25 mm (142) from the hub centre, as on bought hubs, so a
# bought wheel meets the brakes. The spoke bed is offset 3 mm away from the flange nearest the rim plane, so both sides of the
# wheel carry nearer-equal tension (spoke_tension). It is one rim extrusion: the front wheel uses
# it turned round.
FRONT_HUB = HubSpec(100.0, 44.0, 44.0, -23.5, 32.0, -40.4, rim_offset=3.0)
REAR_HUB = HubSpec(142.0, 46.0, 46.0, -35.5, 19.0, -53.15, (22.2, 66.5, 34.9), rim_offset=-3.0)
FLANGE_T = 3.0


# ---------------------------------------------------------------------------------- rim
RIM_WALL, RIM_SIDE, RIM_BED = 1.5, 1.0, 1.8     # bead wall, side wall, spoke bed (thick for the nipple seat)
HOOK = 0.6                                       # bead hook


def rim_section(w, off=0.0):
    """Hooked tubeless box section (r, z) with an offset spoke bed: (outer, cavity, bed radius)."""
    R = w.bsd / 2
    ho, hi = w.rim_outer_w / 2, w.rim_inner_w / 2
    ho = max(ho, hi + RIM_WALL)
    top = R + 6.0
    bed = R - w.rim_h + 6.0             # spoke-bed bottom (inner diameter)
    outer = [(top, -ho), (top, -hi + HOOK), (top - 1.6, -hi + HOOK), (top - 2.4, -hi), (R, -hi), (R, -hi + 3.0),
             (R - 3.5, -3.5), (R - 3.5, 3.5), (R, hi - 3.0), (R, hi), (top - 2.4, hi), (top - 1.6, hi - HOOK),
             (top, hi - HOOK), (top, ho), (R - 5, ho), (bed + 3.0, off + 7.2), (bed, off + 4.8), (bed, off - 4.8),
             (bed + 3.0, off - 7.2), (R - 5, -ho)]
    c, t = ho - RIM_SIDE, 1.1
    cav = [(bed + RIM_BED, off - 4.6), (bed + RIM_BED + 2.0, off - 6.2), (R - 5.2, -c), (R - t, -c),
           (R - t, -hi + 2.6), (R - 3.5 - t, -3.9), (R - 3.5 - t, 3.9), (R - t, hi - 2.6), (R - t, c), (R - 5.2, c),
           (bed + RIM_BED + 2.0, off + 6.2), (bed + RIM_BED, off + 4.6)]
    return outer, cav, bed


def _area(pts):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))) / 2


def rim(w, nspokes, off=0.0):
    outer, cav, bed = rim_section(w, off)
    body = _rev(outer) - _rev(cav)
    # spoke holes (nipple 4.6) through the bed, alternately offset +-1.5 mm; valve hole 6.5 through both walls
    for i in range(nspokes):
        a = 360.0 * i / nspokes
        z = off + (1.5 if i % 2 else -1.5)
        body = body - Rot(0, 0, a) * (Plane(origin=(bed - 3, 0, z), z_dir=(1, 0, 0)) * Cylinder(2.3, 9.0, align=C3))
    a = 180.0 / nspokes
    body = body - Rot(0, 0, a) * (Plane(origin=(bed - 5, 0, 0), z_dir=(1, 0, 0)) * Cylinder(3.25, w.rim_h + 8, align=C3))
    return body


def spoke_rim_point(w, i, nspokes, off=0.0):
    """Nipple-head seat: the inner face of the spoke bed."""
    _, _, bed = rim_section(w, off)
    a = math.radians(360.0 * i / nspokes)
    r = bed + RIM_BED
    return Vector(r * math.cos(a), r * math.sin(a), off + (1.5 if i % 2 else -1.5))


def tyre(w):
    """Tyre envelope: section of nominal width, beads inside the rim walls (solid envelope;
    BOM mass from the purchase spec)."""
    R = w.bsd / 2
    top = R + 6.0
    hw = w.tyre_w / 2 + 0.5
    h = 0.95 * w.tyre_w
    rc = R + h / 2
    n = 24
    arc = []
    tmin = math.asin((top + 0.6 - rc) / (h / 2))         # angle where the ellipse clears the wall top
    for i in range(n + 1):
        t = tmin + (math.pi - 2 * tmin) * i / n           # sweep from -z side over the tread to +z side
        r = rc + (h / 2) * math.sin(t)
        z = -hw * math.cos(t)
        arc.append((r, z))
    bw = w.rim_inner_w / 2 - HOOK - 0.05
    pts = [(R, -w.rim_inner_w / 2 + 0.05), (top - 2.6, -w.rim_inner_w / 2 + 0.05), (top - 1.6, -bw), (top + 0.6, -bw)] + arc[1:-1] + \
          [(top + 0.6, bw), (top - 1.6, bw), (top - 2.6, w.rim_inner_w / 2 - 0.05), (R, w.rim_inner_w / 2 - 0.05)]
    return _rev(pts)


# ---------------------------------------------------------------------------------- hub
BRG = (7.5, 14.0, 7.0)          # 6902: bore radius, outer radius, width
FH_BRG = (7.5, 12.0, 5.0)       # 6802 in the freehub


def hub_layout(h: HubSpec, rotor_t=1.8):
    """Axial positions: rotor face, shell ends, bearing seats [(z0, spec)] and the freehub's bearings."""
    face = h.rotor_z + rotor_t / 2
    zl = face - 1.5                                  # 1.5 mm spigot centres the rotor
    if h.freehub:
        zr, b_r = h.freehub[0] - 0.8, h.freehub[0] - 0.5 - 4.0 - BRG[2]   # ratchet recess outboard of the bearing
        fh = [h.freehub[0] + 1.5, h.freehub[1] - 0.5 - FH_BRG[2]]
    else:
        zr, b_r, fh = h.flange_z_r + 6.0, h.flange_z_r + 6.0 - BRG[2], []
    return {"face": face, "zl": zl, "zr": zr, "brg": [zl, b_r], "fh": fh}


def hub_shell(h: HubSpec, rotor_t=1.8):
    """Machined 6061 shell: two flanges, bored barrel, 6-bolt rotor boss with a centring spigot."""
    y = hub_layout(h, rotor_t)
    fl, fr, ft = h.flange_z_l, h.flange_z_r, FLANGE_T / 2
    rl, rr = h.flange_d_l / 2 + 4.0, h.flange_d_r / 2 + 4.0
    rb = 12.6                                        # barrel
    face = y["face"]
    pts = [(BRG[1], y["zl"]), (17.0, y["zl"]), (17.0, face), (26.0, face), (26.0, face + 4.5), (17.0, face + 7.5)]
    if fl - ft - 5 > face + 8:
        pts.append((17.0, max(face + 8, y["brg"][0] + BRG[2] + 2)))
        if fl - ft - 6 > face + 13:
            pts.append((rb + 1, fl - ft - 6))
    pts += [(18.0, fl - ft - 1.5), (rl - 7, fl - ft), (rl, fl - ft), (rl, fl + ft), (rl - 7, fl + ft), (rb + 2, fl + ft + 5),
            (rb, fl + ft + 9), (rb, fr - ft - 13), (17.0, fr - ft - 8), (17.5, fr - ft - 1.5), (rr - 7, fr - ft), (rr, fr - ft),
            (rr, fr + ft), (rr - 7, fr + ft), (17.5, fr + ft + 0.5), (17.5, y["zr"]), (BRG[1], y["zr"]),
            (BRG[1], y["brg"][1]), (10.4, y["brg"][1]), (10.4, y["brg"][0] + BRG[2]), (BRG[1], y["brg"][0] + BRG[2])]
    body = _rev(pts)
    for loc in PolarLocations(22.0, 6):              # M5 rotor bolts (tap drill 4.2)
        body = body - Pos(0, 0, face - 1) * loc * Cylinder(2.1, 9, align=C3)
    for z, d in ((fl, h.flange_d_l), (fr, h.flange_d_r)):
        for loc in PolarLocations(d / 2, 12):
            body = body - Pos(0, 0, z - 3) * loc * Cylinder(1.25, 6, align=C3)
    return body.solids()[0]


def hub_axle(h: HubSpec, axle_d=12.0, rotor_t=1.8):
    """15 mm hollow axle with end caps, shouldered on the bearings' inner rings."""
    y, o = hub_layout(h, rotor_t), h.old / 2
    ri = axle_d / 2 + 0.05
    z_r = (y["fh"][1] + FH_BRG[2]) if h.freehub else y["zr"]
    pts = [(ri, -o), (9.5, -o), (9.5, y["zl"]), (BRG[0], y["zl"])]
    if h.freehub:                                    # spacer between the shell and freehub bearings
        a, b = y["brg"][1] + BRG[2], y["fh"][0]
        pts += [(BRG[0], a), (9.0, a), (9.0, b), (BRG[0], b)]
    pts += [(BRG[0], z_r), (9.5, z_r), (9.5, o), (ri, o)]
    return _rev(pts)


def bearing(spec):
    r0, r1, w = spec
    c = (r1 - r0) * 0.3
    ring = Cylinder(r1, w, align=C3) - Cylinder(r0, w, align=C3)
    groove = Cylinder(r1 - c, 0.4, align=C3) - Cylinder(r0 + c, 0.4, align=C3)
    return ring - groove - Pos(0, 0, w - 0.4) * groove


def freehub(h: HubSpec):
    z0, z1, d = h.freehub
    y = hub_layout(h)
    a, b = y["fh"]
    return _rev([(FH_BRG[1], z0), (d / 2, z0), (d / 2, z1), (FH_BRG[1], z1), (FH_BRG[1], b), (10.2, b),
                 (10.2, a + FH_BRG[2]), (FH_BRG[1], a + FH_BRG[2])])


def rotor(d_outer, t=1.8, bcd=44.0):
    """Fine-blanked stainless rotor: 14.5 mm braking track with staggered relief holes, six arms
    swept so that braking puts them in compression along their length, 6-bolt carrier."""
    R = d_outer / 2
    band = Circle(R) - Circle(R - 14.5)
    n = 24
    holes = Sketch() + [loc * Circle(2.4) for loc in PolarLocations(R - 4.6, n)]
    holes = holes + (Sketch() + [loc * Circle(2.4) for loc in PolarLocations(R - 10.2, n, start_angle=180.0 / n)])
    band = band - holes
    r0, r1 = bcd / 2 + 1.0, R - 13.0
    sk = band + Circle(bcd / 2 + 4.6)
    for i in range(6):
        a0 = math.radians(60 * i)
        a1 = a0 + math.radians(38.0)
        p0, p1 = Vector(r0 * math.cos(a0), r0 * math.sin(a0)), Vector(r1 * math.cos(a1), r1 * math.sin(a1))
        v = p1 - p0
        sk = sk + Pos((p0.X + p1.X) / 2, (p0.Y + p1.Y) / 2) * Rot(0, 0, math.degrees(math.atan2(v.Y, v.X))) * \
            Rectangle(v.length + 3, 7.5)
    sk = sk - Circle(17.05) - (Sketch() + [loc * Circle(2.6) for loc in PolarLocations(bcd / 2, 6)])
    return extrude(sk, t / 2, both=True)


# ---------------------------------------------------------------------------------- spokes
def spoke_pattern(w, h: HubSpec, n=24, cross=2):
    """[(hub point, rim point, stub sign)] for a cross-laced wheel, n/2 spokes per flange. Heads
    alternate in and out: the spoke lies on one face of the flange and its elbow passes through."""
    out = []
    step = 360.0 / n
    for i in range(n):
        side_r = i % 2 == 1               # odd rim holes go to the right flange
        z, d = (h.flange_z_r, h.flange_d_r) if side_r else (h.flange_z_l, h.flange_d_l)
        j = i // 2
        lead = 1 if j % 2 == 0 else -1
        ah = math.radians(step * i + lead * cross * 2 * step)
        z = z + lead * (FLANGE_T / 2 + 1.0)
        out.append((Vector(d / 2 * math.cos(ah), d / 2 * math.sin(ah), z), spoke_rim_point(w, i, n, h.rim_offset), -lead))
    return out


def spoke_shape(L, elbow: Vector):
    """2.0/1.8/2.0 butted J-bend spoke along Z with its nipple; `elbow` is the
    direction (spoke frame) in which the head end passes through the flange."""
    s = Cylinder(1.0, 30, align=C3) + Pos(0, 0, 30) * Cylinder(0.9, L - 60, align=C3) + \
        Pos(0, 0, L - 30) * Cylinder(1.0, 30, align=C3)
    s = s + Plane(origin=(0, 0, 0), z_dir=elbow) * (Cylinder(1.0, FLANGE_T + 1.6, align=C3)
                                                  + Pos(0, 0, FLANGE_T + 1.05) * Cylinder(1.9, 0.9, align=C3))
    return s + Pos(0, 0, L - 11) * Cylinder(2.0, 11.5, align=C3) + Pos(0, 0, L + 0.3) * Cylinder(2.9, 1.5, align=C3)


def spoke_tension(w, h: HubSpec, t_max=1200.0):
    """Side tensions that keep the rim centred: T sin(bracing angle) balances left against right.
    The steeper-braced side is slacker; t_max is set on the tight side."""
    pat = spoke_pattern(w, h, w.spokes)
    sb = {0: 0.0, 1: 0.0}
    for i, (a, b, _) in enumerate(pat):
        v = a - b
        sb[i % 2] += abs(v.Z) / v.length / (w.spokes / 2)
    tight = min(sb.values())
    return {"left_N": round(t_max * tight / sb[0]), "right_N": round(t_max * tight / sb[1]),
            "ratio": round(tight / max(sb.values()), 3)}


def rim_checks(w, h: HubSpec, p_bar=6.0, t_max=1200.0, fy=276.0):
    """Hand calculations for the rim (6061-T6), not a replacement for the ISO 4210-7 wheel test."""
    outer, cav, _ = rim_section(w, h.rim_offset)
    A = _area(outer) - _area(cav)
    t = spoke_tension(w, h, t_max)
    N = w.spokes / 2 * (t["left_N"] + t["right_N"]) / (2 * math.pi)
    p = p_bar * 0.1
    # bead wall as a cantilever 6 mm high: casing tension p*w/2 pulling outward at the hook + pressure on the wall
    m = p * w.tyre_w / 2 * 5.2 + p * 6.0 ** 2 / 2
    s_wall = 6 * m / RIM_WALL ** 2
    shear = t_max / (math.pi * 6.0 * RIM_BED)
    return {"section_mm2": round(A, 1), "hoop_compression_MPa": round(N / A, 1), "bead_wall_MPa": round(s_wall, 1),
            "bead_wall_sf": round(fy / s_wall, 2), "nipple_shear_MPa": round(shear, 1),
            "nipple_shear_sf": round(0.577 * fy / shear, 2), "tension": t, "pressure_bar": p_bar,
            "pass": fy / s_wall >= 1.5 and 0.577 * fy / shear >= 2.0 and N / A < 0.4 * fy}


def rotor_checks(d_outer, t=1.8, mass_kg=85.0, v=12.5, share=0.7):
    """One stop from v (m/s, 45 km/h) with no cooling: temperature rise of the rotor track."""
    m = rotor(d_outer, t).volume * 7.75e-6
    dT = share * 0.5 * mass_kg * v ** 2 / (m * 460.0)
    return {"rotor_g": round(m * 1000, 1), "dT_single_stop_K": round(dT), "pass": dT <= 150}


def build(k, which="front"):
    w = k.std.wheel
    h = FRONT_HUB if which == "front" else REAR_HUB
    pre = "front" if which == "front" else "rear"
    jp = "前" if which == "front" else "後"
    axle_port = {"front": ("axle_12x100", 100.0), "rear": ("axle_12x142", 142.0)}[which]
    rt = k.std.brake.rotor_t
    y = hub_layout(h, rt)
    comps = []

    def comp(name, shape, bom, color, ports=None):
        c = Component(f"{pre}_{name}", shape, bom, color=color, group=f"{pre}_wheel")
        c.ports = {"axle": Port(Location(), *axle_port)}
        if ports:
            c.ports.update(ports)
        comps.append(c)
        return c

    comp("hub", hub_shell(h, rt), Bom("AC-2402" if which == "front" else "AC-2403", f"ハブシェル {jp}", True, "A6061-T6",
                                      "旋削＋穴あけ＋ベアリング座仕上げ＋アルマイト", f"12x{int(h.old)} / 6-bolt / 6902",
                                      density_g_cm3=2.7), BLACK)
    comp("hub_axle", hub_axle(h, rotor_t=rt), Bom("AC-2404" if which == "front" else "AC-2405", f"ハブ軸 {jp}", True,
                                                   "A7075-T6", "旋削＋アルマイト", f"12x{int(h.old)}",
                                                   density_g_cm3=2.81), ALU)
    brg = [(z, BRG, "6902 (15x28x7)") for z in y["brg"]] + [(z, FH_BRG, "6802 (15x24x5)") for z in y["fh"]]
    shapes_b = {}
    for i, (z, spec, nm) in enumerate(brg):
        sh = shapes_b.setdefault(nm, bearing(spec))
        c = comp(f"hub_bearing_{i}", sh, Bom("", f"深溝玉軸受 {nm}", False, "SUJ2", standard=nm.split()[0],
                                             density_g_cm3=6.2), STEEL)
        c.ports["axle"] = Port(Location((0, 0, -z)), *axle_port)
    if h.freehub:
        comp("freehub", freehub(h), Bom("", "フリーハブボディ 12速ロード", False, "A7075", standard="12s road freehub",
                                         density_g_cm3=2.81), ALU)
    comp("rim", rim(w, w.spokes, h.rim_offset),
         Bom("AC-2401", f"リム {int(w.bsd)}x{w.rim_inner_w:g} TL オフセット {w.spokes}H", True, "A6061-T6",
             "押出＋ロール曲げ＋フラッシュバット溶接＋穴あけ＋T6（前後同一・前は裏返し）", f"ISO 5775 {int(w.bsd)}x21C",
             density_g_cm3=2.7), BLACK)
    comp("tyre", tyre(w), Bom("", f"タイヤ {int(w.tyre_w)}-622 チューブレス", False, standard=f"ISO 5775 {int(w.tyre_w)}-622",
                               mass_g=300.0), RUBBER)
    vb = rim_section(w, h.rim_offset)[2]
    valve = Plane(origin=(vb - 32, 0, 0), z_dir=(1, 0, 0)) * Cylinder(3.0, 32 + w.bsd / 2 - 3.5 - vb, align=C3)
    valve = valve + Plane(origin=(w.bsd / 2 - 3.5, 0, 0), z_dir=(1, 0, 0)) * Cylinder(3.4, 2.5, align=C3)
    comp("valve", Rot(0, 0, 180.0 / w.spokes) * valve, Bom("", "チューブレスバルブ 仏式", False, standard="Presta TL",
                                                          mass_g=5.0), STEEL)
    rd = int(k.std.brake.rotor_front if which == "front" else k.std.brake.rotor_rear)
    comp("rotor", Pos(0, 0, h.rotor_z) * rotor(rd, rt),
         Bom("AC-2601" if which == "front" else "AC-2602", f"ディスクローター {rd}", True, "SUS410（焼入れ）",
             "精密打抜き＋焼入れ＋平面研削", f"6-bolt {rd} mm", density_g_cm3=7.75), STEEL,
         {"rotor_plane": Port(Location((0, 0, h.rotor_z)), f"rotor_{rd}", rd)})
    bolt = Cylinder(2.5 - 0.4, 9.0, align=C3) + Pos(0, 0, -2.0) * Cylinder(4.2, 2.0, align=C3)
    for i, loc in enumerate(PolarLocations(k.std.brake.rotor_bcd / 2, 6)):
        c = comp(f"rotor_bolt_{i}", bolt, Bom("", "ローターボルト M5x9", False, "SUS304", standard="M5x0.8 T25",
                                             density_g_cm3=7.9), STEEL)
        c.ports["axle"] = Port((Pos(0, 0, h.rotor_z - rt / 2) * loc).inverse(), *axle_port)
    # hollow thru-axle: shaft + head on the non-drive side
    o = h.old / 2
    ax = Pos(0, 0, -o - 9) * Cylinder(6.0, h.old + 9 + 12, align=C3) + Pos(0, 0, -o - 11) * Cylinder(9.5, 4, align=C3)
    ax = ax - Pos(0, 0, -o - 12) * Cylinder(3.0, h.old + 40, align=C3)
    comp("thru_axle", ax, Bom("", f"スルーアクスル 12x{int(h.old)} M12x1.0", False, "A7075",
                              standard=f"12x{int(h.old)}", density_g_cm3=2.81), BLACK)
    # spokes: one definition per length and lacing class, placed by location (STEP instances)
    shapes = {}
    for i, (a, b, sg) in enumerate(spoke_pattern(w, h, w.spokes)):
        v = b - a
        L = round(v.length, 1)
        zl = v.normalized()
        xl = (Vector(0, 0, 1) - zl * zl.Z).normalized()
        yl = zl.cross(xl)
        e = Vector(0, 0, sg)
        key = (L, i % 4)
        if key not in shapes:
            shapes[key] = spoke_shape(L, Vector(e.dot(xl), e.dot(yl), e.dot(zl)))
        c = Component(f"{pre}_spoke_{i:02d}", shapes[key],
                      Bom("", f"スポーク 2.0/1.8/2.0 L{L:.0f}＋ニップル", False, "SUS304", standard="J-bend butted",
                          density_g_cm3=7.9), STEEL, group=f"{pre}_wheel")
        c.local = Location(Plane(origin=a, x_dir=xl, z_dir=zl))
        c.ports = {"axle": Port(c.local.inverse(), *axle_port)}
        comps.append(c)
    return comps
