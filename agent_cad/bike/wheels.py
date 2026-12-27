"""Wheels: extruded-and-welded aluminium rim, machined hubs (front 12x100, rear 12x142
with a road freehub), 2-cross spokes, tyre, stamped steel disc rotors, thru-axles.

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


FRONT_HUB = HubSpec(100.0, 44.0, 44.0, -23.5, 32.0, -38.5)
REAR_HUB = HubSpec(142.0, 46.0, 46.0, -35.5, 19.0, -57.0, (23.0, 66.5, 34.9))


# ---------------------------------------------------------------------------------- rim
def rim_section(w):
    """Closed rim section (r, z): hookless tubeless rim, inner width w.rim_inner_w, hollow box
    spoke bed. Wall 1.6-2.0 mm (extrusion die)."""
    R = w.bsd / 2
    ho, hi = w.rim_outer_w / 2, w.rim_inner_w / 2
    top = R + 5.5                       # hookless wall top
    bed = R - w.rim_h + 5.5             # spoke-bed bottom (inner diameter)
    outer = [(top, -ho), (top, -hi), (R + 0.3, -hi), (R, -hi + 2.5), (R - 1.0, -hi + 4.0), (R - 4.5, -3.0),
             (R - 4.5, 3.0), (R - 1.0, hi - 4.0), (R, hi - 2.5), (R + 0.3, hi), (top, hi), (top, ho),
             (R - 4, ho), (bed + 5, 6.0), (bed, 0.0), (bed + 5, -6.0), (R - 4, -ho)]
    c, t = ho - 1.3, 1.3                # side wall / bead-shelf wall 1.3 mm, spoke bed 1.5 mm
    cav = [(bed + 1.5, 0.0), (bed + 6.0, -4.6), (R - 4.0, -c), (R - t, -c), (R - t, -8.7), (R - 4.5 - t, -3.3),
           (R - 4.5 - t, 3.3), (R - t, 8.7), (R - t, c), (R - 4.0, c), (bed + 6.0, 4.6)]
    return outer, cav, bed


def rim(w, nspokes):
    outer, cav, bed = rim_section(w)
    body = _rev(outer) - _rev(cav)
    # spoke holes (nipple 4.3) through the bed only, alternately offset +-2 mm; valve hole 6.5
    for i in range(nspokes):
        a = 360.0 * i / nspokes
        z = 2.0 if i % 2 else -2.0
        body = body - (Rot(0, 0, a) * Plane(origin=(bed - 3, 0, z), z_dir=(1, 0, 0))
                       * Cylinder(2.15, 9.0, align=C3))
    a = 180.0 / nspokes
    body = body - (Rot(0, 0, a) * Plane(origin=(bed - 3, 0, 0), z_dir=(1, 0, 0)) * Cylinder(3.25, 9.0, align=C3))
    return body


def spoke_rim_point(w, i, nspokes):
    _, _, bed = rim_section(w)
    a = math.radians(360.0 * i / nspokes)
    r = bed + 3.0                       # nipple head seat inside the bed
    return Vector(r * math.cos(a), r * math.sin(a), 2.0 if i % 2 else -2.0)


def tyre(w):
    """Tyre envelope: section of nominal width, beads inside the rim walls (solid envelope;
    BOM mass from the purchase spec)."""
    R = w.bsd / 2
    top = R + 5.5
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
    pts = [(R + 0.4, -w.rim_inner_w / 2 + 0.05), (top + 0.6, -w.rim_inner_w / 2 + 0.05)] + arc[1:-1] + \
          [(top + 0.6, w.rim_inner_w / 2 - 0.05), (R + 0.4, w.rim_inner_w / 2 - 0.05)]
    return _rev(pts)


# ---------------------------------------------------------------------------------- hub
def hub(h: HubSpec, axle_d=12.0):
    o = h.old / 2
    r_end = 9.5
    pts = [(axle_d / 2 + 0.1, -o), (r_end, -o), (r_end, -o + 6), (14, -o + 8)]
    pts += [(14, h.flange_z_l - 6), (h.flange_d_l / 2 + 4.5, h.flange_z_l - 1.4),
            (h.flange_d_l / 2 + 4.5, h.flange_z_l + 1.4), (13.5, h.flange_z_l + 6)]
    pts += [(12.5, h.flange_z_r - 6), (h.flange_d_r / 2 + 4.5, h.flange_z_r - 1.4),
            (h.flange_d_r / 2 + 4.5, h.flange_z_r + 1.4), (14, h.flange_z_r + 5)]
    if h.freehub:
        z0, z1, d = h.freehub
        pts += [(18, z0 - 1), (d / 2, z0), (d / 2, z1), (r_end, z1), (r_end, o), (axle_d / 2 + 0.1, o)]
    else:
        pts += [(14, o - 8), (r_end, o - 6), (r_end, o), (axle_d / 2 + 0.1, o)]
    body = _rev(pts)
    # rotor mount: 6-bolt boss on the left
    zb = h.rotor_z + 1.0                                 # rotor's inboard face sits on the boss face
    boss = Pos(0, 0, zb) * Cylinder(27.0, 4.0, align=C3)
    for loc in PolarLocations(22.0, 6):
        boss = boss - Pos(0, 0, zb) * loc * Cylinder(2.5, 4.0, align=C3)
    boss = boss - Pos(0, 0, zb) * Cylinder(axle_d / 2 + 0.1, 4.0, align=C3)
    body = body + boss
    if h.flange_z_l > h.rotor_z + 5:                     # neck from boss to the left end cap region
        body = body + Pos(0, 0, zb + 4) * Cylinder(16.0, h.flange_z_l - 6 - (zb + 4), align=C3) \
            - Pos(0, 0, zb) * Cylinder(axle_d / 2 + 0.1, 80, align=C3)
    # spoke holes in the flanges (12 per flange, 2.6 mm)
    for z, d in ((h.flange_z_l, h.flange_d_l), (h.flange_z_r, h.flange_d_r)):
        for loc in PolarLocations(d / 2, 12):
            body = body - Pos(0, 0, z - 3) * loc * Cylinder(1.3, 6, align=C3)
    return body


def rotor(d_outer, t=1.8, bcd=44.0):
    """Stamped (fine-blanked) stainless rotor: 16 mm braking band with relief holes,
    6 arms to the 6-bolt carrier."""
    R = d_outer / 2
    band = Circle(R) - Circle(R - 16)
    holes = Sketch() + [loc * Circle(2.6) for loc in PolarLocations(R - 8, 24)]
    band = band - holes
    carrier = Circle(bcd / 2 + 6) - Circle(bcd / 2 - 7.5)
    arms = Sketch() + [loc * Rot(0, 0, 25) * Rectangle(R - 14 - (bcd / 2), 7, align=(Align.MIN, Align.CENTER))
                       for loc in PolarLocations(bcd / 2 + 2, 6, rotate=True)]
    sk = band + carrier + arms
    sk = sk - (Sketch() + [loc * Circle(2.6) for loc in PolarLocations(bcd / 2, 6)])
    return extrude(sk, t / 2, both=True)


# ---------------------------------------------------------------------------------- spokes
def spoke_pattern(w, h: HubSpec, n=24, cross=2):
    """[(hub point, rim point)] for a cross-laced wheel, n/2 spokes per flange."""
    out = []
    step = 360.0 / n
    for i in range(n):
        side_r = i % 2 == 1               # odd rim holes go to the right flange (their offset is +2)
        z, d = (h.flange_z_r, h.flange_d_r) if side_r else (h.flange_z_l, h.flange_d_l)
        j = i // 2
        lead = 1 if j % 2 == 0 else -1
        a_rim = step * i
        a_hub = a_rim + lead * cross * 2 * step
        ah = math.radians(a_hub)
        hp = Vector(d / 2 * math.cos(ah), d / 2 * math.sin(ah), z)
        out.append((hp, spoke_rim_point(w, i, n)))
    return out


def spoke_shape(L, d=2.0):
    """J-bend spoke simplified to a straight 2.0 mm rod with a 4 mm nipple at the rim end."""
    return Cylinder(d / 2, L, align=C3) + Pos(0, 0, L - 12) * Cylinder(2.0, 12, align=C3)


def build(k, which="front"):
    w = k.std.wheel
    h = FRONT_HUB if which == "front" else REAR_HUB
    pre = "front" if which == "front" else "rear"
    jp = "前" if which == "front" else "後"
    axle_port = {"front": ("axle_12x100", 100.0), "rear": ("axle_12x142", 142.0)}[which]
    comps = []

    def comp(name, shape, bom, color, ports=None):
        c = Component(f"{pre}_{name}", shape, bom, color=color, group=f"{pre}_wheel")
        c.ports = {"axle": Port(Location(), *axle_port)}
        if ports:
            c.ports.update(ports)
        comps.append(c)
        return c

    comp("hub", hub(h), Bom("AC-2402" if which == "front" else "AC-2403", f"ハブ {jp}", True, "A6061-T6",
                            "旋削＋穴あけ（フリーハブ・ベアリング・ラチェットは購入）",
                            f"12x{int(h.old)} / 6-bolt" + (" / 12s road freehub" if h.freehub else ""),
                            density_g_cm3=2.7), ALU)
    comp("rim", rim(w, w.spokes), Bom("AC-2401", "リム 622x21 TL 24H", True, "A6061-T6",
                                       "押出＋ロール曲げ＋フラッシュバット溶接＋穴あけ＋T6", "ISO 5775 622x21C",
                                       density_g_cm3=2.7), BLACK)
    comp("tyre", tyre(w), Bom("", f"タイヤ {int(w.tyre_w)}-622 チューブレス", False, standard=f"ISO 5775 {int(w.tyre_w)}-622",
                               mass_g=300.0), RUBBER)
    rot = rotor(k.std.brake.rotor_front if which == "front" else k.std.brake.rotor_rear, k.std.brake.rotor_t)
    rd = int(k.std.brake.rotor_front if which == "front" else k.std.brake.rotor_rear)
    comp("rotor", Pos(0, 0, h.rotor_z) * rot,
         Bom("AC-2601" if which == "front" else "AC-2602", f"ディスクローター {rd}", True, "SUS410（焼入れ）",
             "精密打抜き＋焼入れ＋平面研削", f"6-bolt {rd} mm", density_g_cm3=7.75), STEEL,
         {"rotor_plane": Port(Location((0, 0, h.rotor_z)), f"rotor_{rd}", rd)})
    # thru-axle: shaft + head on the non-drive side
    o = h.old / 2
    ax = Pos(0, 0, -o - 9) * Cylinder(6.0, h.old + 9 + 12, align=C3) + Pos(0, 0, -o - 13) * Cylinder(10.0, 4, align=C3)
    comp("thru_axle", ax, Bom("", f"スルーアクスル 12x{int(h.old)} M12x1.0", False, "A7075",
                              standard=f"12x{int(h.old)}", density_g_cm3=2.81), BLACK)
    # spokes: one definition per length, placed by location (STEP instances)
    pat = spoke_pattern(w, h, w.spokes)
    shapes = {}
    for i, (a, b) in enumerate(pat):
        v = b - a
        L = round(v.length, 1)
        if L not in shapes:
            shapes[L] = spoke_shape(L)
        c = Component(f"{pre}_spoke_{i:02d}", shapes[L],
                      Bom("", f"スポーク 2.0 / {L:.0f} mm＋ニップル", False, "SUS304", standard="2.0 J-bend",
                          density_g_cm3=7.9), STEEL, group=f"{pre}_wheel")
        c.local = Location(Plane(origin=a, z_dir=v.normalized()))
        c.ports = {"axle": Port(c.local.inverse(), *axle_port)}
        comps.append(c)
    return comps
