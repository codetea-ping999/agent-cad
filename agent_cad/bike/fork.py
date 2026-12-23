"""Aluminium disc fork (A6061-T6): 1.5" -> 1-1/8" steerer and crown core forged and machined in
one piece, hydroformed oval legs whose tops run into the crown (hollow shoulders), 12x100
thru-axle dropouts and a flat-mount face on the rear of the left leg.

The legs are deep fore-aft (46 mm at the crown) because the ISO 4210-6 bending fatigue load
(+-620 N at the axle) bends them about the wheel axis; the steerer wall is thickest at the
crown race, where the same moment peaks, and the steerer root is parent metal, not a weld.

Modelled in its own frame: origin on the crown-race seat, Z up the steering axis, X
forward (the skeleton's n), Y to the drive side as built. The skeleton places it; steering
turns it about its Z axis.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from build123d import (Plane, Cylinder, Cone, Vector, Location, Box, Pos, Align, Circle, extrude, make_hull, Bezier)
from .core import Component, Bom, Port
from .geometry import Skeleton
from .frame import _main_solid, _shaped

C3 = (Align.CENTER, Align.CENTER, Align.MIN)


@dataclass(frozen=True)
class ForkParams:
    steerer_wall: float = 2.2     # 1-1/8" part
    steerer_wall_bot: float = 3.6 # at the crown race (butted over the cone)
    taper_top: float = 60.0       # steerer is 1-1/8" from this far below the head-tube top upward
    race_boss: float = 25.0       # the steerer's wall runs down through the crown to its lower face
    crown_od: float = 59.0        # crown collar under the head tube: flush with its lower end (60)
    crown_sec: tuple = (56.0, 21.0)   # section on the centre line (fore-aft, vertical)
    shoulder_sec: tuple = (52.0, 27.0)
    leg_top: tuple = (47.0, 27.0)     # leg section under the crown (fore-aft, across)
    leg_mid: tuple = (36.0, 22.0)
    leg_bot: tuple = (28.5, 18.2)
    walls: tuple = (3.8, 4.2, 3.8, 1.6, 1.6)   # centre, shoulder, leg top, middle, bottom
    brake_leg: float = 1.0        # extra wall of the left (disc) leg from the middle down
    leg_y_crown: float = 43.0     # leg axis |y| under the crown
    dropout_t: float = 7.0
    fm_height: float = 63.0       # centre of the flat mount above the axle, along the leg
    material: str = "A6061-T6"
    density_g_cm3: float = 2.70


def _cone(p0, p1, d0, d1):
    v = p1 - p0
    return Plane(origin=p0, z_dir=v.normalized()) * Cone(d0 / 2, d1 / 2, v.length, align=C3)


def steerer_length(k: Skeleton):
    """Crown-race seat to steerer top: 3 mm below the top of the stem clamp."""
    hs = k.std.headset
    from ..parts.stem import StemParams
    return hs.lower_stack + k.head_tube_len + k.steerer_top_d + StemParams().stack_h - 3.0


def build(k: Skeleton, p: ForkParams = ForkParams(), stem_stack=40.0):
    hs, fa = k.std.headset, k.std.front_axle
    Ls = hs.lower_stack + k.head_tube_len + k.steerer_top_d + stem_stack - 3.0
    z_taper = hs.lower_stack + k.head_tube_len - p.taper_top
    d0, d1 = hs.steerer_lower_d, hs.steerer_upper_d
    t = p.steerer_wall
    # steerer: 1.5" cylinder, cone, 1-1/8" cylinder (outside); same minus wall inside
    zc = 0.4 * z_taper
    zb = 22.0                                            # full wall this far above the race
    st_out = (Cylinder(d0 / 2, zc, align=C3) + Pos(0, 0, zc) * Cone(d0 / 2, d1 / 2, z_taper - zc, align=C3)
              + Pos(0, 0, z_taper) * Cylinder(d1 / 2, Ls - z_taper, align=C3))
    tb = p.steerer_wall_bot
    st_in = (Pos(0, 0, -40) * Cylinder(d0 / 2 - tb, 40 + zb, align=C3)
             + Pos(0, 0, zb) * Cone(d0 / 2 - tb, d1 / 2 - t, z_taper - zb, align=C3)
             + Pos(0, 0, z_taper) * Cylinder(d1 / 2 - t, Ls - z_taper + 1, align=C3))
    core = Pos(0, 0, -p.race_boss) * Cylinder(d0 / 2 + 2.5, p.race_boss, align=C3)
    # collar under the head tube: as wide as the tube's lower end, then drawn in to the crown
    rc = p.crown_od / 2
    collar = (Pos(0, 0, -6.0) * Cylinder(rc, 6.0, align=C3)
              + Pos(0, 0, -p.race_boss) * Cone(d0 / 2 + 3.0, rc, p.race_boss - 6.0, align=C3))
    core = core + collar
    axle = Vector(k.g.fork_offset, 0, -k.g.fork_a2c)
    yd = fa.old / 2 + p.dropout_t / 2
    X = Vector(1, 0, 0)
    zc0 = -p.crown_sec[1] / 2 - 4.0                       # crown centre line on the mid plane
    outs, ins, drops = [], [], []
    for side in (1, -1):
        yc = side * p.leg_y_crown
        bot = Vector(axle.X - 4, side * yd, axle.Z + 18)
        top = Vector(7, yc, -62.0)
        leg = (bot - top).normalized()
        w0, w1, w2, w3, w4 = p.walls
        if side < 0:
            w3, w4 = w3 + p.brake_leg, w4 + p.brake_leg
        # crown and shoulder: evenly spaced stations on a smooth centre line that runs into the leg's own
        # line and taper before `top`, so the two lofts meet there without a crease
        mid = top + (bot - top) * 0.5
        taper = [(b - a) / (mid - top).length for a, b in zip(p.leg_top, p.leg_mid)]     # leg section per mm
        x_ = lambda z: top.X + leg.X / leg.Z * (z - top.Z)            # on the leg's line in the side view
        line = Bezier(Vector(x_(zc0), 0, zc0), Vector(x_(zc0), side * 30.0, zc0), top - leg * 34.0, top)
        L = line.length
        before = tuple(a - 24.0 * d for a, d in zip(p.leg_top, taper))
        size = PchipInterpolator([0.0, 0.42 * L, L - 24.0, L],
                                 np.array([(*p.crown_sec, w0), (*p.shoulder_sec, w1), (*before, w2), (*p.leg_top, w2)]))
        n = max(4, round(L / 15.0))
        st = [(line.position_at(j / n), line.tangent_at(j / n), *map(float, size(L * j / n))) for j in range(n + 1)]
        for o, i in (_shaped(st, xdir=X),
                     _shaped([(top, leg, *p.leg_top, w2), (mid, leg, *p.leg_mid, w3), (bot, leg, *p.leg_bot, w4)], xdir=X)):
            outs.append(o)
            ins.append(i)
        prof = Plane.XZ * make_hull([e for c, r in ((axle, 12.0), (bot - leg * 8, p.leg_bot[0] / 2))
                                     for e in (Pos(c.X, c.Z) * Circle(r)).edges()])
        drops.append(extrude(Pos(0, side * fa.old / 2, 0) * prof, -p.dropout_t * side))
    body = st_out + core
    for x in outs + drops:
        body = body + x
    fm, fm_holes, fm_loc = _flat_mount_front(k, p, axle, yd)
    body = body + fm
    keep = core + st_out + drops[0] + drops[1] + fm
    for i in ins:
        body = body - (i - keep)
    body = body - st_in
    # crown turned flat under the head tube, outside the race seat
    body = body - Pos(0, 0, -0.6) * (Cylinder(70, 12, align=C3) - Cylinder(d0 / 2 + 2.5, 12, align=C3))
    for h in fm_holes:
        body = body - h
    # axle holes: drive side tapped M12x1.0 (drill 11.0), non-drive 12.2
    for side, dia in ((1, 11.0), (-1, 12.2)):
        body = body - (Plane(origin=(axle.X, side * (fa.old / 2 - 1), axle.Z), z_dir=(0, side, 0))
                       * Cylinder(dia / 2, p.dropout_t + 4, align=C3))
    body = _main_solid(body, "fork")
    comp = Component("fork", body, Bom("AC-2200", "フォーク 溶接組立", True, p.material,
                                       "A6061 コラム・クラウン一体鍛造＋切削、脚ハイドロフォーム管 TIG溶接 + T6",
                                       "1-1/8\"-1.5\" / 12x100 / FM160", density_g_cm3=p.density_g_cm3),
                     color=(0.16, 0.36, 0.55))
    comp.ports = {
        "crown_race": Port(Location(), "IS52_seat", hs.lower_bearing_od),
        "steerer_top": Port(Location((0, 0, Ls)), "steerer_top", 0),
        "front_axle": Port(Location(Plane(origin=axle, x_dir=(1, 0, 0), z_dir=(0, 1, 0))), "axle_12x100", 100.0),
        "flat_mount_front": Port(fm_loc, "flat_mount", 25.0),
    }
    comp.steerer_len = Ls
    return comp


def _flat_mount_front(k: Skeleton, p: ForkParams, axle: Vector, yd: float):
    """Flat mount on the rear of the left leg: a machined face parallel to the leg; the caliper
    sits behind it on two M5 threads 25 mm apart, blind so the leg's front wall is not cut."""
    side = -1
    bot = Vector(axle.X - 4, side * yd, axle.Z + 18)
    top = Vector(7, side * p.leg_y_crown, -62.0)
    up = (top - bot).normalized()
    c = bot + up * (p.fm_height - 18.0)
    x = Vector(up.X, 0, up.Z).normalized()               # along the leg in the side view
    back = Vector(-x.Z, 0, x.X)                          # rearward normal
    pl = Plane(origin=Vector(c.X, c.Y, c.Z), x_dir=x, z_dir=back)
    pad = pl * Pos(0, 0, 4.0) * Box(42, 15, 12.0, align=C3)
    holes = [pl * Pos(t, 0, 5.0) * Cylinder(2.1, 14, align=C3) for t in (-12.5, 12.5)]
    loc = Location(Plane(origin=pl.from_local_coords((0, 0, 16.0)), x_dir=x, z_dir=back))
    return pad, holes, loc
