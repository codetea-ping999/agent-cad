"""Aluminium disc fork (A6061-T6): tapered 1.5" -> 1-1/8" steerer, machined crown, tapered
legs, 12x100 thru-axle dropouts and a front flat-mount pad.

Modelled in its own frame: origin on the crown-race seat, Z up the steering axis, X
forward (the skeleton's n), Y to the right. The skeleton places it; steering turns it
about its Z axis.
"""
from __future__ import annotations
from dataclasses import dataclass
from build123d import (Plane, Cylinder, Cone, Vector, Location, Box, Pos, Align, Circle, extrude, make_hull)
from .core import Component, Bom, Port
from .geometry import Skeleton
from .frame import _main_solid

C3 = (Align.CENTER, Align.CENTER, Align.MIN)


@dataclass(frozen=True)
class ForkParams:
    steerer_wall: float = 2.2
    taper_top: float = 60.0       # steerer is 1-1/8" from this far below the head-tube top upward
    crown_h: float = 26.0
    crown_w: float = 112.0
    crown_depth: float = 40.0
    leg_od_top: float = 30.0
    leg_od_bot: float = 18.0
    leg_wall: float = 1.4
    leg_y_crown: float = 44.0     # leg axis |y| at the crown
    dropout_t: float = 7.0
    fm_height: float = 55.0       # flat-mount pad above the axle (along the leg)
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
    st_out = (Cylinder(d0 / 2, zc, align=C3) + Pos(0, 0, zc) * Cone(d0 / 2, d1 / 2, z_taper - zc, align=C3)
              + Pos(0, 0, z_taper) * Cylinder(d1 / 2, Ls - z_taper, align=C3))
    st_in = (Pos(0, 0, -p.crown_h) * Cylinder(d0 / 2 - t, zc + p.crown_h, align=C3)
             + Pos(0, 0, zc) * Cone(d0 / 2 - t, d1 / 2 - t, z_taper - zc, align=C3)
             + Pos(0, 0, z_taper) * Cylinder(d1 / 2 - t, Ls - z_taper + 1, align=C3))
    # crown race seat shoulder (1.5" -> crown)
    crown = Pos(8, 0, -p.crown_h) * Box(p.crown_depth, p.crown_w, p.crown_h, align=C3)
    crown = crown + Pos(0, 0, -6) * Cylinder(d0 / 2 + 2.5, 6, align=C3)
    axle = Vector(k.g.fork_offset, 0, -k.g.fork_a2c)
    yd = fa.old / 2 + p.dropout_t / 2
    legs_o, legs_i, drops = [], [], []
    for side in (1, -1):
        top = Vector(6, side * p.leg_y_crown, -p.crown_h + 4)
        bot = Vector(axle.X - 4, side * yd, axle.Z + 18)
        legs_o.append(_cone(top, bot, p.leg_od_top, p.leg_od_bot))
        legs_i.append(_cone(top + (bot - top).normalized() * 6, bot, p.leg_od_top - 2 * p.leg_wall,
                            p.leg_od_bot - 2 * p.leg_wall))
        prof = Plane.XZ * make_hull([e for c, r in ((axle, 12.0), (bot + (top - bot).normalized() * 8, 10.5))
                                     for e in (Pos(c.X, c.Z) * Circle(r)).edges()])
        drops.append(extrude(Pos(0, side * fa.old / 2, 0) * prof, -p.dropout_t * side))
    body = st_out + crown
    for x in legs_o + drops:
        body = body + x
    fm, fm_loc = _flat_mount_front(k, p, axle)
    body = body + fm
    keep = crown + drops[0] + drops[1]
    body = body - st_in
    for li in legs_i:
        body = body - (li - keep)
    # axle holes: drive side tapped M12x1.0 (drill 11.0), non-drive 12.2
    for side, dia in ((1, 11.0), (-1, 12.2)):
        body = body - (Plane(origin=(axle.X, side * (fa.old / 2 - 1), axle.Z), z_dir=(0, side, 0))
                       * Cylinder(dia / 2, p.dropout_t + 4, align=C3))
    body = _main_solid(body, "fork")
    comp = Component("fork", body, Bom("AC-2200", "フォーク 溶接組立", True, p.material,
                                       "A6061 テーパーコラム・クラウン切削・脚テーパー管 TIG溶接 + T6",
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


def _flat_mount_front(k: Skeleton, p: ForkParams, axle: Vector):
    """Pad behind the left leg; its top face (normal up the leg) takes the 160 mm caliper
    (front flat mount: bolts from below through the pad)."""
    y = -(k.std.front_axle.old / 2 + p.dropout_t / 2 - 3)
    c = Vector(axle.X - 26, y, axle.Z + 34)
    pl = Plane(origin=c, x_dir=(1, 0, 0), z_dir=(0, 0, 1))
    pad = pl * Box(34, 14, 14, align=C3)
    for t in (-12.5, 12.5):
        pad = pad - Plane(origin=pl.from_local_coords((t, 0, -1)), z_dir=(0, 0, 1)) * Cylinder(2.75, 20, align=C3)
    loc = Location(Plane(origin=pl.from_local_coords((0, 0, 14)), x_dir=(1, 0, 0), z_dir=(0, 0, 1)))
    return pad, loc
