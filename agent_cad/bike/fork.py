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
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from build123d import (Plane, Cylinder, Cone, Vector, Location, Box, Pos, Align, Circle, extrude, make_hull, Bezier, SlotOverall)
from .core import Component, Bom, Port
from .geometry import Skeleton
from . import hoses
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
    leg_bot: tuple = (28.5, 17.0)
    walls: tuple = (3.8, 4.2, 3.8, 1.6, 1.6)   # centre, shoulder, leg top, middle, bottom
    brake_leg: float = 1.0        # extra wall of the left (disc) leg from the middle down
    leg_y_crown: float = 45.0     # leg axis |y| under the crown
    leg_y_drop: float = 55.0      # and at the dropout (room for the rotor, whose place the bought hub sets)
    rotor_relief: tuple = ((28.0, 44.8), (82.0, 43.45))  # radius round the axle, |y|: clear of the bolt heads, the rotor
    leg_ahead: float = 3.5        # leg axis passes this far in front of the axle
    dropout_t: float = 7.0
    fm_land: float = 4.0          # solid thickness under the flat-mount face
    fm_depth: float = 11.5        # and at its two threaded bosses
    hose_in: float = 25.0         # brake-hose entry this far below the crown end of the left leg
    hose_in_deg: float = 30.0     # slant of the hose through the wall there
    hose_out: float = 150.0       # and its exit this far above the axle
    hose_out_deg: float = 34.0    # slant to the wall
    hose_out_run: float = 0.0
    hose_cal: tuple = (0.8, 0.4, 5.0)  # hose fitting at the caliper turned outboard, rearward (slopes); its shift inboard
    wall_exit: float = 3.4        # wall of the brake leg there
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
        bot, top = leg_line(k, p, side)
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
        # the leg below: even stations; the brake leg's wall thickens round the hose exit (part of its forged
        # lower end, so there is no weld and no step at the slot)
        Lg = (bot - top).length
        dims = PchipInterpolator([0.0, Lg / 2, Lg], np.array([p.leg_top, p.leg_mid, p.leg_bot]))
        if side < 0:
            q = Lg + 18.0 - p.hose_out
            wall = PchipInterpolator([0.0, q - 75.0, q - 14.0, q + 14.0, Lg], [w2, w3, p.wall_exit, p.wall_exit, w4])
        else:
            wall = PchipInterpolator([0.0, Lg / 2, Lg], [w2, w3, w4])
        m = round(Lg / 18.0)
        low = [(top + (bot - top) * (j / m), leg, *map(float, dims(Lg * j / m)), float(wall(Lg * j / m))) for j in range(m + 1)]
        for o, i in (_shaped(st, xdir=X), _shaped(low, xdir=X)):
            outs.append(o)
            ins.append(i)
        prof = Plane.XZ * make_hull([e for c, r in ((axle, 12.0), (bot - leg * 8, p.leg_bot[0] / 2))
                                     for e in (Pos(c.X, c.Z) * Circle(r)).edges()])
        drops.append(extrude(Pos(0, side * fa.old / 2, 0) * prof, -p.dropout_t * side))
    body = st_out + core
    for x in outs + drops:
        body = body + x
    fm, fm_holes, fm_face, fm_loc = _flat_mount_front(k, p)
    body = body + fm
    keep = core + st_out + drops[0] + drops[1] + fm
    slots = _hose_slots(k, p)
    for i in ins:
        body = body - (i - keep)
    body = body - st_in
    # crown turned flat under the head tube, outside the race seat
    body = body - Pos(0, 0, -0.6) * (Cylinder(70, 12, align=C3) - Cylinder(d0 / 2 + 2.5, 12, align=C3))
    for h in [fm_face, *fm_holes, *(q for _, _, q in slots)]:
        body = body - h
    # axle holes: drive side tapped M12x1.0 (drill 11.0), non-drive 12.2
    for side, dia in ((1, 11.0), (-1, 12.2)):
        body = body - (Plane(origin=(axle.X, side * (fa.old / 2 - 1), axle.Z), z_dir=(0, side, 0))
                       * Cylinder(dia / 2, p.dropout_t + 4, align=C3))
    # turned relief inside the brake leg: the rotor and its bolt heads pass here on every turn
    for r, y in p.rotor_relief:
        body = body - Plane(origin=(axle.X, -y, axle.Z), z_dir=(0, 1, 0)) * Cylinder(r, 15.0, align=C3)
    body = _main_solid(body, "fork")
    comp = Component("fork", body, Bom("AC-2200", "フォーク 溶接組立", True, p.material,
                                       "A6061 コラム・クラウン一体鍛造＋切削、脚ハイドロフォーム管 TIG溶接 + T6",
                                       "1-1/8\"-1.5\" / 12x100 / FM160", density_g_cm3=p.density_g_cm3),
                     color=(0.16, 0.36, 0.55))
    comp.ports = {
        "crown_race": Port(Location(), "IS52_seat", hs.lower_bearing_od),
        "steerer_top": Port(Location((0, 0, Ls)), "steerer_top", 0),
        "front_axle": Port(Location(Plane(origin=axle, x_dir=(1, 0, 0), z_dir=(0, 1, 0))), "axle_12x100", 100.0),
        "flat_mount_front": Port(fm_loc, "flat_mount_fork", k.std.brake.fm_pitch_front),
    }
    comp.steerer_len = Ls
    comp.slots = [(pl, L_, w) for (pl, L_, _), w in zip(slots, (hoses.SLOT_W, 9.0))]
    return comp


def leg_line(k: Skeleton, p: ForkParams, side: int):
    """(lower end, upper end) of a leg's straight centre line. In the side view it passes p.leg_ahead in
    front of the axle, so the leg's rear face lies on the flat-mount face 11 mm behind the axle."""
    axle = Vector(k.g.fork_offset, 0, -k.g.fork_a2c)
    top = Vector(7, side * p.leg_y_crown, -62.0)
    d = Vector(axle.X - top.X, 0, axle.Z - top.Z)
    turn = math.asin(p.leg_ahead / d.length)              # the line is tangent to a circle round the axle
    a = math.atan2(d.Z, d.X) + turn
    s = math.sqrt(d.length ** 2 - p.leg_ahead ** 2) - 18.0
    return Vector(top.X + math.cos(a) * s, side * p.leg_y_drop, top.Z + math.sin(a) * s), top


def fm_plane(k: Skeleton, p: ForkParams):
    """Flat-mount face of the left leg: origin level with the axle, x up the leg, z rearward, y = 0 on the bolt line."""
    axle = Vector(k.g.fork_offset, 0, -k.g.fork_a2c)
    bot, top = leg_line(k, p, -1)
    x = Vector(top.X - bot.X, 0, top.Z - bot.Z).normalized()
    back = Vector(-x.Z, 0, x.X)
    o = axle + back * k.std.brake.fm_front[0] + Vector(0, -bolt_line_y(k), 0)
    return Plane(origin=o, x_dir=x, z_dir=back)


def bolt_line_y(k: Skeleton):
    from .wheels import FRONT_HUB
    b = k.std.brake
    return abs(FRONT_HUB.rotor_z) - b.rotor_t / 2 + b.fm_from_rotor


def _flat_mount_front(k: Skeleton, p: ForkParams):
    """Flat mount for the front bracket (rotors 140/160): two M5 threads 70 mm apart, blind so the leg's
    front wall is not cut, in bosses joined by a land, with the leg faced off behind them."""
    b = k.std.brake
    pl = fm_plane(k, p)
    x0, x1 = b.fm_front[1], b.fm_front[1] + b.fm_pitch_front
    m = (x0 + x1) / 2
    pad = pl * Pos(m, 0, -p.fm_land) * extrude(SlotOverall(x1 - x0 + 17.0, 17.0), p.fm_land)
    for x in (x0, x1):
        pad = pad + pl * Pos(x, 0, -p.fm_depth) * Cylinder(b.fm_boss_d / 2, p.fm_depth, align=C3)
    holes = [pl * Pos(x, 0, -p.fm_depth + 1.5) * Cylinder(2.1, 40, align=C3) for x in (x0, x1)]
    face = pl * Pos(m, 0, 0) * extrude(SlotOverall(x1 - x0 + 24.0, 24.0), 12.0)
    return pad, holes, face, Location(pl * Pos(m, 0, 0))


def hose_path(k: Skeleton, p: ForkParams, start=None):
    """Front hose in the fork's frame: start (point, direction; default just outside the entry) to the caliper."""
    b = k.std.brake
    bot, top = leg_line(k, p, -1)
    up = (top - bot).normalized()
    out = Vector(0, -1, 0)
    pl = fm_plane(k, p)
    at = lambda s: bot + up * (s - 18.0)                   # on the leg's centre line, s above the axle
    from .wheels import FRONT_HUB
    a, bb = b.fm_caliper_front
    y = bolt_line_y(k) - abs(FRONT_HUB.rotor_z) - hoses.CAL_Y + p.hose_cal[2]
    end = pl.from_local_coords((bb + b.fm_pitch_rear / 2 + hoses.CAL_X, y, a - b.fm_front[0] + hoses.CAL_Z))
    L = (top - bot).length + 18.0
    w = p.leg_top[1] / 2
    enter = at(L - p.hose_in) + out * w
    c, n = _exit_point(k, p)                               # out of the inner face at a slant: a short slot
    a_ = math.radians(p.hose_out_deg)
    t = up * -math.cos(a_) + n * math.sin(a_)
    a1 = math.radians(p.hose_in_deg)
    t1 = up * -math.cos(a1) - out * math.sin(a1)
    hi, lo = L - p.hose_in - 55.0, p.hose_out + 62.0       # down the middle of the hollow leg; short legs (650B): one point
    inside = [at(hi) + out * 1.0, at(lo)] if hi - lo > 15.0 else [at((hi + lo) / 2)]
    pts = [enter - t1 * 40.0 + up * 8.0, enter - t1 * 10.0, enter + t1 * 8.0, *inside, c - t * 8.0, c + t * p.hose_out_run, end]
    t0 = -up + out * -0.1
    if start is not None:
        pts, t0 = [*start[0], *pts[1:]], start[1]
    return hoses.spline(pts, t0, pl.x_dir * -1 + Vector(0, -p.hose_cal[0], 0) + pl.z_dir * p.hose_cal[1])


def _hose_slots(k: Skeleton, p: ForkParams):
    path = hose_path(k, p)
    bot, top = leg_line(k, p, -1)
    up = (top - bot).normalized()
    L = (top - bot).length + 18.0
    n1 = (Vector(0, -1, 0) - up * up.dot(Vector(0, -1, 0))).normalized()
    a = bot + up * (L - p.hose_in - 18.0) + n1 * (p.leg_top[1] / 2)
    return [hoses.slot(path, a, n1, p.walls[2]), hoses.slot(path, *_exit_point(k, p), p.wall_exit, w=9.0)]


def _exit_point(k: Skeleton, p: ForkParams):
    """(point, normal) on the left leg's inner face where the hose comes out: on the neutral axis of
    fore-aft bending. A slot in the rear face, in tension under braking, was over the limit (107%)."""
    bot, top = leg_line(k, p, -1)
    L = (top - bot).length
    up = (top - bot).normalized()
    w = PchipInterpolator([0.0, L / 2, L], [p.leg_bot[1], p.leg_mid[1], p.leg_top[1]])
    n = (Vector(0, 1, 0) - up * up.Y).normalized()
    s = p.hose_out - 18.0
    return bot + up * s + n * (float(w(s)) / 2), n
