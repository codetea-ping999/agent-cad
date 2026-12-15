"""Brakes, cockpit fittings and the seat: flat-mount calipers, road shift/brake levers,
seat post (made), saddle and seat clamp.

Purchased parts (calipers, levers, saddle) are envelopes with the correct mounting
interface only.
"""
from __future__ import annotations
import math
from build123d import (Plane, Cylinder, Box, Pos, Align, Location, Vector, RectangleRounded, loft)

C3 = (Align.CENTER, Align.CENTER, Align.MIN)
CC = (Align.CENTER, Align.CENTER, Align.CENTER)
BLACK, DARK, ALU, STEEL = (0.09, 0.09, 0.1), (0.22, 0.23, 0.25), (0.78, 0.79, 0.8), (0.62, 0.64, 0.66)


def caliper(mount_world: Location, axle_world: Vector, rotor_y: float, rotor_r: float, length=44.0):
    """Two-piston flat-mount caliper envelope in world coordinates: a body standing on the
    mount face, centred on the rotor plane, with the rotor slot cut as the rotor's own
    disc (+1.5 mm) so the bridge stays outside the rotor edge."""
    m = mount_world
    p = m.position
    xd = m.x_axis.direction
    zd = m.z_axis.direction
    org = Vector(p.X, rotor_y, p.Z)
    # body: local X along the mount, local Z up from the mount face; width across the rotor 36
    # asymmetric about the rotor: 13 mm inboard (spoke side), 23 mm outboard (piston + hose side)
    inboard = 1 if p.Y < 0 else -1               # toward the hub centre
    body = Plane(origin=org, x_dir=xd, z_dir=zd) * Pos(0, -inboard * 5, 0) * Box(length, 36, 30, align=C3)
    foot = Plane(origin=p, x_dir=xd, z_dir=zd) * Box(length - 6, 14, 2.0, align=C3)
    slot = Plane(origin=(axle_world.X, rotor_y - 2.25, axle_world.Z), z_dir=(0, 1, 0)) * Cylinder(rotor_r + 1.5, 4.5,
                                                                                                  align=C3)
    return body + foot - slot


def lever(bar_pt: Vector, tangent: Vector, side: int, yaw_deg: float = 0.0):
    """Road shift/brake lever body on the hood: clamp band on the bar and the hood forward of
    it. The blade is a separate part (lever_blade) so its gap to the bar is checked.

    yaw_deg turns the hood's nose toward the bike's centre about the hood's up axis (an
    "inward-angled" hood, as on current Shimano road levers): the hand on the hood then
    lines up better with the forearm, which comes in from the elbow (see posture.wrist)."""
    t, up = _hood_axes(tangent, side, yaw_deg)
    org = bar_pt + up * 13.0
    pl = Plane(origin=org, x_dir=t, z_dir=up)
    hood = pl * Pos(30, 0, 8) * Box(64, 28, 34, align=CC)
    band = Plane(origin=bar_pt, z_dir=Vector(0, 1, 0)) * (Cylinder(14.5, 16, align=CC) - Cylinder(11.95, 20, align=CC))
    return hood + band


def _hood_axes(tangent: Vector, side: int = 1, yaw_deg: float = 0.0):
    """Hood axes (forward along the hood, up) from the bar tangent at the clamp. `side` is
    the side as built (+1 = +Y); yaw turns the forward axis toward Y = 0."""
    t = Vector(tangent.X, 0, tangent.Z).normalized() if abs(tangent.Y) < 0.99 else Vector(1, 0, 0)
    if t.X < 0:
        t = -t
    up = Vector(-t.Z, 0, t.X)
    if yaw_deg:
        a = math.radians(yaw_deg)
        t = (t * math.cos(a) + Vector(0, -side, 0) * math.sin(a)).normalized()   # rotate about `up`
    return t, up


def blade_top(bar_pt: Vector, tangent: Vector, side: int = 1, yaw_deg: float = 0.0) -> Vector:
    """Pivot end of the brake blade: the front underside of the hood."""
    t, up = _hood_axes(tangent, side, yaw_deg)
    return bar_pt + t * 58.0 + up * 2.0


def lever_blade(top: Vector, bottom: Vector, y: float):
    """Brake blade 14 (fore-aft) x 20 (across) from the hood pivot `top` to its tip `bottom`
    (both on the blade's centre line, side view)."""
    d = Vector(bottom.X - top.X, 0, bottom.Z - top.Z)
    L = d.length
    x = Vector(d.Z, 0, -d.X).normalized()          # fore-aft across the blade
    pl = Plane(origin=Vector(top.X, y, top.Z), x_dir=x, z_dir=d.normalized())
    return pl * Box(14, 20, L, align=C3)


def seatpost(k, length=350.0, setback=20.0):
    """Ø27.2 aluminium post (drawn tube 1.6 mm wall, butted) with a two-bolt head; built in
    the seat-tube frame (Z up the seat tube, origin at the head's rail-clamp centre)."""
    d = k.std.seatpost.d
    tube = Pos(0, 0, -length) * Cylinder(d / 2, length - 6, align=C3) - Pos(0, 0, -length - 1) * \
        Cylinder(d / 2 - 1.6, length - 15, align=C3)
    head = Pos(-setback / 2, 0, -8) * Box(setback + 40, 34, 14, align=C3)
    cradle = Pos(-setback, 0, 6) * Box(50, 30, 4, align=C3)
    return tube + head + cradle


def saddle():
    """Saddle envelope in its own frame: origin at the rail clamp point, X forward (nose),
    Z up; shell 270 x 142, rails Ø7 37 mm below the top."""
    pts = [(-130, 142, 0), (-80, 136, 4), (-20, 90, 8), (40, 48, 10), (120, 30, 6), (138, 22, 0)]
    secs = []
    for x, w, dz in pts:
        secs.append(Plane(origin=(x, 0, 30 + dz * 0.5), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) *
                    RectangleRounded(w, 14 + dz, min(w, 14 + dz) / 2 - 0.5))
    shell = loft(secs)
    rails = None
    for s in (1, -1):
        r = Plane(origin=(-95, s * 22, 4), z_dir=(1, 0, 0)) * Cylinder(3.5, 190, align=C3)
        rails = r if rails is None else rails + r
    posts = None
    for x, y in ((-100, 30), (100, 12)):
        for s in (1, -1):
            pp = Pos(x, s * y, 4) * Cylinder(4, 24, align=C3)
            posts = pp if posts is None else posts + pp
    return shell + rails + posts


def seat_clamp(k, st_od):
    ring = Cylinder(st_od / 2 + 4.5, 14, align=C3) - Cylinder(st_od / 2, 40, align=CC)
    ears = Pos(-(st_od / 2 + 7), 0, 0) * Box(12, 12, 14, align=C3)
    ears = ears - Pos(-(st_od / 2 + 7), 0, 0) * Box(14, 2.2, 30, align=CC)
    ears = ears - Plane(origin=(-(st_od / 2 + 8), 0, 7), z_dir=(0, 1, 0)) * Cylinder(2.75, 30, align=CC)
    return ring + ears
