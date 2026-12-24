"""Brakes, cockpit fittings and the seat: flat-mount calipers with pads, road shift/brake levers,
bar tape, seat post with its two-bolt head (made), saddle and seat clamp.

Purchased parts (calipers, levers, saddle) are envelopes with the correct mounting
interface only.
"""
from __future__ import annotations
import math
from build123d import (Plane, Cylinder, Box, Pos, Align, Location, Vector, RectangleRounded, loft, Sphere, Circle,
                       extrude, SlotOverall, Spline, Polyline, make_face, revolve, Axis, Rot)
from .rider import LEVER_S

C3 = (Align.CENTER, Align.CENTER, Align.MIN)
CC = (Align.CENTER, Align.CENTER, Align.CENTER)
BLACK, DARK, ALU, STEEL = (0.09, 0.09, 0.1), (0.22, 0.23, 0.25), (0.78, 0.79, 0.8), (0.62, 0.64, 0.66)


def caliper(mount_world: Location, axle_world: Vector, rotor_y: float, rotor_r: float, length=44.0):
    """Two-piston flat-mount caliper envelope in world coordinates: a body standing on the
    mount face, centred on the rotor plane, with the rotor slot cut as the rotor's own
    disc (+1.5 mm) so the bridge stays outside the rotor edge. Returns (body, [pads])."""
    m = mount_world
    p = m.position
    xd = m.x_axis.direction
    zd = m.z_axis.direction
    org = Vector(p.X, rotor_y, p.Z)
    # body: local X along the mount, local Z up from the mount face; width across the rotor 36
    # asymmetric about the rotor: 13 mm inboard (spoke side), 23 mm outboard (piston + hose side)
    inboard = 1 if p.Y < 0 else -1               # toward the hub centre
    pl = Plane(origin=org, x_dir=xd, z_dir=zd)
    # the piston bulge (23 mm outboard) sits away from the dropout; the axle end is only 12 mm wide there
    sec = lambda x, w, yo, h, z: pl * Pos(x, -inboard * yo, z) * RectangleRounded(w, h, 4.0)
    body = loft([sec(0, length, -0.5, 25, 0), sec(0, length, -0.5, 25, 26)], ruled=True)
    body = body + loft([sec(10, 24, 5, 36, 0), sec(10, 24, 5, 36, 21)], ruled=True) + \
        loft([sec(10, 24, 5, 36, 21), sec(8, 18, 3, 28, 30)], ruled=True)
    mp = Plane(origin=p, x_dir=xd, z_dir=zd)
    foot = mp * extrude(SlotOverall(FM_CALIPER_PITCH + 12.0, 12.0), 9.0)
    slot = Plane(origin=(axle_world.X, rotor_y - 2.6, axle_world.Z), z_dir=(0, 1, 0)) * Cylinder(rotor_r + 1.5, 5.2, align=C3)
    body = body + foot - slot
    for t in (-0.5, 0.5):                          # M5 threads, open at the foot (tap drill)
        body = body - mp * Pos(t * FM_CALIPER_PITCH, 0, -1) * Cylinder(2.1, 10, align=C3)
    # pads: 1.45 mm friction+backing slabs each side of the rotor, 0.25 mm off it
    pads = []
    track = Cylinder(rotor_r - 0.5, 60, align=CC) - Cylinder(rotor_r - 14.0, 60, align=CC)
    track = Plane(origin=(axle_world.X, rotor_y, axle_world.Z), z_dir=(0, 1, 0)) * track
    for sg in (1, -1):
        slab = pl * Pos(0, sg * (0.9 + 0.25 + 0.725), 0) * Box(24, 1.45, 40, align=CC)
        pads.append((slab & track).solids()[0])
    return body, pads


FM_CALIPER_PITCH = 34.0
BRACKET_T, BRACKET_END_T = 10.0, 5.0


def m5(shank: float, head_h=5.0, head_d=8.5, washer=0.0):
    """M5 bolt, seat of its head at z = 0, shank up; optional loose washer (diameter) under the head."""
    b = Cylinder(2.5, shank, align=C3) + Pos(0, 0, -head_h - (1.0 if washer else 0)) * Cylinder(head_d / 2, head_h, align=C3)
    if washer:
        b = b + Pos(0, 0, -1.0) * Cylinder(washer / 2, 1.0, align=C3)
    return b.solids()[0]


def front_bracket(pitch: float, shift: float):
    """Flat-mount front bracket set for a 160 rotor, in the fork mount's frame (centre between the fork's
    threads, x up the leg, z rearward): fork bolts at the thin ends, caliper bolts countersunk from the
    fork side, `shift` = caliper centre up the leg from the fork mount's centre."""
    b = extrude(SlotOverall(pitch + 15.0, 15.0), BRACKET_T)
    for sg in (1, -1):
        b = b - Pos(sg * (pitch / 2 + 2.0), 0, BRACKET_END_T) * Box(17.0, 20, 20, align=C3)
        b = b - Pos(sg * pitch / 2, 0, -1) * Cylinder(2.75, 20, align=C3)
        x = shift + sg * FM_CALIPER_PITCH / 2
        b = b - Pos(x, 0, -1) * Cylinder(2.75, 20, align=C3) - Pos(x, 0, -1) * Cylinder(4.9, 4.2, align=C3)
    return b.solids()[0]


def hose_guide(y: float, z_bb: float, shell_r: float, hose):
    """Clip under the BB shell that holds the rear hose off it: one M5 screw into the shell."""
    g = Pos(0, y + 5.0, -z_bb - 5.0) * Box(13, 24, z_bb + 5.0 - shell_r + 6.0, align=C3)
    g = g - Plane(origin=(0, 0, 0), z_dir=(0, 1, 0)) * Cylinder(shell_r, 80, align=CC) - hose
    return max((g - Pos(0, y + 11.0, -60) * Cylinder(2.6, 60, align=C3)).solids(), key=lambda q: q.volume)


# hood stations: (along the hood, bottom, top, width) from the band on the bar, up = away from the bar.
# The rear end is flush with the taped ramp and wraps the bar, the top climbs to the pommel
# (rider.HOOD_GRIP_UP: the hand's centre at x = 25), the underside sweeps up in front of the bar.
HOOD = ((-16, -15.5, 15.5, 30.5), (-4, -17, 20, 32), (10, -18, 29, 32), (25, -15, 36, 31), (40, -3, 39, 29),
        (56, 9, 42.5, 28), (71, 18, 50, 28), (83, 27, 57, 26), (90, 35, 57, 21), (94, 40, 54, 12))
BLADE_PIVOT = (72.0, 30.0)        # blade pivot inside the hood (along, up)
BLADE_T = 12.0                    # blade thickness fore-aft where the fingers pull


def lever(bar_pt: Vector, tangent: Vector, side: int, yaw_deg: float = 0.0):
    """Road shift/brake lever body: hood wrapped round the bar, flush with the ramp, rising to
    the pommel; the inside is cut to the bar by the assembly. The blade is a separate part
    (lever_blade) so its gap to the bar is checked.

    yaw_deg turns the hood's nose toward the bike's centre about the hood's up axis (an
    "inward-angled" hood, as on current Shimano road levers): the hand on the hood then
    lines up better with the forearm, which comes in from the elbow (see posture.wrist)."""
    t, up = _hood_axes(tangent, side, yaw_deg)
    secs = []
    for x, z0, z1, w in HOOD:
        o = bar_pt + t * x + up * ((z0 + z1) / 2)
        secs.append(Plane(origin=o, x_dir=t.cross(up) * -1, z_dir=t) * RectangleRounded(w, z1 - z0, 0.44 * min(w, z1 - z0)))
    return loft(secs, ruled=False).solids()[0]


def _hood_axes(tangent: Vector, side: int = 1, yaw_deg: float = 0.0):
    """Hood axes (forward along the hood, up) from the bar tangent at the clamp. `side` is
    the side as built (+1 = +Y); yaw turns the forward axis toward Y = 0."""
    t = tangent.normalized() if abs(tangent.Y) < 0.99 else Vector(1, 0, 0)      # toed-in bars: along the bar
    if t.X < 0:
        t = -t
    up = (Vector(0, 0, 1) - t * t.Z).normalized()
    if yaw_deg:
        a = math.radians(yaw_deg)
        t = (t * math.cos(a) - up.cross(t) * side * math.sin(a)).normalized()   # rotate about `up`
    return t, up


def blade_line(bar_pt: Vector, tangent: Vector, m: Vector, side: int = 1, yaw_deg: float = 0.0):
    """Centre line of the brake blade in the side view: from its pivot under the pommel, down
    past `m` (the point set by the lever reach) with the tip flicked forward."""
    t, up = _hood_axes(tangent, side, yaw_deg)
    top = bar_pt + t * BLADE_PIVOT[0] + up * BLADE_PIVOT[1]
    P = lambda x, z: Vector(x, top.Y, z)
    return Spline(top, P(m.X, m.Z), P(m.X + 1.0, m.Z - 28.0), P(m.X + 9.0, m.Z - 56.0),
                  tangents=[Vector(m.X - top.X + 2.0, 0, m.Z - top.Z).normalized(), Vector(0.5, 0, -1.0).normalized()])


def lever_blade(line):
    """Curved brake blade along `line`: broad where the fingers pull, slim at the tip."""
    secs = []
    for f, w, h in ((0.0, 13.0, 14.0), (0.22, 13.0, 16.0), (0.45, BLADE_T, 20.0), (0.72, 10.0, 21.0), (0.93, 8.0, 17.0), (1.0, 6.0, 11.0)):
        d = line.tangent_at(f)
        x = Vector(d.Z, 0, -d.X).normalized()      # fore-aft across the blade
        secs.append(Plane(origin=line.position_at(f), x_dir=x, z_dir=d) * RectangleRounded(w, h, 0.42 * min(w, h)))
    return loft(secs, ruled=False).solids()[0]


TAPE_FROM = 37.0                 # tape starts this far from the bar's centre: stem half 20 + room for a mount


def bar_tape(p, side, t=2.2, start=6.0):
    """Bar tape over the bends and the drops, from the back of the lever band to 6 mm before the
    end, and over the thick tops; one side. Built with the bar's own path."""
    from ..parts import handlebar as hb
    segs = hb.path(p, side)
    r0, r1 = p.grip_d / 2, p.grip_d / 2 + t
    out = []
    for s in segs[1:]:
        out.append(hb._seg_solid(s, r1, r0))
    y1 = segs[0].length
    # the tops: from TAPE_FROM off the centre (clear of the stem) over the thick grip and its taper
    prof = lambda dr: [(hb.radii_at(p, y)[0] + dr, y) for y in (TAPE_FROM, p.clamp_zone_w / 2, p.clamp_zone_w / 2 + p.taper_len, y1)]
    f = make_face(Polyline(*[(r, 0, y) for r, y in prof(t) + prof(0.0)[::-1]], close=True))
    out.insert(0, Rot(-90 * side, 0, 0) * revolve(f, Axis.Z, 360))
    shp = out[0]
    for o in out[1:]:
        shp = shp + o
    # cleared round the lever band and hood
    b2 = [s for s in segs if s.name == "B2"][0]
    q, _ = b2.point(LEVER_S)
    return shp, Vector(*q)


def bar_plug(p, side):
    from ..parts import handlebar as hb
    s = hb.path(p, side)[-1]
    q, t = s.point(s.length)
    pl = Plane(origin=Vector(*q), z_dir=Vector(*t))
    ri = p.grip_d / 2 - p.wall_grip
    return pl * (Cylinder(p.grip_d / 2 + 2.2, 3, align=C3) + Pos(0, 0, -15) * Cylinder(ri, 15, align=C3))


# ------------------------------------------------------------------------------------ seat
HEAD_R = 15.0            # cylindrical trough of the seat-post head; the lower cradle rocks in it
CRADLE_H = 10.0          # rail centre above the trough's axis
BOLT_X = 21.0            # clamp bolts fore and aft of the trough's axis
POST_WALL = 2.0


def trough_x(setback, sta_deg=72.5):
    """Trough axis behind the post axis so that the rails end up `setback` behind it when the
    cradle is level and the post leans back by 90 - sta."""
    return setback + CRADLE_H * math.cos(math.radians(sta_deg))


def seatpost(d=27.2, length=350.0, setback=20.0, sta_deg=72.5, wall=POST_WALL):
    """Ø27.2 post forged in one piece with its head (A7075-T6), bored from below; built in the
    seat-tube frame (Z up the post, origin on the post axis at the height of the trough's axis)."""
    cx = trough_x(setback, sta_deg)
    r = d / 2
    n1 = -46.0                                        # full round post below this height
    body = Pos(0, 0, -length) * Cylinder(r, length + n1, align=C3)
    neck = loft([Pos(0, 0, n1) * Circle(r),
                 Pos(-cx * 0.45, 0, -30) * RectangleRounded(34, 28, 11), Pos(-cx, 0, -19.5) * RectangleRounded(52, 30, 8)])
    block = Pos(-cx, 0, -20) * extrude(RectangleRounded(2 * BOLT_X + 14, 32, 6), 13.0)
    part = body + neck + block
    part = part - Plane(origin=(-cx, 0, 0), z_dir=(0, 1, 0)) * Cylinder(HEAD_R, 60, align=CC)
    part = part - Pos(0, 0, -length - 1) * Cylinder(r - wall, length + n1 - 4 + 1, align=C3)
    part = part - Pos(0, 0, n1 - 4) * Sphere(r - wall)
    for sx in (1, -1):                                # bolt slots, long fore-aft for the tilt range
        x = -cx + sx * BOLT_X
        part = part - Pos(x, 0, -40) * extrude(SlotOverall(8.0, 5.6), 40)
        part = part - Pos(x, 0, -60) * Cylinder(5.2, 60 - 14.0, align=C3)
    return part.solids()[0]


def post_clamp(setback, sta_deg=72.5):
    """Lower cradle, upper clamp, two M5 bolts with barrel nuts, in the post's frame, with the rails level."""
    cx = trough_x(setback, sta_deg)
    lvl = Location(Plane(origin=(-cx, 0, 0), x_dir=(math.sin(math.radians(sta_deg)), 0, -math.cos(math.radians(sta_deg))),
                         z_dir=(math.cos(math.radians(sta_deg)), 0, math.sin(math.radians(sta_deg)))))
    rails = None
    for s in (1, -1):
        rr = Plane(origin=(-60, s * 22, CRADLE_H), z_dir=(1, 0, 0)) * Cylinder(3.5, 120, align=C3)
        rails = rr if rails is None else rails + rr
    low = Plane(origin=(0, 0, 0), z_dir=(0, 1, 0)) * Cylinder(HEAD_R, 31, align=CC)
    low = low - Pos(0, 0, 0) * Box(60, 60, 40, align=C3)
    low = low + Pos(0, 0, 0) * Box(2 * HEAD_R - 2, 31, CRADLE_H - 1.0, align=C3) + \
        Pos(0, 0, 3.0) * Box(2 * HEAD_R - 2, 55, CRADLE_H - 4.0, align=C3)
    low = low - rails - Pos(0, 0, -11) * Cylinder(8.5, 40, align=C3)
    z1 = CRADLE_H + 1.0
    up = Pos(0, 0, z1) * Box(2 * HEAD_R - 2, 55, 5.5, align=C3) + Pos(0, 0, z1) * Box(2 * BOLT_X + 22, 14, 7.0, align=C3)
    up = up - rails
    low, up = lvl * low, lvl * up
    bolts = []
    for sx in (1, -1):
        x = -cx + sx * BOLT_X
        zt = 21.5 + sx * -BOLT_X * math.cos(math.radians(sta_deg)) * 1.0
        up = up - Pos(x, 0, -10) * extrude(SlotOverall(9.0, 5.6), 60)
        bar = Plane(origin=(x, 0, zt), z_dir=(0, 1, 0)) * Cylinder(4.5, 13, align=CC)
        up = up - Plane(origin=(x, 0, zt), z_dir=(0, 1, 0)) * Cylinder(4.5, 60, align=CC)
        b = Pos(x, 0, -14.0) * Cylinder(2.5, zt + 14.0 + 5.0, align=C3) + Pos(x, 0, -19.0) * Cylinder(4.25, 5.0, align=C3)
        bolts.append(b + bar)
    return low.solids()[0], up.solids()[0], bolts


SADDLE_L = 255.0


def saddle(width=142.0):
    """Short-nose saddle in its own frame: origin at the rail clamp point, X forward (nose),
    Z up. The top is level under the sit bones (rider.SIT_LOCAL is on it), with a relief
    channel along the middle. Returns (shell, rails)."""
    #        x, width, top z, depth of the skirt
    st = [(-130, 0.60, 48.5, 14), (-118, 0.86, 48.0, 23), (-95, 0.99, 46.6, 28), (-65, 1.0, 45.0, 29), (-30, 0.86, 44.0, 26),
          (10, 0.55, 43.6, 22), (55, 0.34, 43.0, 21), (95, 0.28, 41.0, 20), (118, 0.24, 37.5, 17), (128, 0.17, 34.5, 12)]

    def body(inset, roof, use):
        out = []
        for x, fw, top, th in use:
            w, h, z1 = width * fw - 2 * inset, th - roof, top - roof
            h = h + (4 if roof else 0)             # the hollow opens downward
            out.append(Plane(origin=(x, 0, z1 - h / 2), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) *
                       RectangleRounded(w, h, 0.46 * min(w, h)))
        return loft(out).solids()[0]
    shell = body(0, 0, st) - body(7.0, 13.0, st[2:6])
    shell = shell - Pos(-15, 0, 38) * extrude(SlotOverall(190, 17), 20)
    rails = None

    def tube(a, b):
        v = b - a
        return Plane(origin=a, z_dir=v.normalized()) * Cylinder(3.5, v.length, align=C3)
    for s in (1, -1):
        P = [Vector(-106, s * 32, 37), Vector(-66, s * 22, 4), Vector(58, s * 22, 4), Vector(102, s * 8, 28)]
        r = tube(P[0], P[1]) + tube(P[1], P[2]) + tube(P[2], P[3]) + Pos(*P[1]) * Sphere(3.5) + Pos(*P[2]) * Sphere(3.5)
        rails = r if rails is None else rails + r
    return shell, rails - shell


def seat_clamp(k, st_od):
    """Collar with one M5 bolt across the slot at the back. Returns (collar, bolt)."""
    r = st_od / 2
    ring = Cylinder(r + 3.8, 14, align=C3)
    ears = Pos(-(r + 6.5), 0, 0) * extrude(RectangleRounded(15, 16, 3.5), 14)
    c = ring + ears - Cylinder(r, 40, align=CC)
    c = c - Pos(-(r + 8), 0, 0) * Box(16, 2.2, 40, align=CC)
    ax = Plane(origin=(-(r + 8.0), 0, 7), z_dir=(0, 1, 0))
    c = c - ax * Cylinder(2.6, 40, align=CC) - ax * Pos(0, 0, 5.0) * Cylinder(4.6, 10, align=C3)
    bolt = ax * (Pos(0, 0, -8) * Cylinder(2.5, 13, align=C3) + Pos(0, 0, 5.0) * Cylinder(4.25, 5, align=C3))
    return c.solids()[0], bolt
