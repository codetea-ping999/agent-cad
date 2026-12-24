"""Hydraulic brake hoses: their paths, and the slots the frame and the fork need for them.

Hose 5.0 mm outside (Jagwire Sport mineral-oil hose), bend radius >= 30 mm at 20 C and a passage of
at least 5.1 mm in the frame or fork (SRAM 2024 road frame fit specifications).

Front (fork frame): from the bar into the outside of the left leg just under the crown (thick wall,
near the neutral axis of fore-aft bending), down the hollow leg, out of its inner face above the
brake mount. Rear (build frame): into the left side of the down tube, out of its underside ahead of
the BB shell, under the shell in a guide, up into the left chainstay and out of its inner face ahead of
the caliper. Nothing passes through the BB shell: 4.8 mm between shell and spindle do not take a hose.
"""
from __future__ import annotations
import numpy as np
from build123d import Vector, Spline, Plane, Circle, SlotOverall, Pos, extrude, sweep

OD = 5.0
R_MIN = 30.0
SLOT_W = 7.0
# where the hose leaves a caliper, in the caliper mount's frame (x along the mount away from the axle,
# z off the caliper's face) and outboard of the rotor's mid plane
CAL_X, CAL_Z, CAL_Y = 22.0, 11.0, 13.0


def spline(pts, t0, t1, step=25.0):
    """Smooth curve through the points. Interpolated over the chord length, then handed to the CAD spline
    as close points: a CAD spline through unevenly spaced points loops."""
    from scipy.interpolate import CubicSpline
    q = np.array([tuple(v) for v in pts])
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    t0, t1 = t0.normalized(), t1.normalized()
    cs = CubicSpline(u, q, bc_type=((1, np.array(tuple(t0))), (1, np.array(tuple(t1)))))
    n = max(4, round(u[-1] / step))
    return Spline(*[Vector(*cs(u[-1] * i / n)) for i in range(n + 1)])


def min_radius(path, n=400):
    q = np.array([tuple(path.position_at(i / n)) for i in range(n + 1)])
    a, b, c = q[:-2], q[1:-1], q[2:]
    ab, bc, ca = (np.linalg.norm(v, axis=1) for v in (b - a, c - b, a - c))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return float(np.min(ab * bc * ca / np.maximum(4 * area, 1e-9)))


def solid(path, d=OD):
    return sweep(Plane(origin=path @ 0, z_dir=path % 0) * Circle(d / 2), path=path)


def slot(path, at: Vector, normal: Vector, wall: float, depth=12.0, w=SLOT_W):
    """Milled slot, normal to the wall (outer face through `at`), over the stretch where the hose is in the wall.
    Returns (plane, length, solid). w: wider where the hose also bends sideways in the slot."""
    n = 2000
    q = [path.position_at(i / n) for i in range(n + 1)]
    h = [(v - at).dot(normal) for v in q]
    j = min(range(n + 1), key=lambda i: abs(h[i]) + 0.05 * (q[i] - at).length)
    a = b = j
    inside = lambda i: -wall - OD * 0.5 <= h[i] <= OD * 0.65
    while a > 0 and inside(a - 1):
        a -= 1
    while b < n and inside(b + 1):
        b += 1
    flat = lambda v: v - normal * (v - at).dot(normal)
    p0, p1 = flat(q[a]), flat(q[b])
    L = (p1 - p0).length + w + 1.0
    pl = Plane(origin=(p0 + p1) / 2, x_dir=p1 - p0, z_dir=normal)
    return pl, L, pl * Pos(0, 0, -depth / 2) * extrude(SlotOverall(L, w), depth)
