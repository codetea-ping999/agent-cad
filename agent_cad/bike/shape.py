"""Does it look like a road bike? Shape rules measured on the built solids.

Strength, clearance and fit can all pass on a shape no bike has (tubes showing on the far side of
the tube they are welded to, a step under the head tube, a square bar, stick-like levers). The
limits come from comparing the model with side-view photographs of four production road bikes; the
proportions were read off the photographs, so the limits are loose.
"""
from __future__ import annotations
import math
from build123d import Align, Box, Cylinder, Plane, Vector
from .rider import HOOD_GRIP_UP

CC = (Align.CENTER, Align.CENTER, Align.CENTER)


def _extent(shape, d: Vector, o: Vector):
    """(min, max) of the shape along direction d from point o."""
    pl = Plane(origin=o, z_dir=d.normalized())
    b = pl.to_local_coords(shape).bounding_box()
    return b.min.Z, b.max.Z


def _slab(o: Vector, d: Vector, t: float, size=300.0):
    return Plane(origin=o, z_dir=d.normalized()) * Box(size, size, t, align=CC)


def _volume(shape):
    return sum(s.volume for s in shape.solids()) if shape else 0.0


def through(frame, k, st_od, at: Vector, sign: int, half=45.0):
    """Volume (mm3) of frame material on the far side of the seat tube at a joint: sign +1 looks
    ahead of the tube (seat stays), -1 behind it (top tube)."""
    s = k.s.normalized()
    fwd = Vector(s.Z, 0, -s.X) * sign
    zone = Plane(origin=at, x_dir=fwd, z_dir=s) * Box(40, 60, 2 * half, align=(Align.MIN, Align.CENTER, Align.CENTER))
    zone = zone - Plane(origin=at, z_dir=s) * Cylinder(st_od / 2 + 0.2, 2 * half + 2, align=CC)
    return _volume(frame & zone)


def checks(A):
    k, p, out = A.skeleton, A.cfg.frame, []

    def rule(name, value, lo, hi, basis, unit="mm"):
        ok = (lo is None or value >= lo) and (hi is None or value <= hi)
        out.append({"rule": f"shape.{name}", "value": round(value, 2), "range": [lo, hi], "unit": unit, "pass": ok, "basis": basis})
    fr, fk = A["frame"].placed(), A["fork"].placed()
    s = k.s.normalized()
    ss = k.tt_seat - s * p.ss_below_tt
    # the top tube joins at the front only 60 mm up: look only at the stays' own height there
    rule("seatstay_through", through(fr, k, p.st_od, ss, +1, 22.0), None, 1.0,
         "シートステーの端がシートチューブの前側へ出ていない", "mm3")
    rule("toptube_through", through(fr, k, p.st_od, k.tt_seat, -1, 22.0), None, 1.0,
         "トップチューブの端がシートチューブの後ろ側へ出ていない", "mm3")
    u, o = k.u.normalized(), k.head_bottom
    front = lambda sh, z: _extent(sh & _slab(o + u * z, u, 1.0), k.n, o)[1]
    rule("crown_step", abs(front(fr, 1.0) - front(fk, -A.cfg.std.headset.lower_stack - 2.0)), None, 3.0,
         "ヘッドチューブ下端とフォーク肩の前面の段差（実車は面がつながる）")
    b = A.cfg.bar
    rule("bar_drop_radius", b.r_drop, 55.0, None, "下ハンドルの曲げ半径。小さいと角張った「コ」の字に見える")
    for nm in ("right", "left"):
        lv, bl = A[f"lever_{nm}"].placed(), A[f"brake_blade_{nm}"].placed()
        q, t = A.hand_points["hoods"][nm]
        L, B = lv.bounding_box(), bl.bounding_box()
        zc = lambda sh, z: (sh & _slab(Vector(0, 0, z), Vector(0, 0, 1), 1.0, 4000)).center().X
        lean = math.degrees(math.atan2(zc(bl, B.min.Z + 2) - zc(bl, B.max.Z - 8), B.max.Z - B.min.Z - 10))
        rule(f"blade_lean.{nm}", lean, -5.0, 20.0, "ブレーキレバーの傾き（鉛直から前へ）。実車はブラケット先端からほぼ真下に下がる", "deg")
        rule(f"blade_past_hood.{nm}", B.max.X - L.max.X, None, 15.0, "レバー先端がブラケット先端より前へ出る量")
        # hood's rear end, in the hood's own axes (t along it, up), against the tape's radius round the bar
        up = Vector(-t.Z, 0, t.X)
        axis = q - t * 25.0 - up * HOOD_GRIP_UP
        rear = lv & _slab(axis + t * (_extent(lv, t, axis)[0] + 1.0), t, 1.0)
        rule(f"hood_flush.{nm}", _extent(rear, up, axis)[1] - (b.grip_d / 2 + 2.2), None, 4.0,
             "ブラケット後端の上面とバーテープ上面の段差（実車は手のひらが乗るよう平らにつながる）")
    return out
