"""Integrated headset (purchased bearings + made spacer) and the top cap.

All parts are revolved about Z (the steering axis) in their own frame; the bottom face
of each part is its "seat" port and its top face its "top" port, so the stack is built
by mating top -> seat in order: crown race, lower bearing | head tube | upper bearing,
compression ring + top cover, spacers, stem, top cap.
"""
from __future__ import annotations
from build123d import Plane, Polyline, make_face, revolve, Axis, Location, Cylinder, Pos, Align
from .core import Component, Bom, Port

C3 = (Align.CENTER, Align.CENTER, Align.MIN)


def _ring(ro, ri, h, chamfer=0.0):
    """Revolved ring section in XZ (x = radius), optional 45 deg chamfer on the outer top."""
    c = min(chamfer, h * 0.6, (ro - ri) * 0.6)
    pts = [(ri, 0), (ro, 0)] + ([(ro, h - c), (ro - c, h)] if c > 0 else [(ro, h)]) + [(ri, h), (ri, 0)]
    return revolve(Plane.XZ * make_face(Polyline(*pts)), Axis.Z)


def _stacked(name, shape, h, bom, kind_seat, d_seat, color, kind_top=None, d_top=None):
    c = Component(name, shape, bom, color=color)
    c.ports = {"seat": Port(Location(), kind_seat, d_seat),
               "top": Port(Location((0, 0, h)), kind_top or kind_seat, d_top if d_top is not None else d_seat)}
    return c


def build(k, plug_d=24.2):
    hs = k.std.headset
    steel, black = (0.55, 0.57, 0.6), (0.1, 0.1, 0.11)
    out = []
    # lower: crown race (1.5") then the 52 mm bearing, its outer race in the head-tube seat
    out.append(_stacked("crown_race", _ring(hs.lower_bearing_id / 2 + 2, hs.steerer_lower_d / 2, hs.lower_stack)
                        + _ring(hs.lower_bearing_id / 2, hs.steerer_lower_d / 2, hs.lower_stack + 4.5),
                        hs.lower_stack, Bom("", "クラウンレース 1.5\"", False, "SUS", standard="IS52/40", density_g_cm3=7.8),
                        "IS52_seat", hs.lower_bearing_od, steel))
    out.append(_stacked("lower_bearing", _ring(hs.lower_bearing_od / 2, hs.lower_bearing_id / 2, hs.lower_bearing_h, 2.5),
                        hs.lower_bearing_h, Bom("", "下ベアリング 52x40x7 45x45°", False, "SUJ2",
                                                 standard="IS52/40 ACB", density_g_cm3=7.8),
                        "IS52_seat", hs.lower_bearing_od, steel))
    out.append(_stacked("upper_bearing", _ring(hs.upper_bearing_od / 2, hs.upper_bearing_id / 2, hs.upper_bearing_h, 2.5),
                        hs.upper_bearing_h, Bom("", "上ベアリング 41.8x30.15x8 45x45°", False, "SUJ2",
                                                 standard="IS42/28.6 ACB", density_g_cm3=7.8),
                        "IS42_seat", hs.upper_bearing_od, steel, "IS42_top", hs.upper_bearing_od))
    # top cover + compression ring, as one purchased part above the upper bearing
    cov_h = hs.top_cover_h
    cover = _ring(25.0, hs.steerer_upper_d / 2, cov_h, 4.0)
    ring = _ring(hs.upper_bearing_id / 2, hs.steerer_upper_d / 2, 6.0)          # centres the steerer in the bearing
    cover = cover + Pos(0, 0, -6) * ring
    out.append(_stacked("top_cover", cover, cov_h, Bom("", "トップカバー＋コンプレッションリング", False, "A6061",
                                                      standard="IS42/28.6", density_g_cm3=2.7),
                        "IS42_top", hs.upper_bearing_od, black, "spacer_28.6", hs.steerer_upper_d))
    sp = k.g.spacer_stack
    if sp > 0:
        out.append(_stacked("spacer", _ring(17.5, hs.steerer_upper_d / 2, sp), sp,
                            Bom("AC-2301", f"ヘッドスペーサー {sp:g} mm", True, "A6061-T6", "旋削＋アルマイト",
                                density_g_cm3=2.7),
                            "spacer_28.6", hs.steerer_upper_d, black))
    # top cap with M6 bolt on top of the stem, with its expander plug inside the steerer
    cap = _ring(17.0, 3.2, 5.0, 2.0) + Pos(0, 0, 5) * Cylinder(5.0, 3.5, align=C3) + Pos(0, 0, -30) * Cylinder(3.0, 36, align=C3)
    cap = cap + Pos(0, 0, -45) * Cylinder(plug_d / 2, 36, align=C3)          # expander, clamped to the steerer bore
    out.append(_stacked("top_cap", cap, 8.5, Bom("", "トップキャップ＋M6ボルト＋エキスパンダー", False, "A6061",
                                                 standard="1-1/8\"", density_g_cm3=2.7),
                        "steerer_cap", hs.steerer_upper_d, black))
    return out
