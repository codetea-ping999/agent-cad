"""Ergonomic verification on the *built* bike, and a rider mannequin for renders.

The rider is posed on the assembly's actual contact points -- the saddle where it was
placed, the hood grips on the levers as built, the pedals on the cranks -- and the joint
angles are solved through a full crank revolution. Every rule reports value, range and
basis (see rider.py for the sources).
"""
from __future__ import annotations
import math
from build123d import Cylinder, Sphere, Plane, Vector, Location, Box, Align
from .core import Component, Bom
from .rider import (Rider, FitTargets, SIT_LOCAL, hip_xy, solve_torso, arm_ik, leg_cycle, kops_offset,
                    _ang, _v, pedal_xy, ankle_xy, knee_ik)
from .drivetrain import ring_z


def contact_points(A):
    sad = A["saddle"].loc
    sit = (sad * Location((SIT_LOCAL[0], 0, SIT_LOCAL[1]))).position
    hp = A.hood_points
    hood = ((hp["right"].X + hp["left"].X) / 2, (hp["right"].Z + hp["left"].Z) / 2)
    d = A.skeleton.std.drive
    return {"sit": (sit.X, sit.Z), "hood": hood, "crank": d.crank_l,
            "pedal_y": ring_z(d, 0) + 5.0 + 14.0 + 30.0, "hood_y": abs(hp["right"].Y)}


def posture(A, r: Rider, t: FitTargets):
    """Torso from the built hood position with the elbow at its target flexion, then the leg
    cycle. The pelvis tilt depends on the torso, so iterate."""
    cp = contact_points(A)
    torso = t.torso
    for _ in range(4):
        hip = hip_xy(r, cp["sit"], torso)
        torso, sh = solve_torso(r, hip, cp["hood"], t.elbow)
    hip = hip_xy(r, cp["sit"], torso)
    elbow = arm_ik(r, sh, cp["hood"], t.elbow)
    shoulder_ang = _ang(_v(sh, hip), _v(sh, elbow))
    cyc = leg_cycle(r, t, cp["sit"], cp["crank"], torso, 2.0)
    hip_ang = min(_ang(_v(hip, c["knee"]), _v(hip, sh)) for c in cyc)
    return {"contact": cp, "torso_deg": torso, "hip": hip, "shoulder": sh, "elbow": elbow,
            "shoulder_deg": shoulder_ang, "knee_bdc_deg": min(c["knee_flex"] for c in cyc),
            "knee_tdc_deg": max(c["knee_flex"] for c in cyc), "hip_min_deg": hip_ang,
            "kops_mm": kops_offset(r, t, cp["sit"], cp["crank"], torso),
            "legs_reach": all(c["reach_ok"] for c in cyc)}


def _rule(key, value, rng, basis, warn_only=False, unit="deg"):
    lo, hi = rng
    ok = (lo is None or value >= lo) and (hi is None or value <= hi)
    return {"rule": f"ergo.{key}", "value": round(value, 1), "unit": unit, "range": [lo, hi],
            "pass": True if warn_only else ok, "warn": (not ok) if warn_only else False, "basis": basis}


def checks(A, r: Rider, t: FitTargets = FitTargets()):
    p = posture(A, r, t)
    k = A.skeleton
    out = [
        _rule("knee_bdc", p["knee_bdc_deg"], t.knee_range,
              "下死点の膝屈曲 25–35°（Holmes 1994 ほか。Holliday & Swart 2021 で唯一の科学的根拠ありとされる基準）"),
        _rule("kops", p["kops_mm"], t.kops_range,
              "クランク水平時、膝前面とペダル軸の前後差（KOPS。検証された基準ではないため ±20 mm の目安）",
              unit="mm"),
        _rule("torso", p["torso_deg"], t.torso_range, "ブラケット把持時の体幹前傾 40–50°（フィットネス、Pruitt & Matheny 2006）"),
        _rule("shoulder", p["shoulder_deg"], t.shoulder_range, "体幹と上腕のなす角（推奨範囲の定説なし。Holliday 2021 実測 99–129°）"),
        _rule("hip_tdc", p["hip_min_deg"], (t.hip_min, None), "上死点の股関節角（体幹–大腿）の最小値。小さすぎると腹部圧迫・骨盤後傾"),
        {"rule": "ergo.leg_reach", "value": p["legs_reach"], "pass": p["legs_reach"],
         "basis": "全クランク角で脚が届く（膝が伸び切らない）"},
    ]
    # standover: top-tube top at mid length, shoes on
    tt_mid = (k.tt_head + k.tt_seat) * 0.5
    bb_h = k.wheel_r - k.g.bb_drop
    so = r.crotch_h + t.shoe_sole - (tt_mid.Z + A.cfg.frame.tt_od / 2 + bb_h)
    out.append(_rule("standover", so, (t.standover_min, None), "股下（靴含む）とトップチューブ中央上面の差", unit="mm"))
    toe = k.toe_overlap(r.ball_to_toe)
    out.append(_rule("toe_overlap", toe, (None, 0.0), "つま先（母趾球+0.27×足長+15）と前タイヤの重なり。>0 は大きく切ると当たり得る",
                     warn_only=True, unit="mm"))
    bw = A.cfg.bar.width
    out.append(_rule("bar_width", bw - r.shoulder_w, (-30.0, 30.0), "ハンドル幅（芯々）− 肩峰幅", unit="mm"))
    lr = min(v["reach_mm"] for v in A.levers.values())
    out.append(_rule("lever_span", lr + 11.9 + 14.0, (None, t.lever_reach_k * r.hand_len),
                     f"下ハンドル握りでの指の届き：バー後面からブレーキレバー前面まで ≤ {t.lever_reach_k}×手長"
                     "（AIST 手の寸法DB）", unit="mm"))
    out.append(_rule("lever_finger_gap", lr - 11.9, (15.0, None),
                     "ブラケット握りで指が入る、バー表面とレバーの隙間 ≥ 15 mm", unit="mm"))
    out.append(_rule("saddle_rail", A.seatpost.get("rail_offset", 0.0), (-20.0, 20.0),
                     "サドルのレール上の前後位置（中央から）", unit="mm"))
    cp = p["contact"]
    sp = math.hypot(cp["sit"][0], cp["sit"][1]) + cp["crank"]
    out.append(_rule("saddle_height_pct_leg", 100 * sp / r.trochanter_h, (93.9, 103.3),
                     "サドル–ペダル（下死点）距離 / 転子高（Holliday 2021 実測 97.1±2.2%、範囲 93.9–103.3）",
                     unit="%"))
    return {"rules": out, "posture": {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in p.items()
                                      if k_ in ("torso_deg", "shoulder_deg", "knee_bdc_deg", "knee_tdc_deg",
                                                "hip_min_deg", "kops_mm")},
            "pass": all(o["pass"] for o in out)}


# ------------------------------------------------------------------------------ mannequin
SKIN = (0.86, 0.72, 0.62)
KIT = (0.16, 0.32, 0.55)


def _limb(a: Vector, b: Vector, r1: float, r2: float = None):
    r2 = r2 or r1
    d = b - a
    L = d.length
    seg = Plane(origin=a, z_dir=d.normalized()) * Cylinder(max(r1, r2), L, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return seg + Location(a) * Sphere(r1) + Location(b) * Sphere(r2)


def mannequin(A, r: Rider, t: FitTargets = FitTargets(), crank_deg=None):
    """Simple rider of capsules posed on the built bike (for renders and a separate STEP)."""
    p = posture(A, r, t)
    cp = p["contact"]
    crank_deg = A.cfg.drive.crank_deg if crank_deg is None else crank_deg
    hipw = 0.052 * r.stature
    shw = r.shoulder_w / 2 - 20.0
    hip, sh = p["hip"], p["shoulder"]
    parts = []

    def add(name, shape, col):
        c = Component(f"rider_{name}", shape, Bom("", "ライダー（参考）", False, mass_g=0.0), {}, col, group="rider")
        parts.append(c)

    for side, th in ((1, crank_deg), (-1, crank_deg + 180.0)):
        ped = pedal_xy(cp["crank"], th)
        an = ankle_xy(r, t, ped, th)
        kn = knee_ik(hip, an, r.thigh, r.shank)
        yh, yp = side * hipw, side * (cp["pedal_y"] - 8.0)
        H = Vector(hip[0], yh, hip[1])
        K = Vector(kn[0], (yh + yp) / 2, kn[1])
        An = Vector(an[0], yp, an[1])
        fa = math.radians(10.0 + 8.0 * math.sin(math.radians(th)))
        fwd = Vector(math.cos(fa), 0, -math.sin(fa))
        ball = Vector(ped[0], yp, ped[1]) + Vector(math.sin(fa), 0, math.cos(fa)) * t.stack_sole
        toe = ball + fwd * r.ball_to_toe
        heel = ball - fwd * (0.73 * r.foot)
        nm = "r" if side > 0 else "l"
        add(f"thigh_{nm}", _limb(H, K, 0.035 * r.stature, 0.028 * r.stature), KIT)
        add(f"shank_{nm}", _limb(K, An, 0.025 * r.stature, 0.018 * r.stature), SKIN)
        add(f"foot_{nm}", _limb(heel + Vector(0, 0, 25), toe + Vector(0, 0, 12), 0.016 * r.stature, 0.012 * r.stature),
            (0.1, 0.1, 0.1))
        add(f"ankle_{nm}", _limb(An, heel + Vector(0, 0, 25), 0.016 * r.stature), (0.1, 0.1, 0.1))
        # arm
        S = Vector(sh[0], side * shw, sh[1])
        G = Vector(cp["hood"][0], side * cp["hood_y"], cp["hood"][1])
        el = arm_ik(r, sh, cp["hood"], t.elbow)
        E = Vector(el[0], side * (shw + cp["hood_y"]) / 2, el[1])
        add(f"upperarm_{nm}", _limb(S, E, 0.022 * r.stature, 0.018 * r.stature), KIT)
        add(f"forearm_{nm}", _limb(E, G, 0.017 * r.stature, 0.014 * r.stature), SKIN)
    # torso: box from hip centre to shoulder centre
    Hc, Sc = Vector(hip[0], 0, hip[1]), Vector(sh[0], 0, sh[1])
    d = Sc - Hc
    tor = Plane(origin=Hc, x_dir=Vector(-d.Z, 0, d.X).normalized(), z_dir=d.normalized()) * \
        Box(0.12 * r.stature, 2 * shw, d.length, align=(Align.CENTER, Align.CENTER, Align.MIN))
    add("torso", tor + Location(Hc) * Sphere(0.06 * r.stature), KIT)
    head_c = Sc + d.normalized() * (0.09 * r.stature) + Vector(0.03 * r.stature, 0, 0.02 * r.stature)
    add("neck", _limb(Sc, head_c, 0.03 * r.stature), SKIN)
    add("head", Location(head_c) * Sphere(0.06 * r.stature), (0.9, 0.9, 0.92))
    return parts, p
