"""Ergonomic verification on the *built* bike, and the anatomical rider for renders.

The rider is posed on the assembly's actual contact points -- the saddle where it was
placed, the hood grips on the levers as built, the pedals on the cranks -- and the joint
angles are solved through a full crank revolution. Every rule reports value, range and
basis (see rider.py for the sources).
"""
from __future__ import annotations
import math
from build123d import Location
from .rider import Rider, FitTargets, LEVELS, SIT_LOCAL, hip_xy, solve_torso, arm_ik, leg_cycle, kops_offset, _ang, _v
from . import posture as posture3d
from .drivetrain import crank_faces, PEDAL_STANCE
from .fittings import BLADE_T


def contact_points(A):
    sad = A["saddle"].loc
    sit = (sad * Location((SIT_LOCAL[0], 0, SIT_LOCAL[1]))).position
    hp = A.hood_points
    hood = ((hp["right"].X + hp["left"].X) / 2, (hp["right"].Z + hp["left"].Z) / 2)
    d = A.skeleton.std.drive
    return {"sit": (sit.X, sit.Z), "hood": hood, "crank": d.crank_l,
            "pedal_y": crank_faces(d)[1] + PEDAL_STANCE, "hood_y": abs(hp["right"].Y)}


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
        _rule("torso", p["torso_deg"], t.torso_range,
              f"ブラケット把持時の体幹前傾 {t.torso_range[0]:g}–{t.torso_range[1]:g}°（{LEVELS[t.level]['label']}。"
              "Pruitt & Matheny 2006：フィットネス 40–50°、レーシング 30–45°）"),
        _rule("shoulder", p["shoulder_deg"], t.shoulder_range, "腰・肩・肘のなす角（Retül の Shoulder Angle to Elbow。推奨 60–70°、Scoz 2021）"),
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
    out.append(_rule("lever_span", lr + 11.9 + BLADE_T, (None, t.lever_reach_k * r.hand_len),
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
    # every riding posture (tops / hoods / drops / aero): range of motion and comfort, in 3D
    prules, poses = posture3d.rules(A, r, t)
    out += prules
    # loads from the postures: hands, braking pitch-over, sight line under the helmet/eyewear
    from . import loads
    lrules, lrep = loads.rules(A, r, poses)
    out += lrules
    return {"rules": out, "posture": {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in p.items()
                                      if k_ in ("torso_deg", "shoulder_deg", "knee_bdc_deg", "knee_tdc_deg",
                                                "hip_min_deg", "kops_mm")},
            "postures": {nm: {k_: round(v, 1) for k_, v in ps.angles.items()} for nm, ps in poses.items()},
            "loads": lrep,
            "pass": all(o["pass"] for o in out)}


# ------------------------------------------------------------------------------ anatomical rider
def rider(A, r: Rider, t: FitTargets = FitTargets(), name: str = "hoods", layers=None, crank_deg=None):
    """The anatomical rider (skeleton / muscle / skin layers) in posture `name`
    (tops, hoods, drops, aero) on the built bike: (components, Pose)."""
    from . import anatomy
    pose = posture3d.solve(A, r, t, name, crank_deg)
    return anatomy.components(pose, r, layers or anatomy.LAYERS), pose
