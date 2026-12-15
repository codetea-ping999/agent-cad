"""Loads on the rider and the bike from the posture: hand load, braking pitch-over, sight line.

Three checks prompted by aero-position coaching (GCN Japan, "初めてエアロフォームに挑戦する時の
コツと注意点"): don't lean on your hands, mind the rear wheel unloading under hard braking,
and watch that the helmet / eyewear rim doesn't block the view when the head is low.

Body segment masses and centre-of-mass positions: de Leva 1996 (J Biomech 29:1223,
adjustments to Zatsiorsky-Seluyanov), per sex, placed on the posture's joints
(posture.solve). Fractions of body mass and CoM position from the proximal joint:

    head+neck  6.94 / 6.68 %   at the head centre (posture joint head_c)
    trunk     43.46 / 42.57 %  C7 -> hip-joint centre, 0.45 / 0.50 along it (approx.)
    upper arm  2.71 / 2.55 %   0.577 from the shoulder
    forearm    1.62 / 1.38 %   0.457 from the elbow
    hand       0.61 / 0.56 %   at the grip
    thigh     14.16 / 14.78 %  0.410 / 0.361 from the hip
    shank      4.33 / 4.81 %   0.446 / 0.442 from the knee
    foot       1.37 / 1.29 %   0.44 heel -> toe

Coordinates as posture.py: X forward, Z up, origin at the BB centre.
"""
from __future__ import annotations
import math
from build123d import Vector

G = 9.81
SEG = {  # name: (male %, female %, proximal, distal, CoM fraction male, female)
    "head":     (6.94, 6.68, "head_c", "head_c", 0.0, 0.0),
    "trunk":    (43.46, 42.57, "c7", "hip_c", 0.45, 0.50),
    "upperarm": (2.71, 2.55, "shoulder", "elbow", 0.577, 0.575),
    "forearm":  (1.62, 1.38, "elbow", "wrist", 0.457, 0.456),
    "hand":     (0.61, 0.56, "grip", "grip", 0.0, 0.0),
    "thigh":    (14.16, 14.78, "hip", "knee", 0.410, 0.361),
    "shank":    (4.33, 4.81, "knee", "ankle", 0.446, 0.442),
    "foot":     (1.37, 1.29, "heel", "toe", 0.44, 0.44),
}
UPPER = ("head", "trunk", "upperarm", "forearm", "hand")      # carried by saddle + hands
PAIRED = ("upperarm", "forearm", "hand", "thigh", "shank", "foot")


def segments(pose, r):
    """[(name, mass kg, CoM Vector)] of the rider in this pose."""
    J = pose.joints
    fem = r.sex == "female"
    out = []
    for nm, (pm, pf, a, b, km, kf) in SEG.items():
        frac = (pf if fem else pm) / 100.0
        k = kf if fem else km
        for side in (("right", "left") if nm in PAIRED else ("",)):
            ja = J[f"{a}_{side}" if side else a]
            jb = J[f"{b}_{side}" if side else b]
            out.append((f"{nm}_{side}" if side else nm, frac * r.mass_kg, ja + (jb - ja) * k))
    return out


def _com(segs):
    m = sum(s[1] for s in segs)
    c = Vector(0, 0, 0)
    for _, mi, ci in segs:
        c += ci * (mi / m)
    return m, c


# ------------------------------------------------------------------------------ 1. hands
def hand_load(pose, r):
    """Share of body weight on the hands when the rider rests on the bar.

    The head, trunk and arms are one rigid body hinged at the hip joints (the pelvis rests
    on the saddle; the legs hang on the pedals and the saddle). With no hip-extensor/core
    torque the hands take  F = W_ub (x_cg - x_hip) / (x_grip - x_hip)  -- the load when
    the rider "leans on the hands" (upper bound). Holding the trunk with the core instead
    needs a hip-extension torque  M = W_ub (x_cg - x_hip),  which is the other side of the
    same number: the further the upper body's CoM sits ahead of the hips, the more either
    the hands or the core must carry."""
    J = pose.joints
    segs = [s for s in segments(pose, r) if s[0].split("_")[0] in UPPER]
    m_ub, c = _com(segs)
    xh = J["hip_c"].X
    xg = (J["grip_right"].X + J["grip_left"].X) / 2
    arm = c.X - xh
    F = m_ub * G * arm / (xg - xh)
    return {"upper_body_kg": round(m_ub, 1), "upper_cg_ahead_of_hip_mm": round(arm, 1),
            "grip_ahead_of_hip_mm": round(xg - xh, 1),
            "hands_pct_bw": round(100 * F / (r.mass_kg * G), 1), "hands_N": round(F, 0),
            "hip_torque_Nm": round(m_ub * G * arm / 1000.0, 1)}


# ------------------------------------------------------------------------------ 2. braking
def system_com(A, pose, r):
    """Bike (every component, placed) + rider (segments) centre of mass."""
    m_b, mx, mz = 0.0, 0.0, 0.0
    for comp in A.components:
        m = comp.mass_g() / 1000.0
        if m <= 0:
            continue
        sh = comp.placed()
        try:
            c = sh.center()
        except Exception:                          # noqa: BLE001 -- fall back to the box centre
            c = sh.bounding_box().center()
        m_b += m
        mx += m * c.X
        mz += m * c.Z
    m_r, c_r = _com(segments(pose, r))
    m = m_b + m_r
    return {"bike_kg": round(m_b, 2), "rider_kg": round(m_r, 1), "total_kg": round(m, 1),
            "x": (mx + m_r * c_r.X) / m, "z": (mz + m_r * c_r.Z) / m}


def braking(A, pose, r, decel_g=0.5, mu=0.8):
    """Front-brake weight transfer on level ground, rider braced (rigid).

    Rear wheel load  N_r = W [(x_f - x_cg) - (a/g) h] / L ; it reaches zero (the rear lifts,
    the bike pitches over the front wheel) at  a/g = (x_f - x_cg) / h.  A road tyre on dry
    asphalt grips to about mu = 0.8 (assumed), so when the lift-off deceleration is below
    mu*g, pitch-over, not front-tyre grip, limits braking."""
    k = A.skeleton
    s = system_com(A, pose, r)
    z_g = k.front_axle.Z - k.wheel_r                 # ground under the contact patches
    xf, xr = k.front_axle.X, k.rear_axle.X
    L = xf - xr
    h = s["z"] - z_g
    a_lift = (xf - s["x"]) / h
    rear_static = (xf - s["x"]) / L
    rear_at = max(0.0, ((xf - s["x"]) - decel_g * h) / L)
    ub = hand_load(pose, r)["upper_body_kg"]
    return {"total_kg": s["total_kg"], "cg_behind_front_mm": round(xf - s["x"], 1), "cg_height_mm": round(h, 1),
            "wheelbase_mm": round(L, 1), "rear_static_pct": round(100 * rear_static, 1),
            "rear_pct_at": {"decel_g": decel_g, "pct": round(100 * rear_at, 1)},
            "lift_decel_g": round(a_lift, 3), "limited_by": "pitch-over" if a_lift < mu else "tyre grip",
            "upper_body_inertia_N_at": round(ub * decel_g * G, 0)}


# ------------------------------------------------------------------------------ 3. sight line
# Upper edges of the view, deg above the Frankfurt plane as seen from the eye. ASSUMED
# typical values (to be measured on the actual helmet / eyewear): helmet brow edge 25,
# sport eyewear upper rim 20. EN 1078 sets a field-of-vision requirement for cycle
# helmets; the clause's angles were not checked here.
HELMET_BROW_UP = 25.0
EYEWEAR_RIM_UP = 20.0
LOOK_AHEAD_MM = 10000.0      # road point to watch, besides the horizon (traffic, signals)


def sight(A, pose, rims=None):
    """Up-gaze the eye needs (above the Frankfurt plane) to see the horizon and the road
    10 m ahead, against the helmet brow and the eyewear rim; and the neck extension that
    keeps the horizon below the eyewear rim."""
    rims = rims or {"helmet": HELMET_BROW_UP, "eyewear": EYEWEAR_RIM_UP}
    k = A.skeleton
    eye_h = pose.joints["eye"].Z - (k.front_axle.Z - k.wheel_r)
    pitch = pose.angles["head_pitch_deg"]           # head tipped forward of upright (neck at its limit)
    targets = {"horizon": 0.0, "road_10m": -math.degrees(math.atan2(eye_h, LOOK_AHEAD_MM))}
    need = {t: e + pitch for t, e in targets.items()}
    lo = min(rims.values())
    return {"eye_height_mm": round(eye_h, 0), "head_pitch_deg": round(pitch, 1),
            "upgaze_need_deg": {t: round(v, 1) for t, v in need.items()},
            "rims_deg": rims,
            "margin_deg": {f"{t}_vs_{rn}": round(rv - v, 1) for t, v in need.items() for rn, rv in rims.items()},
            "neck_ext_for_horizon_deg": round(max(0.0, pose.angles["neck_ext_need_deg"] - lo), 1)}


# ------------------------------------------------------------------------------ rules
def rules(A, r, poses):
    """Rules for the checks report (all warnings: the inputs are estimates)."""
    from .ergonomics import _rule
    out, rep = [], {"hands": {}, "braking": {}, "sight": {}}
    for nm, p in poses.items():
        rep["hands"][nm] = hand_load(p, r)
    for nm in ("hoods", "drops"):
        rep["braking"][nm] = braking(A, poses[nm], r)
    for nm in ("hoods", "aero"):
        rep["sight"][nm] = sight(A, poses[nm])
    h = rep["hands"]["hoods"]
    out.append(_rule("hoods.hand_load", h["hands_pct_bw"], (None, 30.0),
                     "ブラケットで腕に体を預けたときの手の荷重（体重比、体幹を体幹筋で支えない上限）。"
                     "上体重心が股関節より前にあるほど大きい。30% は目安", unit="%", warn_only=True))
    b = rep["braking"]["hoods"]
    out.append(_rule("braking.lift_decel", b["lift_decel_g"], (0.5, None),
                     "前ブレーキで後輪が浮き始める減速度（ブラケット、体を固めた場合）≥ 0.5 g を目安", unit="g",
                     warn_only=True))
    for nm in ("hoods", "aero"):
        s = rep["sight"][nm]
        out.append(_rule(f"{nm}.sight_horizon", s["margin_deg"]["horizon_vs_eyewear"], (0.0, None),
                         f"地平線を見る視線とアイウェア上縁（仮定 {EYEWEAR_RIM_UP:g}°）の余裕。"
                         "首が可動域の限界で頭が前に傾くと視線を上げる必要が出る", warn_only=True))
    return out, rep
