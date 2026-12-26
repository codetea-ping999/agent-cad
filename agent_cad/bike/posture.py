"""Riding postures in 3D: the rider's joints on the built bike for each hand position.

A road rider changes posture all the time; the frame is fitted on the hoods (the design
posture) but must also work on the tops, in the drops and in the low "aero hoods" tuck
(hands on the hoods, forearms level). Each posture is solved on the assembly's actual
contact points -- saddle, pedals, and the hand positions recorded on the built bar
(``A.hand_points``) -- with the same link model as rider.py, extended to 3D:

* torso: the shoulder joint is where the trunk (hip -> shoulder joint, length r.torso)
  meets the arm's reach to the grip at the posture's elbow flexion. The hands are wider or
  narrower than the shoulders, so the sagittal reach is sqrt(D^2 - dy^2). The pelvis rolls
  forward with the trunk (half the trunk lean), which moves the hip joints; iterated.
* limbs: two-link IK with a pole vector (knee forward and slightly out, elbow out and down).
* neck: the head is held so the line of sight reaches the road ahead (gaze 15 deg below the
  horizon, eyes 15 deg below the Frankfurt plane: ISO 9241-5 normal line of sight), the
  upper thoracic spine gives up to 10 deg of extension, the cervical spine the rest.

Joint limits are the Japanese reference ranges of motion (日本整形外科学会・日本リハビリテー
ション医学会「関節可動域表示ならびに測定法」): hip flexion 125, knee flexion 130, elbow
flexion 145, cervical extension 50 deg. Coordinates: X forward, Z up, +Y = rider's LEFT
(right-hand drive after assembly._to_right_hand_drive), origin at the BB centre.
"""
from __future__ import annotations
import functools
import math
from dataclasses import dataclass, field
from build123d import Vector, Location
from .rider import Rider, FitTargets, SIT_LOCAL, PELVIS_K, hip_xy, arm_reach, pedal_xy, ankle_xy, foot_angle
from .drivetrain import crank_faces, PEDAL_STANCE

# posture name -> hand position on the bar, elbow flexion, torso range (deg above horizontal)
POSTURES = {
    "tops":  dict(hands="tops",  elbow=15.0, torso_rel=(3.0, 15.0), label="上ハンドル（トップ）",
                  basis="上体を起こした巡航・登坂"),
    "hoods": dict(hands="hoods", elbow=25.0, torso_rel=(0.0, 0.0), label="ブラケット（設計姿勢）",
                  basis="設計姿勢。肘 20–30°（Burt 2014）"),
    "drops": dict(hands="drops", elbow=30.0, torso_rel=(-12.0, -3.0), label="下ハンドル（ドロップ）",
                  basis="下り・スプリント。ブラケットより 8–10° 低い（PLOS ONE 2020, 15:e0237768）"),
    "aero":  dict(hands="hoods", elbow=90.0, torso_rel=(-25.0, -12.0), label="エアロ（ブラケットで前腕水平）",
                  basis="前腕を水平にした低い巡航姿勢（目安）"),
}


def torso_range(name, t):
    lo, hi = t.torso_range
    a, b = POSTURES[name]["torso_rel"]
    return (lo + a, hi + b)


ROM = {"hip_flex": 125.0, "knee_flex": 130.0, "elbow_flex": 145.0, "neck_ext": 50.0,
       "trunk_flex": 45.0}            # JOA/JARM reference ROM (trunk = 胸腰部屈曲)
GAZE_DOWN = 15.0          # line of sight below the horizon (road ~5 m ahead from eye height ~1.3 m)
EYE_DOWN = 15.0           # normal line of sight below the Frankfurt plane (ISO 9241-5)
# Spine in the sagittal plane, standing (Muyor et al. 2011 JSSM 10:355, 120 cyclists, and
# 2022 Sensors 22:9346): lumbar lordosis -27, thoracic kyphosis 38 deg. On the bike the
# lumbar spine flexes (to +15 in Muyor 2022) and the thoracic curve flattens slightly
# (-2 to -13 deg, more with lower hands); the pelvis tilts forward (PELVIS_K of the lean).
LORDOSIS, KYPHOSIS = -27.0, 38.0
THORACIC_FLATTEN = 0.10              # thoracic curve change per degree of trunk flexion (negative)
PROTRACTION = 45.0                   # scapular protraction when reaching to the bar, mm
S1_DIR0 = 10.0                       # standing L5/S1 direction, deg forward of vertical


def shoulder_half(r: Rider):
    """Shoulder-joint (glenohumeral) centre from the mid plane: ~30 mm medial of the acromion."""
    return r.shoulder_w / 2 - 30.0


def hip_half(r: Rider):
    """Hip-joint centre from the mid plane (inter-HJC ~ 0.104 x stature)."""
    return 0.052 * r.stature


def ik3(a: Vector, c: Vector, l1: float, l2: float, pole: Vector) -> Vector:
    """Middle joint of a two-link chain a -> b -> c, bending toward `pole`."""
    d = c - a
    L = min(d.length, l1 + l2 - 1e-6)
    u = d.normalized()
    along = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - along * along, 0.0))
    n = pole - u * pole.dot(u)
    n = n.normalized() if n.length > 1e-9 else Vector(0, 0, -1)
    return a + u * along + n * h


def angle(u: Vector, v: Vector) -> float:
    c = u.dot(v) / (u.length * v.length)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def contact(A):
    sad = A["saddle"].loc
    sit = (sad * Location((SIT_LOCAL[0], 0, SIT_LOCAL[1]))).position
    d = A.skeleton.std.drive
    return {"sit": (sit.X, sit.Z), "crank": d.crank_l, "pedal_y": crank_faces(d)[1] + PEDAL_STANCE}


@dataclass
class Pose:
    name: str
    joints: dict                       # name -> Vector (world, bike frame)
    frames: dict                       # pelvis / torso / head: (origin, x_fwd, y_left, z_up)
    angles: dict = field(default_factory=dict)
    crank_deg: float = 0.0
    spine: list = field(default_factory=list)   # vertebral body centres L5 .. T1, C7 .. C1


def _frame(origin: Vector, z: Vector, fwd_hint: Vector = Vector(1, 0, 0)):
    z = z.normalized()
    x = (fwd_hint - z * fwd_hint.dot(z)).normalized()
    y = z.cross(x)
    return (origin, x, y, z)


def _rot_sagittal(v: Vector, deg: float) -> Vector:
    """Rotate v about +Y by deg (positive = pitch the top backward, i.e. extension)."""
    a = math.radians(deg)
    return Vector(v.X * math.cos(a) - v.Z * math.sin(a), v.Y, v.X * math.sin(a) + v.Z * math.cos(a))


def _arc(p0, phi0, length, dphi, n):
    """Points along a sagittal arc of constant curvature: start p0 (x, z), direction phi0
    (deg forward of vertical), turning dphi over `length`; returns n+1 points and end phi."""
    pts, (x, z), phi = [p0], p0, phi0
    ds = length / (n * 8)
    for i in range(n * 8):
        ph = math.radians(phi + dphi * (i + 0.5) / (n * 8))
        x, z = x + ds * math.sin(ph), z + ds * math.cos(ph)
        if (i + 1) % 8 == 0:
            pts.append((x, z))
    return pts, phi0 + dphi


def spine(r: Rider, hip, flex, pelvis_rot):
    """Vertebral body centres S1 .. T1 for trunk flexion `flex` (deg, 0 = standing) with the
    pelvis rotated `pelvis_rot` forward: (points, lumbar curve, thoracic curve, T1 direction)."""
    k = r.stature / 1695.0
    pr = math.radians(pelvis_rot)
    s1_local = (-38.0 * k, 78.0 * k)                    # S1 body from the hip-joint centre, pelvis frame
    s1 = (hip[0] + s1_local[0] * math.cos(pr) + s1_local[1] * math.sin(pr),
          hip[1] - s1_local[0] * math.sin(pr) + s1_local[1] * math.cos(pr))
    th_curve = KYPHOSIS - THORACIC_FLATTEN * flex
    lum_curve = LORDOSIS + (flex - pelvis_rot) + THORACIC_FLATTEN * flex
    lum, phi = _arc(s1, S1_DIR0 + pelvis_rot, 0.105 * r.stature * _SPINE_SCALE(r), lum_curve, 5)
    tho, phi_t1 = _arc(lum[-1], phi, 0.165 * r.stature * _SPINE_SCALE(r), th_curve, 12)
    return lum[1:] + tho[1:], lum_curve, th_curve, phi_t1


@functools.lru_cache(maxsize=64)
def _SPINE_SCALE(r):
    """Scale the spine so that standing, T1 is ~75 mm behind and 25 mm above the shoulder
    joint (T1 body vs glenohumeral centre, adult proportions)."""
    k = r.stature / 1695.0
    target = math.hypot(-75.0 * k, r.torso + 25.0 * k)
    lo, hi = 0.5, 1.5
    for _ in range(40):
        m = (lo + hi) / 2
        sc = m
        lum, phi = _arc((-38.0 * k, 78.0 * k), S1_DIR0, 0.105 * r.stature * sc, LORDOSIS, 5)
        tho, _ = _arc(lum[-1], phi, 0.165 * r.stature * sc, KYPHOSIS, 12)
        if math.hypot(*tho[-1]) < target:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def solve_spine(r: Rider, hip, torso_deg):
    """Trunk flexion that puts T1 where the thorax must be for the shoulder joints the arm
    solution found: T1 keeps its standing offset to the shoulder joints, turned with the
    trunk, less the scapular protraction of reaching forward (the shoulders slide ~45 mm
    forward round the rib cage; PROTRACTION)."""
    k = r.stature / 1695.0
    pts0, _, _, _ = spine(r, (0.0, 0.0), 0.0, 0.0)
    off = (pts0[-1][0], pts0[-1][1] - r.torso)                    # T1 - shoulder joint, standing
    th = math.radians(torso_deg)
    rot = math.radians(90.0 - torso_deg)                           # trunk turned forward
    o = (off[0] * math.cos(rot) + off[1] * math.sin(rot), -off[0] * math.sin(rot) + off[1] * math.cos(rot))
    prot = PROTRACTION * k * min(1.0, max(0.0, (90.0 - torso_deg) / 45.0))
    n = (math.sin(th), -math.cos(th))                              # trunk's anterior direction
    sh = (hip[0] + r.torso * math.cos(th), hip[1] + r.torso * math.sin(th))
    tgt = (sh[0] + o[0] - n[0] * prot, sh[1] + o[1] - n[1] * prot)
    want = math.degrees(math.atan2(tgt[1] - hip[1], tgt[0] - hip[0]))
    lo, hi = -20.0, 110.0
    for _ in range(50):
        f = (lo + hi) / 2
        pts, *_ = spine(r, hip, f, PELVIS_K * (90.0 - torso_deg))
        a = math.degrees(math.atan2(pts[-1][1] - hip[1], pts[-1][0] - hip[0]))
        if a > want:
            lo = f
        else:
            hi = f
    f = (lo + hi) / 2
    pts, lum, tho, phi_t1 = spine(r, hip, f, PELVIS_K * (90.0 - torso_deg))
    return {"pts": pts, "flex": f, "lumbar": lum, "thoracic": tho, "phi_t1": phi_t1,
            "spinal_flex": (lum - LORDOSIS) + (tho - KYPHOSIS)}


def _torso(r, sit, grip2, dy, elbow):
    """Shoulder (sagittal) from hip circle and arm-reach circle; pelvis tilt iterated."""
    D3 = arm_reach(r, elbow)
    D2 = math.sqrt(max(D3 * D3 - dy * dy, 1.0))
    torso = 45.0
    for _ in range(6):
        hip = hip_xy(r, sit, torso)
        dx, dz = grip2[0] - hip[0], grip2[1] - hip[1]
        L = math.hypot(dx, dz)
        a = (r.torso ** 2 - D2 ** 2 + L ** 2) / (2 * L)
        h = math.sqrt(max(r.torso ** 2 - a * a, 0.0))
        ux, uz = dx / L, dz / L
        nx, nz = -uz, ux
        if nz < 0:
            nx, nz = -nx, -nz
        sh = (hip[0] + a * ux + h * nx, hip[1] + a * uz + h * nz)
        torso = math.degrees(math.atan2(sh[1] - hip[1], sh[0] - hip[0]))
    return torso, hip_xy(r, sit, torso), sh


def solve(A, r: Rider, t: FitTargets = FitTargets(), name: str = "hoods", crank_deg: float = None,
          sit=None, hands=None) -> Pose:
    """sit: (x, z) override of the ischial contact point (standing: off the saddle, dancing.py);
    hands: override of the hand position ("tops" / "hoods" / "drops")."""
    P = dict(POSTURES[name])
    if hands:
        P["hands"] = hands
    cp = contact(A)
    if sit is not None:
        cp["sit"] = tuple(sit)
    crank_deg = A.cfg.drive.crank_deg if crank_deg is None else crank_deg
    hands = A.hand_points[P["hands"]]
    G = {"left": hands["left"][0], "right": hands["right"][0]}
    gy = (abs(G["left"].Y) + abs(G["right"].Y)) / 2
    grip2 = ((G["left"].X + G["right"].X) / 2, (G["left"].Z + G["right"].Z) / 2)
    shw = shoulder_half(r)
    torso, hip, sh = _torso(r, cp["sit"], grip2, abs(gy - shw), P["elbow"])
    tilt = PELVIS_K * (90.0 - torso)
    J = {}
    hipc = Vector(hip[0], 0, hip[1])
    shc = Vector(sh[0], 0, sh[1])
    sitv = Vector(cp["sit"][0], 0, cp["sit"][1])
    pel_z = Vector(math.sin(math.radians(tilt)), 0, math.cos(math.radians(tilt)))
    fr = {"pelvis": _frame(hipc, pel_z), "torso": _frame(hipc, shc - hipc, Vector(1, 0, -1))}
    J["sit"], J["hip_c"], J["shoulder_c"] = sitv, hipc, shc
    # ----------------------------------------------------------- legs (right = -Y, on the drive side)
    for nm, s, th in (("right", -1, crank_deg), ("left", 1, crank_deg + 180.0)):
        H = Vector(hip[0], s * hip_half(r), hip[1])
        ped = pedal_xy(cp["crank"], th)
        an = ankle_xy(r, t, ped, th)
        fy = s * (cp["pedal_y"] - 8.0)
        An = Vector(an[0], fy, an[1])
        K = ik3(H, An, r.thigh, r.shank, Vector(1, s * 0.12, 0))
        fa = math.radians(foot_angle(th))
        fwd = Vector(math.cos(fa), 0, -math.sin(fa))
        up = Vector(math.sin(fa), 0, math.cos(fa))
        ball = Vector(ped[0], fy, ped[1]) + up * t.stack_sole
        J.update({f"hip_{nm}": H, f"knee_{nm}": K, f"ankle_{nm}": An, f"ball_{nm}": ball,
                  f"toe_{nm}": ball + fwd * (0.27 * r.foot), f"heel_{nm}": ball - fwd * (0.73 * r.foot),
                  f"pedal_{nm}": Vector(ped[0], fy, ped[1]), f"foot_up_{nm}": up})
    # ----------------------------------------------------------- arms
    fore = r.forearm + r.grip
    for nm, s in (("right", -1), ("left", 1)):
        S = Vector(sh[0], s * shw, sh[1])
        Gp = G[nm]
        out = 0.15 if P["elbow"] >= 60 else 0.45
        E = ik3(S, Gp, r.upper_arm, fore, Vector(-0.25, s * out, -1.0))
        W = E + (Gp - E).normalized() * r.forearm
        J.update({f"shoulder_{nm}": S, f"elbow_{nm}": E, f"wrist_{nm}": W, f"grip_{nm}": Gp,
                  f"grip_tan_{nm}": hands[nm][1]})
    # ----------------------------------------------------------- spine, neck and head
    sp = solve_spine(r, hip, torso)
    k = r.stature / 1695.0
    vert = [Vector(x, 0, z) for x, z in sp["pts"]]                  # L5 .. T1
    J["t1"] = vert[-1]
    # neck: the cervical spine leaves T1 along the thoracic direction and extends so the head
    # is upright for the line of sight; beyond the JOA 50 deg the head tips forward (gaze lower)
    phi_t1_stand = S1_DIR0 + LORDOSIS + KYPHOSIS
    head_pitch = GAZE_DOWN - EYE_DOWN                               # 0: Frankfurt plane level
    need = sp["phi_t1"] - phi_t1_stand - head_pitch
    neck = min(max(need, 0.0), ROM["neck_ext"])
    phi_head = sp["phi_t1"] - (phi_t1_stand + neck)                 # head axis from vertical (+ = tipped forward)
    cerv, _ = _arc((J["t1"].X, J["t1"].Z), sp["phi_t1"], 0.064 * r.stature, phi_head - sp["phi_t1"], 7)
    cv = [Vector(x, 0, z) for x, z in cerv[1:]]                     # C7 .. C1
    J["c7"], J["occiput"] = cv[0], cv[-1] + Vector(math.sin(math.radians(phi_head)), 0,
                                                    math.cos(math.radians(phi_head))) * (12 * k)
    head_up = Vector(math.sin(math.radians(phi_head)), 0, math.cos(math.radians(phi_head)))
    fr["head"] = _frame(J["occiput"], head_up, Vector(1, 0, 0))
    hx = fr["head"][1]
    J["head_c"] = J["occiput"] + head_up * (0.046 * r.stature) + hx * (0.016 * r.stature)
    J["eye"] = J["occiput"] + head_up * (0.045 * r.stature) + hx * (0.058 * r.stature)
    # ----------------------------------------------------------- angles over a crank revolution
    pose = Pose(name, J, fr, crank_deg=crank_deg, spine=vert + cv)
    cyc = [solve_leg(r, t, cp, hip, th) for th in range(0, 360, 5)]
    knee_flex = [c["knee_flex"] for c in cyc]
    trunk = shc - hipc
    trunk_thigh = min(angle(trunk, c["knee"] - hipc) for c in cyc)
    hip_flex = max(180.0 - angle(pel_z, c["knee"] - hipc) for c in cyc)
    elbow = [180.0 - angle(J[f"shoulder_{n}"] - J[f"elbow_{n}"], J[f"grip_{n}"] - J[f"elbow_{n}"]) for n in ("right", "left")]
    shoulder = [angle(hipc - shc, J[f"elbow_{n}"] - J[f"shoulder_{n}"]) for n in ("right", "left")]
    forearm_slope = max(abs(math.degrees(math.asin((J[f"grip_{n}"].Z - J[f"elbow_{n}"].Z) /
                                                    (J[f"grip_{n}"] - J[f"elbow_{n}"]).length))) for n in ("right", "left"))
    # knee vs arm clearance through the stroke (skin-to-skin, capsule radii from AIST girths)
    k_r = 365.0 / (2 * math.pi) * r.stature / 1695.0
    a_r = 282.0 / (2 * math.pi) * r.stature / 1695.0 * 0.9
    gap = 1e9
    for c in cyc:
        for n, s in (("right", -1), ("left", 1)):
            Kc = Vector(c["knee"].X, s * abs(c["knee"].Y), c["knee"].Z)
            for a_, b_ in ((J[f"shoulder_{n}"], J[f"elbow_{n}"]), (J[f"elbow_{n}"], J[f"wrist_{n}"])):
                gap = min(gap, _seg_dist(Kc, a_, b_) - k_r - a_r)
    pose.angles = {"torso_deg": torso, "pelvis_tilt_deg": tilt, "elbow_deg": max(elbow), "shoulder_deg": min(shoulder),
                   "knee_bdc_deg": min(knee_flex), "knee_tdc_deg": max(knee_flex), "trunk_thigh_min_deg": trunk_thigh,
                   "hip_flex_max_deg": hip_flex, "neck_ext_need_deg": max(need, 0.0), "neck_ext_deg": neck,
                   "spinal_flex_deg": sp["spinal_flex"], "lumbar_curve_deg": sp["lumbar"],
                   "thoracic_curve_deg": sp["thoracic"],
                   "forearm_slope_deg": forearm_slope, "knee_arm_gap_mm": gap,
                   "hand_width_mm": 2 * gy, "shoulder_width_mm": 2 * shw,
                   "head_pitch_deg": phi_head}
    if P["hands"] == "hoods":
        w = [wrist(J, n) for n in ("right", "left")]
        pose.angles["wrist_ext_deg"] = max(w, key=abs)  # + extension, - flexion (worse side)
        # inward hood angle that would put the hand in line with the forearm (seen from above)
        pose.angles["hood_yaw_neutral_deg"] = getattr(A.cfg, "hood_yaw_deg", 0.0) + pose.angles["wrist_ext_deg"]
    return pose


# Wrist on the hoods. The hand holds the hood in the "handshake" grip: palm facing the bike's
# centre, thumb up. So a bend seen from above is wrist extension (back of the hand turned
# outward) or flexion; this is what the hood's inward angle changes. Seen from above the
# hand's long axis lies along the hood (grip_tan); the forearm runs elbow -> wrist. The
# side-view bend (radial/ulnar deviation) depends on how the hand wraps the hood's ramp,
# which the link model does not resolve, so it is not evaluated.
# JOA reference ROM: extension 70, flexion 90 deg.
WRIST_ROM = {"ext": 70.0, "flex": 90.0}
WRIST_COMFORT = 15.0     # RULA (McAtamney & Corlett 1993): flexion/extension 0-15 deg is the lowest-risk band


def wrist(J, side):
    """Extension (+) / flexion (-) of the wrist on the hood seen from above, deg."""
    f = J[f"wrist_{side}"] - J[f"elbow_{side}"]
    h = J[f"grip_tan_{side}"]
    if h.X < 0:
        h = -h
    out = -1.0 if side == "right" else 1.0          # rider's right is -Y after right-hand-drive mirroring

    def yaw(v):
        return math.degrees(math.atan2(v.Y * out, v.X))
    return yaw(h) - yaw(f)


def solve_leg(r, t, cp, hip, th):
    ped = pedal_xy(cp["crank"], th)
    an = ankle_xy(r, t, ped, th)
    fy = cp["pedal_y"] - 8.0
    H = Vector(hip[0], hip_half(r), hip[1])
    An = Vector(an[0], fy, an[1])
    K = ik3(H, An, r.thigh, r.shank, Vector(1, 0.12, 0))
    return {"knee": K, "knee_flex": 180.0 - angle(H - K, An - K)}


def _seg_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    s = max(0.0, min(1.0, (p - a).dot(ab) / ab.dot(ab)))
    return (p - (a + ab * s)).length


def rules(A, r: Rider, t: FitTargets = FitTargets()):
    """Per-posture joint-angle rules. The hoods are the design posture (hard limits); the
    others must stay inside the joints' range of motion (hard) and report comfort (warn)."""
    from .ergonomics import _rule
    out, poses = [], {}
    for nm, P in POSTURES.items():
        p = solve(A, r, t, nm)
        poses[nm] = p
        a = p.angles
        design = nm == "hoods"
        out += [
            _rule(f"{nm}.torso", a["torso_deg"], torso_range(nm, t), f"{P['label']}：体幹前傾。{P['basis']}",
                  warn_only=not design),
            _rule(f"{nm}.spinal_flex", a["spinal_flex_deg"], (None, ROM["trunk_flex"]),
                  "腰椎・胸椎の屈曲（立位から）≤ 45°（胸腰部屈曲の参考可動域）。骨盤前傾は含まない", warn_only=True),
            _rule(f"{nm}.hip_flex", a["hip_flex_max_deg"], (None, ROM["hip_flex"]),
                  "上死点の股関節屈曲（骨盤–大腿）≤ 125°（日整会・日リハ医学会 参考可動域）"),
            _rule(f"{nm}.knee_tdc", a["knee_tdc_deg"], (None, ROM["knee_flex"]), "上死点の膝屈曲 ≤ 130°（同 参考可動域）"),
            _rule(f"{nm}.elbow", a["elbow_deg"], (None, ROM["elbow_flex"]), "肘屈曲 ≤ 145°（同 参考可動域）"),
            _rule(f"{nm}.neck_ext", a["neck_ext_need_deg"], (None, ROM["neck_ext"]),
                  "前方 5 m の路面を見るのに要る頸椎伸展（立位から）≤ 50°（参考可動域）。超過分は視線を下げて補う",
                  warn_only=True),
            _rule(f"{nm}.knee_arm_gap", a["knee_arm_gap_mm"], (0.0, None),
                  "クランク一回転中の膝と腕（上腕・前腕）の皮膚どうしの隙間", unit="mm", warn_only=not design),
        ]
        if "wrist_ext_deg" in a:
            out += [
                _rule(f"{nm}.wrist_ext", a["wrist_ext_deg"], (-WRIST_ROM["flex"], WRIST_ROM["ext"]),
                      "上から見た手首の折れ（+ 伸展＝手の甲側 / − 屈曲）：伸展 ≤ 70°・屈曲 ≤ 90°（参考可動域）"),
                _rule(f"{nm}.wrist_comfort", abs(a["wrist_ext_deg"]), (None, WRIST_COMFORT), "手首の屈曲・伸展 ≤ 15°（RULA の最小リスク域）。ブラケットの内向き角で減らせる",
                      warn_only=True),
            ]
        if nm == "aero":
            out.append(_rule("aero.forearm_level", a["forearm_slope_deg"], (None, 15.0),
                             "エアロ姿勢で前腕がほぼ水平（±15°）", warn_only=True))
    return out, poses
