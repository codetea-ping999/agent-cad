"""Standing pedalling ("dancing"): the rider's pose off the saddle, the bike's side-to-side
rocking through the crank revolution, and the frame's lateral flex under the pedal.

Pose (solved, posture.solve with the ischial point moved off the saddle). Two conditions fix
where the hips go; both are ASSUMPTIONS stated here, not measurements:
  1. leg extension: the knee's smallest flexion over the revolution is KNEE_MIN_STAND
     (seated design value 30 deg; standing riders straighten the leg further at the bottom);
  2. fore-aft balance: averaged over a revolution the hands carry none of the body weight
     (all of it goes to the pedals); within the revolution they push and pull.
The hands stay on the bar with the elbow flexion of the seated posture (tops 15, drops 30 deg).
The hips are held still through the revolution (real riders' hips bob and sway).

Pedal force split (ASSUMED quasi-static): the body weight not taken by the hands is shared by
the two pedals as  right : left = (1 + cos th) : (1 - cos th),  th = right crank from forward
horizontal, 90 = bottom (rider.pedal_xy). So the forward pedal carries it all at 3 o'clock
and the two share it equally at top/bottom dead centre. Muscular forces beyond the weight
(a sprint's pull on the bar against a harder push on the pedal) are a separate case.

Rocking: the rider's weight passes through the bike to the tyre contacts. With the rider
balanced (CoM over the contact line) and the hands pressing equally left and right, the bike
leans until the moment of the forces it carries about the contact line is zero:
    tan(phi) = - sum(F_i y_i) / sum(F_i z_i)      (F_i down, y lateral, z above the ground)
for the pedal and hand forces and the bike's own weight. phi > 0: the bike leans to the
rider's left (+Y), away from a loaded right pedal. The moment the hands would need to keep
the bike upright instead is  -sum(F_i y_i).

Coordinates: assembly axes (X forward, Z up, BB at the origin, +Y = rider's left; the drive
side is -Y). The FEA works in the frame's build axes (drive side +Y, strength.frame).
"""
from __future__ import annotations
import math

import numpy as np

from . import posture, loads
from .rider import pedal_xy

G = 9.81
KNEE_MIN_STAND = 20.0                     # deg, assumed (seated design 30)
ELBOW = {"tops": 15.0, "drops": 30.0}
LEANS = (0.0, 5.0, 10.0, 15.0, 20.0)     # bike lean (deg) at which the hand force is reported
SPRINT_PEDAL_N = 1100.0                  # standing sprint pedal force: the ISO 4210-6 4.3 test force


def _rider_com_x(pose, r):
    segs = loads.segments(pose, r)
    m = sum(s[1] for s in segs)
    return sum(s[1] * s[2].X for s in segs) / m


def pedal_shares(th):
    c = math.cos(math.radians(th))
    return (1 + c) / 2, (1 - c) / 2       # right, left


def mean_pedal_x(L):
    """Weight-averaged pedal x over a revolution: <(1+c)/2 * Lc + (1-c)/2 * (-Lc)> = L <c^2> = L/2."""
    return L / 2


def solve(A, r, t, hands="tops", knee_min=KNEE_MIN_STAND, iters=30):
    """Standing pose: ischial point (x, z) off the saddle meeting the two conditions."""
    L = A.skeleton.std.drive.crank_l
    x_target = mean_pedal_x(L)
    cp = posture.contact(A)
    sx, sz = cp["sit"][0] + 250.0, cp["sit"][1] + 100.0
    pose = None
    for _ in range(iters):
        # z: knee extension (bisection; knee flexion falls as the hip rises)
        lo, hi = sz - 250.0, sz + 250.0
        for _ in range(40):
            mid = (lo + hi) / 2
            p = posture.solve(A, r, t, hands, crank_deg=0.0, sit=(sx, mid))
            if p.angles["knee_bdc_deg"] > knee_min:
                lo = mid
            else:
                hi = mid
        sz = (lo + hi) / 2
        pose = posture.solve(A, r, t, hands, crank_deg=0.0, sit=(sx, sz))
        dx = x_target - _rider_com_x(pose, r)
        sx += dx * 1.4                        # the hips carry most of the body; arms are pinned at the grips
        if abs(dx) < 0.2:
            break
    pose.angles["sit_rise_mm"] = sz - cp["sit"][1]
    pose.angles["sit_forward_mm"] = sx - cp["sit"][0]
    pose.angles["rider_com_x_mm"] = _rider_com_x(pose, r)
    pose.sit = (sx, sz)
    return pose


def cycle(A, r, t, pose, hands, step=15.0, bike_mass_kg=None):
    """Hand share, pedal forces and the bike's lean through a revolution (quasi-static)."""
    k = A.skeleton
    J = pose.joints
    W = r.mass_kg * G
    L = k.std.drive.crank_l
    zg = k.front_axle.Z - k.wheel_r                       # ground
    y_p = posture.contact(A)["pedal_y"]                   # pedal centre off the bike's mid-plane
    xg = (J["grip_right"].X + J["grip_left"].X) / 2
    zgr = (J["grip_right"].Z + J["grip_left"].Z) / 2 - zg
    yg = (abs(J["grip_right"].Y) + abs(J["grip_left"].Y)) / 2
    xc = pose.angles["rider_com_x_mm"]
    s = loads.system_com(A, pose, r)
    mb = s["bike_kg"] if bike_mass_kg is None else bike_mass_kg
    # bike's own CoM height
    mz = 0.0
    for comp in A.components:
        m = comp.mass_g() / 1000.0
        if m > 0:
            mz += m * comp.placed().bounding_box().center().Z
    zb = mz / (A.mass_g() / 1000.0) - zg
    rows = []
    th = 0.0
    while th < 360.0 - 1e-9:
        pr, pl = pedal_shares(th)
        xr, zr = pedal_xy(L, th)
        xl, zl = pedal_xy(L, th + 180.0)
        xpe = pr * xr + pl * xl
        h = (xc - xpe) / (xg - xpe)                       # hands' share of the weight (+ pushes down)
        Fr, Fl, Fh = W * (1 - h) * pr, W * (1 - h) * pl, W * h
        Fy = Fr * (-y_p) + Fl * y_p                       # hands symmetric: no lateral moment
        Fz = Fr * (zr - zg) + Fl * (zl - zg) + Fh * zgr + mb * G * zb
        phi = math.degrees(math.atan2(-Fy, Fz))
        # hand push/pull difference (one hand down, the other up) that holds the bike at a lean
        # of LEANS deg toward the unloaded side: the rider's choice between rocking and holding
        sg = 1.0 if Fy <= 0 else -1.0
        dF = {f"{a:g}": round(abs(Fy * math.cos(math.radians(a)) + sg * Fz * math.sin(math.radians(a)))
                              / (2 * yg * math.cos(math.radians(a)))) for a in LEANS}
        rows.append({"crank_deg": th, "right_pedal_N": round(Fr), "left_pedal_N": round(Fl),
                     "hands_N": round(Fh), "hands_pct_bw": round(100 * h, 1),
                     "lean_deg": round(phi, 1), "upright_hand_moment_Nm": round(-Fy / 1000.0, 1),
                     "upright_hand_force_N": round(abs(Fy) / (2 * yg), 0), "hand_diff_N_at_lean": dF})
        th += step
    return {"rows": rows, "grip_x_mm": round(xg), "rider_com_x_mm": round(xc), "pedal_y_mm": round(y_p),
            "bar_half_width_mm": round(yg), "bike_cg_height_mm": round(zb),
            "lean_max_deg": max(abs(q["lean_deg"]) for q in rows),
            "hands_pct_range": [min(q["hands_pct_bw"] for q in rows), max(q["hands_pct_bw"] for q in rows)]}


# ---------------------------------------------------------------------------------- FEA
def bb_flex(k, shape, cases, material="A6061-T6", h=6.5):
    """Lateral flex of the frame at the bottom bracket and the pedal.

    Fixture as strength.frame's ISO pedalling test: rear axle on a ball joint at the tyre
    contact, front axle on a mount free to pitch and steer, the chain replaced by a tie rod to
    the rear axle; the crank and spindle are rigid (their own flex is NOT included).
    cases: {name: (pedal force N, crank deg from forward horizontal, side +1 drive / -1 left,
                   inward tilt deg of the force in the frame's axes (the lean))}.
    Returns per case the BB shell's lateral shift and roll, and the pedal's lateral shift."""
    from ..fea.coupled import Model, free
    from .strength import _axis_sel, _v
    m = Model(shape, material, h, 14)
    std = k.std
    ra, fa = _v(k.rear_axle), _v(k.front_axle)
    u, s = _v(k.u), _v(k.s)
    hb, st = _v(k.head_bottom), _v(k.seat_top)
    Lh = k.head_tube_len
    hs = std.headset
    m.grip("bb", _axis_sel((0, 0, 0), (0, 1, 0), std.bb.shell_id / 2, -40, 40), (0, 0, 0))
    o = std.rear_axle.old / 2
    m.grip("rear", lambda x: _axis_sel(ra, (0, 1, 0), 5.5, o - 1, o + 12)(x)
           | _axis_sel(ra, (0, 1, 0), 6.1, -o - 12, -o + 1)(x), ra)
    m.grip("head", lambda x: _axis_sel(hb, u, hs.lower_bearing_od / 2 + 0.05, -1, hs.lower_bearing_h + 1)(x)
           | _axis_sel(hb, u, hs.upper_bearing_od / 2 + 0.05, Lh - hs.upper_bearing_h - 1.5, Lh + 1)(x), hb)
    m.grip("seat", _axis_sel(st, s, std.seatpost.d / 2 + 0.05, -75, 1), st)
    ey = np.array([0, 1.0, 0])

    def about(P, w, master):
        return (np.cross(w, m.masters[master][1] - P), w)
    ball = ra - np.array([0, 0, k.wheel_r])
    mo = [{"rear": about(ball, w, "rear")} for w in np.eye(3)] + \
         [{"head": about(fa, ey, "head")}, {"head": about(hb, u, "head")}] + free("bb") + free("seat")
    n0 = 5
    from .drivetrain import crank_faces, PEDAL_STANCE
    y_p = crank_faces(std.drive)[1] + PEDAL_STANCE
    Lc = std.drive.crank_l
    loads_, pts = {}, {}
    for nm, (F, th, side, tilt) in cases.items():
        a = math.radians(th)
        P = np.array([Lc * math.cos(a), side * y_p, -Lc * math.sin(a)])
        f = F * np.array([0, -side * math.sin(math.radians(tilt)), -math.cos(math.radians(tilt))])
        T = float(np.cross(P, f)[1]) / 75.0
        top = np.array([0, 50.0, 75.0])
        rod = np.array([-1.0, 0, 0]) * T
        loads_[nm] = [("bb", f, P), ("bb", rod, top), ("rear", -rod, np.array([ra[0], 50.0, 75.0]))]
        pts[nm] = (P, F, side)
    c = m.solve(loads_, mo)
    out = {}
    for nm, cs in c.items():
        q = cs.q[n0:n0 + 6]
        tr, w = np.array([q[0], q[2], q[4]]), np.array([q[1], q[3], q[5]])
        P, F, side = pts[nm]
        dp = tr + np.cross(w, P)
        out[nm] = {"pedal_N": F, "crank_deg": cases[nm][1], "tilt_deg": cases[nm][2 + 1],
                   "bb_lateral_mm": round(float(abs(tr[1])), 3),
                   "bb_roll_deg": round(math.degrees(float(abs(w[0]))), 3),
                   "pedal_lateral_mm": round(float(abs(dp[1])), 3),
                   "pedal_down_mm": round(float(-dp[2]), 3),
                   "N_per_mm_lateral_at_pedal": round(F / max(abs(float(dp[1])), 1e-9), 0)}
    out["_mesh"] = {"tets": int(m.mesh.t.shape[1]), "h": h}
    return out
