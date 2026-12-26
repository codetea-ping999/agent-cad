"""Predict how AC-2000 behaves under the rider in each riding position.

Positions: seated (saddle forward / normal / back, on the hoods), tops / hoods / drops / aero,
and standing ("dancing") on the tops and on the drops.

Per position:
  * wheel load split front/rear, system CoM height (bike parts + de Leva segments)
  * hand load, braking limits (front-brake pitch-over, rear-brake skid)
  * lateral self-stability from the linearised Whipple model (Meijaard et al. 2007,
    Proc. R. Soc. A 463:1955): weave and capsize speeds, self-stable speed range, and the
    weave / capsize eigenvalues at 20, 30, 40 km/h. Rider rigid on the rear frame,
    hands-free (the classical assumption): the arms' stiffness and damping on the bar
    are not modelled.

Standing (dancing): pose solved by agent_cad.bike.dancing (hips off the saddle from leg
extension and fore-aft balance), the bike's rocking through a revolution, and the frame's
lateral flex at the bottom bracket by solid FEA (--no-fea to skip, ~3 min, ~8 GB).

Usage: python scripts/ride_behavior.py --out out/ride
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from build123d import Vector

from make_bike import rider_from
from agent_cad.bike.assembly import build_bike, config_for
from agent_cad.bike.rider import FitTargets
from agent_cad.bike import posture, loads

G = 9.81
MU = 0.8                         # dry asphalt, road tyre (assumed, as loads.braking)
SADDLE_SHIFT = 30.0              # mm the sit point moves along the saddle for "front" / "back"

FRONT_FRAME = ("fork", "crown_race", "lower_bearing", "upper_bearing", "spacer", "top_cap", "top_cover",
               "stem_body", "stem_faceplate", "handlebar", "bar_tape_left", "bar_tape_right", "bar_plug_left",
               "bar_plug_right", "lever_left", "lever_right", "brake_blade_left", "brake_blade_right",
               "caliper_front", "caliper_front_pad_0", "caliper_front_pad_1", "front_thru_axle", "front_hub_axle")


def group(name):
    if name in FRONT_FRAME:
        return "H"
    if name.startswith("front_"):
        return "F"
    if (name.startswith("rear_") and name not in ("rear_thru_axle", "rear_hub_axle")) or name.startswith("cog_"):
        return "R"
    return "B"


def inertia(comp):
    """(mass kg, CoM m, inertia tensor kg m^2 about CoM) in bike axes X fwd, Y left, Z up."""
    m = comp.mass_g() / 1000.0
    sh = comp.placed()
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(sh.wrapped, p)
    vol = p.Mass()
    c = p.CentreOfMass()
    I = np.zeros((3, 3))
    if vol > 0:
        M = p.MatrixOfInertia()
        I = np.array([[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]) * (m / vol) * 1e-6
    return m, np.array([c.X(), c.Y(), c.Z()]) / 1000.0, I


def combine(items):
    m = sum(i[0] for i in items)
    c = sum(i[0] * i[1] for i in items) / m
    I = np.zeros((3, 3))
    for mi, ci, Ii in items:
        d = ci - c
        I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, c, I


def rider_items(segs):
    """de Leva segments as bodies: trunk and limbs as slender rods along their axis, head a sphere."""
    out = []
    for nm, m, c, a, b in segs:
        I = np.zeros((3, 3))
        if a is not None:
            u = (b - a)
            L = np.linalg.norm(u)
            if L > 1e-6:
                u = u / L
                # rod (trunk: elliptic cylinder ~ rod + radial term)
                rad = 0.12 if nm == "trunk" else 0.05
                It = m * (L * L / 12 + rad * rad / 4)
                Ia = m * rad * rad / 2
                I = It * (np.eye(3) - np.outer(u, u)) + Ia * np.outer(u, u)
        elif nm == "head":
            I = 0.4 * m * 0.095 ** 2 * np.eye(3)
        out.append((m, c, I))
    return out


def segments(pose, r, shift=None):
    """[(name, mass, CoM m, prox m, dist m)] from loads.SEG; shift (dx, dz) mm moves the upper
    body as a block and the thighs by half (standing estimate)."""
    J = pose.joints
    fem = r.sex == "female"
    out = []
    for nm, (pm, pf, a, b, km, kf) in loads.SEG.items():
        frac = (pf if fem else pm) / 100.0
        k = kf if fem else km
        for side in (("right", "left") if nm in loads.PAIRED else ("",)):
            ja = J[f"{a}_{side}" if side else a]
            jb = J[f"{b}_{side}" if side else b]
            pa = np.array([ja.X, ja.Y, ja.Z]) / 1000.0
            pb = np.array([jb.X, jb.Y, jb.Z]) / 1000.0
            if shift is not None:
                d = np.array([shift[0], 0.0, shift[1]]) / 1000.0
                f = {"head": 1, "trunk": 1, "upperarm": 1, "forearm": 0.5, "hand": 0, "thigh": 0.5}.get(nm, 0)
                fa = f if nm != "thigh" else 1.0      # hip end moves fully, knee end half
                fb = f if nm != "thigh" else 0.0
                pa, pb = pa + d * fa, pb + d * fb
            c = pa + (pb - pa) * k
            out.append((nm, frac * r.mass_kg, c, None if a == b else pa, None if a == b else pb))
    return out


# ------------------------------------------------------------------ Whipple (Meijaard 2007)
def whipple(par):
    w, c, lam, g = par["w"], par["c"], par["lam"], G
    rR, mR, IRxx, IRyy = par["rR"], par["mR"], par["IRxx"], par["IRyy"]
    rF, mF, IFxx, IFyy = par["rF"], par["mF"], par["IFxx"], par["IFyy"]
    mB, xB, zB, IB = par["mB"], par["xB"], par["zB"], par["IB"]
    mH, xH, zH, IH = par["mH"], par["xH"], par["zH"], par["IH"]
    IBxx, IBxz, IBzz = IB[0, 0], IB[0, 2], IB[2, 2]
    IHxx, IHxz, IHzz = IH[0, 0], IH[0, 2], IH[2, 2]
    mT = mR + mB + mH + mF
    xT = (xB * mB + xH * mH + w * mF) / mT
    zT = (-rR * mR + zB * mB + zH * mH - rF * mF) / mT
    ITxx = IRxx + IBxx + IHxx + IFxx + mR * rR ** 2 + mB * zB ** 2 + mH * zH ** 2 + mF * rF ** 2
    ITxz = IBxz + IHxz - mB * xB * zB - mH * xH * zH + mF * w * rF
    ITzz = IRxx + IBzz + IHzz + IFxx + mB * xB ** 2 + mH * xH ** 2 + mF * w ** 2
    mA = mH + mF
    xA = (xH * mH + w * mF) / mA
    zA = (zH * mH - rF * mF) / mA
    IAxx = IHxx + IFxx + mH * (zH - zA) ** 2 + mF * (rF + zA) ** 2
    IAxz = IHxz - mH * (xH - xA) * (zH - zA) + mF * (w - xA) * (rF + zA)
    IAzz = IHzz + IFxx + mH * (xH - xA) ** 2 + mF * (w - xA) ** 2
    uA = (xA - w - c) * math.cos(lam) - zA * math.sin(lam)
    sl, cl = math.sin(lam), math.cos(lam)
    IAll = mA * uA ** 2 + IAxx * sl ** 2 + 2 * IAxz * sl * cl + IAzz * cl ** 2
    IAlx = -mA * uA * zA + IAxx * sl + IAxz * cl
    IAlz = mA * uA * xA + IAxz * sl + IAzz * cl
    mu = c / w * cl
    SR, SF = IRyy / rR, IFyy / rF
    ST = SR + SF
    SA = mA * uA + mu * mT * xT
    M = np.array([[ITxx, IAlx + mu * ITxz], [IAlx + mu * ITxz, IAll + 2 * mu * IAlz + mu ** 2 * ITzz]])
    K0 = np.array([[mT * zT, -SA], [-SA, -SA * sl]])
    K2 = np.array([[0, (ST - mT * zT) / w * cl], [0, (SA + SF * sl) / w * cl]])
    C1 = np.array([[0, mu * ST + SF * cl + ITxz / w * cl - mu * mT * zT],
                   [-(mu * ST + SF * cl), IAlz / w * cl + mu * (SA + ITzz / w * cl)]])
    return M, C1, K0, K2


def eig(M, C1, K0, K2, v):
    Mi = np.linalg.inv(M)
    Aa = np.block([[np.zeros((2, 2)), np.eye(2)], [-Mi @ (G * K0 + v * v * K2), -Mi @ (v * C1)]])
    return np.linalg.eigvals(Aa)


def stability(par):
    M, C1, K0, K2 = whipple(par)
    vs = np.arange(0.1, 15.0, 0.01)
    weave = capsize = None
    stab = []
    for v in vs:
        e = eig(M, C1, K0, K2, v)
        osc = [x for x in e if abs(x.imag) > 1e-6]
        real = [x.real for x in e if abs(x.imag) <= 1e-6]
        st = max(x.real for x in e) < 0
        stab.append(st)
        if weave is None and osc and max(x.real for x in osc) < 0:
            weave = v
        if weave is not None and capsize is None and real and max(real) > 0 and v > weave:
            capsize = v
    pts = {}
    for kmh in (15, 20, 30, 40):
        v = kmh / 3.6
        e = eig(M, C1, K0, K2, v)
        osc = sorted([x for x in e if x.imag > 1e-6], key=lambda x: -x.real)
        real = sorted([x.real for x in e if abs(x.imag) <= 1e-6], reverse=True)
        pts[kmh] = {"weave_re": round(osc[0].real, 2) if osc else None,
                    "weave_hz": round(osc[0].imag / 2 / math.pi, 2) if osc else None,
                    "capsize_re": round(real[0], 3) if real else None,
                    "capsize_double_time_s": round(math.log(2) / real[0], 1) if real and real[0] > 0 else None}
    return {"weave_kmh": round(weave * 3.6, 1) if weave else None,
            "capsize_kmh": round(capsize * 3.6, 1) if capsize else None, "at": pts}


def benchmark_check():
    """Meijaard 2007 benchmark: weave 4.292 m/s, capsize 6.024 m/s."""
    par = dict(w=1.02, c=0.08, lam=math.pi / 10, rR=0.3, mR=2, IRxx=0.0603, IRyy=0.12,
               rF=0.35, mF=3, IFxx=0.1405, IFyy=0.28,
               mB=85, xB=0.3, zB=-0.9, IB=np.array([[9.2, 0, 2.4], [0, 11, 0], [2.4, 0, 2.8]]),
               mH=4, xH=0.9, zH=-0.7, IH=np.array([[0.05892, 0, -0.00756], [0, 0.06, 0], [-0.00756, 0, 0.00708]]))
    s = stability(par)
    return s["weave_kmh"] / 3.6, s["capsize_kmh"] / 3.6


# ------------------------------------------------------------------ per position
def to_whipple(items_by_group, k, A):
    """Bike axes (mm-based skeleton, X fwd, Z up, BB origin) -> Meijaard axes (m, origin rear
    contact, x fwd, z down). y and z flip together (rotation about x): Ixz changes sign."""
    zg = (k.front_axle.Z - k.wheel_r) / 1000.0
    xr = k.rear_axle.X / 1000.0
    Rm = np.diag([1.0, -1.0, -1.0])

    def tf(c, I):
        return np.array([c[0] - xr, -c[1], -(c[2] - zg)]), Rm @ I @ Rm.T

    out = {}
    for gname, items in items_by_group.items():
        m, c, I = combine(items)
        c2, I2 = tf(c, I)
        out[gname] = (m, c2, I2)
    lam = math.radians(90.0 - k.g.head_angle) if hasattr(k, "g") else None
    return out, zg, xr


def analyse(A, r, pose, label, shift=None, skel=None, hands_override=None):
    k = A.skeleton
    bike = skel
    rider = rider_items(segments(pose, r, shift))
    groups = {g: list(v) for g, v in bike.items()}
    groups["B"] = groups["B"] + rider
    tw, zg, xr = to_whipple(groups, k, A)
    w = (k.front_axle.X - k.rear_axle.X) / 1000.0
    hta = A.cfg.design.frame_geometry().head_angle if hasattr(A.cfg.design, "frame_geometry") else None
    par = dict(w=w, c=TRAIL / 1000.0, lam=math.radians(90.0 - HTA),
               rR=k.wheel_r / 1000.0, rF=k.wheel_r / 1000.0)
    mR, cR, IR = tw["R"]
    mF, cF, IF = tw["F"]
    par.update(mR=mR, IRxx=IR[0, 0], IRyy=IR[1, 1], mF=mF, IFxx=IF[0, 0], IFyy=IF[1, 1])
    for gname in ("B", "H"):
        m, c, I = tw[gname]
        par.update({f"m{gname}": m, f"x{gname}": c[0], f"z{gname}": c[2], f"I{gname}": I})
    # whole system
    allit = [x for v in groups.values() for x in v]
    mT, cT, _ = combine(allit)
    xf = k.front_axle.X / 1000.0
    L = w
    h = cT[2] - zg
    front = (cT[0] - k.rear_axle.X / 1000.0) / L
    lift = (xf - cT[0]) / h                                     # front brake, rear unloads
    rear_only = MU * (xf - cT[0]) / (L + MU * h)                # rear brake alone, skid limit
    front_only = min(lift, MU * (cT[0] - k.rear_axle.X / 1000.0) / (L - MU * h))
    hl = loads.hand_load(pose, r) if shift is None and hands_override is None else hands_override
    st = stability(par)
    rider_m, rider_c, _ = combine(rider)
    return {"label": label, "total_kg": round(mT, 1),
            "front_pct": round(100 * front, 1), "rear_pct": round(100 * (1 - front), 1),
            "front_N": round(front * mT * G), "rear_N": round((1 - front) * mT * G),
            "cg_height_mm": round(h * 1000), "cg_ahead_of_bb_mm": round(cT[0] * 1000),
            "rider_cg": [round(rider_c[0] * 1000), round((rider_c[2] - zg) * 1000)],
            "hands_pct_bw": hl["hands_pct_bw"] if hl else None, "hands_N": hl["hands_N"] if hl else None,
            "torso_deg": round(pose.angles["torso_deg"], 1),
            "front_brake_lift_g": round(lift, 2), "front_brake_limit_g": round(front_only, 2),
            "front_limited_by": "pitch-over" if lift < MU else "tyre grip",
            "rear_brake_skid_g": round(rear_only, 2),
            "whipple": st, "estimate": shift is not None, "sit_point_mm": None}


def main(argv=None):
    global TRAIL, HTA
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/ride")
    ap.add_argument("--rider", default="male:50")
    ap.add_argument("--knee-stand", type=float, default=20.0, help="smallest knee flexion standing (assumed)")
    ap.add_argument("--lean", type=float, default=10.0, help="bike lean for the FEA pedal force (deg)")
    ap.add_argument("--h-frame", type=float, default=6.5)
    ap.add_argument("--no-fea", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    wv, cs = benchmark_check()
    print(f"benchmark weave {wv:.3f} (4.292) capsize {cs:.3f} (6.024) m/s", file=sys.stderr)
    r = rider_from(a.rider)
    t = FitTargets.for_level("hobby")
    cfg = config_for(r, t)
    A = build_bike(cfg)
    k = A.skeleton
    rep = k.report()
    TRAIL, HTA = rep["trail"], rep["inputs"]["head_angle"]
    skel = {"B": [], "H": [], "R": [], "F": []}
    for comp in A.components:
        skel[group(comp.name)].append(inertia(comp))
    parts = {g: round(sum(i[0] for i in v), 2) for g, v in skel.items()}
    print("groups kg:", parts, file=sys.stderr)
    res = {"rider": r.name, "rider_kg": r.mass_kg, "bike_groups_kg": parts,
           "geometry": {"trail_mm": TRAIL, "head_angle": HTA, "wheelbase_mm": rep["wheelbase"],
                        "wheel_flop_mm": round(TRAIL * math.sin(math.radians(HTA)) * math.cos(math.radians(HTA)), 1)},
           "benchmark_check_m_s": [round(wv, 3), round(cs, 3)], "positions": {}}
    poses = {nm: posture.solve(A, r, t, nm) for nm in posture.POSTURES}
    for nm in posture.POSTURES:
        res["positions"][nm] = analyse(A, r, poses[nm], posture.POSTURES[nm]["label"], skel=skel)
    # saddle fore / aft on the hoods: move the sit point along the saddle
    orig = posture.contact
    for tag, dx in (("saddle_front", SADDLE_SHIFT), ("saddle_back", -SADDLE_SHIFT)):
        def c2(A_, dx=dx):
            d = orig(A_)
            d["sit"] = (d["sit"][0] + dx, d["sit"][1])
            return d
        posture.contact = c2
        p = posture.solve(A, r, t, "hoods")
        posture.contact = orig
        lab = f"シッティング {'前乗り' if dx > 0 else '後ろ乗り'}（ブラケット、座る位置 {dx:+.0f} mm）"
        res["positions"][tag] = analyse(A, r, p, lab, skel=skel)
    # standing (dancing): solved pose (agent_cad.bike.dancing), rocking through a revolution
    from agent_cad.bike import dancing
    stand = {}
    for hands in ("tops", "drops"):
        p = dancing.solve(A, r, t, hands, knee_min=a.knee_stand)
        cyc = dancing.cycle(A, r, t, p, hands)
        lab = f"ダンシング {'上ハンドル' if hands == 'tops' else '下ハンドル'}"
        hb = {"hands_pct_bw": round(sum(q["hands_pct_bw"] for q in cyc["rows"]) / len(cyc["rows"]), 1), "hands_N": None}
        d = analyse(A, r, p, lab, skel=skel, hands_override=hb)
        d["pose"] = {k_: round(v, 1) for k_, v in p.angles.items() if isinstance(v, float)}
        d["cycle"] = cyc
        res["positions"][f"stand_{hands}"] = d
        stand[hands] = (p, cyc)
    if not a.no_fea:
        from dataclasses import replace
        from agent_cad.bike.geometry import solve as geo_solve
        from agent_cad.bike import frame as frame_mod
        c = cfg
        kk = geo_solve(replace(c.geometry, stem_length=c.stem.length, stem_angle=c.stem.angle_deg), c.std)
        shape = frame_mod.build(kk, c.frame).shape
        pk = {h: max(cy["rows"], key=lambda q: q["right_pedal_N"]) for h, (_, cy) in stand.items()}
        F_climb = max(q["right_pedal_N"] for q in pk.values())
        cases = {"iso_check_1100N_45deg": (1100.0, 45.0, 1, 7.5),
                 "climb_drive": (F_climb, 0.0, 1, a.lean), "climb_left": (F_climb, 0.0, -1, a.lean),
                 "sprint_drive": (dancing.SPRINT_PEDAL_N, 0.0, 1, a.lean),
                 "sprint_left": (dancing.SPRINT_PEDAL_N, 0.0, -1, a.lean),
                 "seated_drive": (0.6 * r.mass_kg * G, 0.0, 1, 0.0)}
        res["bb_flex"] = dancing.bb_flex(kk, shape, cases, h=a.h_frame)
        res["bb_flex"]["_note"] = ("ISO 4210-6 4.3 fixture; crank and spindle rigid; climb = peak pedal force of the "
                                   "solved standing pose at 3 o'clock; seated = 60 % of body weight (assumed); "
                                   f"lean {a.lean} deg tilts the force inward")
    json.dump(res, open(f"{a.out}/ride_behavior.json", "w"), ensure_ascii=False, indent=1)
    for nm, d in res["positions"].items():
        w_ = d["whipple"]
        if "pose" in d:
            print(nm, d["pose"], {k_: v for k_, v in d["cycle"].items() if k_ != "rows"}, file=sys.stderr)
        print(f"{nm:13s} F/R {d['front_pct']:5.1f}/{d['rear_pct']:5.1f}  h {d['cg_height_mm']:5d}  hands {d['hands_pct_bw']}"
              f"  lift {d['front_brake_lift_g']}  rear {d['rear_brake_skid_g']}  weave {w_['weave_kmh']} capsize {w_['capsize_kmh']}"
              f"  30: {w_['at'][30]}", file=sys.stderr)
    if "bb_flex" in res:
        for nm, v in res["bb_flex"].items():
            print(nm, v, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
