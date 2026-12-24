"""Structural verification of the made bicycle parts against the ISO 4210 laboratory loads
(racing bicycles), by solid FEA with the test fixtures' kinematics (fea/coupled.py).

Loads (stage 1 forces; read from the Taiwanese adoptions TBIS 4210-6:2020, -8:2016 and
-9:2016 of the ISO parts, racing column; every fatigue stage 1 there is <= 120 000 cycles):
  frame   4.3 pedalling   1100 N on each pedal in turn, 150 mm off centre, 7.5 deg, crank 45 deg fwd-down
          4.4 horizontal  +-600 N at the front axle
          4.5 vertical    0..1200 N, 70 mm behind the saddle clamp (60 000 cycles)
  fork    5.3 static      1200 N at the axle, perpendicular to the steerer
          5.5 bending     +-620 N at the axle (value from a summary of the standard, not its table)
          5.6 brake       1000 N at the tyre, static; mount fatigue 600 N (summary value)
          rear brake      0..300 N at the rear tyre (own case: the skid limit)
  crank   4.6 45 deg      1800 N on each pedal in turn, 65 mm outboard of the crank face
  post    4.5 fatigue     0..1200 N, 70 mm behind the clamp, axis 73 deg, minimum insertion; static 2000 N

Acceptance at 1.2e5 cycles:
  parent metal   the project's fatigue basis (stem_verify, chosen by the user 2026-12-06):
                 amplitude at 1e5 cycles 6061-T6 140 / 7075-T6 200 MPa, R = -1, safety 1.25;
                 mean stress by Goodman against the tensile strength.
  weld toe       IIW structural hot-spot class FAT 36 (load-carrying fillet weld, aluminium),
                 m = 3, stress range; f(R) for a post-weld heat-treated (low residual stress)
                 joint: 1.6 at R = -1, 1.2 at R = 0. Beads are not modelled: the toe is taken
                 3-12 mm from the tube intersection (a 3-4 mm leg bead), largest principal range.
  static         von Mises <= yield / 1.0 at the 99.9th percentile (no visible permanent set)
Impact tests (4.1, 4.2, 5.4) need elastic-plastic dynamics and are NOT covered.
"""
from __future__ import annotations
import math
import numpy as np
from ..materials import MATERIALS
from .fittings import HEAD_R
from ..fea.coupled import Model, von_mises, principal_abs, concave_edge_nodes, free

CYCLES = 1.2e5
AMP_1E5 = {"A6061-T6": 140.0, "A7075-T6": 200.0}       # MPa, R = -1 (verify/stem_verify.py)
SAFETY = 1.25
FAT_WELD = 36.0
# the rear tyre skids at 0.26-0.28 g with the rear brake alone (scripts/ride_behavior.py, PR #26): 300 N at 110 kg all-up
REAR_BRAKE_N = 300.0
TOE = (3.0, 12.0)


def allow_range_parent(material, R):
    """Allowed stress range (MPa) of parent metal for R = -1 or 0 (Goodman)."""
    sf, su = AMP_1E5[material], MATERIALS[material].tensile_MPa
    r = (1 + R) / (1 - R)                               # mean / amplitude
    return 2.0 / (SAFETY * (1 / sf + r / su))


def allow_range_weld(R, cycles=CYCLES):
    f = min(1.6, max(1.0, 1.2 - 0.4 * R))
    return FAT_WELD * (2e6 / cycles) ** (1 / 3) * f


def _fatigue(m: Model, states, R, material, welded):
    """states: list of stress fields visited in one cycle. Utilisation on the surface nodes."""
    rng = np.zeros(m.mesh.p.shape[1])
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            rng = np.maximum(rng, principal_abs(states[i] - states[j]))
    edge, surf = m.edges
    p = m.mesh.p
    out = {}
    toe = np.zeros(p.shape[1], bool)
    near = np.zeros(p.shape[1], bool)
    if welded and len(edge):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(p[:, edge].T).query(p[:, surf].T)
        toe[surf[(d >= TOE[0]) & (d <= TOE[1])]] = True
        near[surf[d < TOE[0]]] = True
    excl = m.excluded                                    # nodes at rigid grips
    sm = np.zeros(p.shape[1], bool); sm[surf] = True
    sm &= ~excl
    zones = {"parent": (sm & ~toe & ~near, allow_range_parent(material, R))}
    if welded:
        zones["weld_toe"] = (sm & toe, allow_range_weld(R))
    for z, (mask, lim) in zones.items():
        idx = np.nonzero(mask)[0]
        # 5th largest node instead of the single maximum: one badly shaped element does not decide
        o = idx[np.argsort(-rng[idx])]
        i = o[min(4, len(o) - 1)]
        out[z] = {"range_MPa": round(float(rng[i]), 1), "allow_MPa": round(lim, 1),
                  "util": round(float(rng[i]) / lim, 3), "at": [round(float(v), 1) for v in p[:, i]]}
        spots = []                                       # separate hot spots (>= 45 mm apart), hottest first
        for n in o[4:4000]:
            if all(np.linalg.norm(p[:, n] - p[:, q]) > 45 for q in spots):
                spots.append(n)
            if len(spots) == 6:
                break
        out[z]["spots"] = [[round(float(rng[n]) / lim, 2)] + [int(round(float(v))) for v in p[:, n]] for n in spots]
    out["_field"] = rng
    return out


def _weld_edges(mesh, slots=()):
    """Re-entrant edges of the joints, without those inside milled slots [(plane, length, width)]: a slot has
    no weld, but its small end radii, meshed with few facets, look re-entrant. Slots are judged as parent metal."""
    edge, surf = concave_edge_nodes(mesh)
    p = mesh.p[:, edge]
    drop = np.zeros(len(edge), bool)
    for pl, L, w in slots:
        o, x, y, z = (_v(v) for v in (pl.origin, pl.x_dir, pl.y_dir, pl.z_dir))
        q = p - o[:, None]
        a = np.maximum(np.abs(x @ q) - (L - w) / 2, 0)
        drop |= (np.hypot(a, y @ q) < w / 2 + 0.3) & (np.abs(z @ q) < 9.0)
    return edge[~drop], surf


def _grip_nodes(m: Model, margin=4.0):
    from scipy.spatial import cKDTree
    ex = np.zeros(m.mesh.p.shape[1], bool)
    for f, _ in m.masters.values():
        n = np.unique(m.mesh.facets[:, f])
        ex[n] = True
        for q in cKDTree(m.mesh.p.T).query_ball_point(m.mesh.p[:, n].T, margin):
            ex[q] = True
    return ex


def _summary(rules):
    worst = max((z["util"] for r in rules for z in r["zones"].values()), default=0)
    return {"rules": rules, "util_max": worst, "pass": worst <= 1.0}


def _rule(name, fat, disp=None, basis=""):
    z = {k: v for k, v in fat.items() if not k.startswith("_")}
    r = {"rule": name, "zones": z, "pass": all(v["util"] <= 1 for v in z.values()), "basis": basis}
    if disp is not None:
        r["disp_mm"] = round(float(disp), 3)
    return r


def _axis_sel(p0, d, r, a0, a1, tol=0.45):
    """Facets on a cylinder about the axis (p0, d) with radius r, between a0 and a1 along it."""
    p0, d = np.asarray(p0, float), np.asarray(d, float) / np.linalg.norm(d)

    def f(x):
        q = x - p0[:, None]
        a = d @ q
        rad = np.linalg.norm(q - np.outer(d, a), axis=0)
        return (np.abs(rad - r) < tol) & (a >= a0) & (a <= a1)
    return f


def _v(x):
    return np.array([x.X, x.Y, x.Z], float)


# ---------------------------------------------------------------------------------- frame
def frame(k, shape, material="A6061-T6", h=5.0, curvature=14, seat_ext=220.0, keep=False, seat_bore_r=None, slots=(), mount=None):
    """shape: the frame in the skeleton's (build) coordinates, drive side +Y. mount: location of the rear
    flat-mount face; adds the rear-brake case."""
    m = Model(shape, material, h, curvature)
    m.edges = _weld_edges(m.mesh, slots)
    std = k.std
    ra, fa = _v(k.rear_axle), _v(k.front_axle)
    u, s = _v(k.u), _v(k.s)
    hb, st = _v(k.head_bottom), _v(k.seat_top)
    L = k.head_tube_len
    hs = std.headset
    m.grip("bb", _axis_sel((0, 0, 0), (0, 1, 0), std.bb.shell_id / 2, -40, 40), (0, 0, 0))
    o = std.rear_axle.old / 2
    m.grip("rear", lambda x: _axis_sel(ra, (0, 1, 0), 5.5, o - 1, o + 12)(x)
           | _axis_sel(ra, (0, 1, 0), 6.1, -o - 12, -o + 1)(x), ra)
    m.grip("head", lambda x: _axis_sel(hb, u, hs.lower_bearing_od / 2 + 0.05, -1, hs.lower_bearing_h + 1)(x)
           | _axis_sel(hb, u, hs.upper_bearing_od / 2 + 0.05, L - hs.upper_bearing_h - 1.5, L + 1)(x), hb)
    m.grip("seat", _axis_sel(st, s, seat_bore_r or std.seatpost.d / 2 + 0.05, -75, 1), st)
    fm = []
    if mount is not None:
        pc, pn, px = _v(mount.position), _v(mount.z_axis.direction), _v(mount.x_axis.direction)
        m.grip("mount", lambda x: (np.abs(pn @ (x - pc[:, None])) < 0.2) & (np.abs(px @ (x - pc[:, None])) < 25)
               & (np.abs(x[1] - pc[1]) < 8), pc)
        fm = free("mount")
    m.excluded = _grip_nodes(m)
    ey = np.array([0, 1.0, 0])

    def about(P, w, master):                             # rotation w about point P, seen at the master
        return (np.cross(w, m.masters[master][1] - P), w)
    rules = []
    # --- pedalling: rear link on a ball joint at the ground, front axle on a rigid mount (free to
    # turn about the axle and to steer), chain replaced by the tie rod to the rear axle
    ball = ra - np.array([0, 0, k.wheel_r])
    mo = [{"rear": about(ball, w, "rear")} for w in np.eye(3)] + \
         [{"head": about(fa, ey, "head")}, {"head": about(hb, u, "head")}] + free("bb") + free("seat") + fm
    F = 1100.0
    a = math.radians(45)
    ped = lambda side: np.array([175 * math.cos(a), side * 150.0, -175 * math.sin(a)])
    cases = {}
    for nm, side in (("drive", 1), ("left", -1)):
        f = F * np.array([0, -side * math.sin(math.radians(7.5)), -math.cos(math.radians(7.5))])
        P = ped(side)
        T = float(np.cross(P, f)[1]) / 75.0              # tie rod on a 75 mm arm balances the crank torque
        top = np.array([0, 50.0, 75.0])
        rod = np.array([-1.0, 0, 0]) * T
        cases[nm] = [("bb", f, P), ("bb", rod, top), ("rear", -rod, np.array([ra[0], 50.0, 75.0]))]
    c = m.solve(cases, mo)
    z = np.zeros_like(c["drive"].stress())
    fat = _fatigue(m, [z, c["drive"].stress(), c["left"].stress()], 0, material, True)
    n0 = len(mo) - 12 - len(fm)
    rules.append(_rule("frame.pedalling", fat, basis="ISO 4210-6 4.3 ペダリング 1100 N 左右交互"))
    rules[-1]["bb_lateral_mm"] = round(float(abs(c["drive"].q[n0 + 2])), 3)
    fields = {"pedalling": fat["_field"]}
    # --- horizontal: rear pivot about the axle, front axle rolls fore-aft
    mo = [{"rear": (np.zeros(3), ey)}, {"head": (np.array([1.0, 0, 0]), np.zeros(3))},
          {"head": about(fa, ey, "head")}] + free("bb") + free("seat") + fm
    mo_h = mo
    ex = 70.0                                            # vertical force: 70 mm behind the saddle clamp
    clamp = st + s * seat_ext
    c = m.solve({"h": [("head", np.array([600.0, 0, 0]), fa)],
                 "v": [("seat", np.array([0, 0, -1200.0]), clamp - np.array([ex, 0, 0]))]}, mo)
    sh = c["h"].stress()
    fat = _fatigue(m, [sh, -sh], -1, material, True)
    rules.append(_rule("frame.horizontal", fat, c["h"].q[1], "ISO 4210-6 4.4 前後 ±600 N（前車軸）"))
    fields["horizontal"] = fat["_field"]
    sv = c["v"].stress()
    fat = _fatigue(m, [np.zeros_like(sv), sv], 0, material, True)
    rules.append(_rule("frame.vertical", fat, basis="ISO 4210-6 4.5 鉛直 1200 N（サドルクランプの70 mm後方）"))
    rules[-1]["work_mm"] = round(2 * c["v"].work / 1200.0 / 2, 3)
    fields["vertical"] = fat["_field"]
    if mount is not None:
        # rear brake, REAR_BRAKE_N at the tyre (project case: no ISO load for the rear mount was found).
        # Supports of the horizontal test; the wheel's torque reaches the frame as the caliper's tangential force.
        r_eff = std.brake.rotor_rear / 2 - 8.0
        rad = pc + pn * 15.0 - ra; rad[1] = 0
        rad = rad / np.linalg.norm(rad)
        Fc = np.cross(ey, rad) * REAR_BRAKE_N * k.wheel_r / r_eff        # +y turns a forward-rolling wheel; the pads are dragged with it
        Pc = ra + rad * r_eff; Pc[1] = -(abs(pc[1]) - std.brake.fm_from_rotor)
        s = m.solve({"b": [("mount", Fc, Pc)]}, mo_h)["b"].stress()
        fat = _fatigue(m, [np.zeros_like(s), s], 0, material, True)
        rules.append(_rule("frame.rear_brake", fat, basis="後ディスクブレーキ 0..300 N（タイヤ外周。後輪が滑り出す力・自主基準）"))
        fields["rear_brake"] = fat["_field"]
    # --- stiffness figures used by frame makers: head-tube torsion with the rear axle held
    mo = [{"head": (np.zeros(3), np.array([1.0, 0, 0]))}] + free("bb") + free("seat") + fm
    c = m.solve({"t": [("head", np.array([0, 1000.0, 0]), hb + np.array([0, 0, 100.0]))]}, mo)
    M = c["t"].f[0]
    res = _summary(rules)
    res["stiffness"] = {"head_torsion_Nm_per_deg": round(abs(M) / 1000 / math.degrees(abs(c["t"].q[0])), 1)}
    res["mesh"] = {"tets": int(m.mesh.t.shape[1]), "h": h}
    if keep:
        res["_model"], res["_fields"] = m, fields
    return res


# ------------------------------------------------------------------------------- fork
def fork(k, comp, material="A6061-T6", h=5.0, curvature=14, keep=False):
    """comp: the fork Component in its own frame (Z up the steerer)."""
    from .wheels import FRONT_HUB
    m = Model(comp.shape, material, h, curvature)
    m.edges = _weld_edges(m.mesh, getattr(comp, "slots", ()))
    std = k.std
    d0, d1 = std.headset.steerer_lower_d, std.headset.steerer_upper_d
    ztop = std.headset.lower_stack + k.head_tube_len
    ax = _v(comp.ports["front_axle"].loc.position)
    o = std.front_axle.old / 2
    ez, ey = (0, 0, 1), np.array([0, 1.0, 0])
    m.grip("head", lambda x: _axis_sel((0, 0, 0), ez, d0 / 2, 0.2, 9)(x)
           | _axis_sel((0, 0, 0), ez, d1 / 2, ztop - 8, ztop + 30)(x), (0, 0, 0))
    m.grip("axle", lambda x: _axis_sel(ax, ey, 5.5, o - 1, o + 12)(x) | _axis_sel(ax, ey, 6.1, -o - 12, -o + 1)(x), ax)
    fm = comp.ports["flat_mount_front"].loc
    pc, pn, px = _v(fm.position), _v(fm.z_axis.direction), _v(fm.x_axis.direction)
    m.grip("mount", lambda x: (np.abs(pn @ (x - pc[:, None])) < 0.2) & (np.abs(px @ (x - pc[:, None])) < 22)
           & (np.abs(x[1] - pc[1]) < 8), pc)
    m.excluded = _grip_nodes(m)
    mo = free("axle") + free("mount")
    # brake: 1000 N at the tyre, rearward and perpendicular to the steerer; the caliper takes the
    # wheel's torque as a tangential force on the rotor, the axle the rest
    B = 1000.0
    rw = k.wheel_r
    G = ax + np.array([0, 0, -rw])
    r_eff = std.brake.rotor_front / 2 - 8.0
    rad = pc + pn * 15.0 - ax; rad[1] = 0
    rad = rad / np.linalg.norm(rad)
    tang = np.cross(ey, rad)                              # rotation sense of a wheel rolling forward (+Y omega)
    Fg = np.array([-B, 0, 0])
    Fc = tang * (np.cross(G - ax, Fg)[1] * -1.0) / r_eff * np.sign(np.cross(rad, tang)[1])
    Pc = ax + rad * r_eff; Pc[1] = FRONT_HUB.rotor_z
    if np.cross(Pc - ax, Fc)[1] * np.cross(G - ax, Fg)[1] < 0:
        Fc = -Fc
    c = m.solve({"bend": [("axle", np.array([620.0, 0, 0]), ax)],
                 "brake": [("axle", Fg, G), ("axle", -Fc, Pc), ("mount", Fc, Pc)]}, mo)
    sb = c["bend"].stress()
    rules, fields = [], {}
    fat = _fatigue(m, [sb, -sb], -1, material, True)
    rules.append(_rule("fork.bending", fat, c["bend"].q[0], "ISO 4210-6 5.5 曲げ疲労 ±620 N（前車軸）"))
    fields["bending"] = fat["_field"]
    s6 = 0.6 * c["brake"].stress()
    fat = _fatigue(m, [np.zeros_like(s6), s6], 0, material, True)
    for z in fat:                                        # 24 000 cycles: the weld class gains (120/24)^(1/3)
        if z == "weld_toe":
            f = (CYCLES / 2.4e4) ** (1 / 3)
            fat[z]["allow_MPa"] = round(fat[z]["allow_MPa"] * f, 1)
            fat[z]["util"] = round(fat[z]["util"] / f, 3)
            fat[z]["spots"] = [[round(q[0] / f, 2)] + q[1:] for q in fat[z]["spots"]]
    rules.append(_rule("fork.brake_fatigue", fat, basis="ISO 4210-6 5.6 ディスクブレーキ台座 0..600 N（タイヤ外周）"))
    fields["brake"] = fat["_field"]
    rules.append(_static(m, "fork.static_bending", 1200 / 620.0 * sb, material, "ISO 4210-6 5.3 静曲げ 1200 N"))
    rules.append(_static(m, "fork.brake_static", c["brake"].stress(), material, "ISO 4210-6 5.6 制動 1000 N 静的"))
    res = _summary(rules)
    res["mesh"] = {"tets": int(m.mesh.t.shape[1]), "h": h}
    res["stiffness"] = {"fore_aft_N_per_mm": round(620 / abs(float(c["bend"].q[0])), 1)}
    if keep:
        res["_model"], res["_fields"] = m, fields
    return res


def _static(m, name, s, material, basis):
    vm = von_mises(s)
    _, surf = m.edges
    idx = surf[~m.excluded[surf]]
    i = idx[np.argsort(-vm[idx])[min(len(idx) // 1000, len(idx) - 1)]]     # 99.9th percentile of the surface
    y = MATERIALS[material].yield_MPa
    z = {"static": {"range_MPa": round(float(vm[i]), 1), "allow_MPa": y, "util": round(float(vm[i]) / y, 3),
                    "at": [round(float(v), 1) for v in m.mesh.p[:, i]]}}
    return {"rule": name, "zones": z, "pass": z["static"]["util"] <= 1, "basis": basis}


# ------------------------------------------------------------------------------ crank arm
def crank(shape, L, z_face, side=1, material="A7075-T6", h=3.5, keep=False, bore_r=12.05):
    """One arm in the BB frame (Z = spindle axis, pedal at x = L): spindle bore held, 1800 N
    at 65 mm outboard of the pedal face, crank 45 deg below horizontal (4.6.2)."""
    m = Model(shape, material, h, 16)
    m.edges = concave_edge_nodes(m.mesh)
    ez = np.array([0, 0, 1.0])
    m.grip("spindle", _axis_sel((0, 0, 0), ez, bore_r, -200, 200), (0, 0, 0))
    m.grip("pedal", _axis_sel((L, 0, 0), ez, 7.0, -200, 200), (L, 0, z_face))
    m.excluded = _grip_nodes(m, 3.0)
    a = math.radians(45)
    F = 1800.0 * np.array([math.sin(a), math.cos(a), 0])    # along and across the arm
    c = m.solve({"f": [("pedal", F, np.array([L, 0, z_face + side * 65.0]))]}, free("pedal"))["f"]
    s = c.stress()
    fat = _fatigue(m, [np.zeros_like(s), s], 0, material, False)
    res = _summary([_rule("crank.fatigue45", fat, np.linalg.norm(c.q[[0, 2, 4]]), "ISO 4210-8 4.6 クランク45° 1800 N（ペダル面から65 mm外側）")])
    res["mesh"] = {"tets": int(m.mesh.t.shape[1]), "h": h}
    if keep:
        res["_model"], res["_fields"] = m, {"fatigue45": fat["_field"]}
    return res


# ------------------------------------------------------------------------------- seat post
def seatpost(shape, d, exposure, cx, length, material="A7075-T6", h=4.0, keep=False):
    """Post in its own frame (Z up the post, clamp centre near the origin) held at the minimum
    insertion; 1200 N repeated and 2000 N static, axis 73 deg."""
    m = Model(shape, material, h, 18)
    m.edges = concave_edge_nodes(m.mesh)
    m.grip("collar", lambda x: _axis_sel((0, 0, 0), (0, 0, 1), d / 2, -length - 1, -exposure)(x), (0, 0, -exposure))
    m.grip("clamp", lambda x: _axis_sel((-cx, 0, 0), (0, 1, 0), HEAD_R, -40, 40)(x) & (x[2] < 0), (-cx, 0, 0))
    m.excluded = _grip_nodes(m, 3.0)
    t = math.radians(90 - 73)
    down = np.array([math.sin(t), 0, -math.cos(t)])         # world vertical in the post frame (post leans back)
    back = np.array([-math.cos(t), 0, -math.sin(t)])
    ext = back * math.cos(math.radians(10)) + down * math.sin(math.radians(10))
    P = np.array([-cx, 0, 0.0])
    c = m.solve({"f": [("clamp", 1200 * down, P + ext * 70.0)], "s": [("clamp", 2000 * down, P)]}, free("clamp"))
    s = c["f"].stress()
    fat = _fatigue(m, [np.zeros_like(s), s], 0, material, False)
    rules = [_rule("seatpost.fatigue", fat, basis="ISO 4210-9 4.5.2 疲労 0..1200 N（クランプの70 mm後方、最小挿入）"),
             _static(m, "seatpost.static", c["s"].stress(), material, "ISO 4210-9 4.5.3 静荷重 2000 N")]
    res = _summary(rules)
    res["mesh"] = {"tets": int(m.mesh.t.shape[1]), "h": h}
    # vertical compliance at the saddle clamp (comfort)
    u = c["s"].q
    res["stiffness"] = {"clamp_N_per_mm": round(2000 / abs(float(np.array([u[0], u[2], u[4]]) @ down)), 1)}
    if keep:
        res["_model"], res["_fields"] = m, {"fatigue": fat["_field"]}
    return res
