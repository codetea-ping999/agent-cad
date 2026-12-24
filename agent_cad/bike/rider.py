"""Rider model and bike fit: the human is the first input of the skeleton.

Ergonomic design order (the rider fixes the contact points, the frame follows):

1. Body dimensions -- ``Rider`` -- from the AIST Japanese body-dimension database 2003
   (young adults, 49 men / 48 women; mean, SD, 5/50/95th percentiles) and the AIST hand
   database; dimensions that database does not hold are estimated from stature with the
   proportions named on each field.
2. Contact points -- ``solve_fit`` -- saddle (sit point), pedals (crank length) and hands
   (hood grip) from target joint angles, using a planar link model of the rider:
   knee flexion 25-35 deg at bottom dead centre (Holmes 1994 et al., the only "scientifically
   based" fit rule per Holliday & Swart 2021), knee over pedal spindle (KOPS) at 3 o'clock,
   torso (back angle) 50 deg and hip-shoulder-elbow 69 deg on the hoods (Retül ranges,
   calibrated on production frames -- see LEVELS),
   elbow 20-30 deg flexed (Burt 2014). Crank length 20 % of leg length (Martin & Spirduso
   2001), bar width = shoulder (biacromial) breadth, brake-lever reach from hand length.
3. Frame -- ``design`` -- stack, reach, seat angle, seat-tube length, top-tube slope (for
   standover) and spacers are solved so the built bike puts the contact points there.
4. Verification -- ``checks.ergonomics`` -- re-solves the rider's posture on the *built*
   assembly (actual saddle, lever and pedal positions) through a full crank revolution.

Coordinates: bike side view, X forward, Z up, origin at the BB centre (the skeleton's).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field, replace, asdict
from build123d import Vector

# ------------------------------------------------------------------------------ body data
# AIST 2003 young adults (20-35 y): p50 values; stature also as p5/p95 for scaling.
# item numbers: 2 身長, 19 股下高, 5 肩峰高, 16 転子外突高, 21 膝蓋骨中央高, 24 上腕長, 25 前腕長, 1 体重
_AIST2003 = {
    "male": dict(stature=(1592.8, 1695.0, 1792.6), crotch_h=747.0, acromion_h=1369.0, trochanter_h=825.0,
                 patella_h=452.5, upper_arm=315.0, forearm=252.0, mass_kg=63.6, hand_len=189.1),
    "female": dict(stature=(1497.1, 1583.0, 1641.3), crotch_h=705.0, acromion_h=1271.0, trochanter_h=777.8,
                   patella_h=415.0, upper_arm=294.0, forearm=227.0, mass_kg=51.5, hand_len=174.4),
}
# hand_len: AIST hand database, L01 手長（茎突点より）p50, men n=327 / women n=203.
# Not in those tables -> proportions of stature (AIST 1997-98 data, 肩峰幅 348.2 / 足長 228.6 /
# 外果高 58.7 over 身長 1493.4; consistent with Drillis & Contini's segment proportions).
BIACROMIAL_R = 0.233
FOOT_R = 0.153
ANKLE_R = 0.039
PCT = {5: 0, 50: 1, 95: 2}


@dataclass(frozen=True)
class Rider:
    name: str = "AIST2003 男性 50%ile"
    stature: float = 1695.0
    crotch_h: float = 747.0           # inseam, barefoot standing
    acromion_h: float = 1369.0
    trochanter_h: float = 825.0       # ~ hip-joint height
    patella_h: float = 452.5
    upper_arm: float = 315.0
    forearm: float = 252.0
    hand_len: float = 189.1
    biacromial: float = 0.0           # 0 -> BIACROMIAL_R x stature
    foot_len: float = 0.0             # 0 -> FOOT_R x stature
    ankle_h: float = 0.0              # 0 -> ANKLE_R x stature
    mass_kg: float = 63.6
    source: str = "AIST 人体寸法DB 2003 青年男性 p50"
    sex: str = "male"                 # selects the body-shape table (anatomy.BODY)

    @staticmethod
    def aist(sex: str = "male", pct: int = 50) -> "Rider":
        """A rider of the AIST 2003 p50 proportions scaled to the stature percentile `pct`
        (5/50/95). Scaling whole proportions keeps one coherent body; mixing the per-item
        percentiles would not."""
        d = dict(_AIST2003[sex])
        h = d.pop("stature")
        k = h[PCT[pct]] / h[1]
        mass = d.pop("mass_kg") * k ** 3
        out = {key: v * k for key, v in d.items()}
        label = "男性" if sex == "male" else "女性"
        return Rider(name=f"AIST2003 {label} {pct}%ile", stature=h[PCT[pct]], mass_kg=round(mass, 1), sex=sex,
                     source=f"AIST 人体寸法DB 2003 青年{label} p50 の比率を身長 p{pct} に拡縮", **out)

    # derived segment lengths (link model)
    @property
    def shoulder_w(self):
        return self.biacromial or BIACROMIAL_R * self.stature

    @property
    def foot(self):
        return self.foot_len or FOOT_R * self.stature

    @property
    def ankle(self):
        return self.ankle_h or ANKLE_R * self.stature

    @property
    def knee_h(self):                 # knee joint line ~15 mm below the patella centre
        return self.patella_h - 15.0

    @property
    def thigh(self):
        return self.trochanter_h - self.knee_h

    @property
    def shank(self):
        return self.knee_h - self.ankle

    @property
    def torso(self):                  # hip joint -> shoulder joint (joint ~40 mm under acromion)
        return self.acromion_h - 40.0 - self.trochanter_h

    @property
    def ankle_to_ball(self):          # lateral malleolus -> 1st MTP, along the sole
        return 0.53 * self.foot

    @property
    def ball_to_toe(self):            # 1st MTP -> shoe toe (foot 0.27 + shoe 15 mm)
        return 0.27 * self.foot + 15.0

    @property
    def grip(self):                   # wrist -> centre of the hand's grip on the hood
        return 0.40 * self.hand_len

    @property
    def pelvis_r(self):               # sit bone -> hip joint
        return 0.056 * self.stature


@dataclass(frozen=True)
class FitTargets:
    """Target posture (the design point) and the acceptance ranges checked on the build."""
    knee_bdc: float = 30.0            # knee flexion at max extension, deg (25-35)
    knee_range: tuple = (25.0, 35.0)
    kops: float = 0.0                 # anterior knee ahead of the pedal spindle at 3 o'clock, mm
    kops_range: tuple = (-20.0, 20.0)
    torso: float = 50.0               # back angle (hip-shoulder line above horizontal), hands on hoods
    torso_range: tuple = (45.0, 55.0)
    shoulder: float = 69.0            # hip-shoulder-elbow angle (Retül "shoulder angle to elbow")
    shoulder_range: tuple = (60.0, 70.0)
    elbow: float = 25.0               # flexion (Burt 2014: 20-30 on the hoods)
    elbow_range: tuple = (15.0, 30.0)
    hip_min: float = 50.0             # min torso-thigh angle at TDC (Burt 2014: 55-65 road; >= 50 accepted)
    standover_min: float = 20.0       # crotch above top tube (shoes on, 15 mm sole)
    shoe_sole: float = 15.0
    stack_sole: float = 22.0          # pedal spindle -> plantar foot surface (pedal 6 + cleat 8 + sole 8)
    crank_pct_leg: float = 0.20       # Martin & Spirduso 2001: 20 % of leg (trochanter height)
    cranks: tuple = (160.0, 165.0, 170.0, 172.5, 175.0)
    bar_widths: tuple = (360.0, 380.0, 400.0, 420.0, 440.0)    # AC-1302 family (shared tools; 360 added 2026-12-14)
    lever_reach_k: float = 0.42       # finger reach from the drop to the blade <= k x hand length
    level: str = "hobby"              # riding level (LEVELS): sets the design torso lean

    @staticmethod
    def for_level(level: str = "hobby", **kw) -> "FitTargets":
        L = LEVELS[level]
        return FitTargets(torso=L["torso"], torso_range=L["torso_range"], shoulder=L["shoulder"],
                          shoulder_range=L["shoulder_range"], level=level, **kw)


# Riding level -> torso lean on the hoods (deg above horizontal). Pruitt & Matheny 2006:
# fitness 40-50, racing 30-45; recreational riders sit ~5 deg more upright than
# professionals on the same grip (PLOS ONE 2020, 15:e0237768). Racers reach further: trunk to
# upper-arm angle measured 112 +- 7 deg in competitive riders (Holliday & Swart 2021).
# Racers run longer, steeper (inverted) stems to get the bar low: stem = (length, angle).
# Only 90 mm / 6 deg is released (AC-1001); the others are dimension variants of it.
# Calibration (2026-12-15, user-approved): the hobby targets are set from two independent sources.
# Retül (Specialized's fit system) defines back angle = hip-shoulder line vs horizontal, recommended
# 50-65 (measured 50 +- 8, Branco et al. 2022) and shoulder angle to elbow = hip-shoulder-elbow,
# recommended 60-70 (Scoz et al. 2021). This model's rider placed on seven production race frames
# sized for 169.5 cm (benchmark.py: Specialized, BMC, Giant, Felt, Cannondale x2, Trek) sits at
# torso 48-50 / shoulder 67-69. The former 45 / 80 lay outside both and gave reach +78 mm.
# Amateur / pro keep their earlier values: not yet calibrated (the model reads the torso high for
# low positions -- open item).
LEVELS = {
    "hobby":   dict(torso=50.0, torso_range=(45.0, 55.0), shoulder=69.0, shoulder_range=(60.0, 70.0), stem=(90.0, 6.0),
                    label="ホビーライダー（フィットネス）"),
    "amateur": dict(torso=40.0, torso_range=(35.0, 45.0), shoulder=83.0, shoulder_range=(75.0, 115.0), stem=(100.0, 10.0),
                    label="アマチュアレーサー"),
    "pro":     dict(torso=35.0, torso_range=(30.0, 40.0), shoulder=86.0, shoulder_range=(75.0, 115.0), stem=(110.0, 17.0),
                    label="選手（ロードレース）"),
}


# ------------------------------------------------------------------------------ geometry
def _v(a, b):
    return (b[0] - a[0], b[1] - a[1])


def _len(v):
    return math.hypot(v[0], v[1])


def _ang(u, v):
    c = (u[0] * v[0] + u[1] * v[1]) / (_len(u) * _len(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def knee_ik(hip, ankle, thigh, shank, forward=True):
    """Knee of a two-link leg (planar). The knee bends forward (toward +X)."""
    d = _v(hip, ankle)
    L = _len(d)
    L = min(L, thigh + shank - 1e-6)
    a = (thigh ** 2 - shank ** 2 + L ** 2) / (2 * L)
    h = math.sqrt(max(thigh ** 2 - a ** 2, 0.0))
    ux, uz = d[0] / _len(d), d[1] / _len(d)
    px, pz = hip[0] + a * ux, hip[1] + a * uz
    # perpendicular toward +X
    nx, nz = (uz, -ux) if uz < 0 else (-uz, ux)
    if nx < 0:
        nx, nz = -nx, -nz
    return (px + h * nx, pz + h * nz)


def foot_angle(theta_deg):
    """Sole angle (heel up, deg) through the stroke: ~10 deg at 3 o'clock, ~18 at BDC."""
    return 10.0 + 8.0 * math.sin(math.radians(theta_deg))


def pedal_xy(crank, theta_deg):
    """Pedal spindle in side view; theta 0 = forward horizontal, 90 = bottom (BDC)."""
    a = math.radians(theta_deg)
    return (crank * math.cos(a), -crank * math.sin(a))


def ankle_xy(r: Rider, t: FitTargets, pedal, theta_deg):
    fa = math.radians(foot_angle(theta_deg))
    fwd = (math.cos(fa), -math.sin(fa))            # along the sole, toward the toe
    up = (math.sin(fa), math.cos(fa))
    ball = (pedal[0] + up[0] * t.stack_sole, pedal[1] + up[1] * t.stack_sole)
    return (ball[0] - fwd[0] * r.ankle_to_ball + up[0] * r.ankle, ball[1] - fwd[1] * r.ankle_to_ball + up[1] * r.ankle)


# Share of the trunk's forward lean taken by the pelvis (the rest by the lumbar spine).
# Muyor et al. 2022 (Sensors 22:9346, 12 competitive cyclists, Optitrack): sacral tilt
# 15.1 -> 27.8 deg (+12.7) while the lumbar curve went from -26.8 (lordosis) to +15.1
# (flexion, +41.9) and the thoracic curve 37.7 -> 35.8: pelvis ~0.24 of the total.
PELVIS_K = 0.24


def hip_xy(r: Rider, sit, torso_deg):
    tilt = math.radians(PELVIS_K * (90.0 - torso_deg))   # pelvis rolls forward with the torso
    return (sit[0] + r.pelvis_r * math.sin(tilt), sit[1] + r.pelvis_r * math.cos(tilt))


def knee_flexion(hip, knee, ankle):
    return 180.0 - _ang(_v(knee, hip), _v(knee, ankle))


def leg_cycle(r: Rider, t: FitTargets, sit, crank, torso_deg, step=5.0):
    """Joint positions/angles through one revolution."""
    hip = hip_xy(r, sit, torso_deg)
    out = []
    th = 0.0
    while th < 360.0:
        p = pedal_xy(crank, th)
        an = ankle_xy(r, t, p, th)
        kn = knee_ik(hip, an, r.thigh, r.shank)
        out.append({"theta": th, "pedal": p, "ankle": an, "knee": kn, "hip": hip,
                    "knee_flex": knee_flexion(hip, kn, an),
                    "reach_ok": _len(_v(hip, an)) <= r.thigh + r.shank})
        th += step
    return out


def kops_offset(r: Rider, t: FitTargets, sit, crank, torso_deg):
    """Anterior knee (joint + 0.12 x thigh ahead, ~ kneecap front) minus the pedal spindle,
    horizontal, with the crank forward (3 o'clock)."""
    hip = hip_xy(r, sit, torso_deg)
    p = pedal_xy(crank, 0.0)
    kn = knee_ik(hip, ankle_xy(r, t, p, 0.0), r.thigh, r.shank)
    return kn[0] + 0.12 * r.thigh - p[0]


def min_knee_flex(r, t, sit, crank, torso_deg):
    return min(c["knee_flex"] for c in leg_cycle(r, t, sit, crank, torso_deg, 2.0))


def arm_point(r: Rider, shoulder, torso_deg, shoulder_deg, elbow_deg):
    """Hood grip point from the shoulder, given torso, shoulder and elbow angles."""
    ua = math.radians(torso_deg + 180.0 + shoulder_deg)
    elbow = (shoulder[0] + r.upper_arm * math.cos(ua), shoulder[1] + r.upper_arm * math.sin(ua))
    fa = ua + math.radians(elbow_deg)
    wrist = (elbow[0] + r.forearm * math.cos(fa), elbow[1] + r.forearm * math.sin(fa))
    grip = (wrist[0] + r.grip * math.cos(fa), wrist[1] + r.grip * math.sin(fa))
    return elbow, wrist, grip


def arm_ik(r: Rider, shoulder, grip, elbow_deg):
    """Elbow for a given shoulder -> grip with the arm's own geometry (elbow bends down)."""
    fore = r.forearm + r.grip
    d = _v(shoulder, grip)
    L = _len(d)
    a = (r.upper_arm ** 2 - fore ** 2 + L ** 2) / (2 * L)
    h = math.sqrt(max(r.upper_arm ** 2 - a ** 2, 0.0))
    ux, uz = d[0] / L, d[1] / L
    px, pz = shoulder[0] + a * ux, shoulder[1] + a * uz
    nx, nz = (uz, -ux)
    if nz > 0:
        nx, nz = -nx, -nz
    return (px + h * nx, pz + h * nz)


def arm_reach(r: Rider, elbow_deg):
    """Shoulder-to-grip distance with the elbow flexed elbow_deg."""
    fore = r.forearm + r.grip
    return math.sqrt(r.upper_arm ** 2 + fore ** 2 + 2 * r.upper_arm * fore * math.cos(math.radians(elbow_deg)))


def solve_torso(r: Rider, hip, grip, elbow_deg):
    """Torso angle that puts the hands on `grip` with the elbow at elbow_deg: the shoulder is
    on the circle (hip, torso) and on the circle (grip, arm reach); the upper solution."""
    D = arm_reach(r, elbow_deg)
    d = _v(hip, grip)
    L = _len(d)
    a = (r.torso ** 2 - D ** 2 + L ** 2) / (2 * L)
    h = math.sqrt(max(r.torso ** 2 - a ** 2, 0.0))
    ux, uz = d[0] / L, d[1] / L
    px, pz = hip[0] + a * ux, hip[1] + a * uz
    nx, nz = -uz, ux
    if nz < 0:
        nx, nz = -nx, -nz
    sh = (px + h * nx, pz + h * nz)
    return math.degrees(math.atan2(sh[1] - hip[1], sh[0] - hip[0])), sh


# ------------------------------------------------------------------------------ the fit
@dataclass
class Fit:
    rider: Rider
    targets: FitTargets
    crank: float
    bar_width: float
    sit: tuple                # saddle sit point (sit bones on the saddle top)
    hip: tuple
    shoulder: tuple
    grip: tuple               # hood grip (palm) point
    lever_reach_max: float
    leg_len: float

    @property
    def saddle_height(self):          # BB -> sit point
        return _len(self.sit)

    def report(self):
        s = self
        return {"rider": asdict(s.rider), "crank_mm": s.crank, "bar_width_mm": s.bar_width,
                "sit_point": [round(v, 1) for v in s.sit], "hood_grip": [round(v, 1) for v in s.grip],
                "saddle_height_bb_to_sit": round(s.saddle_height, 1),
                "saddle_to_hood_reach": round(s.grip[0] - s.sit[0], 1),
                "saddle_to_hood_drop": round(s.sit[1] - s.grip[1], 1),
                "lever_reach_max_mm": round(s.lever_reach_max, 1),
                "cross_check": {
                    "LeMond_0.883xinseam": round(0.883 * s.rider.crotch_h, 1),
                    "Hamley_1.09xinseam_saddle_to_pedal": round(1.09 * s.rider.crotch_h, 1),
                    "this_saddle_to_pedal": round(s.saddle_height + s.crank, 1),
                    "Holliday_saddle_to_pedal_pct_leg(97.1±2.2)": round(100 * (s.saddle_height + s.crank) /
                                                                         s.rider.trochanter_h, 1)}}


def _nearest(v, options):
    return min(options, key=lambda o: abs(o - v))


def solve_fit(r: Rider = Rider(), t: FitTargets = FitTargets()) -> Fit:
    crank = _nearest(t.crank_pct_leg * r.trochanter_h, t.cranks)
    bar = _nearest(r.shoulder_w, t.bar_widths)
    # saddle: 2 equations (knee flexion at BDC, KOPS) in 2 unknowns (sit x, z) -- Newton
    sx, sz = -150.0, 0.8 * r.crotch_h
    for _ in range(40):
        f1 = min_knee_flex(r, t, (sx, sz), crank, t.torso) - t.knee_bdc
        f2 = kops_offset(r, t, (sx, sz), crank, t.torso) - t.kops
        e = 0.5
        a11 = (min_knee_flex(r, t, (sx + e, sz), crank, t.torso) - t.knee_bdc - f1) / e
        a12 = (min_knee_flex(r, t, (sx, sz + e), crank, t.torso) - t.knee_bdc - f1) / e
        a21 = (kops_offset(r, t, (sx + e, sz), crank, t.torso) - t.kops - f2) / e
        a22 = (kops_offset(r, t, (sx, sz + e), crank, t.torso) - t.kops - f2) / e
        det = a11 * a22 - a12 * a21
        dx = (f1 * a22 - f2 * a12) / det
        dz = (a11 * f2 - a21 * f1) / det
        m = math.hypot(dx, dz)
        if m > 40.0:                              # damped: never jump into the over-extended (flat) zone
            dx, dz = dx * 40.0 / m, dz * 40.0 / m
        sx, sz = sx - dx, sz - dz
        if abs(f1) < 0.01 and abs(f2) < 0.05:
            break
    sit = (sx, sz)
    hip = hip_xy(r, sit, t.torso)
    shoulder = (hip[0] + r.torso * math.cos(math.radians(t.torso)), hip[1] + r.torso * math.sin(math.radians(t.torso)))
    _, _, grip = arm_point(r, shoulder, t.torso, t.shoulder, t.elbow)
    return Fit(r, t, crank, bar, sit, hip, shoulder, grip, t.lever_reach_k * r.hand_len, r.trochanter_h)


# ------------------------------------------------------------------------------ cockpit / frame
HOOD_GRIP_UP = 22.0


LEVER_S = 6.5                 # lever band centre on the hood bend, mm past its start (keeps the grip where the frame was fitted)


def road_bar(width=400.0, **kw):
    """The complete bike's drop bar: the ergonomic bar AC-1303 (parts/handlebar_family.ergo) --
    thick tops, hoods toed in along the forearms, one long flared R74 drop curve."""
    from ..parts.handlebar_family import ergo
    return ergo(width, **kw)


def hood_offset(bar_params):
    """Hood grip point relative to the bar clamp centre (bar frame = world, bar level): the
    centre of the hand wrapped round the lever hood, 25 mm along the bar from the lever's band
    and HOOD_GRIP_UP above the bar axis (the hood top is 38 mm up; see fittings.lever)."""
    from ..parts import handlebar as hb
    b2 = [s for s in hb.path(bar_params, 1) if s.name == "B2"][0]
    p, t = (Vector(*v) for v in b2.point(LEVER_S))
    q = p + t * 25.0 + (Vector(0, 0, 1) - t * t.Z).normalized() * HOOD_GRIP_UP
    return (q.X, q.Z), q.Y


SIT_LOCAL = (-30.0, 44.0)     # sit point in the saddle frame (rail clamp origin): fittings.saddle


@dataclass
class Design:
    fit: Fit
    geometry: object          # FrameGeometry
    bar: object               # HandlebarParams
    crank: float
    spacer: float
    clamp: tuple              # saddle rail-clamp point (saddle frame origin), world XZ
    rail_offset: float        # saddle ahead of the post's cradle along the rails (+ = forward), mm
    post_setback: float
    notes: list = field(default_factory=list)
    std: object = None        # RoadStandards with this rider's wheel and crank
    stem: object = None       # StemParams (level preset)

    def report(self):
        g = self.geometry
        return {"fit": self.fit.report(), "frame": {"stack": round(g.stack, 1), "reach": round(g.reach, 1),
                                                  "seat_angle": round(g.seat_angle, 2),
                                                  "seat_tube_c_top": round(g.seat_tube_c_top, 1),
                                                  "top_tube_drop": round(g.top_tube_drop, 1)},
                "cockpit": {"stem_length": g.stem_length, "stem_angle": g.stem_angle, "spacers": self.spacer, "post_setback": self.post_setback, "bar_width": self.bar.width,
                            "crank": self.crank}, "saddle_rail_offset_mm": round(self.rail_offset, 1),
                "wheel_bsd": self.std.wheel.bsd, "notes": self.notes}


WHEEL_650B = 584.0
# narrow bars have short tops: the swaged taper and butt must end before the shoulder bend,
# so the full-diameter clamp zone shrinks (AC-1302 family: 380 -> 100, 360 -> 80, only a stem fits)
BAR_CLAMP_ZONE = {360.0: 80.0, 380.0: 100.0}


def design(r: Rider = Rider(), t: FitTargets = FitTargets(), base=None, stem=None, bar=None, std=None,
           post_setbacks=(20.0, 25.0, 0.0), ht_min=95.0, seat_angle_range=(72.0, 75.0),
           proportional=True) -> Design:
    """Solve the frame and cockpit for rider r: contact points first, frame after.

    A short rider on 700C wheels can need a head tube shorter than the bearings allow (the
    hoods sit low, the fork is long). Then, in order: the same posture on 650B wheels
    (ISO 584, as small production road frames do), then a torso up to the top of its range."""
    from .geometry import FrameGeometry
    from .standards import ROAD_DISC
    base = base or FrameGeometry()
    std = std or ROAD_DISC
    errors = []
    lo, hi = t.torso_range
    if stem is None:
        from ..parts.stem import StemParams
        ln, ang = LEVELS[t.level]["stem"]
        stem = StemParams(length=ln, angle_deg=ang)
    if proportional:
        return _proportional(r, t, base, stem, bar, std, post_setbacks, ht_min, seat_angle_range)
    torsos = [x for x in (t.torso, t.torso + 2.5, t.torso + 5.0, hi) if x <= hi]
    # racers raise the torso before going to small wheels; fitness riders keep their posture
    order = ([(tor, b) for b in (std.wheel.bsd, WHEEL_650B) for tor in torsos] if t.level != "hobby" else
             [(tor, b) for tor in torsos for b in (std.wheel.bsd, WHEEL_650B)])
    for torso, bsd in order:
        st = std if bsd == std.wheel.bsd else replace(std, wheel=replace(std.wheel, bsd=bsd))
        dz = (std.wheel.tyre_od - st.wheel.tyre_od) / 2       # same BB height and crown clearance
        b = replace(base, bb_drop=base.bb_drop - dz, fork_a2c=base.fork_a2c - dz)
        try:
            d = _design(r, replace(t, torso=torso), b, stem, bar, st, post_setbacks, ht_min, seat_angle_range)
        except ValueError as e:
            errors.append(f"torso {torso}° / BSD {bsd:.0f}: {e}")
            continue
        if bsd != std.wheel.bsd:
            d.notes.insert(0, f"700C ではヘッドチューブが {ht_min:.0f} mm 未満になるため 650B（ISO 584）を採用")
        if torso != t.torso:
            d.notes.insert(0, f"前傾を {t.torso:.0f}° から {torso:.1f}° に起こした（範囲内）")
        return d
    raise ValueError(f"{r.name}: 解なし -- " + " / ".join(errors))


# ------------------------------------------------------------------------------ size-proportional design
# Production practice (benchmark.py, 2026-12-15), applied size by size:
# - Cannondale / Felt / Specialized change head angle and fork offset with size and keep the trail
#   (BMC keeps 63 mm on every size); makers' median trail is 57 mm. The head angle follows the
#   makers' regression on stack (70.7 deg at 470 -> 73.2 deg at 600).
# - Makers keep frame reach on one line of stack (SD 3.6 mm) and fit the rider with the stem:
#   Tarmac SL8 70 -> 110 mm, BMC 90 -> 120 mm. Same here for the hobby level (the level
#   calibrated on those frames); racers keep their level stem.
# - Makers stay on 700C down to the smallest size (EVO 44: 144-154 cm riders): every torso
#   in range is tried on 700C before 650B.
TRAIL_TARGET = 57.0
FORK_OFFSETS = (43.0, 45.0, 47.0, 50.0, 53.0, 55.0)
STEM_LENGTHS = (70.0, 80.0, 90.0, 100.0, 110.0)
RELEASED_STEM, STEM_TIE = 90.0, 2.0      # AC-1001 as drawn; mm of reach error it may lose by
HTA_RANGE = (70.5, 73.5)


def market_head_angle(stack):
    from .benchmark import head_angle_at_stack
    return min(max(round(head_angle_at_stack(stack), 1), HTA_RANGE[0]), HTA_RANGE[1])


def offset_for_trail(head_angle, wheel_r, target=TRAIL_TARGET):
    a = math.radians(head_angle)
    return min(FORK_OFFSETS, key=lambda o: abs((wheel_r * math.cos(a) - o) / math.sin(a) - target))


def _proportional(r, t, base, stem, bar, std, post_setbacks, ht_min, seat_angle_range) -> Design:
    from ..parts.stem import StemParams
    from .benchmark import reach_at_stack
    lo, hi = t.torso_range
    # the top of the range is left out: the built bike re-solves the posture and lands a little off
    torsos = [x for x in (t.torso, t.torso + 2.5, t.torso + 5.0) if x < hi]
    stems = ([replace(stem, length=L) for L in STEM_LENGTHS] if t.level == "hobby" else [stem])
    errors = []
    for bsd in (std.wheel.bsd, WHEEL_650B):
        st = std if bsd == std.wheel.bsd else replace(std, wheel=replace(std.wheel, bsd=bsd))
        dz = (std.wheel.tyre_od - st.wheel.tyre_od) / 2
        wr = st.wheel.tyre_od / 2
        for torso in torsos:
            tt = replace(t, torso=torso)
            best = None
            for sp in stems:
                g = replace(base, bb_drop=base.bb_drop - dz, fork_a2c=base.fork_a2c - dz)
                try:
                    d = None
                    for _ in range(3):           # head angle depends on stack, stack (weakly) on head angle
                        d = _design(r, tt, g, sp, bar, st, post_setbacks, ht_min, seat_angle_range)
                        ha = market_head_angle(d.geometry.stack)
                        if abs(ha - g.head_angle) < 0.05:
                            break
                        g = replace(g, head_angle=ha, fork_offset=offset_for_trail(ha, wr))
                        d = None
                    if d is None:
                        d = _design(r, tt, g, sp, bar, st, post_setbacks, ht_min, seat_angle_range)
                except ValueError as e:
                    errors.append(f"torso {torso}° / BSD {bsd:.0f} / stem {sp.length:.0f}: {e}")
                    continue
                err = d.geometry.reach - reach_at_stack(d.geometry.stack)[0]
                # the released 90 mm stem wins a near tie: makers' own scatter on that line is SD 3.6 mm
                cost = abs(err) - (STEM_TIE if sp.length == RELEASED_STEM else 0.0)
                if best is None or cost < best[2]:
                    best = (err, d, cost)
            if best is None:
                continue
            d = best[1]
            g = d.geometry
            d.notes.insert(0, f"サイズ別設計：ヘッド角 {g.head_angle:.1f}°・フォークオフセット {g.fork_offset:.0f} mm"
                              f"（トレール目標 {TRAIL_TARGET:.0f} mm）、ステム {g.stem_length:.0f} mm"
                              f"（リーチは市販車のスタック–リーチ線に対し {best[0]:+.0f} mm）")
            if bsd != std.wheel.bsd:
                d.notes.insert(0, f"700C では前傾を範囲内で起こしてもヘッドチューブが {ht_min:.0f} mm 未満のため 650B（ISO 584）を採用")
            if torso != t.torso:
                d.notes.insert(0, f"前傾を {t.torso:.0f}° から {torso:.1f}° に起こした（範囲内）")
            return d
    raise ValueError(f"{r.name}: 解なし -- " + " / ".join(errors[-6:]))


def _design(r, t, base, stem, bar, std, post_setbacks, ht_min, seat_angle_range) -> Design:
    from ..parts.stem import StemParams, frame as stem_frame
    stem = stem or StemParams()
    fit = solve_fit(r, t)
    bar = replace(bar, width=fit.bar_width, clamp_zone_w=BAR_CLAMP_ZONE.get(fit.bar_width, 110.0)) if bar else road_bar(fit.bar_width)
    notes = []
    # ---- seat: rail clamp under the sit point; seat angle puts the post axis post_setback ahead
    clamp = (fit.sit[0] - SIT_LOCAL[0], fit.sit[1] - SIT_LOCAL[1])
    # perpendicular offset of the clamp from the seat-tube axis line must be -setback:
    #   x sin(a) + z cos(a) = -setback  ->  solve a
    x, z = clamp

    def perp(deg, setback):
        ar = math.radians(deg)
        return x * math.sin(ar) + z * math.cos(ar) + setback

    def seat_for(setback):
        lo, hi = 55.0, 90.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (perp(lo, setback) > 0) == (perp(mid, setback) > 0):
                lo = mid
            else:
                hi = mid
        sa = 0.5 * (lo + hi)
        used = min(max(sa, seat_angle_range[0]), seat_angle_range[1])
        return sa, used, perp(used, setback)

    # the post with the least saddle slide on its rails
    post_setback = min(post_setbacks, key=lambda sb: abs(seat_for(sb)[2]))
    sa, sa_used, rail = seat_for(post_setback)
    if abs(sa_used - sa) > 1e-6:
        notes.append(f"KOPS が求めるシート角 {sa:.1f}° は範囲外のため {sa_used:.1f}° とし、"
                     f"サドルをレール上で {rail:+.1f} mm 移動（ポスト後退 {post_setback:.0f} mm）")
    s_dir = (-math.cos(math.radians(sa_used)), math.sin(math.radians(sa_used)))
    along = x * s_dir[0] + z * s_dir[1]          # clamp projected on the seat-tube axis
    # ---- head: hood grip -> bar clamp -> stem -> head-tube top
    hood, _ = hood_offset(bar)
    bar_c = (fit.grip[0] - hood[0], fit.grip[1] - hood[1])
    ha = math.radians(base.head_angle)
    u = (-math.cos(ha), math.sin(ha))
    n = (math.sin(ha), math.cos(ha))
    _, _, _, B = stem_frame(stem)
    # flipped stem (rotated 180 about X at mid stack): bar point (Bx, h - Bz) in (n, u)
    bx, bz = B.X, (stem.stack_h - B.Z) if base.stem_flip else B.Z
    ls = std.headset.lower_stack

    def head_top(spacer):
        d = std.headset.top_cover_h + spacer + bz
        return (bar_c[0] - u[0] * d - n[0] * bx, bar_c[1] - u[1] * d - n[1] * bx)

    def ht_len(stack):
        return (stack - base.bb_drop + base.fork_offset * math.cos(ha)) / math.sin(ha) - ls - base.fork_a2c

    spacer = None
    for sp in (15.0, 10.0, 5.0, 20.0, 25.0, 30.0, 0.0):
        ht = head_top(sp)
        if ht_len(ht[1]) >= ht_min:
            spacer = sp
            break
    if spacer is None:
        raise ValueError(f"head tube < {ht_min} mm")
    if spacer != 15.0:
        notes.append(f"ヘッドチューブ長 ≥ {ht_min} mm を保つためスペーサー {spacer:.0f} mm")
    reach, stack = head_top(spacer)
    # ---- seat tube length: post exposed ~190 mm above the seat-clamp top, kept above the top tube
    g = replace(base, stack=stack, reach=reach, seat_angle=sa_used, spacer_stack=spacer,
                stem_length=stem.length, stem_angle=stem.angle_deg)
    st_top = along - 190.0
    tt_head_z = stack - base.tt_head_offset * math.sin(ha)
    # standover: top-tube top at mid-length + sole <= crotch - margin; slope the top tube if needed
    bb_h = std.wheel.tyre_od / 2 - base.bb_drop
    from .frame import TUBE_OD_RANGE
    tt_od = TUBE_OD_RANGE["tt"][1]          # largest top tube of the size run (frame.proportional_params)
    allowed = r.crotch_h + t.shoe_sole - t.standover_min - bb_h - tt_od / 2   # max tt axis z at mid
    drop = base.top_tube_drop
    for _ in range(60):
        z_seat = tt_head_z - drop
        z_mid = 0.5 * (tt_head_z + z_seat)
        if z_mid <= allowed:
            break
        drop += 5.0
    z_seat = tt_head_z - drop
    st_min = z_seat / math.sin(math.radians(sa_used)) + 40.0
    if drop != base.top_tube_drop:
        notes.append(f"スタンドオーバー確保のためトップチューブ傾斜 {drop:.0f} mm")
    g = replace(g, top_tube_drop=drop, seat_tube_c_top=max(round(st_top / 5) * 5, round(st_min / 5) * 5),
                saddle_height=along + 42.0)
    if (stem.length, stem.angle_deg) != (90.0, 6.0):
        notes.append(f"ステム {stem.length:.0f} mm・{stem.angle_deg:.0f}°（AC-1001 の寸法違い、未出図）")
    return Design(fit, g, bar, fit.crank, spacer, clamp, rail, post_setback, notes, std, stem)
