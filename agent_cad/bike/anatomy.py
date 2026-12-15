"""Anatomical rider: skeleton, muscle and skin layers posed on the bike.

The model is built on the joint positions of a solved posture (posture.py) and sized from
the rider's own dimensions: segment lengths from the Rider (link model), body breadths,
depths and girths from the AIST 2003 body-dimension database (p50 of the rider's sex,
scaled by stature). Three layers, each its own group of solids so they can be shown,
hidden or exported separately:

* skeleton -- pelvis (ilium, ischium with the ischial tuberosities on the saddle, pubis,
  sacrum), 24 presacral vertebrae on a lordotic/kyphotic curve, 12 rib pairs and the
  sternum, clavicles and scapulae, humerus / radius / ulna / hand, femur / patella / tibia /
  fibula / foot, skull and mandible;
* muscle -- the main muscles of pedalling and of holding the bar, each a fusiform body from
  its origin to its insertion on the bones above (gluteus maximus/medius, quadriceps,
  hamstrings, adductors, gastrocnemius, soleus, tibialis anterior, erector spinae, rectus
  abdominis, obliques, latissimus dorsi, trapezius, pectoralis major, deltoid, biceps,
  triceps, forearm flexors/extensors, sternocleidomastoid);
* skin -- segment surfaces lofted through AIST cross-sections (breadth x depth at the
  measured heights) with shoes on.

It is a reference model for posture, clearance and visual checks, not a medical model:
bone and muscle shapes are simplified solids at anatomically placed landmarks.
Coordinates as in posture.py (X forward, Z up, +Y = rider's left).
"""
from __future__ import annotations
import math
from build123d import Vector, Plane, Sphere, Ellipse, Circle, Spline, loft, sweep, scale, Compound
from .core import Component, Bom
from .posture import Pose

# AIST 2003 young adults, p50 (mm). breadth = left-right, depth = front-back.
BODY = {
    "male": dict(stature=1695.0, chest_b=306.5, chest_d=207.0, waist_b=257.3, waist_d=194.5, hip_b=329.0,
                 buttock_d=244.5, thigh_b=167.0, thigh_d=173.5, knee_b=110.0, knee_d=121.0, calf_b=111.5,
                 calf_d=115.0, ankle_b=55.0, ankle_d=77.0, upper_arm_c=282.0, neck_c=420.0, back_w=388.0,
                 iliac_h=960.0, calf_h=305.0, head_l=191.0, head_b=160.0, head_h=232.0),
    "female": dict(stature=1583.0, chest_b=268.5, chest_d=215.5, waist_b=235.3, waist_d=171.5, hip_b=338.0,
                   buttock_d=214.8, thigh_b=160.8, thigh_d=172.5, knee_b=108.8, knee_d=115.0, calf_b=107.8,
                   calf_d=108.0, ankle_b=52.0, ankle_d=71.3, upper_arm_c=259.0, neck_c=368.0, back_w=347.0,
                   iliac_h=892.0, calf_h=280.0, head_l=182.0, head_b=154.0, head_h=220.0),
}
# head length/breadth/height: AIST head database p50 (approx.), the rest: AIST 2003 items.

BONE = (0.93, 0.90, 0.82)
MUSCLE = (0.70, 0.18, 0.16)
TENDON = (0.90, 0.86, 0.78)
SKIN = (0.87, 0.70, 0.60)
SHOE = (0.12, 0.12, 0.13)
LAYERS = ("skeleton", "muscle", "skin")


# ------------------------------------------------------------------------------ geometry helpers
def ellipsoid(c: Vector, x: Vector, z: Vector, rx, ry, rz):
    """Ellipsoid at c with radii rx along x, rz along z, ry along z x x."""
    return Plane(origin=c, x_dir=x, z_dir=z) * scale(Sphere(1.0), (max(rx, 0.5), max(ry, 0.5), max(rz, 0.5)))


def _perp(v: Vector, hint: Vector) -> Vector:
    p = hint - v * hint.dot(v)
    if p.length < 1e-6:
        p = Vector(0, 0, 1) - v * v.Z
    return p.normalized()


def tube(points, radii, hint=Vector(1, 0, 0)):
    """Loft of ellipses through world `points`, radii = [(r_hint, r_other)], each section
    perpendicular to the local path direction."""
    secs = []
    n = len(points)
    for i, (p, (ra, rb)) in enumerate(zip(points, radii)):
        d = (points[min(i + 1, n - 1)] - points[max(i - 1, 0)]).normalized()
        xd = _perp(d, hint)
        ra, rb = max(ra, 0.6), max(rb, 0.6)
        if ra < rb:                                  # OCCT ellipses need major >= minor: turn the section
            xd, ra, rb = d.cross(xd), rb, ra
        if abs(ra - rb) < 0.05:
            ra += 0.05
        secs.append(Plane(origin=p, x_dir=xd, z_dir=d) * Ellipse(ra, rb))
    for ruled in (False, True):
        try:
            out = loft(secs, ruled=ruled)
            if out.is_valid:
                return out
        except Exception:
            pass
    # last resort: a chain of ellipsoids through the sections (always a valid solid set)
    beads = []
    for i, (p, (ra, rb)) in enumerate(zip(points, radii)):
        d = (points[min(i + 1, n - 1)] - points[max(i - 1, 0)])
        step = d.length / (2 if 0 < i < n - 1 else 1)
        beads.append(ellipsoid(p, _perp(d.normalized(), hint), d.normalized(), ra, rb, max(step * 0.6, 2.0)))
    return Compound(beads)


def limb(points, radii, hint=Vector(1, 0, 0)):
    """Skin of a body segment: a lofted tube with rounded (ellipsoid) ends, so joints blend."""
    out = [tube(points, radii, hint)]
    for i, j in ((0, 1), (len(points) - 1, len(points) - 2)):
        d = (points[i] - points[j]).normalized()
        ra, rb = radii[i]
        out.append(ellipsoid(points[i], _perp(d, hint), d, ra, rb, min(ra, rb) * 0.9))
    return out


def rod(points, r):
    sp = Spline(*points) if len(points) > 2 else Spline(points[0], points[1])
    return sweep(Plane(origin=sp @ 0, z_dir=sp % 0) * Circle(r), path=sp)


def fusi(a: Vector, b: Vector, w, d, push=Vector(0, 0, 0), hint=Vector(1, 0, 0), tend=0.12,
         profile=((0.0, 0.18), (0.2, 0.75), (0.5, 1.0), (0.8, 0.7), (1.0, 0.15))):
    """Fusiform muscle from a to b: belly w (along hint) x d, tendons at the ends, the belly
    pushed off the a-b line by `push` (scaled by sin(pi t))."""
    pts, rr = [], []
    for t, s in profile:
        pts.append(a + (b - a) * t + push * math.sin(math.pi * t))
        rr.append((max(w / 2 * s, 2.0), max(d / 2 * s, 2.0)))
    return tube(pts, rr, hint)


class Seg:
    """Local frame of a body segment: z along a->b, x anterior, y lateral (to the rider's
    side `side`: +1 left, -1 right, 0 = mid plane -> rider's left)."""

    def __init__(self, a: Vector, b: Vector, ant: Vector, side: int = 0):
        self.a, self.b = a, b
        self.L = (b - a).length
        self.z = (b - a).normalized()
        self.x = _perp(self.z, ant)
        y = self.z.cross(self.x)
        lat = Vector(0, 1 if side >= 0 else -1, 0)
        self.y = y if y.dot(lat) >= 0 else y * -1

    def p(self, z, x=0.0, y=0.0) -> Vector:
        return self.a + self.z * z + self.x * x + self.y * y

    def ell(self, z, x, y, rx, ry, rz):
        return ellipsoid(self.p(z, x, y), self.x, self.z, rx, ry, rz)


def _ant(d: Vector, flip=False) -> Vector:
    """Anterior direction of a limb segment in the sagittal plane (see module notes)."""
    v = Vector(-d.Z, 0, d.X)
    return v * -1 if flip else v


# ------------------------------------------------------------------------------ the model
class Anatomy:
    def __init__(self, pose: Pose, r):
        self.P, self.r, self.J = pose, r, pose.joints
        self.B = BODY.get(getattr(r, "sex", "male"), BODY["male"])
        self.k = r.stature / self.B["stature"]
        self.parts = {L: [] for L in LAYERS}
        J = self.J
        o, x, y, z = pose.frames["torso"]
        self.T = Seg(o, J["shoulder_c"], x)                                  # trunk
        po, px, py, pz = pose.frames["pelvis"]
        self.Pv = Seg(po, po + pz * 100.0, px)                                # pelvis
        ho, hx, hy, hz = pose.frames["head"]
        self.Hd = Seg(ho, ho + hz * 100.0, hx)
        self.seg = {}
        for nm, s in (("right", -1), ("left", 1)):
            th = J[f"knee_{nm}"] - J[f"hip_{nm}"]
            sh = J[f"ankle_{nm}"] - J[f"knee_{nm}"]
            ua = J[f"elbow_{nm}"] - J[f"shoulder_{nm}"]
            self.seg[nm] = {
                "thigh": Seg(J[f"hip_{nm}"], J[f"knee_{nm}"], _ant(th), s),
                "shank": Seg(J[f"knee_{nm}"], J[f"ankle_{nm}"], _ant(sh), s),
                "upper_arm": Seg(J[f"shoulder_{nm}"], J[f"elbow_{nm}"], _ant(ua), s),
                "forearm": Seg(J[f"elbow_{nm}"], J[f"wrist_{nm}"], Vector(0, 0, 1), s),
                "side": s,
            }

    def m(self, v):            # mm at the reference stature -> this rider
        return v * self.k

    def add(self, layer, name, solids, color):
        solids = [s for s in (solids if isinstance(solids, (list, tuple)) else [solids]) if s is not None]
        self.parts[layer].append((name, Compound(solids), color))

    # ------------------------------------------------------------------ landmarks
    def spine_pts(self):
        """Vertebral body centres from the posture's spine: L5 .. T1, then C7 .. C1."""
        V = self.P.spine
        return V[:17], V[17:]

    def tan(self, i):
        V = self.P.spine
        return (V[min(i + 1, len(V) - 1)] - V[max(i - 1, 0)]).normalized()

    def ant(self, i):
        t = self.tan(i)
        return Vector(t.Z, 0, -t.X).normalized()

    def sp(self, i, a=0.0, y=0.0, u=0.0):
        """Point in vertebra i's frame (mm at the reference stature): a anterior, y to the
        rider's left, u up the spine. 0..4 = L5..L1, 5..16 = T12..T1, 17.. = C7.."""
        m = self.m
        return self.P.spine[i] + self.ant(i) * m(a) + Vector(0, m(y), 0) + self.tan(i) * m(u)

    @staticmethod
    def T_(n):                    # index of thoracic vertebra Tn
        return 17 - n

    @staticmethod
    def L_(n):                    # index of lumbar vertebra Ln
        return 5 - n

    def pelvis_pt(self, x, y, z):
        return self.Pv.p(self.m(z), self.m(x), self.m(y))

    # ------------------------------------------------------------------ skeleton
    def skeleton(self):
        m, J, Pv = self.m, self.J, self.Pv
        # pelvis: origin at the hip-joint mid point, z from the sit bones to the hip joints
        pel = []
        for s in (-1, 1):
            asis, psis, crest = self.pelvis_pt(44, 115 * s, 69), self.pelvis_pt(-105, 40 * s, 70), self.pelvis_pt(-30, 140 * s, 110)
            c = (asis + psis + crest) * (1 / 3)
            pel.append(ellipsoid(c + Pv.z * m(-8), (asis - psis).normalized(), Pv.z, m(88), m(11), m(52)))   # ilium wing
            pel.append(ellipsoid(self.pelvis_pt(0, 98 * s, 0), Pv.x, Pv.z, m(30), m(16), m(32)))           # acetabulum
            isch_t = self.pelvis_pt(-8, 0.034 * self.r.stature / self.k * s, -82)
            pel.append(rod([self.pelvis_pt(-6, 86 * s, -18), (self.pelvis_pt(-6, 86 * s, -18) + isch_t) * 0.5 + Pv.y * m(4 * s), isch_t], m(12)))
            pel.append(ellipsoid(isch_t, Pv.x, Pv.z, m(18), m(14), m(14)))                                  # ischial tuberosity
            pel.append(rod([self.pelvis_pt(14, 80 * s, -12), self.pelvis_pt(32, 40 * s, -30), self.pelvis_pt(46, 6 * s, -44)], m(8)))
            pel.append(rod([self.pelvis_pt(42, 8 * s, -58), self.pelvis_pt(18, 38 * s, -74), isch_t], m(6.5)))
        pel.append(ellipsoid(self.pelvis_pt(-62, 0, 28), Pv.x, Pv.z, m(20), m(46), m(58)))                  # sacrum
        pel.append(ellipsoid(self.pelvis_pt(-70, 0, -32), Pv.x, Pv.z, m(9), m(12), m(18)))                  # coccyx
        self.add("skeleton", "pelvis", pel, BONE)
        # spine
        tl, cerv = self.spine_pts()
        verts = []
        allv = tl + cerv
        for i, c in enumerate(allv):
            d = self.tan(i)
            ant = self.ant(i)
            if i < 5:
                rb = (m(17), m(25), m(12)); sp_len, sp_r = m(32), (m(14), m(4), m(8))
            elif i < 17:
                f = (i - 5) / 11.0
                rb = (m(16 - 4 * f), m(19 - 5 * f), m(11 - 2 * f)); sp_len, sp_r = m(30), (m(18), m(3.5), m(5))
            else:
                rb = (m(9), m(13), m(6)); sp_len, sp_r = m(22 if i == 17 else 16), (m(10), m(3), m(4))
            verts.append(ellipsoid(c, ant, d, *rb))
            verts.append(ellipsoid(c - ant * sp_len - d * m(6 if 5 <= i < 17 else 0), ant, d, *sp_r))      # spinous process
            if i < 5:
                verts.append(ellipsoid(c - ant * m(14), ant, d, m(5), m(36), m(5)))                     # transverse processes
        self.add("skeleton", "spine", verts, BONE)
        # ribs and sternum, each rib in its own vertebra's frame (they fan with the kyphosis)
        W, D = self.B["chest_b"] * 0.80, self.B["chest_d"]
        xf = D - 60.0 - 14.0                                        # vertebral body -> sternum
        taper = [0.55, 0.68, 0.78, 0.86, 0.92, 0.96, 1.0, 1.0, 0.98, 0.95, 0.90, 0.85]
        ends = [12, 12, 12, 12, 12, 12, 14, 32, 45, 58, 100, 120]
        ribs, front = [], []
        for i in range(12):                                          # T1 .. T12
            vi = self.T_(i + 1)
            xc, a, b = xf / 2 - 4, xf / 2 + 8, W / 2 * taper[i]
            drop = 30 + 3 * i
            for s in (-1, 1):
                pts = []
                for phi in [f for f in (172, 150, 120, 90, 60, 35) if f > ends[i] + 5] + [ends[i]]:
                    prog = (180 - phi) / 180
                    up = -drop * prog + (25 * prog if 7 <= i < 10 else 0)
                    pts.append(self.sp(vi, xc + a * math.cos(math.radians(phi)), s * b * math.sin(math.radians(phi)), up))
                ribs.append(rod(pts, m(4.5 if i else 6.0)))
            if i < 7:
                front.append(self.sp(vi, xf + 6, 0, -drop * 0.93))
        ribs.append(tube([front[0] + (front[0] - front[2]).normalized() * m(12), front[3], front[6]],
                         [(m(9), m(26)), (m(8), m(16)), (m(5), m(9))], self.ant(self.T_(4))))      # sternum
        self.add("skeleton", "thorax", ribs, BONE)
        # shoulder girdle, arms
        manub = front[0] + (front[0] - front[2]).normalized() * m(10)
        t1 = self.T_(1)
        for nm, S in self.seg.items():
            s = S["side"]
            sj, wr, gr = J[f"shoulder_{nm}"], J[f"wrist_{nm}"], J[f"grip_{nm}"]
            acro = sj + self.tan(t1) * m(18) + Vector(0, s * m(18), 0)
            girdle = [rod([manub + Vector(0, s * m(12), 0), (manub + acro) * 0.5 + self.ant(t1) * m(10) + self.tan(t1) * m(12), acro], m(6.5))]
            girdle.append(ellipsoid(self.sp(self.T_(5), -52, s * 92, 10), self.ant(self.T_(5)), self.tan(self.T_(5)),
                                    m(10), m(55), m(72)))                                          # scapula
            self.add("skeleton", f"shoulder_girdle_{nm}", girdle, BONE)
            U = S["upper_arm"]
            arm = [ellipsoid(sj, U.x, U.z, m(23), m(23), m(23)),
                   tube([U.p(m(25)), U.p(U.L * 0.5), U.p(U.L - m(30))], [(m(13), m(14)), (m(10), m(11)), (m(12), m(16))], U.x),
                   ellipsoid(U.p(U.L - m(8)), U.x, U.z, m(16), m(30), m(14))]
            F = S["forearm"]
            for off, r0, r1 in ((1, m(9), m(11)), (-1, m(10), m(7))):            # radius / ulna
                arm.append(tube([F.p(m(5), 0, off * m(11)), F.p(F.L * 0.5, 0, off * m(13)), F.p(F.L - m(5), 0, off * m(13))],
                                [(r0, r0), (r0 * 0.8, r0 * 0.8), (r1, r1)], F.x))
            arm.append(ellipsoid(F.p(-m(12), -U.x.dot(F.x) * 0, 0) - U.z * m(4) - U.x * m(18), U.x, U.z, m(10), m(12), m(16)))   # olecranon
            # hand: carpals + metacarpals + fingers wrapped round the grip
            hd = (gr - wr).normalized()
            t = J[f"grip_tan_{nm}"].normalized()
            side_ax = _perp(t, Vector(0, 1, 0))
            arm.append(ellipsoid(wr + hd * m(18), hd, _perp(hd, Vector(0, 0, 1)), m(16), m(24), m(10)))
            for f in range(4):
                base = wr + hd * m(30) + t * m(-18 + 12 * f)
                knuck = gr + hd * m(14) + t * m(-18 + 12 * f) + Vector(0, 0, m(10))
                tip = gr - hd * m(6) + t * m(-18 + 12 * f) - Vector(0, 0, m(22))
                arm.append(rod([base, knuck, (knuck + tip) * 0.5 + hd * m(14), tip], m(4.2)))
            arm.append(rod([wr + hd * m(15) - side_ax * m(15), gr - side_ax * m(20) + Vector(0, 0, m(8)), gr - side_ax * m(8) + hd * m(6)], m(5)))   # thumb
            self.add("skeleton", f"arm_{nm}", arm, BONE)
            # leg
            Th, Sh = S["thigh"], S["shank"]
            leg = [ellipsoid(J[f"hip_{nm}"], Th.x, Th.z, m(23), m(23), m(23)),
                   rod([J[f"hip_{nm}"], Th.p(m(30), 0, m(30)), Th.p(m(60), m(-3), m(34))], m(14)),           # femoral neck
                   Th.ell(m(20), m(-8), m(48), m(18), m(16), m(28)),                                         # greater trochanter
                   tube([Th.p(m(60), 0, m(30)), Th.p(Th.L * 0.5, m(6), m(12)), Th.p(Th.L - m(45), 0, 0)],
                        [(m(15), m(14)), (m(14), m(13)), (m(20), m(26))], Th.x),
                   Th.ell(Th.L - m(14), m(-6), m(22), m(26), m(17), m(22)),
                   Th.ell(Th.L - m(14), m(-6), m(-22), m(26), m(17), m(22)),
                   Th.ell(Th.L - m(10), m(42), 0, m(11), m(22), m(26)),                                      # patella
                   Sh.ell(m(18), m(-2), 0, m(26), m(38), m(16)),                                              # tibial plateau
                   tube([Sh.p(m(30), m(8)), Sh.p(Sh.L * 0.5, m(8)), Sh.p(Sh.L - m(25), m(2))],
                        [(m(17), m(14)), (m(12), m(11)), (m(16), m(18))], Sh.x),
                   Sh.ell(Sh.L - m(8), 0, m(-16), m(18), m(14), m(20)),                                       # medial malleolus
                   rod([Sh.p(m(30), m(-12), m(32)), Sh.p(Sh.L * 0.5, m(-10), m(28)), Sh.p(Sh.L, m(-6), m(26))], m(6)),   # fibula
                   Sh.ell(Sh.L + m(2), m(-6), m(28), m(11), m(8), m(16))]                                     # lateral malleolus
            # foot
            an, ball, heel, toe, up = J[f"ankle_{nm}"], J[f"ball_{nm}"], J[f"heel_{nm}"], J[f"toe_{nm}"], J[f"foot_up_{nm}"]
            fw = (toe - heel).normalized()
            sole = 10.0                                              # shoe sole under the bones
            hb = heel + up * m(sole + 22) + fw * m(30)
            leg += [ellipsoid(an - up * m(8), fw, up, m(26), m(20), m(16)),                                  # talus
                    ellipsoid((hb + an) * 0.5 - fw * m(8), fw, up, m(42), m(19), m(22)),                      # calcaneus
                    ellipsoid(an + (ball - an) * 0.42 + up * m(2), fw, up, m(28), m(30), m(14))]             # tarsals
            lat = Vector(0, s, 0)
            for i in range(5):
                yy = (-18 + 11 * i) * self.k
                mb = an + (ball - an) * 0.55 + lat * yy + up * m(2)
                me = ball + up * m(sole + 10) + lat * yy - fw * m(2 * i)
                leg.append(rod([mb, me], m(7.5 - 0.7 * i)))
                tip = me + fw * m(42 - 5 * i) - up * m(4)
                leg.append(rod([me + fw * m(4), tip], m(6.0 - 0.6 * i)))
            self.add("skeleton", f"leg_{nm}", leg, BONE)
        # skull
        Hd = self.Hd
        hc = J["head_c"]
        self.add("skeleton", "skull", [
            ellipsoid(hc - Hd.x * m(8), Hd.x, Hd.z, m(self.B["head_l"] / 2 - 10), m(self.B["head_b"] / 2 - 10), m(72)),
            ellipsoid(hc + Hd.x * m(55) - Hd.z * m(38), Hd.x, Hd.z, m(36), m(48), m(36)),                    # face / maxilla
            rod([hc + Hd.x * m(-5) + Hd.y * m(50) - Hd.z * m(50), hc + Hd.x * m(55) + Hd.y * m(30) - Hd.z * m(95),
                 hc + Hd.x * m(75) - Hd.z * m(100), hc + Hd.x * m(55) - Hd.y * m(30) - Hd.z * m(95),
                 hc + Hd.x * m(-5) - Hd.y * m(50) - Hd.z * m(50)], m(7))], BONE)                              # mandible

    # ------------------------------------------------------------------ muscles
    def muscles(self):
        m, J, Pv = self.m, self.J, self.Pv
        tl, cerv = self.spine_pts()
        T_, xf = self.T_, self.B["chest_d"] - 74.0
        sternum_top = self.sp(T_(1), xf + 6, 0, -32)
        for nm, S in self.seg.items():
            s = S["side"]
            Th, Sh, U, F = S["thigh"], S["shank"], S["upper_arm"], S["forearm"]
            post_t, lat_t = Th.x * -1, Th.y
            isch = self.pelvis_pt(-8, 58 * s, -82)
            ms = [
                # hip and thigh
                ("gluteus_maximus", fusi(self.pelvis_pt(-110, 50 * s, 40), Th.p(m(80), m(-18), m(26)), m(50), m(110),
                                        push=Pv.x * m(-40) + Pv.z * m(-10), hint=Pv.x)),
                ("gluteus_medius", fusi(self.pelvis_pt(-25, 125 * s, 95), Th.p(m(15), m(-6), m(52)), m(30), m(80),
                                       push=Vector(0, s * m(14), 0), hint=Vector(0, 1, 0))),
                ("rectus_femoris", fusi(self.pelvis_pt(40, 100 * s, 40), Th.p(Th.L - m(20), m(42)), m(48), m(34),
                                       push=Th.x * m(30), hint=Vector(0, 1, 0))),
                ("vastus_lateralis", fusi(Th.p(m(50), m(0), m(40)), Th.p(Th.L - m(30), m(25), m(24)), m(52), m(36),
                                         push=Th.x * m(10) + lat_t * m(24), hint=Th.x)),
                ("vastus_medialis", fusi(Th.p(Th.L * 0.35, m(5), m(-20)), Th.p(Th.L - m(20), m(30), m(-22)), m(46), m(34),
                                        push=Th.x * m(8) - lat_t * m(22), hint=Th.x)),
                ("biceps_femoris", fusi(isch, Sh.p(m(30), m(-10), m(34)), m(36), m(34),
                                       push=post_t * m(36) + lat_t * m(10), hint=lat_t)),
                ("semimembranosus", fusi(isch, Sh.p(m(30), m(-12), m(-28)), m(40), m(36),
                                        push=post_t * m(36) - lat_t * m(10), hint=lat_t)),
                ("adductor_magnus", fusi(self.pelvis_pt(30, 20 * s, -55), Th.p(Th.L * 0.75, m(-8), m(-20)), m(60), m(40),
                                        push=lat_t * m(-28) + post_t * m(10), hint=Th.x)),
                ("sartorius", fusi(self.pelvis_pt(44, 115 * s, 69), Sh.p(m(45), m(5), m(-30)), m(22), m(10),
                                  push=Th.x * m(28) - lat_t * m(22), hint=Th.x,
                                  profile=((0, 0.4), (0.3, 1), (0.7, 1), (1, 0.4)))),
                # lower leg
                ("gastrocnemius_lat", fusi(Th.p(Th.L - m(20), m(-24), m(20)), Sh.p(Sh.L * 0.6, m(-34), m(4)), m(42), m(34),
                                          push=Sh.x * m(-24) + Sh.y * m(6), hint=Sh.y)),
                ("gastrocnemius_med", fusi(Th.p(Th.L - m(20), m(-24), m(-20)), Sh.p(Sh.L * 0.62, m(-34), m(-4)), m(46), m(38),
                                          push=Sh.x * m(-26) - Sh.y * m(8), hint=Sh.y)),
                ("soleus", fusi(Sh.p(m(60), m(-20), m(10)), Sh.p(Sh.L - m(60), m(-32)), m(70), m(30),
                               push=Sh.x * m(-14), hint=Sh.y)),
                ("tibialis_anterior", fusi(Sh.p(m(40), m(18), m(20)), Sh.p(Sh.L - m(20), m(30), m(-6)), m(30), m(26),
                                          push=Sh.x * m(8) + Sh.y * m(8), hint=Sh.y)),
                ("peroneus", fusi(Sh.p(m(40), m(-4), m(34)), Sh.p(Sh.L - m(10), m(-10), m(30)), m(22), m(18),
                                 push=Sh.y * m(8), hint=Sh.x)),
                # trunk (one side)
                ("rectus_abdominis", fusi(self.pelvis_pt(48, 22 * s, -34), self.sp(T_(8), xf + 8, 42 * s),
                                         m(70), m(14), push=self.ant(self.L_(2)) * m(30), hint=Vector(0, 1, 0),
                                         profile=((0, 0.5), (0.3, 1), (0.7, 1), (1, 0.9)))),
                ("external_oblique", fusi(self.sp(T_(9), xf * 0.55, s * 120), self.pelvis_pt(20, 125 * s, 85), m(14), m(90),
                                         push=Vector(0, s * m(26), 0), hint=Vector(0, 1, 0))),
                ("latissimus_dorsi", fusi(self.sp(self.L_(3), -45, 40 * s), U.p(m(55), m(-5), m(-14)), m(14), m(130),
                                         push=self.ant(T_(10)) * m(-30) + Vector(0, s * m(40), 0), hint=self.ant(T_(10)),
                                         profile=((0, 1.0), (0.4, 1.0), (0.8, 0.6), (1, 0.15)))),
                ("pectoralis_major", fusi(self.sp(T_(4), xf + 12, 20 * s, -15), U.p(m(50), m(12), m(-8)), m(22), m(110),
                                         push=self.ant(T_(4)) * m(24), hint=self.ant(T_(4)),
                                         profile=((0, 1.0), (0.4, 1.0), (0.8, 0.6), (1, 0.2)))),
                ("trapezius_upper", fusi(J["occiput"] - self.Hd.x * m(30) + Vector(0, s * m(15), 0), J[f"shoulder_{nm}"] + self.tan(T_(1)) * m(20) - self.ant(T_(1)) * m(10),
                                        m(16), m(60), push=self.tan(T_(1)) * m(25) - self.ant(T_(1)) * m(20), hint=self.ant(T_(1)))),
                ("trapezius_mid", fusi(self.sp(T_(5), -42), J[f"shoulder_{nm}"] + self.tan(T_(1)) * m(10) - self.ant(T_(1)) * m(30), m(12), m(70),
                                      push=self.ant(T_(4)) * m(-30), hint=self.ant(T_(4)))),
                ("erector_spinae", tube([self.sp(i, -(42 if i < 5 else 36), s * 26) for i in range(0, 17, 2)],
                                        [(m(28 - 1.2 * i), m(22 - 0.9 * i)) for i in range(0, 17, 2)], self.ant(8))),
                ("sternocleidomastoid", fusi(J["occiput"] + self.Hd.x * m(10) + Vector(0, s * m(52), 0) - self.Hd.z * m(20),
                                            sternum_top + Vector(0, s * m(18), 0), m(26), m(14), push=self.ant(T_(1)) * m(8), hint=self.ant(T_(1)))),
                # arm
                ("deltoid", fusi(J[f"shoulder_{nm}"] + self.tan(T_(1)) * m(26) + Vector(0, s * m(6), 0), U.p(U.L * 0.48, 0, m(16)), m(96), m(78),
                                push=U.y * m(10), hint=U.x, profile=((0, 0.75), (0.3, 1.0), (0.65, 0.75), (1, 0.15)))),
                ("biceps_brachii", fusi(U.p(m(45), m(16)), F.p(m(30), m(12)), m(40), m(36), push=U.x * m(18), hint=U.y)),
                ("triceps_brachii", fusi(U.p(m(30), m(-20)), U.p(U.L + m(10), m(-28)), m(50), m(42), push=U.x * m(-20), hint=U.y)),
                ("forearm_flexors", fusi(U.p(U.L - m(5), 0, m(-28)), J[f"wrist_{nm}"] + F.y * m(-8), m(44), m(34),
                                        push=F.y * m(-14) + F.x * m(6), hint=F.x)),
                ("forearm_extensors", fusi(U.p(U.L - m(35), 0, m(30)), J[f"wrist_{nm}"] + F.y * m(8), m(44), m(34),
                                          push=F.y * m(14) - F.x * m(4), hint=F.x)),
            ]
            for name, shp in ms:
                self.add("muscle", f"{name}_{nm}", shp, MUSCLE)
            # tendons: Achilles, patellar ligament
            heel = J[f"heel_{nm}"] + J[f"foot_up_{nm}"] * m(36)
            self.add("muscle", f"tendons_{nm}", [rod([Sh.p(Sh.L * 0.62, m(-36)), Sh.p(Sh.L - m(30), m(-34)), heel], m(6)),
                                                rod([Th.p(Th.L + m(10), m(44)), Sh.p(m(45), m(22))], m(8))], TENDON)

    # ------------------------------------------------------------------ skin
    def skin(self):
        m, J, B, Pv, T_ = self.m, self.J, self.B, self.Pv, self.T_
        hb, bd, D = B["hip_b"] / 2, B["buttock_d"] / 2, B["chest_d"]
        # trunk sections follow the posture's spine: pelvis (pelvis frame) then L3 .. C6 in each
        # vertebra's frame; centres from the vertebral body forward (back surface ~70 mm behind it)
        zl = (Pv.z + self.tan(0)).normalized()                     # pelvis -> lumbar transition
        secs = [(self.pelvis_pt(-22, 0, -58), Pv.x, Pv.z, bd * 0.70, hb * 0.84),
                (self.pelvis_pt(-18, 0, 0), _perp(zl, Pv.x), zl, bd * 0.86, hb * 0.98)]
        for i, a, u, d, b in ((self.L_(3), B["waist_d"] / 2 - 68, 0, B["waist_d"] / 2, B["waist_b"] / 2),
                              (T_(10), D / 2 - 62, 0, D / 2 * 0.97, (B["waist_b"] + B["chest_b"]) / 4 + 4),
                              (T_(6), D / 2 - 60, 0, D / 2, B["chest_b"] / 2 + 8),
                              (T_(3), D / 2 - 64, 0, D / 2 * 0.92, B["back_w"] / 2 + 6),
                              (T_(1), D * 0.36 - 58, 18, D / 2 * 0.66, self.r.shoulder_w / self.k / 2 - 8),
                              (17, 4, 14, D / 2 * 0.62, B["neck_c"] / 6.3 + 40),
                              (18, 22, 0, B["neck_c"] / 6.6, B["neck_c"] / 6.0)):
            secs.append((self.sp(i, a, 0, u), self.ant(i), self.tan(i), d, b))
        faces = [Plane(origin=p, x_dir=x, z_dir=z) * Ellipse(m(d), m(b)) for p, x, z, d, b in secs]
        skin = {"trunk": loft(faces)}
        # neck: along the cervical spine, in front of it, into the skull
        Hd = self.Hd
        neck_top = J["occiput"] + Hd.x * m(30) + Hd.z * m(25)
        skin["neck"] = limb([self.sp(18, 22), self.sp(20, 24), self.sp(22, 22), neck_top],
                            [(m(B["neck_c"] / 6.6), m(B["neck_c"] / 6.0)), (m(56), m(60)), (m(54), m(58)), (m(52), m(56))],
                            self.ant(20))
        hc = J["head_c"]
        skin["head"] = [ellipsoid(hc, Hd.x, Hd.z, m(B["head_l"] / 2), m(B["head_b"] / 2), m(B["head_h"] / 2 - 30)),
                        ellipsoid(hc + Hd.x * m(52) - Hd.z * m(60), Hd.x, Hd.z, m(48), m(58), m(55)),          # jaw / face
                        ellipsoid(hc + Hd.x * m(B["head_l"] / 2 + 6) - Hd.z * m(30), Hd.x, Hd.z, m(14), m(10), m(20))]   # nose
        for nm, S in self.seg.items():
            Th, Sh, U, F = S["thigh"], S["shank"], S["upper_arm"], S["forearm"]
            skin[f"thigh_{nm}"] = limb([Th.p(-m(30), m(-14), m(8)), Th.p(Th.L * 0.25, m(2), m(6)), Th.p(Th.L * 0.6, m(4)),
                                        Th.p(Th.L * 0.88, m(6)), Th.p(Th.L + m(25), m(10))],
                                       [(m(B["thigh_d"] / 2 + 4), m(B["thigh_b"] / 2 + 4)), (m(B["thigh_d"] / 2), m(B["thigh_b"] / 2)),
                                        (m(76), m(70)), (m(64), m(60)), (m(B["knee_d"] / 2), m(B["knee_b"] / 2))], Th.x)
            cz = (self.r.knee_h / self.k - B["calf_h"])
            skin[f"shank_{nm}"] = limb([Sh.p(m(0), m(8)), Sh.p(m(cz), m(-12)), Sh.p(Sh.L * 0.68, m(-4)),
                                        Sh.p(Sh.L - m(40), m(-2)), Sh.p(Sh.L + m(10), m(-4))],
                                       [(m(B["knee_d"] / 2), m(B["knee_b"] / 2)), (m(B["calf_d"] / 2), m(B["calf_b"] / 2)),
                                        (m(44), m(40)), (m(B["ankle_d"] / 2), m(B["ankle_b"] / 2)), (m(40), m(32))], Sh.x)
            ua_r = B["upper_arm_c"] / (2 * math.pi)
            skin[f"upper_arm_{nm}"] = limb([U.p(-m(20), 0, m(8)), U.p(m(40), 0, m(10)), U.p(U.L * 0.55), U.p(U.L + m(15))],
                                           [(m(54), m(56)), (m(ua_r + 8), m(ua_r + 12)), (m(ua_r), m(ua_r - 2)), (m(38), m(42))], U.x)
            skin[f"forearm_{nm}"] = limb([F.p(-m(15)), F.p(F.L * 0.3), F.p(F.L * 0.75), F.p(F.L + m(10))],
                                         [(m(40), m(42)), (m(42), m(44)), (m(30), m(36)), (m(24), m(32))], F.x)
            wr, gr = J[f"wrist_{nm}"], J[f"grip_{nm}"]
            hd = (gr - wr).normalized()
            skin[f"hand_{nm}"] = ellipsoid(wr + hd * (self.r.hand_len * 0.42) - Vector(0, 0, m(8)), hd,
                                           _perp(hd, Vector(0, 0, 1)), self.r.hand_len * 0.34, m(48), m(34))
            # shoe: sole on the pedal, upper over the foot bones
            heel, toe, up = J[f"heel_{nm}"], J[f"toe_{nm}"], J[f"foot_up_{nm}"]
            fw = (toe - heel).normalized()
            prof = [(-0.02, 30, 32), (0.15, 52, 40), (0.45, 58, 46), (0.72, 40, 54), (0.92, 26, 44), (1.0, 12, 30)]
            L_ = (toe - heel).length
            skin[f"shoe_{nm}"] = tube([heel + fw * (L_ * t) + up * m(h - 10) for t, h, _ in prof],
                                      [(m(h), m(w)) for _, h, w in prof], up)
        for nm, shp in skin.items():
            self.add("skin", nm, shp, SHOE if nm.startswith("shoe") else SKIN)

    def build(self, layers=LAYERS):
        if "skeleton" in layers:
            self.skeleton()
        if "muscle" in layers:
            self.muscles()
        if "skin" in layers:
            self.skin()
        return self.parts


def components(pose: Pose, r, layers=LAYERS):
    """Rider layers as assembly components (group rider_<layer>), in world coordinates."""
    parts = Anatomy(pose, r).build(layers)
    out = []
    for layer, items in parts.items():
        for name, shp, col in items:
            out.append(Component(f"rider_{layer}_{name}", shp, Bom("", f"ライダー {layer}（参考）", False, mass_g=0.0),
                                 {}, col, group=f"rider_{layer}"))
    return out


def check_volume(pose: Pose, r):
    """Body volume of the skin layer (union) vs the rider's mass at whole-body density 1.06."""
    a = Anatomy(pose, r)
    a.skin()
    solids = []
    for name, shp, _ in a.parts["skin"]:
        solids += list(shp.solids())
    u = solids[0].fuse(*solids[1:], tol=1e-3)
    vol_l = u.volume / 1e6
    return {"skin_volume_l": round(vol_l, 1), "mass_from_volume_kg": round(vol_l * 1.06, 1), "mass_kg": r.mass_kg}
