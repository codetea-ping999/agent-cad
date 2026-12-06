"""Verification loop for the stem: every parameter set is rebuilt and checked.

    report = verify(StemParams(length=110), fea=True)

Each rule records its value, its limit and its basis, so a failure says what to
change. Geometry and walls are measured on the B-rep; strength comes from a linear
FEA of the ISO test set-up: body + faceplate + test bar bonded, steerer bore fixed, the
load (force and moment) on the test bar just outside the clamp.

Load cases: ISO 4210-5 racing-bicycle stem and handlebar-stem tests (forces and load
points from ISO 4210-5:2014 / TBIS 4210-5:2016, ISO 4210-5:2023 Tables 1 and 3), applied
as a force AND a moment about the bar-clamp centre, so that the lever arm of the test
fixture (lateral test bar, brake-lever devices) is in the model:

    forward bending   stage 1 1600 N, stage 2 2300 N, through the bar clamp, forward and
                      downward at 45 deg to the steerer axis (4.4)
    lateral bending   1000 N lateral at 230 mm from the steerer axis (4.2, racing d)
    fatigue           stage 3 out of phase +-330 N per side parallel to the steerer axis,
                      stage 4 in phase +-450 N per side parallel to the stem axis, at the
                      brake-lever (hood) points of this project's drop bar (4.9.2)

The forces still have to be confirmed against the purchased ISO 4210-5:2023 text
before a release (the 2023 fatigue table was not available); the report marks them as
provisional.
"""
import math
from dataclasses import dataclass, asdict
import numpy as np
from ..parts import stem
from ..materials import MATERIALS
from .wall import min_wall

MIN_WALL_MM = 1.5            # forged + machined aluminium: thinnest wall we accept
THREAD_ENGAGEMENT_D = 1.5    # internal thread in aluminium: engagement >= 1.5 x d
SF_STATIC = 1.2              # on yield, static load cases
SF_FATIGUE = 1.25            # on the fatigue strength at the ISO 4210-5 test life (1e5 cycles), as the handlebar
# fully reversed fatigue strength at the ISO test life (1e5 cycles); the same handbook-level
# estimates as the handlebar verification (agent_cad/verify/handlebar_verify.py)
FATIGUE_TEST_MPA = {"A7075-T6": 200.0, "A6061-T6": 140.0}
SF_ULTIMATE = 1.0            # stage 2 forward bending: no fracture, linear elastic stress vs tensile strength
BOLT_D = 5.0                 # M5 throughout


@dataclass(frozen=True)
class LoadCase:
    name: str
    force_N: tuple           # resultant, global axes: X forward (stem direction at 0 deg), Y lateral, Z up (steerer axis)
    kind: str                # "static", "ultimate" or "fatigue" (fully reversed: force = amplitude)
    provisional: bool = True
    moment_Nmm: tuple = (0.0, 0.0, 0.0)   # about the bar-clamp centre B
    lever_mm: float = 0.0    # > 0: force_N acts at this distance from the steerer axis along the stem (test bar)
    along_stem: bool = False  # force_N[0] is a magnitude along the stem axis d (in-phase fatigue)


_C45 = math.sqrt(0.5)
# brake-lever (hood) load point of this project's drop bar, relative to the bar-clamp centre:
# lever-band centre on B2 + the hand offset (agent_cad/verify/handlebar_verify.py)
HOOD_POINT_MM = (81.9, 210.0, 36.3)
F_OUT_OF_PHASE = 330.0       # N per side, ISO 4210-5 racing stage 3
F_IN_PHASE = 450.0           # N per side, ISO 4210-5 racing stage 4
_hx, _hy, _hz = HOOD_POINT_MM

LOAD_CASES = (
    LoadCase("forward_bending_static", (1600.0 * _C45, 0.0, -1600.0 * _C45), "static"),
    LoadCase("forward_bending_stage2", (2300.0 * _C45, 0.0, -2300.0 * _C45), "ultimate"),
    LoadCase("lateral_bending_static", (0.0, 1000.0, 0.0), "static", lever_mm=230.0),
    # out of phase: +-F parallel to the steerer axis at y = +-hy: no net force, a moment
    # (sum of q x F over both sides: Mx = 2 hy F, My = Mz = 0)
    LoadCase("fatigue_out_of_phase", (0.0, 0.0, 0.0), "fatigue", moment_Nmm=(2 * _hy * F_OUT_OF_PHASE, 0.0, 0.0)),
    # in phase: 2F along the stem axis, acting at the hood points (moment added in loads_of)
    LoadCase("forward_bending_fatigue", (2 * F_IN_PHASE, 0.0, 0.0), "fatigue", along_stem=True),
)


def loads_of(p, lc):
    """Resultant force and moment about the bar-clamp centre B of a load case on stem p."""
    d, n, S, B = stem.frame(p)
    dv = np.array([d.X, d.Y, d.Z])
    F = np.array(lc.force_N, float)
    M = np.array(lc.moment_Nmm, float)
    if lc.along_stem:
        F = F[0] * dv
        M = M + np.cross(np.array([_hx, 0.0, _hz]), F)   # the two hood points' mean (y cancels)
    if lc.lever_mm:
        # load point on the test bar at lever_mm from the steerer axis (measured square to it)
        s = lc.lever_mm / math.cos(math.radians(p.angle_deg))
        M = M + np.cross((s - p.length) * dv, F)
    return F, M


def _rule(name, ok, value, limit, basis, **kw):
    return {"check": name, "pass": bool(ok), "value": value, "limit": limit, "basis": basis, **kw}


def body_supports(p):
    """Facet selectors of the body FEA: (fixed, loaded)."""
    d, n, S, B = stem.frame(p)
    Bv = np.array([B.X, B.Y, B.Z])
    rs, rb = p.steerer_d / 2, p.bar_d / 2

    def fixed(c):      # steerer bore (the steerer tube holds the stem)
        return (np.abs(np.hypot(c[0], c[1]) - rs) < 0.3) & (c[2] > -0.1) & (c[2] < p.stack_h + 0.1)

    def bar(c):        # bar bore (the handlebar pushes on it)
        rel = c - Bv[:, None]
        return np.abs(np.hypot(rel[0], rel[2]) - rb) < 0.3
    return fixed, bar


TEST_BAR_EXT = 12.0          # test bar length beyond each side of the bar clamp (load band)
TEST_BAR_OVERLAP = 0.02      # radial overlap of the test bar into the clamp bores (bonded)
TEST_BAR_WALL = 3.0          # test bar: tube (fewer elements than a solid bar, still far stiffer than the clamp)
AMG_ABOVE_TETS = 60_000      # larger meshes: AMG-CG instead of the sparse LU (memory), as in mesh_study


def assembly_shape(p, body, faceplate):
    """FEA model of the ISO test set-up: body + faceplate + a solid test bar in the clamp,
    bonded (no slip, no separation; bolts not modelled). The test bar carries the load
    into both clamp halves, as the handlebar does."""
    from build123d import Cylinder, Plane
    d, n, S, B = stem.frame(p)
    L = p.bar_clamp_w + 2 * TEST_BAR_EXT
    pl = Plane(origin=B, x_dir=d, z_dir=(0, 1, 0))
    bar = pl * Cylinder(p.bar_d / 2 + TEST_BAR_OVERLAP, L) - pl * Cylinder(p.bar_d / 2 - TEST_BAR_WALL, L + 2)
    return body.fuse(faceplate).fuse(bar).clean()


def assembly_selectors(p):
    """(fixed, load band on the test bar outside the clamp, part-element mask by centroid)."""
    fixed, _ = body_supports(p)
    B = stem.frame(p)[3]
    Bv = np.array([B.X, B.Y, B.Z])
    rb = p.bar_d / 2 + TEST_BAR_OVERLAP

    def band(c):
        rel = c - Bv[:, None]
        return (np.abs(np.hypot(rel[0], rel[2]) - rb) < 0.3) & (np.abs(rel[1]) > p.bar_clamp_w / 2 + 1.0)

    def part(c):       # elements of the stem (not the test bar)
        rel = c - Bv[:, None]
        return (np.hypot(rel[0], rel[2]) > p.bar_d / 2) | (np.abs(rel[1]) > p.bar_clamp_w / 2 + TEST_BAR_EXT + 0.1)
    return fixed, band, part


def case_loads(p, cases=LOAD_CASES, sel=None):
    """{name: [(load selector, F, M about B, B)]} for fea.static.solve_cases."""
    sel = sel or assembly_selectors(p)[1]
    B = stem.frame(p)[3]
    return {lc.name: [(sel, *loads_of(p, lc), (B.X, B.Y, B.Z))] for lc in cases}


def part_results(res, part):
    """Restrict the stress results of solve_cases(fields=True) to the stem's own elements."""
    for r in res.values():
        vm, c = r.fields["vm_el"], r.fields["centroids"]
        m = part(c)
        k = int(np.argmax(np.where(m, vm, -1)))
        r.vm_max_MPa = round(float(vm[k]), 1)
        r.vm_p999_MPa = round(float(np.percentile(vm[m], 99.9)), 1)
        r.vm_at_mm = tuple(round(float(x), 1) for x in c[:, k])
    return res


def body_fea(p, body, cases=LOAD_CASES, h=2.0, curvature=12, solver=None, fields=False, faceplate=None):
    """Stem + faceplate + test bar: one mesh, one stiffness factorisation, one
    back-substitution per load case. Stresses are over the stem's elements only."""
    from ..fea.static import mesh_shape, solve_cases
    if faceplate is None:
        body, faceplate = stem.build(p)
    mesh = mesh_shape(assembly_shape(p, body, faceplate), h, curvature)
    fixed, band, part = assembly_selectors(p)
    mat = MATERIALS[p.material]
    solver = solver or ("amg" if mesh.t.shape[1] > AMG_ABOVE_TETS else "direct")
    res = solve_cases(mesh, mat, fixed, case_loads(p, cases, band), solver, fields=True)
    part_results(res, part)
    if not fields:
        for r in res.values():
            del r.fields
    return res


def allowable(mat, kind):
    if kind == "static":
        return mat.yield_MPa / SF_STATIC, f"yield {mat.yield_MPa} MPa / {SF_STATIC}"
    if kind == "ultimate":
        return mat.tensile_MPa / SF_ULTIMATE, f"tensile {mat.tensile_MPa} MPa / {SF_ULTIMATE} (no fracture, linear estimate)"
    sf = FATIGUE_TEST_MPA.get(_mat_name(mat), mat.fatigue_MPa)
    return sf / SF_FATIGUE, f"fatigue {sf:g} MPa @1e5 / {SF_FATIGUE}"


def _mat_name(mat):
    return next((k for k, v in MATERIALS.items() if v == mat), None)


def verify(p: stem.StemParams, fea=True, h=2.0, cases=LOAD_CASES):
    cases = tuple(cases)                        # iterated twice: the solves, then the rules
    names = [lc.name for lc in cases]
    if len(set(names)) != len(names):           # results are keyed by name
        raise ValueError(f"duplicate load case names: {names}")
    b, f = stem.build(p)
    g = stem.checks(p, b, f)
    mat = MATERIALS[p.material]
    rules = [
        _rule("geometry.valid_solids", g["body_valid"] and g["faceplate_valid"], True, True, "B-rep check, one solid each"),
        *[_rule(f"geometry.interference.{k}", v == 0, v, 0, "mm3 overlap with mating part")
          for k, v in g["interference_mm3"].items()],
    ]
    walls = {"body": min_wall(b), "faceplate": min_wall(f)}
    for k, w in walls.items():
        t = w["min_mm"] if w else 0.0
        rules.append(_rule(f"wall.{k}", t >= MIN_WALL_MM - 1e-3, t, MIN_WALL_MM,
                           "measured on the B-rep (ray along inward normal)", at_mm=w and w["at_mm"]))
    for k, v in g["thread_engagement_mm"].items():
        rules.append(_rule(f"thread.{k}", v >= THREAD_ENGAGEMENT_D * BOLT_D, v, THREAD_ENGAGEMENT_D * BOLT_D,
                           f"M{BOLT_D:g} in aluminium: engagement >= {THREAD_ENGAGEMENT_D} d"))
    rules.append(_rule("thread.tap_drill_M5", g["tap_drill_fits_M5"], p.tap_drill_d, list(stem.M5_DRILL),
                       "tap drill within the M5 minor-diameter band"))
    m = g["mass_g"]["total_excl_bolts"]
    rules.append(_rule("mass.total_g", m <= p.mass_target_g, m, p.mass_target_g, "parameter mass_target_g"))
    fea_out = {}
    if fea:
        res = body_fea(p, b, cases, h, faceplate=f)
        for lc in cases:
            r = res[lc.name]
            allow, basis = allowable(mat, lc.kind)
            F, M = loads_of(p, lc)
            rules.append(_rule(f"strength.{lc.name}", r.vm_p999_MPa <= allow, r.vm_p999_MPa, round(allow, 1),
                               basis + " (von Mises, 99.9th percentile)", provisional_load=lc.provisional,
                               load_N=[round(float(x), 1) for x in F], moment_Nm=[round(float(x) / 1000, 1) for x in M],
                               at_mm=r.vm_at_mm, max_disp_mm=r.max_disp_mm))
            fea_out[lc.name] = asdict(r)
    return {"params": stem.asdict(p), "material": asdict(mat), "rules": rules, "walls": walls,
            "fea": fea_out, "mass_g": g["mass_g"],
            "pass": all(r["pass"] for r in rules),
            "failed": [r["check"] for r in rules if not r["pass"]]}
