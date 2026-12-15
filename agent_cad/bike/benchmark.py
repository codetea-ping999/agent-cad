"""Benchmark: production road race frames (geometry as published) against AC-2000.

The user's view of the brands (2026-12-15) -- ergonomics: Specialized (Body Geometry);
manufacturing craft: Cannondale; refined function / integration: BMC; also Giant, Trek,
Felt -- is checked here against numbers, not taken as given.

Source of every row: Bike Insights geometry pages (bikeinsights.com, which copy the makers'
charts), fetched 2026-12-15. Rider height ranges are the makers' where the page gives them
(BMC, Giant, CAAD13 mapped by table position; Felt converted from feet/inches).

`place_rider` puts this project's rider model (rider.py) on a production bike with the same
saddle height and the bike's stock stem, and reports the posture that results. That is the
calibration test for the fit solver: a rider of the height a maker sizes for should come out
inside the solver's own target ranges on that maker's bike.
"""
from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    brand: str
    model: str
    size: str
    stack: float
    reach: float
    head_angle: float
    seat_angle: float
    fork_offset: float
    bb_drop: float
    chainstay: float
    head_tube: float
    wheelbase: float
    ett: float
    crank: float = 0.0          # stock crank, mm (0: not listed)
    stem: float = 0.0           # stock stem, mm (0: not listed)
    stem_angle: float = -6.0
    bar: float = 0.0
    height: tuple = ()          # maker's rider height range, mm

    @property
    def trail(self):
        r = 622 / 2 + 28           # 28 mm tyre, as AC-2000
        a = math.radians(self.head_angle)
        return (r * math.cos(a) - self.fork_offset) / math.sin(a)

    @property
    def stack_reach(self):
        return self.stack / self.reach


def _rows(brand, model, sizes, cols, **common):
    keys = ("stack", "reach", "head_angle", "seat_angle", "fork_offset", "bb_drop", "chainstay", "head_tube",
            "wheelbase", "ett", "crank", "stem", "bar", "height")
    out = []
    for i, s in enumerate(sizes):
        kw = {k: cols[k][i] for k in keys if k in cols}
        kw.update(common)
        out.append(Frame(brand, model, s, **kw))
    return out


_FT = lambda ft, inch: round((ft * 12 + inch) * 25.4)  # noqa: E731

FRAMES = (
    _rows("Specialized", "Tarmac SL8 (2024)", ("44", "49", "52", "54", "56", "58", "61"), dict(
        stack=(501, 514, 527, 544, 565, 591, 612), reach=(366, 375, 380, 384, 395, 402, 408),
        head_angle=(70.5, 71.75, 72.5, 73, 73.5, 73.5, 74), seat_angle=(75.5, 75.5, 74, 74, 73.5, 73.5, 73),
        fork_offset=(47, 47, 47, 44, 44, 44, 44), bb_drop=(74, 74, 74, 72, 72, 72, 72), chainstay=(410,) * 7,
        head_tube=(99, 109, 120, 137, 157, 184, 204), wheelbase=(970, 973, 975, 978, 991, 1006, 1013),
        ett=(496, 509, 531, 541, 563, 577, 595), crank=(165, 165, 170, 172.5, 172.5, 175, 175),
        stem=(70, 80, 90, 100, 100, 110, 110), bar=(360, 380, 400, 420, 420, 440, 440)))
    + _rows("BMC", "Teammachine SLR 01 (2026)", ("47", "51", "54", "56", "58", "61"), dict(
        stack=(506, 530, 550, 565, 584, 608), reach=(367, 377, 386, 392, 401, 409),
        head_angle=(71.5, 71.5, 72.3, 72.3, 72.3, 72.3), seat_angle=(74, 74, 73.5, 73.5, 73, 73),
        fork_offset=(48, 48, 43, 43, 43, 43), bb_drop=(69,) * 6, chainstay=(410,) * 6,
        head_tube=(108, 133, 149, 165, 184, 211), wheelbase=(968, 986, 989, 1000, 1015, 1030),
        ett=(515, 532, 552, 562, 582, 598), crank=(170, 170, 172.5, 172.5, 175, 175),
        stem=(90, 100, 100, 110, 110, 120),
        height=((), (1660, 1740), (1720, 1800), (1780, 1860), (1840, 1920), (1900, 2000))), stem_angle=-12.0)
    + _rows("Giant", "TCR Advanced SL Disc (2025)", ("M", "ML", "L", "XL"), dict(
        stack=(528, 545, 562, 581), reach=(383, 388, 393, 402), head_angle=(72.3, 73, 73, 73),
        seat_angle=(74, 73.5, 73, 73), fork_offset=(45,) * 4, bb_drop=(70, 70, 67, 67), chainstay=(405,) * 4,
        head_tube=(130, 145, 165, 185), wheelbase=(977, 980, 991, 1006), ett=(535, 550, 565, 580),
        crank=(170, 172.5, 172.5, 175), stem=(90, 100, 110, 110), bar=(400, 420, 420, 440),
        height=((1710, 1810), (1770, 1870), (1830, 1930), (1890, 1990))))
    + _rows("Felt", "FR Advanced (2024)", ("45", "48", "51", "54", "56", "58", "61"), dict(
        stack=(496.2, 509.2, 526.6, 546.2, 567.3, 590.5, 617.4), reach=(364.6, 370.8, 375.2, 384.8, 390, 404.2, 411.5),
        head_angle=(70.5, 71.5, 72.4, 72.6, 73.2, 73.8, 73.8), seat_angle=(75.3, 74.5, 74, 73.5, 73.5, 73.3, 73),
        fork_offset=(51, 51, 51, 45, 45, 45, 45), bb_drop=(74, 74, 74, 72, 72, 72, 72),
        chainstay=(406, 406, 406, 408, 408, 410, 410), head_tube=(90, 100, 115, 135, 155, 177, 205),
        wheelbase=(967.4, 969.4, 971.4, 982.1, 988.2, 1005.3, 1020.4),
        ett=(494.8, 512, 526.2, 546.6, 558.1, 581.4, 600.3), crank=(167.5, 167.5, 170, 172.5, 172.5, 175, 175),
        stem=(80, 80, 90, 100, 100, 110, 120),
        height=((_FT(4, 9), _FT(5, 0)), (_FT(5, 0), _FT(5, 5)), (_FT(5, 5), _FT(5, 8)), (_FT(5, 8), _FT(5, 10)),
                (_FT(5, 10), _FT(6, 0)), (_FT(6, 0), _FT(6, 2)), (_FT(6, 2), _FT(6, 5)))))
    + _rows("Cannondale", "CAAD13 Disc (2022, aluminium)", ("44", "48", "51", "54", "56", "58", "60", "62"), dict(
        stack=(505, 520, 535, 555, 575, 595, 615, 635), reach=(370, 374, 378, 384, 389, 395, 400, 406),
        head_angle=(70.9, 71.2, 71.2, 71.2, 73, 73, 73, 73),
        seat_angle=(74.5, 74.3, 74.1, 73.7, 73.3, 72.9, 72.5, 72.1), fork_offset=(55, 55, 55, 55, 45, 45, 45, 45),
        bb_drop=(79, 74, 74, 72, 72, 69, 69, 69), chainstay=(408,) * 8,
        head_tube=(94, 114, 130, 154, 164, 188, 209, 230), wheelbase=(976, 985, 994, 1008, 992, 1005, 1016, 1028),
        ett=(510, 520, 530, 546, 562, 578, 594, 611), crank=(0,) * 8, stem=(0,) * 8,
        height=((), (1600, 1700), (1650, 1750), (1700, 1800), (1770, 1870), (1820, 1930), (1870, 1980),
                (1950, 2050))))
    + _rows("Cannondale", "SuperSix EVO (2026)", ("44", "48", "50", "52", "54", "56", "58", "61"), dict(
        stack=(495, 508, 520, 532, 545, 565, 585, 615), reach=(373, 376, 379, 383, 387, 393, 398, 406),
        head_angle=(70.9, 71.2, 71.2, 71.2, 71.2, 73, 73, 73), seat_angle=(74.5, 74, 74, 74, 74, 73.5, 73, 72.5),
        fork_offset=(55, 55, 55, 55, 55, 45, 45, 45), bb_drop=(74, 74, 74, 72, 72, 69, 69, 69), chainstay=(410,) * 8,
        head_tube=(89, 101, 114, 130, 143, 154, 178, 209), wheelbase=(980, 0, 0, 0, 0, 0, 0, 1024),
        ett=(510, 0, 0, 0, 0, 0, 0, 600), crank=(165, 165, 165, 170, 170, 170, 172.5, 172.5),
        stem=(80, 80, 90, 90, 100, 100, 110, 110), height=((1440, 1540),) + ((),) * 6 + ((1900, 2000),)))
    + _rows("Trek", "Emonda SLR H1.5 (2023)", ("50", "52", "54"), dict(
        stack=(521, 533, 541), reach=(378, 383, 386), head_angle=(72.1, 72.8, 73), seat_angle=(74.6, 74.2, 73.7),
        fork_offset=(45, 45, 45), bb_drop=(72, 72, 70), chainstay=(410,) * 3, head_tube=(111, 121, 131),
        wheelbase=(974, 977, 981), ett=(521, 534, 543), stem=(80, 90, 90)))
)


def for_height(stature: float):
    """Each model's size for a rider of this height: the maker's height range where given,
    otherwise the size whose stack is closest to the sized-for neighbours (by brand median)."""
    out = {}
    for f in FRAMES:
        if f.height and f.height[0] <= stature <= f.height[1]:
            key = (f.brand, f.model)
            # overlapping ranges: keep the size whose range is centred nearest
            if key not in out or abs(sum(f.height) / 2 - stature) < abs(sum(out[key].height) / 2 - stature):
                out[key] = f
    return list(out.values())


def by_stack(stack: float):
    """Each model's size with the stack nearest to `stack` (same front-end height)."""
    best = {}
    for f in FRAMES:
        key = (f.brand, f.model)
        if key not in best or abs(f.stack - stack) < abs(best[key].stack - stack):
            best[key] = f
    return list(best.values())


def reach_at_stack(stack: float):
    """Linear fit reach = a + b * stack over all published sizes (makers scale stack/reach
    linearly, BMC and Cannondale say so). Returns (reach, residual SD)."""
    xs = [f.stack for f in FRAMES]
    ys = [f.reach for f in FRAMES]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    sd = math.sqrt(sum((y - a - b * x) ** 2 for x, y in zip(xs, ys)) / (n - 2))
    return a + b * stack, sd


def head_angle_at_stack(stack: float) -> float:
    """Head angle from the makers' linear regression on stack (small frames are slacker)."""
    xs = [f.stack for f in FRAMES]
    ys = [f.head_angle for f in FRAMES]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my + b * (stack - mx)


def place_rider(f: Frame, r=None, saddle_bb_to_sit=None, post_setback=15.0, spacers=15.0, elbow=25.0,
                crank=None, stem=None, bar=None):
    """This project's rider on a production frame: saddle at the same BB-to-sit distance on the
    frame's seat axis (sit point behind the axis by setback + 25 mm, as AC-2000's saddle), stock
    stem with `spacers`, AC-1301-family bar. Returns the posture and contact distances."""
    from . import rider as R
    from ..parts import handlebar as hb
    r = r or R.Rider()
    t = R.FitTargets()
    crank = crank or f.crank or 170.0
    if saddle_bb_to_sit is None:
        saddle_bb_to_sit = math.hypot(*R.solve_fit(r, t).sit)
    sa = math.radians(f.seat_angle)
    z = saddle_bb_to_sit * math.sin(sa)
    sit = (-z / math.tan(sa) - (post_setback + 25.0), z)
    bar_w = bar or f.bar or 400.0
    hood, _ = R.hood_offset(hb.HandlebarParams(width=min(max(bar_w, 360.0), 440.0)))
    ha = math.radians(f.head_angle)
    up = 8.0 + spacers + 20.0                  # top cover + spacers + half stem stack
    st = stem or f.stem or 100.0
    sang = math.radians(90.0 - f.head_angle + f.stem_angle)
    clamp = (f.reach - up * math.cos(ha) + st * math.cos(sang), f.stack + up * math.sin(ha) + st * math.sin(sang))
    grip = (clamp[0] + hood[0], clamp[1] + hood[1])
    torso = 45.0
    for _ in range(40):
        hip = R.hip_xy(r, sit, torso)
        torso, sh = R.solve_torso(r, hip, grip, elbow)
    hip = R.hip_xy(r, sit, torso)
    el = R.arm_ik(r, sh, grip, elbow)
    return {"bike": f"{f.brand} {f.model} {f.size}", "torso_deg": round(torso, 1),
            "shoulder_deg": round(R._ang(R._v(sh, hip), R._v(sh, el)), 1),
            "kops_mm": round(R.kops_offset(r, t, sit, crank, torso), 1),
            "sit_to_hood_mm": round(grip[0] - sit[0], 1), "hood_drop_mm": round(sit[1] - grip[1], 1)}


def compare(design_report: dict, stature: float):
    """AC-2000 frame vs the production sizes for the same rider height and the same stack."""
    fr = design_report["frame"]
    rows = for_height(stature) or by_stack(fr["stack"])
    med = lambda k: sorted(getattr(f, k) for f in rows)[len(rows) // 2]  # noqa: E731
    pred, sd = reach_at_stack(fr["stack"])
    return {"sizes": [f"{f.brand} {f.model} {f.size}" for f in rows],
            "stack": (fr["stack"], med("stack")), "reach": (fr["reach"], med("reach")),
            "seat_angle": (fr["seat_angle"], med("seat_angle")),
            "reach_expected_at_stack": (round(pred, 1), round(sd, 1)),
            "reach_excess_sd": round((fr["reach"] - pred) / sd, 1)}
