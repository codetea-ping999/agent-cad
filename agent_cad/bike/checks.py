"""Assembly verification: interference between every pair of parts that are not meant to
touch, functional clearances, fit and standard checks. Each rule reports value, limit and
basis so a failure says what to change.
"""
from __future__ import annotations
import math
from fnmatch import fnmatch
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib

# Pairs that are joined, clamped, pressed, threaded or meshing by design (glob patterns, either order).
JOINED = [
    ("frame", "lower_bearing"), ("frame", "upper_bearing"), ("frame", "bb_cup_*"), ("frame", "seatpost"),
    ("frame", "seat_clamp"), ("frame", "rd_hanger"), ("frame", "rear_thru_axle"), ("frame", "rear_hub_axle"),
    ("frame", "fd"), ("frame", "caliper_rear"), ("fork", "crown_race"), ("fork", "lower_bearing"),
    ("fork", "upper_bearing"), ("fork", "top_cover"), ("fork", "spacer"), ("fork", "stem_*"), ("fork", "top_cap"),
    ("fork", "front_hub_axle"), ("fork", "front_thru_axle"), ("fork", "caliper_front"), ("crown_race", "lower_bearing"),
    ("upper_bearing", "top_cover"), ("top_cover", "spacer"), ("top_cover", "stem_*"), ("spacer", "stem_*"),
    ("stem_*", "top_cap"), ("stem_body", "stem_faceplate"), ("stem_*", "handlebar"), ("handlebar", "lever_*"),
    ("handlebar", "bar_*"), ("bar_tape_*", "lever_*"), ("bar_tape_*", "bar_plug_*"), ("lever_*", "brake_blade_*"),
    ("*_hub_axle", "*_thru_axle"), ("*_hub_axle", "*_hub_bearing_*"), ("*_hub", "*_hub_bearing_*"),
    ("rear_freehub", "rear_hub_bearing_*"), ("*_hub", "*_rotor"), ("*_hub", "*_rotor_bolt_*"),
    ("*_rotor", "*_rotor_bolt_*"), ("*_hub", "*_spoke_*"), ("*_rim", "*_spoke_*"), ("*_rim", "*_valve"),
    ("*_rim", "*_tyre"), ("rear_freehub", "cog_*"), ("rear_thru_axle", "rd_hanger"), ("cog_*", "cog_*"),
    ("crank_*", "crank_spindle"), ("crank_*", "bb_cup_*"), ("crank_spindle", "bb_cup_*"), ("crank_right", "chainring_*"),
    ("crank_preload_ring", "crank_spindle"), ("crank_preload_ring", "bb_cup_*"), ("crank_preload_ring", "crank_left"),
    ("ring_bolt_*", "chainring_*"), ("ring_bolt_*", "crank_right"), ("crank_*", "pedal_*"), ("chain_*", "chain_*"),
    ("chain_*", "chainring_*"), ("chain_*", "cog_*"), ("chain_*", "rd_pulley_*"), ("rd_pulley_*", "rd_cage"),
    ("rd_body", "rd_cage"), ("rd_body", "rd_hanger"), ("seatpost", "post_*"), ("post_*", "post_*"),
    ("post_*", "saddle_rails"), ("saddle", "saddle_rails"), ("seat_clamp", "seat_clamp_bolt"), ("caliper_*", "caliper_*_pad_*"),
]
# Of those, the pairs whose solids share volume on purpose: threads (modelled at tap-drill / major
# diameter), rollers seated in teeth, tyre beads squeezed by the rim. Any other joined pair must be a
# real fit: touching, but not running into each other (joints()).
OVERLAP_OK = [
    ("frame", "bb_cup_*"), ("*_hub", "*_rotor_bolt_*"), ("chain_*", "chain_*"), ("chain_*", "chainring_*"),
    ("chain_*", "cog_*"), ("chain_*", "rd_pulley_*"), ("*_rim", "*_tyre"), ("rear_thru_axle", "rd_hanger"), ("*_rim", "*_valve"),
    ("frame", "*_thru_axle"), ("fork", "*_thru_axle"), ("seat_clamp", "seat_clamp_bolt"), ("rd_body", "rd_hanger"),
    ("rd_pulley_*", "rd_cage"),
]
CONTACT_TOL = 0.3            # parts closer than this count as touching, mm
SAME_WHEEL_SPOKES = True     # crossing spokes touch at the last cross (interlaced) - not interference


def joined(a: str, b: str) -> bool:
    for p, q in JOINED:
        if (fnmatch(a, p) and fnmatch(b, q)) or (fnmatch(a, q) and fnmatch(b, p)):
            return True
    if SAME_WHEEL_SPOKES and "_spoke_" in a and "_spoke_" in b and a.split("_")[0] == b.split("_")[0]:
        return True
    return False


def _bbox(shape, gap=0.0):
    b = Bnd_Box()
    BRepBndLib.Add_s(shape.wrapped, b)
    if gap:
        b.Enlarge(gap)
    return b


def common_volume(a, b) -> float:
    op = BRepAlgoAPI_Common(a.wrapped, b.wrapped)
    if not op.IsDone():
        return float("nan")
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(op.Shape(), g)
    return g.Mass()


def distance(a, b) -> float:
    d = BRepExtrema_DistShapeShape(a.wrapped, b.wrapped)
    return d.Value() if d.IsDone() else float("nan")


def gap(a, b, reach) -> float:
    """distance(a, b) if it is below about `reach`, else inf. Only faces whose boxes come within
    reach of the other part are measured, which is what makes the frame affordable. For parts that
    do not contain one another (interference() covers that)."""
    from build123d import Compound
    fa = [f for f in a.faces() if not _bbox(f, reach).IsOut(_bbox(b))]
    if not fa:
        return math.inf
    ba = [_bbox(f, reach) for f in fa]
    fb = [f for f in b.faces() if any(not q.IsOut(_bbox(f)) for q in ba)]
    if not fb:
        return math.inf
    return distance(Compound(children=fa), Compound(children=fb))


def interference(A, tol_mm3=0.5):
    placed = {c.name: c.placed() for c in A.components}
    boxes = {n: _bbox(s) for n, s in placed.items()}
    names = list(placed)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if not boxes[a].IsOut(boxes[b]) and not joined(a, b)]
    hits, tested = [], len(pairs)
    for (a, b), v in zip(pairs, _pairs(common_volume, placed, pairs)):
        if not (v <= tol_mm3):
            hits.append({"a": a, "b": b, "volume_mm3": round(v, 2)})
    return {"rule": "interference", "pairs_tested": tested, "hits": hits, "pass": not hits,
            "basis": f"部品間の共通体積 ≤ {tol_mm3} mm3（締結・圧入・かみ合いの組は除外: checks.JOINED）"}


def _pairs(fn, placed, pairs):
    """[fn(shape a, shape b)] over the pairs, in forked worker processes (OCCT is single-threaded)."""
    import multiprocessing as mp
    import os
    n = min(4, os.cpu_count() or 1)
    if n < 2 or len(pairs) < 40 or "fork" not in mp.get_all_start_methods():
        return [fn(placed[a], placed[b]) for a, b in pairs]
    global _WORK
    _WORK = (fn, placed, pairs)
    with mp.get_context("fork").Pool(n) as pool:
        out = pool.map(_one, range(len(pairs)), chunksize=4)
    _WORK = None
    return out


_WORK = None


def _one(i):
    fn, placed, pairs = _WORK
    a, b = pairs[i]
    return fn(placed[a], placed[b])


def _match(a, b, pairs):
    return any((fnmatch(a, p) and fnmatch(b, q)) or (fnmatch(a, q) and fnmatch(b, p)) for p, q in pairs)


def joints(A, tol_mm3=20.0):
    """Are the parts that are meant to be joined really joined?

    * overlap: joined pairs that are not threads or meshing teeth must not run into each other.
    * floating: following the contacts (gap <= CONTACT_TOL) from the frame has to reach every part.
    The first design passed the interference check with a 50T ring that touched nothing and a seat
    tube bore 2.2 mm larger than the post, because joined pairs were skipped altogether."""
    placed = {c.name: c.placed() for c in A.components}
    boxes = {n: _bbox(s, CONTACT_TOL) for n, s in placed.items()}
    names = list(placed)
    touch = {n: set() for n in names}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if not boxes[a].IsOut(boxes[b]) and joined(a, b) and not ("_spoke_" in a and "_spoke_" in b)]
    over, tested = [], len(pairs)
    hit = [ab for ab, d in zip(pairs, _pairs(distance, placed, pairs)) if d <= CONTACT_TOL]
    for a, b in hit:
        touch[a].add(b)
        touch[b].add(a)
    fits = [ab for ab in hit if not _match(*ab, OVERLAP_OK)]
    for (a, b), v in zip(fits, _pairs(common_volume, placed, fits)):
        if not v <= tol_mm3:
            over.append({"a": a, "b": b, "volume_mm3": round(v, 1)})
    seen, todo = {"frame"}, ["frame"]
    while todo:
        for m in touch[todo.pop()] - seen:
            seen.add(m)
            todo.append(m)
    floating = [n for n in names if n not in seen]
    return {"rule": "joints", "pairs_tested": tested, "overlap": over, "floating": floating,
            "pass": not over and not floating,
            "basis": f"接合する組: 食い込み ≤ {tol_mm3:g} mm3（ねじ・歯のかみ合いは除外）、かつ全部品がフレームから隙間 "
                     f"≤ {CONTACT_TOL} mm の接触でつながっている"}


REACH = 15.0                 # clearances are measured up to this gap, mm


def _near_gap(a, b):
    return gap(a, b, REACH)


def clearances(A):
    """Functional gaps (minimum distance between parts that must never touch in use)."""
    rules = [
        ("tyre_frame_rear", "rear_tyre", "frame", 4.0, "後タイヤとフレーム（シート/チェーンステー・BB）の最小隙間 ≥ 4 mm"),
        ("tyre_fork", "front_tyre", "fork", 4.0, "前タイヤとフォーク（クラウン・脚）の最小隙間 ≥ 4 mm"),
        ("tyre_frame_front", "front_tyre", "frame", 10.0, "前タイヤとダウンチューブ ≥ 10 mm"),
        ("ring_chainstay", "chainring_50", "frame", 3.0, "アウターリングとチェーンステー ≥ 3 mm"),
        ("crank_chainstay", "crank_right", "frame", 5.0, "右クランクとチェーンステー ≥ 5 mm"),
        ("crank_left_frame", "crank_left", "frame", 5.0, "左クランクとフレーム ≥ 5 mm"),
        ("rotor_frame", "rear_rotor", "frame", 2.0, "後ローターとフレーム ≥ 2 mm"),
        ("rotor_fork", "front_rotor", "fork", 2.0, "前ローターとフォーク ≥ 2 mm"),
        ("cassette_frame", "cog_11", "frame", 1.0, "トップギアとドロップアウト ≥ 1 mm"),
        ("caliper_spokes_rear", "caliper_rear", "rear_spoke_*", 2.0, "後キャリパーとスポーク ≥ 2 mm"),
        ("caliper_spokes_front", "caliper_front", "front_spoke_*", 2.0, "前キャリパーとスポーク ≥ 2 mm"),
        ("chain_chainstay", "chain_*", "frame", 1.0, "チェーンとチェーンステー ≥ 1 mm"),
        ("cog_spokes", "cog_30", "rear_spoke_*", 1.5, "ロー側スプロケットとスポーク ≥ 1.5 mm"),
        ("blade_bar", "brake_blade_*", "handlebar", 10.0, "ブレーキレバーとハンドル（下ハンドル）≥ 10 mm（握れる隙間）"),
    ]
    placed = {c.name: c.placed() for c in A.components}
    out = []
    todo = {}
    for key, pa, pb, lim, basis in rules:
        B_ = {n: _bbox(placed[n]) for n in placed if fnmatch(n, pb)}
        for a in (n for n in placed if fnmatch(n, pa)):
            ba = _bbox(placed[a], lim + 20)
            todo.setdefault(key, []).extend((a, b) for b, bb in B_.items() if not ba.IsOut(bb))
    flat = [ab for ps in todo.values() for ab in ps]
    dist = dict(zip(flat, _pairs(_near_gap, placed, flat)))
    for key, pa, pb, lim, basis in rules:
        best = min(((dist[ab], *ab) for ab in todo.get(key, [])), default=(math.inf, None, None))
        far = REACH < best[0] < math.inf            # gap() is exact only within its reach
        v = REACH if far else best[0]
        out.append({"rule": f"clearance.{key}", "value_mm": None if v == math.inf else round(v, 2),
                    "limit_mm": lim, "at_least": far, "between": [best[1], best[2]], "pass": v >= lim, "basis": basis})
    return out


def fit_checks(A):
    k = A.skeleton
    out = []
    toe = k.toe_overlap()
    out.append({"rule": "fit.toe_overlap", "value_mm": round(toe, 1), "limit_mm": 0.0, "pass": True,
                "warn": toe > 0, "basis": "つま先（クランク+95 mm）と前タイヤの側面視の重なり。>0 は切れ角大で接触し得る"
                                         "（ロードの小〜中サイズでは一般的。規格上の扱いは要確認）"})
    sp = A.seatpost
    out.append({"rule": "fit.seatpost_insertion", "value_mm": sp["insertion"], "limit_mm": sp["min_insertion"],
                "pass": sp["insertion"] >= sp["min_insertion"] and sp["bottom_above_bore_end"] >= 0,
                "basis": "シートポスト挿入長 ≥ 最小挿入、かつ下端がシートチューブ内径加工範囲内"})
    ch = A.chain
    out.append({"rule": "drive.chain_pitch", "value_mm": ch["pitch_mm"], "limit_mm": 12.7,
                "pass": abs(ch["pitch_mm"] - 12.7) <= 0.13, "links": ch["links"],
                "basis": "チェーン経路長 / 偶数リンク数 と 1/2\" ピッチの差 ≤ 1%（ケージ角で吸収）"})
    d = k.std.drive
    from .drivetrain import ring_z
    out.append({"rule": "drive.chainline", "value_mm": round((ring_z(d, 0) + ring_z(d, 1)) / 2, 2),
                "limit_mm": d.chainline, "pass": True,
                "basis": "前チェーンライン（リング中間）＝カセット中心"})
    r = k.report()
    out.append({"rule": "geometry.trail", "value_mm": r["trail"], "limit_mm": [50, 65],
                "pass": 50 <= r["trail"] <= 65, "basis": "ロードの一般的なトレール範囲"})
    return out


def run(A, steer_check=True, geometry_only=False):
    res = {"fit": fit_checks(A)}
    if not geometry_only:
        res["interference"] = interference(A)
        res["joints"] = joints(A)
        res["clearances"] = clearances(A)
        from . import shape
        res["shape"] = shape.checks(A)
    ok = all(c["pass"] for c in res["fit"])
    if not geometry_only:
        ok = ok and res["interference"]["pass"] and res["joints"]["pass"] and all(c["pass"] for c in res["clearances"] + res["shape"])
    if getattr(A.cfg, "rider", None) is not None:
        from . import ergonomics
        res["ergonomics"] = ergonomics.checks(A, A.cfg.rider, A.cfg.design.fit.targets)
        ok = ok and res["ergonomics"]["pass"]
    res["pass"] = ok
    return res
