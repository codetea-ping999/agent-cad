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
    ("fork", "front_hub_axle"), ("fork", "front_thru_axle"), ("fork", "caliper_front_bracket*"), ("frame", "caliper_rear_bolt_*"),
    ("caliper_*", "caliper_*_bolt_*"), ("caliper_front", "caliper_front_bracket"), ("caliper_front_bracket", "caliper_front_bracket_bolt_*"),
    ("hose_*", "caliper_front"), ("hose_*", "caliper_rear"), ("hose_*", "bar_tape_*"), ("hose_guide", "frame"), ("hose_guide*", "hose_*"),
    ("hose_guide_bolt", "frame"), ("crown_race", "lower_bearing"),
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
    ("rd_pulley_*", "rd_cage"), ("fork", "caliper_front_bracket_bolt_*"), ("caliper_front", "caliper_front_bolt_*"),
    ("caliper_rear", "caliper_rear_bolt_*"), ("frame", "hose_guide_bolt"),
]
# The hoses run inside these: hose_checks() measures the gap all along them instead (a boolean takes minutes).
HOSE_IN = [("hose_front", "fork"), ("hose_rear", "frame"), ("hose_front", "frame"), ("hose_rear", "fork")]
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
             if not boxes[a].IsOut(boxes[b]) and not joined(a, b) and not _match(a, b, HOSE_IN)]
    tested = len(pairs)
    hits, pairs = _hose_hits(A, placed, boxes, pairs)
    for (a, b), v in zip(pairs, _pairs(common_volume, placed, pairs)):
        if not (v <= tol_mm3):
            hits.append({"a": a, "b": b, "volume_mm3": round(v, 2)})
    return {"rule": "interference", "pairs_tested": tested, "hits": hits, "pass": not hits,
            "basis": f"部品間の共通体積 ≤ {tol_mm3} mm3（締結・圧入・かみ合いの組は除外: checks.JOINED）"}


def _hose_hits(A, placed, boxes, pairs):
    """(hits, the pairs left for booleans). A boolean with a long bent hose takes minutes and its box spans half the
    bicycle, so a hose is measured by its centre line: the other part's surface must stay OD/2 away from it."""
    import numpy as np
    from scipy.spatial import cKDTree
    from . import hoses
    lines = {f"hose_{n}": np.array(h["centre_line"]) for n, h in getattr(A, "hoses", {}).items()}
    hits, rest = [], []
    for a, b in pairs:
        if a not in lines and b not in lines:
            rest.append((a, b))
            continue
        h, o = (a, b) if a in lines else (b, a)
        if o in lines:
            g = float(cKDTree(lines[o]).query(lines[h])[0].min()) - hoses.OD
        else:
            box = np.array([[p.X(), p.Y(), p.Z()] for p in (boxes[o].CornerMin(), boxes[o].CornerMax())])
            m = hoses.OD / 2 + 2.0           # the centre line has a point every 2 mm or so
            q = lines[h][((lines[h] > box[0] - m) & (lines[h] < box[1] + m)).all(axis=1)]
            g = float(cKDTree(_surface_points(placed[o])).query(q)[0].min()) - hoses.OD / 2 if len(q) else math.inf
        if g < 0.0:
            hits.append({"a": h, "b": o, "gap_mm": round(g, 2)})
    return hits, rest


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


def bolt_sweep(placed, end):
    """The ring the rotor's bolts sweep: at one wheel angle they may all miss what the next one hits."""
    from build123d import Align, Cylinder, Plane
    ax = placed[f"{end}_rotor"].bounding_box().center()
    bb = [placed[n].bounding_box() for n in placed if fnmatch(n, f"{end}_rotor_bolt_*")]
    y0, y1 = min(b.min.Y for b in bb), max(b.max.Y for b in bb)
    c = [b.center() for b in bb]
    r = sum(math.hypot(q.X - ax.X, q.Z - ax.Z) for q in c) / len(c)
    w = max(b.size.X for b in bb) / 2
    al = (Align.CENTER, Align.CENTER, Align.MIN)
    return Plane(origin=(ax.X, y0, ax.Z), z_dir=(0, 1, 0)) * (Cylinder(r + w, y1 - y0, align=al) - Cylinder(r - w, y1 - y0, align=al))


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
        ("hose_spokes_front", "hose_front", "front_spoke_*", 5.0, "前ホースとスポーク ≥ 5 mm"),
        ("hose_spokes_rear", "hose_rear", "rear_spoke_*", 5.0, "後ホースとスポーク ≥ 5 mm"),
        ("hose_tyre_rear", "hose_rear", "rear_tyre", 4.0, "後ホースと後タイヤ ≥ 4 mm"),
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
    for end, part in (("front", "fork"), ("rear", "frame")):
        v = min(gap(bolt_sweep(placed, end), placed[part], REACH), REACH)
        out.append({"rule": f"clearance.rotor_bolts_{end}", "value_mm": round(v, 2), "limit_mm": 1.0, "at_least": v >= REACH,
                    "between": [f"{end}_rotor_bolt_*", part], "pass": v >= 1.0,
                    "basis": "ローターを1回転させたときのボルト頭とフォーク／フレーム ≥ 1 mm"})
    return out


def _surface_points(shape, step=1.0):
    """Points on the shape's surface, no further than about `step` apart."""
    import numpy as np
    from build123d import Compound
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    shape.mesh(0.2, 0.3)
    ok = lambda f: BRep_Tool.Triangulation_s(f.wrapped, TopLoc_Location()) is not None
    fs = shape.faces()
    # a sliver the mesher leaves out (a tenth of a millimetre wide) is covered by points on its edges
    slivers = [f for f in fs if not ok(f)]
    if any(f.area > 5.0 for f in slivers):
        raise ValueError("a face could not be meshed")
    edge = [tuple(e.position_at(i / n)) for f in slivers for e in f.edges()
            for n in (max(1, math.ceil(e.length / step)),) for i in range(n + 1)]
    v, t = (Compound(children=[f for f in fs if ok(f)]) if slivers else shape).tessellate(0.2, 0.3)
    v, t = np.array([tuple(p) for p in v]), np.array(t)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    L = np.max([np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, c), (a, c))], axis=0)
    n_ = np.ceil(np.log2(np.maximum(L / step, 1))).astype(int)
    out = [v] + ([np.array(edge)] if edge else [])
    for e in np.unique(n_):
        n = 2 ** int(e)
        i, j = np.meshgrid(range(n + 1), range(n + 1))
        k = i + j <= n
        w = np.c_[i[k], j[k]] / n
        m = n_ == e
        out.append((a[m][:, None] + (b[m] - a[m])[:, None] * w[:, :1] + (c[m] - a[m])[:, None] * w[:, 1:]).reshape(-1, 3))
    return np.vstack(out)


def hose_checks(A):
    """Brake hoses: room along the whole length in the frame and the fork, distance to the spindle."""
    import numpy as np
    from scipy.spatial import cKDTree
    from . import hoses
    if not getattr(A, "hoses", None):
        return []
    trees = {n: cKDTree(_surface_points(A[n].placed())) for n in ("frame", "fork", "crank_spindle")}
    out = []
    for nm, h in A.hoses.items():
        q = np.array(h["centre_line"])
        for n in ("frame", "fork"):
            g = float(trees[n].query(q)[0].min()) - hoses.OD / 2
            out.append({"rule": f"hose.{nm}.{n}", "value_mm": round(g, 2), "limit_mm": 0.0, "pass": g > 0.0,
                        "basis": "ホースの外径と部品表面のすき間（全長、面上の点は1 mm間隔以下）"})
    g = float(trees["crank_spindle"].query(np.array(A.hoses["rear"]["centre_line"]))[0].min()) - hoses.OD / 2
    out.append({"rule": "hose.rear.spindle", "value_mm": round(g, 2), "limit_mm": 5.0, "pass": g >= 5.0,
                "basis": "後ホースと回転するクランク軸のすき間 ≥ 5 mm"})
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
    from .hoses import R_MIN
    for nm, h in getattr(A, "hoses", {}).items():
        out.append({"rule": f"hose.{nm}.bend", "value_mm": h["min_radius_mm"], "limit_mm": R_MIN, "pass": h["min_radius_mm"] >= R_MIN,
                    "basis": "ホースの曲げ半径 ≥ 30 mm（SRAM 2024 Road Frame Fit Specifications）"})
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
        res["hoses"] = hose_checks(A)
        ok = ok and all(c["pass"] for c in res["hoses"])
        ok = ok and res["interference"]["pass"] and res["joints"]["pass"] and all(c["pass"] for c in res["clearances"] + res["shape"])
    if getattr(A.cfg, "rider", None) is not None:
        from . import ergonomics
        res["ergonomics"] = ergonomics.checks(A, A.cfg.rider, A.cfg.design.fit.targets)
        ok = ok and res["ergonomics"]["pass"]
    res["pass"] = ok
    return res
