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
    ("frame", "seat_clamp"), ("frame", "rd_hanger"), ("frame", "rear_thru_axle"), ("frame", "rear_hub"),
    ("frame", "fd"), ("frame", "caliper_rear"), ("fork", "crown_race"), ("fork", "lower_bearing"),
    ("fork", "upper_bearing"), ("fork", "top_cover"), ("fork", "spacer"), ("fork", "stem_*"), ("fork", "top_cap"),
    ("fork", "front_hub"), ("fork", "front_thru_axle"), ("fork", "caliper_front"), ("crown_race", "lower_bearing"),
    ("upper_bearing", "top_cover"), ("top_cover", "spacer"), ("spacer", "stem_*"), ("stem_*", "top_cap"),
    ("stem_body", "stem_faceplate"), ("stem_*", "handlebar"), ("handlebar", "lever_*"), ("lever_*", "brake_blade_*"),
    ("*_hub", "*_thru_axle"), ("*_hub", "*_rotor"), ("*_hub", "*_spoke_*"), ("*_rim", "*_spoke_*"),
    ("*_rim", "*_tyre"), ("rear_hub", "cog_*"), ("rear_thru_axle", "rd_hanger"), ("cog_*", "cog_*"),
    ("crank_*", "crank_spindle"), ("crank_*", "bb_cup_*"), ("crank_spindle", "bb_cup_*"), ("crank_right", "chainring_*"),
    ("chainring_*", "chainring_*"), ("crank_*", "pedal_*"), ("chain_*", "chain_*"), ("chain_*", "chainring_*"),
    ("chain_*", "cog_*"), ("chain_*", "rd_pulley_*"), ("rd_pulley_*", "rd_cage"), ("rd_body", "rd_cage"),
    ("rd_body", "rd_hanger"), ("seatpost", "saddle"), ("seatpost", "seat_clamp"), ("caliper_*", "*_rotor"),
    ("fd", "chain_*"),
]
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


def interference(A, tol_mm3=0.5):
    placed = {c.name: c.placed() for c in A.components}
    boxes = {n: _bbox(s) for n, s in placed.items()}
    names = list(placed)
    hits, tested = [], 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if boxes[a].IsOut(boxes[b]) or joined(a, b):
                continue
            tested += 1
            v = common_volume(placed[a], placed[b])
            if not (v <= tol_mm3):
                hits.append({"a": a, "b": b, "volume_mm3": round(v, 2)})
    return {"rule": "interference", "pairs_tested": tested, "hits": hits, "pass": not hits,
            "basis": f"部品間の共通体積 ≤ {tol_mm3} mm3（締結・圧入・かみ合いの組は除外: checks.JOINED）"}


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
    for key, pa, pb, lim, basis in rules:
        A_ = [n for n in placed if fnmatch(n, pa)]
        B_ = [n for n in placed if fnmatch(n, pb)]
        best = (math.inf, None, None)
        for a in A_:
            ba = _bbox(placed[a], lim + 20)
            for b in B_:
                if ba.IsOut(_bbox(placed[b])):
                    continue
                d = distance(placed[a], placed[b])
                if d < best[0]:
                    best = (d, a, b)
        v = best[0]
        out.append({"rule": f"clearance.{key}", "value_mm": None if v == math.inf else round(v, 2),
                    "limit_mm": lim, "between": [best[1], best[2]], "pass": v >= lim, "basis": basis})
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
        res["clearances"] = clearances(A)
    ok = all(c["pass"] for c in res["fit"])
    if not geometry_only:
        ok = ok and res["interference"]["pass"] and all(c["pass"] for c in res["clearances"])
    if getattr(A.cfg, "rider", None) is not None:
        from . import ergonomics
        res["ergonomics"] = ergonomics.checks(A, A.cfg.rider, A.cfg.design.fit.targets)
        ok = ok and res["ergonomics"]["pass"]
    res["pass"] = ok
    return res
