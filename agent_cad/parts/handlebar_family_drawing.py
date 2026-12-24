"""Tabulated drawing (一品多様図) of the handlebar size family.

One sheet for every width: the widest bar in front and right views with the width as the
letter W, the fit numbers the tools fix (reach, drop), and tables: the sizes (part
number, W, clamp zone, feed to the first bend, blank cut length, mass), the CNC bending
program (the same for every size except the first feed Y1 = L0 of the size table), and
the tools with the sizes each one serves. Sections, walls, tolerances and finish are
those of the detailed drawing of the reference size (AC-1301), which this sheet cites.

Every table value is read back from the B-rep of that size (width, drop, reach) or from
the process model it was built with, and recorded next to its design intent, so
check_sheet() catches a table that does not match the models.
"""
import numpy as np
from ..drawing.sheet import Sheet, View, A2
from ..drawing.tool import table
from ..process import tube_bending as tb
from . import handlebar as hb
from .handlebar_drawing import measure, end_width, shape_notes, MATERIAL_SPEC, SHAPE_TOL, TOL_CLASS, RA_GENERAL, _fmt, _scale_text, _notes

TOOL_LABEL = {"bend_die": "曲げ型", "clamp": "クランプ型 (B2 倣い)", "insert": "クランプインサート (B2 倣い)",
              "clamp_straight": "クランプ型 (直線)", "insert_straight": "クランプインサート (直線)",
              "pressure_die": "プレッシャー型", "wiper": "ワイパー型", "mandrel": "ボールマンドレル",
              "bend_die_b3": "曲げ型 (B3)", "clamp_b3": "クランプ型 (B3 倣い)", "insert_b3": "クランプインサート (B3 倣い)",
              "swage_die": "スエージ型", "swage_mandrel": "スエージマンドレル"}


def _rec(sh, name, measured, intent, text):
    sh.meta.setdefault("dims", []).append(dict(name=name, measured=round(float(measured), 4), intent=float(intent),
                                               text=text, tol=None))


def family_sheet(fam, dwg_no, detail_no, tool_numbers, k=0.5):
    """fam: verify_family() result; tool_numbers: {tool key: drawing number}."""
    sizes = fam["sizes"]
    names = sorted(sizes, key=lambda n: sizes[n]["params"]["width"])
    show = names[-1]                                   # the widest bar is drawn
    p = hb.HandlebarParams(**sizes[show]["params"])
    bar = sizes[show]["bar"]
    sh = Sheet(A2)
    front = View("front", bar, (-1, 0, 0), (0, 1, 0), (0, 0), k).build()
    right = View("right", bar, (0, -1, 0), (-1, 0, 0), (0, 0), k).build()
    W, H = sh.size
    if not sh.place_third_angle(front, right=right, gap=40, edge=14, region=(16, 255, W - 16, H - 16)):
        raise ValueError("family views do not fit A2")
    mat, finish = MATERIAL_SPEC.get(p.material, (p.material, ""))
    masses = [sizes[n]["mass_g"] for n in names]
    rows = [("図名", "ハンドルバー サイズ展開 (一品多様図)"), ("図番", dwg_no), ("材料", mat),
            ("質量 (計算)", f"{min(masses):.1f}〜{max(masses):.1f} g (サイズ表)"), ("尺度", _scale_text(k)),
            ("投影法", "第三角法"), ("単位", "mm"), ("普通公差", f"JIS B 0405-{TOL_CLASS}")]
    x0, ytop = sh.frame_and_title(rows)
    sh.projection_symbol((x0 + 140, ytop + 4))
    sh.roughness((x0 + 6, ytop + 4), RA_GENERAL)
    sh.text((x0 + 40, ytop + 5.5), f"( 他は {detail_no} による )", 3.2, 0, "left", "bottom")
    sh.meta["roughness_general"] = f"Ra {RA_GENERAL}"
    sh.meta["finish"] = finish
    sh.meta["part"] = "HANDLEBAR_FAMILY"

    # ---- views: W (letter), drop and reach (common), read back from the drawn bar
    m = measure(p, bar, walls=False)
    fs, rs = front.to_sheet, right.to_sheet
    Rc, Rg = p.clamp_d / 2, p.grip_d / 2
    yE, zE = m["ends"][1][1], -m["drop"]
    hoods = p.width_at == "hoods"
    wkey = "hood_width" if hoods else "width"
    sh.centerline(fs((0, 0, Rc + 6)), fs((0, 0, zE - Rg - 6)), ext=0)
    sh.dim(fs((0, -yE, zE)), fs((0, yE, zE)), -(Rg * k + 14), "WE" if hoods else "W")
    if hoods:
        yh = m[wkey] / 2
        sh.dim(fs((0, -yh, 0)), fs((0, yh, 0)), Rc * k + 14, "W")
    _rec(sh, "width_drawn", m[wkey], p.width, "W")
    sh.dim(fs((0, yE, 0)), fs((0, yE, zE)), -(Rg * k + 16), _fmt(m["drop"]), u=(0, -1))
    _rec(sh, "drop", m["drop"], p.drop, _fmt(m["drop"]))
    for q in m["ends"]:
        sh.center_mark(fs(q), Rg * k, ext=2)
    fb = front.bbox()
    sh.text(((fb[0][0] + fb[1][0]) / 2, fb[1][1] + (24 if hoods else 8)), f"図は W{_fmt(p.width)} を示す", 3.5, 0, "center", "bottom")
    rb = right.bbox()
    sh.centerline(rs((Rc + 6, yE, 0)), rs((-Rc - 6, yE, 0)), ext=0)
    sh.dim(rs((0, yE, 0)), rs((m["reach"], yE, 0)), -(rb[1][1] - rs((0, yE, 0))[1]) - 12, _fmt(m["reach"]), u=(-1, 0))
    _rec(sh, "reach", m["reach"], p.reach, _fmt(m["reach"]))

    # ---- size table: every value read back from that size's bar / process model
    srows = []
    for n in names:
        s = sizes[n]
        q = hb.HandlebarParams(**s["params"])
        mm = measure(q, s["bar"], walls=False)
        w = mm[wkey]
        if hoods:
            _rec(sh, f"{n}.end_width", mm["width"], end_width(q), _fmt(mm["width"]))
        _rec(sh, f"{n}.width", w, q.width, _fmt(w))
        _rec(sh, f"{n}.drop", mm["drop"], q.drop, _fmt(mm["drop"]))
        _rec(sh, f"{n}.reach", mm["reach"], q.reach, _fmt(mm["reach"]))
        if "clamp_zone" in mm:
            _rec(sh, f"{n}.clamp_zone", mm["clamp_zone"], q.clamp_zone_w, _fmt(mm["clamp_zone"]))
        srows.append([s["part_no"], _fmt(w), *([_fmt(mm["width"])] if hoods else []), _fmt(mm.get("clamp_zone", q.clamp_zone_w)), _fmt(s["solution"]["L0"]),
                      _fmt(s["blank"]["cut_length"]), f"{s['mass_g']:.1f}"])
    ty = 245
    xs = 16
    sh.text((xs, ty + 1), "サイズ表", 3.5, 0, "left", "bottom")
    cols = [("品番", 30), ("W", 14), *([("WE", 16)] if hoods else []), ("クランプ部", 20), ("Y1 (=L0)", 18), ("素管切断長", 22), ("質量 g", 16)]
    table(sh, (xs, ty), cols, srows, rh=6.0, size=3.0)
    sh.meta["size_table"] = srows

    # ---- CNC bending program (right side; the left mirrors: B and the machine hand reverse)
    cnc = sizes[show]["cnc"]
    crow = []
    for r in cnc:
        if r["side"] != "R":
            continue
        y = "表 Y1" if r["step"] == 1 else _fmt(r["Y"])
        if r["bend"] == "端部":
            crow.append([str(r["step"]), "端部", y, "", "", "", "", f"つかみ代 {_fmt(r['cut_after'])} 切除"])
        else:
            crow.append([str(r["step"]), r["bend"], y, _fmt(r["B"]), f"{_fmt(r['C'])} ({_fmt(r['C_design'])})",
                         f"R{_fmt(r['radius'])}", r["clamp"], r["machine"]])
    # the program must be the same for every size apart from Y1
    same = all([(c["bend"], c["Y"] if c["step"] > 1 else None, c["B"], c["C"], c["clamp"], c["machine"]) for c in sizes[n]["cnc"]]
               == [(c["bend"], c["Y"] if c["step"] > 1 else None, c["B"], c["C"], c["clamp"], c["machine"]) for c in cnc]
               for n in names)
    sh.meta.setdefault("features", []).append(dict(name="cnc_program_common", found=int(same), expected=1))
    xc = xs + sum(c[1] for c in cols) + 14
    sh.text((xc, ty + 1), "曲げ加工表 (CNC、センターマークから右側。左側は B の符号と機械の勝手が逆)", 3.5, 0, "left", "bottom")
    ccols = [("工程", 12), ("曲げ", 12), ("送り Y", 18), ("回転 B°", 18), ("曲げ角 C° (設計)", 32), ("半径", 14),
             ("クランプ", 22), ("機械", 34)]
    table(sh, (xc, ty), ccols, crow, rh=6.0, size=3.0)
    sh.meta["cnc_table"] = crow

    # ---- tools and the sizes they serve
    trow = []
    widths = [_fmt(sizes[n]["params"]["width"]) for n in names]
    ref = sizes[fam["reference"]]["tool_signature"]
    for t in fam["tools"]:
        key = t["tool"]
        marks = ["○" if sizes[n]["tool_signature"][key] == ref[key] else "×" for n in names]
        trow.append([tool_numbers.get(key, ""), TOOL_LABEL[key], *marks])
        sh.meta["features"].append(dict(name=f"tool_shared.{key}", found=marks.count("○"), expected=len(names)))
    xt = xc + sum(c[1] for c in ccols) + 14
    sh.text((xt, ty + 1), "治工具 (○: そのサイズに使用)", 3.5, 0, "left", "bottom")
    tcols = [("図番", 22), ("名称", 64)] + [(f"W{w}", 14) for w in widths]
    table(sh, (xt, ty), tcols, trow, rh=6.0, size=3.0)
    sh.meta["tool_table"] = trow

    notes = [f"指示なき寸法許容差は JIS B 0405-{TOL_CLASS} による。{SHAPE_TOL}。",
             f"断面形状、肉厚、はめあい、表面性状、表面処理 ({finish}) は {detail_no} による (全サイズ共通)。",
             f"曲げ型・クランプ型・プレッシャー型・ワイパー型・マンドレル・スエージ型は全サイズ共用。サイズで変わるのは"
             f"第1曲げまでの送り Y1、素管切断長、スエージの開始位置 (クランプ部長さ) だけ。",
             f"リーチ {_fmt(p.reach)}・ドロップ {_fmt(p.drop)} は曲げ半径 R{_fmt(p.r_shoulder)} の型で決まる。"
             f"これより短いリーチ (最小 {_fmt(fam['min_reach_with_tools'])}) は別の曲げ型が必要。",
             *shape_notes(p),
             "クランプ部長さが 110 未満のサイズ (W380・W360) はステム脇に片側 30・20 しか残らない。"
             "ライト・サイコン台座は可、クリップオンバーは不可。",
             "曲げ角 C はスプリングバック分の推定オーバーベンド込み。初品の試し曲げで補正する。",
             "品番ごとの形状は3Dモデル (STEP AP242、同図番、品番ごとの製品) による。"]
    _notes(sh, notes, (16, 108))
    return sh
