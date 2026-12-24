"""Checks of the handlebar size family (parts/handlebar_family.py).

For every size: the part's geometry rules (parts/handlebar.py checks, on the built solid),
the manufacturing route and the tools at that size (verify/tube_check.py), and the CNC
bending program. Across the family: every tool part built for a size is the same B-rep
as the reference size's (release.geometry_signature: type, area and centre of each face),
so one tool set and one drawing per tool serve all sizes, and the fit numbers that the
tools fix (reach, drop, radii, diameters, walls) are the same.

Strength is not checked here: the handlebar strength analysis (verify/handlebar_verify.py)
is run per size once its load cases are confirmed.
"""
from dataclasses import asdict
from ..parts import handlebar as hb, handlebar_family as hf
from ..process import tube_bending as tb
from ..verify.tube_check import verify_process
from .. import release as rl

SHARED_TOOLS = ("bend_die", "clamp", "insert", "clamp_straight", "insert_straight", "pressure_die", "wiper",
                "mandrel", "swage_die", "swage_mandrel")
FIXED_BY_TOOLS = ("reach", "drop", "flare_deg", "sweep_deg", "clamp_d", "grip_d", "taper_len", "wall_clamp", "sink_exp",
                  "nose_len", "wall_butt", "butt_len", "butt_taper_len", "wall_grip", "r_shoulder", "r_hood", "r_drop",
                  "hood_bend_deg", "drop_len", "drop_end_deg", "width_at", "material")
B3_TOOLS = ("bend_die_b3", "clamp_b3", "insert_b3")      # bars whose drop bend has its own die (r_drop != r_hood)
MACHINE = {1: "右曲げ", -1: "左曲げ", 0: "不可"}


def _rule(name, ok, value, limit, basis, **kw):
    return {"check": name, "pass": bool(ok), "value": value, "limit": limit, "basis": basis, **kw}


def cnc_program(p, tp, plan=None):
    """Rotary-draw bending program per side, from the centre mark outward: feed Y (straight
    before the bend, along the centreline), rotation B of the tube about its axis from the
    previous bend plane, bend angle C set on the machine (with the springback over-bend),
    radius, the clamp pair to use and the machine hand. Then the straight to the end and
    the bending allowance cut off after bending."""
    plan = plan or tb.bending_plan(p, tp)
    pl = {(b["side"], b["bend"]): b for b in plan}
    out = []
    for side in (1, -1):
        s = "R" if side > 0 else "L"
        rows, _ = tb.lra_table(p, side)
        for i, r in enumerate(rows):
            if r["bend"] == "end":
                out.append(dict(side=s, step=i + 1, bend="端部", Y=r["L"], B=None, C=None, C_design=None, radius=None,
                                clamp=None, machine=None, cut_after=tp.end_allow))
                continue
            b = pl[(s, r["bend"])]
            out.append(dict(side=s, step=i + 1, bend=r["bend"], Y=r["L"], B=r["R_rot"], C=r["A_machine"], C_design=r["A"],
                            radius=r["radius"], clamp=f"{r['bend']} 倣い" if b["contoured_clamp"] else "直線",
                            machine=MACHINE[b["machine_up"]], cut_after=None))
    return out


def bar_tooling(p, tp):
    """(process report, {tool key: part}, {bend: tool set}) of a bar over all its bending set-ups:
    B2, and B3 where the drop bend has a die of its own."""
    sets = {"B2": tb.tool_set(p, tp, (1, "B2"))}
    if p.r_drop != p.r_hood:
        sets["B3"] = tb.tool_set(p, tp, (1, "B3"))
    prep = verify_process(p, tp, sets["B2"], {k: v for k, v in sets.items() if k != "B2"})
    parts = tb.tool_parts(p, tp, sets["B2"], (1, "B2"))
    if "B3" in sets:
        more = tb.tool_parts(p, tp, sets["B3"], (1, "B3"))
        parts.update({k: more[k[:-3]] for k in B3_TOOLS})
    return prep, {k: parts[k] for k in (*SHARED_TOOLS, *(B3_TOOLS if "B3" in sets else ()))}, sets


def verify_size(name, p, tp):
    bar = hb.build(p)
    geo = hb.checks(p, bar)
    prep, parts, _ = bar_tooling(p, tp)
    sig = {k: rl.geometry_signature(v["shape"]) for k, v in parts.items()}
    vol = {k: round(v["shape"].volume, 1) for k, v in parts.items()}
    return dict(name=name, part_no=hf.PART_NO.get(name, name), params=asdict(p), bar=bar, geometry=geo, process=prep,
                cnc=cnc_program(p, tp, prep["bending"]), tool_signature=sig, tool_volume=vol, blank=prep["blank"],
                swaging=prep["swaging"], mass_g=geo["mass_g"], solution=geo["solution"],
                pass_=geo["pass"] and prep["pass"],
                failed=[r["check"] for r in geo["rules"] if not r["pass"]] + prep["failed"])


def verify_family(sizes=None, reference=None, tp=None):
    sizes = sizes or hf.SIZES
    reference = reference or (hf.REFERENCE if hf.REFERENCE in sizes else next(iter(sizes)))
    tp = tp or hf.family_tp(sizes)
    res = {name: verify_size(name, p, tp) for name, p in sizes.items()}
    ref = res[reference]
    shared = tuple(ref["tool_signature"])
    rules = []
    for name, r in res.items():
        rules.append(_rule(f"{name}.part", r["pass_"], r["failed"], [], "geometry, process and tool checks of the size"))
        for k in FIXED_BY_TOOLS:
            v, v0 = r["params"][k], ref["params"][k]
            if v != v0:
                rules.append(_rule(f"{name}.fixed.{k}", False, v, v0, "set by the shared tools"))
        for k in shared:
            rules.append(_rule(f"{name}.tool.{k}.shared", r["tool_signature"][k] == ref["tool_signature"][k],
                               r["tool_signature"][k], ref["tool_signature"][k],
                               f"same B-rep as the {reference} tool (face types, areas, centres)"))
        rules.append(_rule(f"{name}.swage_passes", r["swaging"]["passes"] == ref["swaging"]["passes"],
                           r["swaging"]["passes"], ref["swaging"]["passes"], "one swaging schedule for the family"))
    widths = [p.width for p in sizes.values()]
    rules.append(_rule("family.widths_distinct", len(set(widths)) == len(widths), widths, "distinct", "one size per width"))
    tools = [dict(tool=k, shared=all(r["tool_signature"][k] == ref["tool_signature"][k] for r in res.values()),
                  volume_mm3=ref["tool_volume"][k]) for k in shared]
    return dict(reference=reference, process_params=asdict(tp), sizes=res, tools=tools,
                min_reach_with_tools=hf.min_reach(sizes[reference]), min_drop_with_tools=hf.min_drop(sizes[reference]),
                rules=rules, pass_=all(r["pass"] for r in rules), failed=[r["check"] for r in rules if not r["pass"]])
