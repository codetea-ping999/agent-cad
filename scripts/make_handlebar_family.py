"""Handlebar size family -> out/handlebar_family/.

Every size of parts/handlebar_family.py is built and checked (geometry, process and
tools at that size, tool sharing across the family; verify/family_check.py). Written:
each size as AP242 STEP (checked with the STEP exchange check), the CNC bending program
of every size and side as CSV, the family report, the tabulated drawing (PDF + DXF,
checked) and a top view of all sizes on top of each other.
"""
import sys, os, csv, json
from functools import lru_cache
from agent_cad.parts import handlebar as hb, handlebar_family as hf, handlebar_family_drawing as hfd
from agent_cad.verify.family_check import verify_family
from agent_cad.verify.step_check import check_step, summary
from agent_cad.step_io import write_step, PartSpec
from agent_cad.drawing.render import to_pdf, to_dxf
from agent_cad.drawing.check import check_sheet
from agent_cad import render

BAR_RGB = (0.12, 0.12, 0.13)
COLOURS = ("#1f6fb2", "#2a2b2e", "#c0392b", "#27884a", "#8e44ad", "#d68910")
CNC_COLUMNS = ("part_no", "side", "step", "bend", "Y", "B", "C", "C_design", "radius", "clamp", "machine", "cut_after")


@lru_cache(None)
def family(case="family"):
    if case == "ergo":
        return verify_family(hf.ERGO_SIZES, hf.ERGO_REFERENCE, hf.ergo_tp())
    return verify_family()


def part_specs(fam):
    """One STEP product per size, all on the stem's clamp axis (the sizes nest)."""
    out = []
    for name, s in fam["sizes"].items():
        p = hb.HandlebarParams(**s["params"])
        out.append(PartSpec(f"{s['part_no']}_HANDLEBAR", s["bar"], BAR_RGB, p.material, hb.density(p)))
    return out


def cnc_rows(fam):
    rows = []
    for name, s in fam["sizes"].items():
        for r in s["cnc"]:
            rows.append(dict(part_no=s["part_no"], **r))
    return rows


def make(out="out/handlebar_family", do_render=True, dwg_no="AC-1302", detail_no="AC-1301", which="family"):
    os.makedirs(out, exist_ok=True)
    fam = family(which)
    xchk = []
    for spec, (name, s) in zip(part_specs(fam), fam["sizes"].items()):
        path = f"{out}/{name}_7075.step"
        write_step([spec], path)
        x = check_step(path, [spec])
        print(summary(x), file=sys.stderr)
        xchk.append(x)
    with open(f"{out}/cnc_bending_program.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, CNC_COLUMNS)
        w.writeheader()
        for r in cnc_rows(fam):
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CNC_COLUMNS})
    sheet = hfd.family_sheet(fam, dwg_no, detail_no, {})
    to_pdf(sheet, f"{out}/handlebar_family_drawing.pdf")
    to_dxf(sheet, f"{out}/handlebar_family_drawing.dxf")
    dchk = check_sheet(sheet)
    print(f"handlebar_family_drawing: {'PASS' if dchk['pass'] else 'FAIL'}", file=sys.stderr)
    rep = {k: v for k, v in fam.items() if k != "sizes"}
    rep["sizes"] = {n: {k: v for k, v in s.items() if k != "bar"} for n, s in fam["sizes"].items()}
    rep["step_exchange"] = xchk
    rep["drawing"] = dchk
    rep["pass"] = fam["pass_"] and all(x["pass"] for x in xchk) and dchk["pass"]
    json.dump(rep, open(f"{out}/family_report.json", "w"), ensure_ascii=False, indent=1, default=str)
    if do_render:
        shapes = [(s["bar"], COLOURS[i % len(COLOURS)]) for i, s in enumerate(fam["sizes"].values())]
        render.render(shapes, f"{out}/handlebar_family.png", titles=["Iso", "Rear iso", "Top", "Front"])
    return rep


def report(r):
    for n, s in r["sizes"].items():
        print(n, s["part_no"], f"{s['mass_g']:.1f} g", "L0", s["solution"]["L0"], "blank", s["blank"]["cut_length"],
              "pass=", s["pass_"], s["failed"])
    print("tools shared:", all(t["shared"] for t in r["tools"]), "pass=", r["pass"], r["failed"])


if __name__ == "__main__":
    ok = True
    for r in (make(), make("out/handlebar_ergo", dwg_no="AC-1304", detail_no="AC-1303", which="ergo")):
        report(r)
        ok &= r["pass"]
    sys.exit(0 if ok else 1)
