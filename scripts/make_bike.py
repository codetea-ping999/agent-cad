"""Build the complete road bicycle, verify it and write STEP / BOM / renders / report.

    python -m scripts.make_bike                  # -> out/bike/
    python -m scripts.make_bike --no-render --steer 30
    python -m scripts.make_bike --rider female:50       # AIST 2003 female, stature 50th percentile
    python -m scripts.make_bike --rider custom.json     # Rider fields (mm) as JSON
    python -m scripts.make_bike --rider none            # the earlier fixed-geometry bike
"""
import argparse, csv, json, os, sys, time
from agent_cad.bike.assembly import build_bike, BikeConfig, config_for
from agent_cad.bike import checks
from agent_cad.step_io import write_step, read_step, PartSpec


def part_specs(A):
    """One PartSpec per component. Components that share one B-rep (spokes of a length, chain
    links) get the same product name, so the STEP writer stores one definition with many
    placed instances."""
    import re
    specs, first = [], []
    for c in A.components:
        b = c.bom
        name = f"{b.number}_{c.name}" if b.number else c.name
        for shp, nm in first:
            if shp.IsPartner(c.shape.wrapped):
                name = nm
                break
        else:
            name = re.sub(r"_\d+$", "", name) if any(o is not c and o.shape.wrapped.IsPartner(c.shape.wrapped)
                                                    for o in A.components) else name
            first.append((c.shape.wrapped, name))
        rho = b.density_g_cm3
        if b.mass_g is not None and c.shape.volume > 0:      # purchased envelope: density from the spec mass
            rho = b.mass_g / (c.shape.volume / 1000.0)
        specs.append(PartSpec(name, c.shape.moved(c.loc), tuple(c.color),
                              b.material or ("purchased" if not b.make else ""), round(rho, 4)))
    return specs


def write_bom(A, out):
    rows = A.bom()
    keys = ["group", "number", "name", "qty", "make", "material", "process", "standard", "unit_mass_g", "mass_g"]
    with open(f"{out}/bom.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    json.dump(rows, open(f"{out}/bom.json", "w"), ensure_ascii=False, indent=1)
    return rows


def rider_from(arg):
    from agent_cad.bike.rider import Rider
    if arg in (None, "", "none"):
        return None
    if arg.endswith(".json"):
        return Rider(**json.load(open(arg, encoding="utf-8")))
    sex, pct = arg.split(":")
    return Rider.aist(sex, int(pct))


def renders(A, out, rider_parts=()):
    from agent_cad.bike.render import render
    items = [(c.placed(), c.color) for c in A.components]
    files = []
    if rider_parts:
        withr = items + [(c.placed(), c.color) for c in rider_parts]
        for v, z in (("side_drive", 1.0), ("three_quarter", 1.0), ("front", 1.6)):
            p = f"{out}/rider_{v}.png"
            render(withr, p, v, size=(2400, 1600), zoom=z)
            files.append(p)
    for v, z in (("side_drive", 1.0), ("three_quarter", 1.0), ("front", 2.0), ("top", 1.0)):
        p = f"{out}/bike_{v}.png"
        render(items, p, v, size=(2400, 1600), zoom=z)
        files.append(p)
    # close-ups: cockpit and drivetrain
    k = A.skeleton
    render(items, f"{out}/bike_detail_drivetrain.png", ((-0.35, -1, -0.25), (0, 0, 1)), size=(2000, 1400),
           zoom=3.0, focus=((k.rear_axle.X) / 2, 30, 20))
    render(items, f"{out}/bike_detail_cockpit.png", ((-0.8, -0.7, -0.4), (0, 0, 1)), size=(2000, 1400),
           zoom=3.2, focus=(k.head_top.X + 40, 0, k.head_top.Z + 20))
    files += [f"{out}/bike_detail_drivetrain.png", f"{out}/bike_detail_cockpit.png"]
    return files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/bike")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--steer", type=float, default=0.0)
    ap.add_argument("--rider", default="male:50", help="sex:pct (AIST 2003), a JSON file, or none")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    r = rider_from(a.rider)
    cfg = config_for(r, steer_deg=a.steer) if r else BikeConfig(steer_deg=a.steer)
    A = build_bike(cfg)
    rider_parts, design = [], None
    if r:
        from agent_cad.bike import ergonomics
        rider_parts, _ = ergonomics.mannequin(A, r, cfg.design.fit.targets)
        design = cfg.design.report()
        print("fit:", json.dumps(design["frame"]), json.dumps(design["cockpit"]), file=sys.stderr)
    print(f"built {len(A.components)} parts, {A.mass_g() / 1000:.2f} kg ({time.time() - t0:.0f} s)", file=sys.stderr)
    res = checks.run(A)
    print(f"checks: {'PASS' if res['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)", file=sys.stderr)
    rows = write_bom(A, a.out)
    specs = part_specs(A)
    step = f"{a.out}/AC-2000_road_bike.step"
    write_step(specs, step, "AC-2000_ROAD_BIKE")
    # read back: same number of part instances and the same total volume
    _, parts = read_step(step)
    from agent_cad.step_io import mass_props
    v_ref = sum(mass_props(s.shape.wrapped)[0] for s in specs)
    v_back = sum(mass_props(p.shape.wrapped)[0] for p in parts)
    from agent_cad.verify.step_check import text_checks
    tc = text_checks(step)
    xchk = {"parts_written": len(specs), "parts_read": len(parts),
            "volume_rel_err": abs(v_back - v_ref) / v_ref, "text": tc,
            "pass": len(parts) == len(specs) and abs(v_back - v_ref) / v_ref < 1e-5}
    print(f"STEP readback: {'PASS' if xchk['pass'] else 'FAIL'} ({len(parts)} parts, {os.path.getsize(step) / 1e6:.1f} MB)",
          file=sys.stderr)
    if rider_parts:
        write_step([PartSpec(c.name, c.placed(), tuple(c.color), "", 1.0) for c in rider_parts],
                   f"{a.out}/AC-2000_rider_pose.step", "AC-2000_RIDER_POSE")
    imgs = [] if a.no_render else renders(A, a.out, rider_parts)
    k = A.skeleton
    made = sum(r["mass_g"] for r in rows if r["make"] == "内製")
    report = {"skeleton": k.report(), "parts": len(A.components), "bom_rows": len(rows),
              "mass_kg": round(A.mass_g() / 1000, 3), "made_mass_kg": round(made / 1000, 3),
              "chain": A.chain, "seatpost": A.seatpost, "design": design, "checks": res, "step_exchange": xchk,
              "mates": [list(m) for m in A.mates], "images": imgs,
              "pass": res["pass"] and xchk["pass"]}
    json.dump(report, open(f"{a.out}/bike_report.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(f"done ({time.time() - t0:.0f} s): pass={report['pass']}", file=sys.stderr)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
