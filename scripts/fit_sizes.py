"""Size run: design the bike for small to large riders (AIST 2003, stature 5/50/95th
percentile, men and women), build each and check fit, frame and ergonomics (no
interference pass -- run make_bike for one size to get that).

    python -m scripts.fit_sizes            # -> out/bike/fit_sizes.json / .csv
"""
import argparse, csv, json, os, sys, time
from agent_cad.bike.assembly import build_bike, config_for
from agent_cad.bike.rider import Rider
from agent_cad.bike import checks

RIDERS = [("male", 5), ("male", 50), ("male", 95), ("female", 5), ("female", 50), ("female", 95)]


def run_one(sex, pct):
    r = Rider.aist(sex, pct)
    cfg = config_for(r)
    A = build_bike(cfg)
    res = checks.run(A, geometry_only=True)
    d = cfg.design.report()
    k = A.skeleton.report()
    er = {x["rule"].split(".", 1)[1]: x["value"] for x in res["ergonomics"]["rules"]}
    fails = [x["rule"] for x in res["fit"] + res["ergonomics"]["rules"] if not x["pass"]]
    warns = [x["rule"] for x in res["ergonomics"]["rules"] if x.get("warn")]
    return {"rider": r.name, "stature": round(r.stature), "inseam": round(r.crotch_h), "wheel": d["wheel_bsd"],
            **{f"frame_{k_}": round(float(v), 1) for k_, v in d["frame"].items()},
            "head_tube": k["head_tube_len"], "wheelbase": k["wheelbase"], "trail": k["trail"],
            "stem": d["cockpit"]["stem_length"], "spacers": d["cockpit"]["spacers"],
            "post_setback": d["cockpit"]["post_setback"], "bar_width": d["cockpit"]["bar_width"],
            "crank": d["cockpit"]["crank"], "lever_reach": cfg.lever_reach,
            "saddle_bb_to_sit": d["fit"]["saddle_height_bb_to_sit"],
            "saddle_to_hood_reach": d["fit"]["saddle_to_hood_reach"],
            "saddle_to_hood_drop": d["fit"]["saddle_to_hood_drop"],
            **{f"ergo_{k_}": v for k_, v in er.items()},
            **_loads(res["ergonomics"]), "mass_kg": round(A.mass_g() / 1000, 2),
            "notes": " / ".join(d["notes"]), "fails": fails, "warns": warns, "pass": res["pass"]}


def _loads(e):
    L, P = e["loads"], e["postures"]
    return {"hands_pct_hoods": L["hands"]["hoods"]["hands_pct_bw"],
            "hip_torque_hoods_Nm": L["hands"]["hoods"]["hip_torque_Nm"],
            "hip_torque_aero_Nm": L["hands"]["aero"]["hip_torque_Nm"],
            "brake_lift_g": L["braking"]["hoods"]["lift_decel_g"],
            "rear_pct_at_0_5g": L["braking"]["hoods"]["rear_pct_at"]["pct"],
            "aero_upgaze_horizon": L["sight"]["aero"]["upgaze_need_deg"]["horizon"],
            "wrist_ext_hoods": P["hoods"]["wrist_ext_deg"],
            "hood_yaw_neutral": P["hoods"]["hood_yaw_neutral_deg"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/bike")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for sex, pct in RIDERS:
        t0 = time.time()
        row = run_one(sex, pct)
        rows.append(row)
        print(f"{row['rider']}: {'PASS' if row['pass'] else 'FAIL ' + str(row['fails'])} ({time.time() - t0:.0f} s)",
              file=sys.stderr)
    json.dump(rows, open(f"{a.out}/fit_sizes.json", "w"), ensure_ascii=False, indent=1)
    keys = list(rows[0])
    with open(f"{a.out}/fit_sizes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ok = all(r["pass"] for r in rows)
    print(f"size run: {'PASS' if ok else 'FAIL'}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
