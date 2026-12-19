"""Riding form from hobby rider to racer: the same rider, a bike fitted per level, four
postures each (tops, hoods, drops, aero), with joint and spine angles.

    python -m scripts.rider_levels                 # out/bike/levels/
    python -m scripts.rider_levels --rider female:50 --no-render
"""
from __future__ import annotations
import argparse
import json
import os
import sys

from agent_cad.bike.assembly import build_bike, config_for
from agent_cad.bike.rider import FitTargets, LEVELS
from agent_cad.bike import posture, anatomy
from scripts.make_bike import rider_from, _panel

SHORT = {"hobby": "ホビー", "amateur": "アマチュア", "pro": "選手",
         "tops": "上ハンドル", "hoods": "ブラケット", "drops": "下ハンドル", "aero": "エアロ"}
KEYS = ("torso_deg", "pelvis_tilt_deg", "lumbar_curve_deg", "thoracic_curve_deg", "spinal_flex_deg",
        "neck_ext_need_deg", "hip_flex_max_deg", "trunk_thigh_min_deg", "knee_bdc_deg", "elbow_deg",
        "knee_arm_gap_mm")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/bike/levels")
    ap.add_argument("--rider", default="male:50")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    r = rider_from(a.rider)
    res, shots = {}, {"skin": [], "anatomy": []}
    labels = []
    for lv in LEVELS:
        t = FitTargets.for_level(lv)
        cfg = config_for(r, t)
        A = build_bike(cfg)
        rules, poses = posture.rules(A, r, t)
        d = cfg.design.report()
        res[lv] = {"label": LEVELS[lv]["label"], "frame": d["frame"], "cockpit": d["cockpit"],
                   "wheel_bsd": d["wheel_bsd"], "notes": d["notes"],
                   "saddle_to_hood_drop": d["fit"]["saddle_to_hood_drop"],
                   "postures": {n: {k: round(p.angles[k], 1) for k in KEYS} for n, p in poses.items()},
                   "rules_pass": all(x["pass"] for x in rules),
                   "warnings": [x["rule"] for x in rules if x.get("warn")]}
        print(lv, json.dumps({n: v["torso_deg"] for n, v in res[lv]["postures"].items()}), file=sys.stderr)
        if a.no_render:
            continue
        from agent_cad.bike.render import render
        bike = [(c.placed(), c.color) for c in A.components]
        for n, p in poses.items():
            parts = anatomy.Anatomy(p, r).build()
            for kind, layers in (("skin", ("skin",)), ("anatomy", ("skeleton", "muscle"))):
                f = f"{a.out}/_{lv}_{n}_{kind}.png"
                render(bike + [(s, c) for L in layers for _, s, c in parts[L]], f, "side_drive", size=(1200, 950), zoom=1.2)
                shots[kind].append(f)
            labels.append(f"{SHORT[lv]}／{SHORT[n]}  体幹 {p.angles['torso_deg']:.0f}°")
    json.dump(res, open(f"{a.out}/rider_levels.json", "w"), ensure_ascii=False, indent=1, default=float)
    if not a.no_render:
        for kind, files in shots.items():
            _panel(files, labels, f"{a.out}/rider_levels_{kind}.png", 4)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
