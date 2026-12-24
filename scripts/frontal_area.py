"""Projected frontal area of AC-2000 + anatomical rider (skin layer) per riding posture.

Each placed solid is tessellated and its triangles are drawn, seen from ahead (onto the Y-Z
plane), into a 1 mm raster; the area is the count of filled pixels. Bike only, rider only and
both together are reported, with the drag area implied by Cd values from wind-tunnel tests
(see docs in the aero report). Extra hypothetical postures can be added by moving the hands.

Usage: python scripts/frontal_area.py --out out/aero
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from build123d import Vector
from make_bike import rider_from
from agent_cad.bike.assembly import build_bike, config_for
from agent_cad.bike.rider import FitTargets
from agent_cad.bike import posture, anatomy

PX = 1.0                       # mm per pixel
Y0, Z0, W, H = -500.0, -50.0, 1000, 1900


def draw(shapes, img=None, tol=1.0):
    img = img or Image.new("1", (W, H), 0)
    d = ImageDraw.Draw(img)
    for s in shapes:
        try:
            verts, tris = s.tessellate(tol, 0.5)
        except Exception:
            continue
        P = np.array([((v.Y - Y0) / PX, H - (v.Z - Z0) / PX) for v in verts])
        for a, b, c in tris:
            d.polygon([tuple(P[a]), tuple(P[b]), tuple(P[c])], fill=1, outline=1)
    return img


def area_m2(img):
    return np.asarray(img, dtype=bool).sum() * PX * PX * 1e-6


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/aero")
    ap.add_argument("--rider", default="male:50")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    r = rider_from(a.rider)
    t = FitTargets.for_level("hobby")
    A = build_bike(config_for(r, t))
    bike = [c.placed() for c in A.components]
    bike_img = draw(bike)
    res = {"bike_m2": area_m2(bike_img), "bar_width_mm": A.cfg.bar.width, "postures": {}}
    print("bike", res["bike_m2"], file=sys.stderr)
    for nm in posture.POSTURES:
        p = posture.solve(A, r, t, nm)
        comps = anatomy.components(p, r, layers=("skin",))
        rimg = draw([c.placed() for c in comps])
        both = bike_img.copy()
        both.paste(1, mask=rimg)
        res["postures"][nm] = {"rider_m2": area_m2(rimg), "total_m2": area_m2(both),
                               "angles": {k: round(float(v), 1) for k, v in p.angles.items()},
                               "head_top_mm": max(v.Z for v in p.joints.values())}
        both.convert("L").point(lambda v: 255 - v).save(f"{a.out}/frontal_{nm}.png")
        print(nm, res["postures"][nm], file=sys.stderr)
    json.dump(res, open(f"{a.out}/frontal_area.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
