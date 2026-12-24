"""Strength of the bicycle's made parts under the ISO 4210 loads (agent_cad.bike.strength):
frame, fork, crank arms, seat post by finite elements; rim, spokes and rotors by hand formulas.

    python -m scripts.bike_strength                 # -> out/bike/strength.json (~4 min, ~8 GB for the frame)
    python -m scripts.bike_strength --only fork crank seatpost wheels

The handlebar and the stem have their own verification (make_handlebar, verify_stem).
"""
import argparse, json, os, sys, time
from dataclasses import replace
from agent_cad.bike.assembly import config_for
from agent_cad.bike.geometry import solve

PARTS = ("wheels", "seatpost", "crank", "fork", "frame")


def run(only=PARTS, h_frame=6.5):
    from agent_cad.bike import strength as S, frame, fork, drivetrain as dt, fittings, wheels as W
    c = config_for()
    k = solve(replace(c.geometry, stem_length=c.stem.length, stem_angle=c.stem.angle_deg), c.std)
    out = {}
    if "wheels" in only:
        w, b = k.std.wheel, k.std.brake
        for nm, h in (("front", W.FRONT_HUB), ("rear", W.REAR_HUB)):
            out[f"rim_{nm}"] = W.rim_checks(w, h)
        out["rotor_front"] = W.rotor_checks(b.rotor_front, b.rotor_t, share=0.7)
        out["rotor_rear"] = W.rotor_checks(b.rotor_rear, b.rotor_t, share=0.35)
    if "seatpost" in only:
        # held at the minimum insertion, longest post: the largest arm the standard allows
        L, sb, d = 350.0, 20.0, k.std.seatpost.d
        out["seatpost"] = S.seatpost(fittings.seatpost(d, L, sb), d, L - k.std.seatpost.min_insert, fittings.trough_x(sb), L)
    if "crank" in only:
        p, d = dt.CRANK, k.std.drive
        z_in, z_out = dt.crank_faces(d, p)
        L = max(172.5, d.crank_l)                    # the longest arm offered
        out["crank_right_arm"] = S.crank(dt.crank_arm(L, 1, z_in, p), L, z_out, 1, p.material)
        out["crank_left_arm"] = S.crank(dt.pinch(dt.crank_arm(L, -1, z_in, p), z_in, p), L, z_out, -1, p.material)
    if "fork" in only:
        out["fork"] = S.fork(k, fork.build(k, c.fork, c.stem.stack_h))
    if "frame" in only:
        f = frame.build(k, c.frame)
        out["frame"] = S.frame(k, f.shape, h=h_frame, slots=f.slots, mount=f.ports["flat_mount_rear"].loc)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/bike")
    ap.add_argument("--only", nargs="*", default=PARTS, choices=PARTS)
    ap.add_argument("--h-frame", type=float, default=6.5)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    res = run(a.only, a.h_frame)
    for n, r in res.items():
        u = f"  max {100 * r['util_max']:.0f}% of allowable" if "util_max" in r else ""
        print(f"{n}: {'PASS' if r['pass'] else 'FAIL'}{u}", file=sys.stderr)
    ok = all(r["pass"] for r in res.values())
    json.dump({"parts": res, "pass": ok}, open(f"{a.out}/strength.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(f"strength: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
