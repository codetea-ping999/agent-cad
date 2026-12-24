"""One STEP per part of the bicycle, in the part's own frame, and picture sheets of all parts.

    python -m scripts.bike_parts                    # -> out/bike/parts/*.step, parts.csv, parts_*.png
    python -m scripts.bike_parts --no-render
"""
import argparse, csv, os, sys, time
from agent_cad.bike.assembly import build_bike, config_for
from agent_cad.step_io import write_step, PartSpec

SHEETS = (("frame", "フレーム・ヘッド", ("frame", "headset")), ("cockpit", "ハンドルまわり・ブレーキ", ("cockpit", "brakes")),
          ("wheels", "ホイール", ("front_wheel", "rear_wheel")), ("drivetrain", "駆動系", ("drivetrain",)),
          ("seat", "座席まわり", ("seat",)))


def distinct(A):
    """[(component, quantity)]: one entry per drawing number / name and shape."""
    out = []
    for c in A.components:
        for i, (o, n) in enumerate(out):
            if o.shape.wrapped.IsPartner(c.shape.wrapped):
                out[i] = (o, n + 1)
                break
        else:
            out.append((c, 1))
    return out


def file_name(c):
    return f"{c.bom.number}_{c.name}" if c.bom.number else c.name


def _amount(r, c, n, rows):
    if c.name.startswith("cog_"):
        return f"12枚＋スペーサー等  計 {sum(q['mass_g'] * q['qty'] for q in rows if q['name'] == r['name']):.0f} g"
    mass = f"{r['mass_g']:g} g" if r["mass_g"] else "質量は本体に含む"
    return f"{r['material'] or r['standard']}  {mass} × {n}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/bike")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    d = f"{a.out}/parts"
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    A = build_bike(config_for())
    items = distinct(A)
    rows = []
    for c, n in items:
        b, fn = c.bom, file_name(c) + ".step"
        rho = b.density_g_cm3 or c.mass_g() / (c.shape.volume / 1000.0)
        write_step([PartSpec(c.name, c.shape, tuple(c.color), b.material or "purchased", round(rho, 4))], f"{d}/{fn}", c.name)
        rows.append({"file": fn, "number": b.number, "name": b.name, "qty": n, "make": "内製" if b.make else "購入",
                     "material": b.material, "process": b.process, "standard": b.standard, "mass_g": round(c.mass_g(), 1)})
    with open(f"{a.out}/parts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(items)} part files ({time.time() - t0:.0f} s)", file=sys.stderr)
    if not a.no_render:
        from agent_cad.bike.render import render
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf", 25)
        big = ImageFont.truetype("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf", 44)
        W, H, cap = 640, 440, 104
        for key, title, groups in SHEETS:
            sel, seen = [], set()
            for (c, n), r in zip(items, rows):
                # one picture per name: the cogs, spokes and left/right twins look alike
                k = (r["number"], r["name"])
                if c.group in groups and k not in seen:
                    seen.add(k)
                    same = [q for q in rows if (q["number"], q["name"]) == k]
                    sel.append((c, r, sum(q["qty"] for q in same)))
            cols = 4
            sheet = Image.new("RGB", (W * cols, 90 + (H + cap) * ((len(sel) + cols - 1) // cols)), "white")
            dr = ImageDraw.Draw(sheet)
            dr.text((24, 22), f"AC-2000 {title}", fill="black", font=big)
            for i, (c, r, n) in enumerate(sel):
                p = f"{d}/_t.png"
                col = tuple(min(1.0, 0.25 + 0.75 * q) for q in c.color)       # black parts stay readable
                b = c.shape.bounding_box().size
                flat = b.Z < 0.25 * min(b.X, b.Y)
                view = ((-0.35, 0.45, -1), (0, 1, 0)) if flat else ((-0.75, 0.9, -0.45), (0, 0, 1))
                shapes = [(c.shape.moved(c.loc) if not flat else c.shape, col)]
                if c.name.startswith("cog_"):                    # the cassette as one unit
                    view = ((0.75, 0.9, -0.3), (0, 0, 1))
                    shapes = [(q.placed(), q.color) for q in A.components if q.name.startswith("cog_")]
                render(shapes, p, view, size=(W, H), zoom=1.0, fit=True,
                       tol=min(0.15, c.shape.bounding_box().diagonal / 600))
                x, y = (i % cols) * W, 90 + (i // cols) * (H + cap)
                sheet.paste(Image.open(p).convert("RGB"), (x, y))
                name = r["name"] if len(r["name"]) <= 24 else r["name"][:23] + "…"
                dr.text((x + 16, y + H + 2), f"{r['number'] or '購入'}  {name}", fill="black", font=font)
                dr.text((x + 16, y + H + 36), _amount(r, c, n, rows), fill=(80, 80, 80), font=font)
                os.remove(p)
            sheet.save(f"{a.out}/parts_{key}.png")
    print(f"done ({time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
