"""How far can rider + bike aerodynamics go? CdA ladder for AC-2000 and its p50 rider.

Absolute drag areas are anchored to wind-tunnel data (Defraeye et al. 2010, J Biomech 43:1262,
183 cm / 72 kg rider: upright 0.270, dropped 0.243, time trial 0.211 m^2 rider + bike, rider
60-70 % of it) and scaled to the AC-2000 design rider (AIST 2003 male p50, 169.5 cm, 63.6 kg) by
body surface area (DuBois). Each step is a fractional change with a low / high range taken from
the sources listed in STEPS; the model's own frontal areas (scripts/frontal_area.py) are a cross
check, not the anchor, because the anatomical skin is bulkier than a real rider.

Usage: python scripts/aero_limit.py --frontal out/aero/frontal_area.json --out out/aero
"""
from __future__ import annotations
import argparse, json, math, os

RHO, G, CRR, ETA = 1.20, 9.81, 0.004, 0.975
RIDER_KG, BIKE_KG = 63.6, 9.45
REF = dict(h=183.0, m=72.0, rider=0.193, bike=0.077)        # Defraeye 2010 upright (hoods, arms straight)
P50 = dict(h=169.5, m=63.6)


def bsa(h, m):
    return 0.007184 * h ** 0.725 * m ** 0.425


SCALE = bsa(**P50) / bsa(REF["h"], REF["m"])

# base: design posture on the hoods, club jersey + vented helmet, round-tube frame, box-section rims
BASE_RIDER = REF["rider"] * SCALE * 1.08     # +8 %: jersey vs race suit 3-5 %, vented vs aero helmet ~3 %
BASE_BIKE = REF["bike"] + 0.015              # +0.015: round tubes + box rims vs aero frame/deep wheels (~17 W @45)

# (key, label, kind, central, low, high, source). kind "rel": fraction of current total; "abs": m^2
STEPS = {
 "road": [
  ("aero_hoods", "エアロフード（前腕を水平、ブラケットを握ったまま）", "rel", -0.12, -0.06, -0.20,
   "Forte 2020 elbows vs dropped -20 %; Blocken 2018 back horizontal -> back down -6 %; this model's frontal area -12 %"),
  ("tuck", "肘を締め頭を下げる・フードを内向き（UCI: 外-外 400 mm 以上、フード内側 280 mm 以上、10°以内）", "rel", -0.05, -0.03, -0.10,
   "ctyeh (Boardman tunnel table) 420->380 mm bar -6 %; Roadman/Bigham 10-20 W"),
  ("kit", "ウェア：エアロスキンスーツ＋エアロロードヘルメット（通気孔あり）", "rel", -0.05, -0.03, -0.08,
   "ctyeh: aero vs regular jersey 3-5 %, skinsuit vs two-piece 1-2 %; helmet 3-7 W @40 (Roadman)"),
  ("equip", "機材：エアロフレーム＋65 mm リム＋一体型コクピット（UCI: リム高 65 mm 以下）", "abs", -0.015, -0.008, -0.020,
   "aero frame 2-10 W, deep wheels 3-8 W @40-45 km/h (Roadman, ctyeh)"),
 ],
 "beyond": [
  ("puppy", "前腕をハンドルに乗せる（パピーポー：ロードレースで禁止）", "rel", -0.04, -0.03, -0.08,
   "Blocken 2018 back down 2 vs back down 1 -3.6 %; UCI: forearm support only on TT extensions"),
  ("ttbar", "DH バー＋TT ヘルメット＋ディスクホイール（TT では合法）", "set", 0.197, 0.18, 0.22,
   "Defraeye 2010 TTP 0.211 scaled to p50 (rider part x BSA)"),
  ("superman", "スーパーマン姿勢（腕を前に伸ばしきる：禁止、持続的な踏み込み不可）", "set", 0.15 * (0.65 * SCALE + 0.35), 0.13, 0.15,
   "Blocken 2018 'Superman' 0.150 for 183 cm rider, scaled"),
 ],
}


def power(v_kmh, cda, m=RIDER_KG + BIKE_KG):
    v = v_kmh / 3.6
    return (0.5 * RHO * cda * v ** 3 + CRR * m * G * v) / ETA


def speed(p_w, cda, m=RIDER_KG + BIKE_KG):
    lo, hi = 1.0, 150.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power(mid, cda, m) < p_w else (lo, mid)
    return (lo + hi) / 2


def ladder():
    base = BASE_RIDER + BASE_BIKE
    rows = [dict(key="base", label="現状：ブラケット設計姿勢・普通のジャージと通気ヘルメット・AC-2000（丸パイプ・箱型リム）",
                 cda=base, lo=base * 0.9, hi=base * 1.1, source="Defraeye 2010 upright, scaled; +8 % kit, +0.015 bike")]
    c = dict(c=base, lo=base * 0.9, hi=base * 1.1)
    for key, label, kind, mid, a, b, src in STEPS["road"]:
        if kind == "rel":
            c = dict(c=c["c"] * (1 + mid), lo=c["lo"] * (1 + b), hi=c["hi"] * (1 + a))
        else:
            c = dict(c=c["c"] + mid, lo=c["lo"] + b, hi=c["hi"] + a)
        rows.append(dict(key=key, label=label, cda=c["c"], lo=c["lo"], hi=c["hi"], source=src, group="UCI ロードレースで合法"))
    road_limit = dict(c)
    for key, label, kind, mid, a, b, src in STEPS["beyond"]:
        if kind == "rel":
            r = dict(c=road_limit["c"] * (1 + mid), lo=road_limit["lo"] * (1 + b), hi=road_limit["hi"] * (1 + a))
        else:
            r = dict(c=mid, lo=a, hi=b)
        rows.append(dict(key=key, label=label, cda=r["c"], lo=r["lo"], hi=r["hi"], source=src,
                         group="TT なら合法" if key == "ttbar" else "規則外"))
    for r in rows:
        r["w_at_40"] = power(40, r["cda"])
        r["kmh_at_200w"] = speed(200, r["cda"])
        r["kmh_at_200w_range"] = (speed(200, r["hi"]), speed(200, r["lo"]))
        r["saving_w_at_40_vs_base"] = power(40, base) - r["w_at_40"]
    return rows


def streamliner():
    """Faired recumbent (Aerovelo Eta, 144.17 km/h at Battle Mountain, 25 kg empty). Rider power and
    air density are NOT published on the pages read: show the CdA they imply over a plausible range."""
    v = 144.17 / 3.6
    out = []
    for p in (500, 600, 700):
        roll = 0.003 * (25 + 75) * G * v           # assumed Crr 0.003, 75 kg rider
        cda = 2 * (p * ETA - roll) / (1.0 * v ** 3)  # assumed rho 1.0 kg/m^3 (about 1400 m)
        out.append(dict(power_w=p, cda=cda))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontal", default="out/aero/frontal_area.json")
    ap.add_argument("--out", default="out/aero")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = ladder()
    res = dict(assumptions=dict(rho=RHO, crr=CRR, drivetrain_eff=ETA, mass_kg=RIDER_KG + BIKE_KG, bsa_scale=SCALE),
               ladder=rows, streamliner=streamliner())
    if os.path.exists(a.frontal):
        res["model_frontal"] = json.load(open(a.frontal))
    json.dump(res, open(f"{a.out}/aero_limit.json", "w"), indent=1, ensure_ascii=False)
    for r in rows:
        print(f"{r['key']:10s} CdA {r['cda']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})  40km/h {r['w_at_40']:.0f} W  "
              f"200W {r['kmh_at_200w']:.1f} km/h  save {r['saving_w_at_40_vs_base']:.0f} W")
    for s in res["streamliner"]:
        print("eta", s)
    chart(rows, f"{a.out}/aero_ladder.png")


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
    short = {"base": "現状（ブラケット・普段着・丸パイプ）", "aero_hoods": "＋エアロフード（前腕水平）",
             "tuck": "＋肘・頭を締める／内向きフード", "kit": "＋スキンスーツ・エアロロードヘルメット",
             "equip": "＋エアロフレーム・65 mm リム", "puppy": "＋前腕をバーに乗せる", "ttbar": "TT 機材と TT 姿勢",
             "superman": "スーパーマン姿勢"}
    col = {"UCI ロードレースで合法": "#2a6f97", "TT なら合法": "#8a8a8a", "規則外": "#c0504d", None: "#444"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, gridspec_kw=dict(wspace=0.05))
    y = list(range(len(rows)))[::-1]
    for i, r in zip(y, rows):
        c = col[r.get("group")]
        ax[0].barh(i, r["cda"], color=c)
        ax[0].errorbar(r["cda"], i, xerr=[[r["cda"] - r["lo"]], [r["hi"] - r["cda"]]], color="k", capsize=3, lw=1)
        ax[0].text(r["cda"] + 0.004, i + 0.28, f"{r['cda']:.3f}", fontsize=9)
        ax[1].barh(i, r["kmh_at_200w"], color=c)
        ax[1].text(r["kmh_at_200w"] + 0.3, i - 0.1, f"{r['kmh_at_200w']:.1f} km/h ／ 40 km/h に {r['w_at_40']:.0f} W", fontsize=9)
    ax[0].set_yticks(y, [short[r["key"]] for r in rows])
    ax[0].set_xlabel("空気抵抗面積 CdA [m²]（誤差棒は文献の幅）")
    ax[1].set_xlabel("200 W で出る速度 [km/h]（平地・無風）")
    ax[1].set_xlim(25, 62)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=k) for k, c in col.items() if k], loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.55, -0.06), frameon=False)
    fig.suptitle("AC-2000 ＋ 標準体型ライダー（169.5 cm・63.6 kg）：空力を詰めていくと", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
