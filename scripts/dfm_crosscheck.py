"""Second-opinion DFM check of agent-cad's parts with text-to-cad's rule engine -> out/dfm/.

Runs agent_cad.verify.dfm_crosscheck on each part as its own process would make it:
the stem body and faceplate as 5-axis CNC parts, the housing as an injection moulding
(pull -Y: its opening faces -Y), and the die-cast bracket's casting with the moulding
rules as a proxy (no HPDC rule set exists there; draft, wall, rib and undercut rules
are the comparable ones, resin-specific wall ranges are not evaluated).

Writes one JSON per part, summary.json and dfm_crosscheck.md (Japanese summary).
Informational: the exit status is 0 unless a check could not run or returned
not_checked (2), or --strict is given and a check failed (1).

    pip install -r requirements-dfm.txt
    python -m scripts.dfm_crosscheck [--strict]
"""
import sys, json, os
from agent_cad.parts import stem, housing, bracket
from agent_cad.verify import dfm_crosscheck as dfm

CNC = dict(material="aluminum", axes=5, tools=[3, 6, 10])   # shop end mills assumed: 3/6/10 mm


def cases():
    for name, p in (("stem90_6061", stem.StemParams()),
                    ("stem110_-17_7075", stem.StemParams(length=110, angle_deg=-17, material="A7075-T6",
                                                         mass_target_g=165))):
        b, f = stem.build(p)
        yield f"{name}_body", b, "cnc", CNC, "切削 (5軸, 工具 φ3/6/10 仮定)"
        yield f"{name}_faceplate", f, "cnc", CNC, "切削 (5軸, 工具 φ3/6/10 仮定)"
    yield ("housing_std", housing.build(housing.HousingParams()), "molding",
           dict(pull="-y", material="nylon"), "射出成形 (型開き -Y, PA66系として nylon の肉厚範囲)")
    cast, _fin = bracket.build(bracket.BracketParams())
    yield ("bracket_std_casting", cast, "molding", dict(pull="y"),
           "ダイカスト素材 (射出成形ルールで代用, 型開き +Y)")


def _n(x):
    return round(x, 3) if isinstance(x, float) else x


def md(rows):
    out = ["# DFM クロスチェック (text-to-cad ルールエンジン)", "",
           "一般的な設計ガイド (Protolabs/Hubs, Xometry, Fictiv) に基づく第2の意見。JIS・特定工場の基準ではない。"
           "error は「そのままでは作れない」、warning は推奨値からの逸脱。採否は部品ごとに判断する。", "",
           "| 部品 | 工程 | 判定 | error 箇所 | warning 箇所 | 主な指摘 (件数, 最悪値/基準) |", "|---|---|---|---|---|---|"]
    for name, how, r in rows:
        top = sorted(r["by_rule"].items(), key=lambda kv: (kv[1]["severity"] != "error", -kv[1]["count"]))[:5]
        s = "; ".join(f'{k} ×{v["count"]} ({_n(v["worst"])}/{_n(v["limit"])} {v["unit"] or ""})' for k, v in top) or "なし"
        n = {sev: sum(v["count"] for v in r["by_rule"].values() if v["severity"] == sev) for sev in ("error", "warning")}
        out.append(f'| {name} | {how} | {r["status"]} | {n["error"]} | {n["warning"]} | {s} |')
    out += ["", f'エンジン: {rows[0][2]["engine"]}, ルール版: ' +
            ", ".join(sorted({f'{r["process"]} {r["rules_version"]}' for _, _, r in rows}))]
    return "\n".join(out) + "\n"


def main(out="out/dfm", strict=False):
    if not dfm.available():
        print("cad (text-to-cad) is not installed: pip install -r requirements-dfm.txt", file=sys.stderr)
        return 2
    os.makedirs(out, exist_ok=True)
    rows, code = [], 0
    for name, shape, process, opts, how in cases():
        r = dfm.crosscheck(shape, process, label=name, **opts)
        json.dump(r, open(f"{out}/{name}.json", "w"), ensure_ascii=False, indent=1, default=str)
        print(f"{name}: {r['summary']}", file=sys.stderr)
        rows.append((name, how, r))
        if r["status"] == "not_checked":
            code = 2
        elif r["status"] == "failed" and strict and code == 0:
            code = 1
    json.dump({n: {k: r[k] for k in ("process", "options", "status", "counts", "by_rule")} for n, _, r in rows},
              open(f"{out}/summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    open(f"{out}/dfm_crosscheck.md", "w").write(md(rows))
    return code


if __name__ == "__main__":
    sys.exit(main(strict="--strict" in sys.argv))
