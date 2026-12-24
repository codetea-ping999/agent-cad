import dataclasses
import math
import pytest
from agent_cad.parts import handlebar as hb, handlebar_family as hf, handlebar_family_drawing as hfd
from agent_cad.process import tube_bending as tb
from agent_cad.verify import family_check as fc
from agent_cad.drawing.check import check_sheet
from agent_cad import release as rl


@pytest.fixture(scope="module")
def fam():
    return fc.verify_family()


def test_every_size_passes_and_the_tools_are_shared(fam):
    assert fam["pass_"], fam["failed"]
    assert [round(s["params"]["width"]) for s in fam["sizes"].values()] == [360, 380, 400, 420, 440]
    assert all(t["shared"] for t in fam["tools"])
    masses = [s["mass_g"] for s in fam["sizes"].values()]
    assert masses == sorted(masses) and 250 < masses[0] and masses[-1] < 295


def test_reference_size_is_the_default_bar():
    assert hf.SIZES[hf.REFERENCE] == hb.HandlebarParams()


@pytest.mark.parametrize("name, too_long", [("drop380", 110.0), ("drop360", 100.0)])
def test_narrow_bars_need_the_shorter_clamp_zone(name, too_long):
    p = dataclasses.replace(hf.SIZES[name], clamp_zone_w=too_long)
    bad = [r["check"] for r in hb.checks(p)["rules"] if not r["pass"]]
    assert bad == ["geometry.tops_hold_butting"]


def test_a_different_bend_radius_is_caught_as_another_tool():
    sizes = dict(hf.SIZES)
    sizes["drop400"] = dataclasses.replace(sizes["drop400"], r_hood=45.0, reach=85.0)
    r = fc.verify_family(sizes)
    assert not r["pass_"]
    assert "drop400.tool.bend_die.shared" in r["failed"] and "drop400.fixed.r_hood" in r["failed"]


def test_swage_mandrel_length_is_set_by_the_widest_bar():
    tp = hf.family_tp()
    p = hf.SIZES["drop440"]
    a, b, n, c, d = hb.zones(p)
    assert tp.swage_mandrel_len == pytest.approx(hb.solve(p).L0 + 40.0 - (b - 2.0))
    # the default (0) keeps the per-bar length
    v0 = tb.swage_mandrel(p, tb.TubeProcessParams()).volume
    assert tb.swage_mandrel(p, tp).volume == pytest.approx(v0, rel=1e-6)
    with pytest.raises(ValueError):
        tb.swage_mandrel(p, dataclasses.replace(tp, swage_mandrel_len=20.0))


def test_compact_reach_is_beyond_the_tools():
    assert hf.min_reach() == 80.0
    with pytest.raises(Exception):
        hb.solve(dataclasses.replace(hb.HandlebarParams(), reach=70.0))


def test_cnc_program_differs_only_in_the_first_feed(fam):
    progs = {n: s["cnc"] for n, s in fam["sizes"].items()}
    for n, prog in progs.items():
        L0 = fam["sizes"][n]["solution"]["L0"]
        assert [r["Y"] for r in prog if r["step"] == 1] == [L0, L0]
        rest = [(r["side"], r["bend"], r["Y"], r["B"], r["C"], r["clamp"], r["machine"]) for r in prog if r["step"] > 1]
        assert rest == [(r["side"], r["bend"], r["Y"], r["B"], r["C"], r["clamp"], r["machine"])
                        for r in progs[hf.REFERENCE] if r["step"] > 1]
    right = [r for r in progs[hf.REFERENCE] if r["side"] == "R"]
    assert [r["bend"] for r in right] == ["B1", "B2", "B3", "端部"]
    assert right[1]["clamp"] == "B2 倣い" and right[1]["B"] == 90.0
    assert all(r["C"] > r["C_design"] for r in right[:3])          # springback over-bend


def test_family_drawing_passes_and_its_tables_enter_the_fingerprint(fam):
    nums = {"bend_die": "AC-5402"}
    sh = hfd.family_sheet(fam, "AC-1302", "AC-1301", nums)
    chk = check_sheet(sh)
    assert chk["pass"], [c for c in chk["checks"] if not c["pass"]]
    assert len(sh.meta["size_table"]) == 5 and sh.meta["tool_table"][0][0] == "AC-5402"
    names = {d["name"] for d in sh.meta["dims"]}
    assert {"drop380.width", "drop440.width", "drop380.clamp_zone", "drop360.clamp_zone"} <= names
    shape = fam["sizes"]["drop440"]["bar"]
    fp = rl.fingerprint(sh, shape)
    sh.meta["cnc_table"][0][4] = "92 (90)"
    assert rl.fingerprint(sh, shape) != fp


# ---------------------------------------------------------------------------- ergonomic family (AC-1303/1304)
@pytest.fixture(scope="module")
def ergo():
    return fc.verify_family(hf.ERGO_SIZES, hf.ERGO_REFERENCE, hf.ergo_tp())


def test_ergonomic_sizes_pass_on_shared_tools(ergo):
    assert ergo["pass_"], ergo["failed"]
    assert all(t["shared"] for t in ergo["tools"])
    assert set(fc.B3_TOOLS) <= {t["tool"] for t in ergo["tools"]}


def test_ergonomic_shape():
    for p in hf.ERGO_SIZES.values():
        s = {x.name: x for x in hb.path(p, 1)}
        t = s["B2"].t0
        assert math.degrees(math.atan2(-t[1], t[0])) == pytest.approx(3.0, abs=0.05)      # hoods toe in
        taper_end = p.clamp_zone_w / 2 + p.taper_len
        assert hb.solve(p).L0 - taper_end == pytest.approx(60.0, abs=0.5)
    with pytest.raises(ValueError):
        hb.solve(dataclasses.replace(hf.ergo(400.0), reach=78.0))                         # shorter than the dies allow


def test_unbendable_drop_is_caught_with_the_old_tooling():
    """R74 right behind the hood bend leaves no straight to grip: the first AC-1303 draft."""
    rep = fc.verify_family({"ergo400": hf.ergo(400.0)}, "ergo400", hf.family_tp())
    assert not rep["pass_"]


def test_released_tools_are_reused_by_the_ergonomic_bar(fam, ergo):
    a, b = (f["sizes"][f["reference"]]["tool_signature"] for f in (fam, ergo))
    assert [k for k in ("bend_die", "clamp_straight", "insert_straight", "wiper", "swage_die") if a[k] != b[k]] == []


@pytest.mark.parametrize("p, tp", [(hb.HandlebarParams(), hf.family_tp()), (hf.ergo(400.0), hf.ergo_tp())])
def test_die_inserts_stay_clear_of_the_spindle(p, tp):
    rules = {r["check"]: r for r in fc.bar_tooling(p, tp)[0]["rules"]}
    hit = [r for k, r in rules.items() if "insert_vs_spindle" in k]
    assert hit and all(r["pass"] for r in hit)
