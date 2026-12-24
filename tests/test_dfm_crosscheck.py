"""The second-opinion DFM wrapper: it must report a planted fault, pass a clean part,
and keep 'not_checked' distinct from a pass. Skipped without the optional 'cad' package."""
import pytest
from agent_cad.verify import dfm_crosscheck as dfm

pytestmark = pytest.mark.skipif(not dfm.available(), reason="optional 'cad' package not installed")

CNC = dict(material="aluminum", axes=3, tools=[3, 6])


def _plate(corner_r):
    import build123d as bd
    plate = bd.Box(60, 40, 10)
    pocket = bd.Pos(0, 0, 2) * bd.Box(30, 20, 6)
    if corner_r:
        pocket = bd.fillet(pocket.edges().filter_by(bd.Axis.Z), corner_r)
    return plate - pocket


def test_planted_sharp_pocket_corner_fails():
    r = dfm.crosscheck(_plate(0), "cnc", label="plate", **CNC)
    assert r["status"] == "failed"
    rule = r["by_rule"]["cnc.internal_corner_sharp"]
    assert rule["severity"] == "error" and rule["count"] == 4
    assert rule["worst"] == 0.0 and rule["limit"] == 1.5


def test_tool_sized_corner_passes():
    r = dfm.crosscheck(_plate(2.0), "cnc", label="plate", **CNC)
    assert r["status"] == "ok", r["summary"]
    assert not any(v["severity"] == "error" for v in r["by_rule"].values())


def test_open_shell_is_not_checked_not_passed():
    import build123d as bd
    shell = bd.Shell(bd.Box(10, 10, 10).faces()[:5])
    r = dfm.crosscheck(shell, "cnc", label="shell", **CNC)
    assert r["status"] == "not_checked"
