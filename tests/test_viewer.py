"""In-chat viewer (MCP Apps): face-tagged tessellation, CalculiX run driven by face ids,
selection summaries, and the MCP server's tools/resources.

The browser side (clicking, box selection, ui/update-model-context through a real
AppBridge host) is covered by tests/viewer_e2e.mjs, which needs node + Playwright."""
import asyncio, json
from types import SimpleNamespace

import numpy as np
import pytest
from build123d import Box, Cylinder, Align

from agent_cad.viewer import scene, selection, ccx

BEAM = Box(100, 10, 10, align=(Align.MIN, Align.CENTER, Align.CENTER))   # F0 at x=0, F1 at x=100


def test_tessellation_keeps_face_ids():
    part = Box(20, 20, 20) - Cylinder(3, 30)
    v = scene.brep_view({"blk": part})
    b = v["bodies"][0]
    assert len(b["faces"]) == len(part.faces())
    assert len(b["tri_face"]) * 3 == len(b["triangles"])
    assert set(b["tri_face"]) == set(range(len(part.faces())))     # every face has triangles
    hole = [f for f in b["faces"] if f["type"] == "cylinder"]
    assert len(hole) == 1 and hole[0]["diameter_mm"] == 6.0 and hole[0]["concave"] is True
    assert abs(abs(hole[0]["axis_dir"][2]) - 1) < 1e-6
    top = next(f for f in b["faces"] if f["type"] == "plane" and f["center_mm"][2] == 10)
    assert top["normal"] == [0, 0, 1]
    assert scene.find_face({"blk": part}, top["id"]).area == pytest.approx(top["area_mm2"], abs=0.01)


def test_boss_is_not_concave():
    v = scene.brep_view({"c": Cylinder(5, 10)})
    f = next(f for f in v["bodies"][0]["faces"] if f["type"] == "cylinder")
    assert f["concave"] is False


def test_face_id_round_trip():
    assert scene.parse_face_id(scene.face_id("faceplate", 12)) == ("faceplate", 12)
    with pytest.raises(ValueError):
        scene.parse_face_id("F12")


@pytest.mark.skipif(not ccx.ccx_available(), reason="CalculiX (ccx) not installed")
def test_ccx_cantilever_matches_beam_theory(tmp_path):
    """100 N tip load on a 100 x 10 x 10 mm aluminium cantilever, BCs named by face id."""
    mat = SimpleNamespace(E_MPa=70_000, nu=0.33, name="Al")
    r = ccx.run(BEAM, "beam", mat, ["beam/F0"], ["beam/F1"], [0, 0, -100], h=2.5, workdir=str(tmp_path))
    I = 10 ** 4 / 12
    assert np.abs(r.disp[:, 2]).max() == pytest.approx(100 * 100 ** 3 / (3 * 70_000 * I), rel=0.03)
    mid_top = (np.abs(r.mesh.nodes[:, 0] - 50) < 1) & (r.mesh.nodes[:, 2] > 4.99)
    assert r.vm[mid_top].mean() == pytest.approx(100 * 50 * 5 / I, rel=0.05)      # M c / I at x = 50
    v = ccx.fea_view(r)
    b = v["bodies"][0]
    assert len(b["values"]) * 3 == len(b["positions"]) and set(b["tri_face"]) == set(range(6))

    # a box over the root: the summary says where the maximum is and on which faces
    P = np.asarray(b["positions"]).reshape(-1, 3)
    nodes = np.where(P[:, 0] < 10)[0].tolist()
    s = selection.summarize({**v, "view_id": "t"}, region={"body": "beam", "nodes": nodes})
    reg = s["stress_region"]
    assert reg["vm_max_at_mm"][0] < 10 and reg["share_of_model_max"] > 0.95
    assert {f["id"] for f in reg["faces"]} >= {"beam/F4", "beam/F5"}             # top and bottom
    assert "stress region" in selection.as_text(s)


def test_nodal_traction_loads_sum_to_force():
    if not ccx.ccx_available():
        pytest.importorskip("gmsh")
    fm = ccx.mesh_brep(BEAM, "beam", 3.0)
    loads = ccx.nodal_traction_loads(fm, ["beam/F1"], [10, 0, -100])
    assert np.sum(list(loads.values()), axis=0) == pytest.approx([10, 0, -100])
    with pytest.raises(KeyError):
        ccx.nodal_traction_loads(fm, ["other/F1"], [0, 0, 1])


def test_selection_rejects_unknown_and_empty():
    v = {**scene.brep_view({"blk": Box(5, 5, 5)}), "view_id": "x"}
    with pytest.raises(ValueError):
        selection.summarize(v, faces=["blk/F99"])
    with pytest.raises(ValueError):
        selection.summarize(v)
    s = selection.summarize(v, faces=["blk/F0"], note="fix")
    assert "face blk/F0: plane" in selection.as_text(s) and s["note"] == "fix"


def test_mcp_server_tools_and_ui_resource(tmp_path, monkeypatch):
    from mcp import Client
    from agent_cad.viewer import server
    monkeypatch.setattr(server, "OUT_DIR", tmp_path)

    async def go():
        async with Client(server.mcp) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert tools["cad_show_part"].meta["ui"]["resourceUri"] == server.UI_URI
            assert tools["cad_fetch_view"].meta["ui"]["visibility"] == ["app"]
            res = (await c.read_resource(server.UI_URI)).contents[0]
            assert res.mime_type == "text/html;profile=mcp-app"
            r = await c.call_tool("cad_show_part", {"part": "test_beam"})
            vid = r.structured_content["view_id"]
            assert "beam/F0 plane" in r.content[0].text
            mesh = (await c.call_tool("cad_fetch_view", {"view_id": vid})).structured_content
            assert mesh["kind"] == "brep" and "_shapes" not in mesh
            r = await c.call_tool("cad_submit_selection", {"view_id": vid, "faces": ["beam/F1"], "note": "load here"})
            assert "face beam/F1" in r.content[0].text
            got = (await c.call_tool("cad_get_selection", {})).content[0].text
            assert "load here" in got
            bad = await c.call_tool("cad_show_part", {"part": "stem", "params": {"lenght": 110}})
            assert bad.is_error and "unknown StemParams parameters ['lenght']" in bad.content[0].text
    asyncio.run(go())
    assert json.loads((tmp_path / "selection.json").read_text())["faces"][0]["id"] == "beam/F1"


def test_viewer_bundle_is_self_contained():
    from agent_cad.viewer.server import UI_HTML
    html = UI_HTML.read_text(encoding="utf-8")
    # MCP Apps iframes have a strict CSP: no external scripts or styles
    assert "<script src=" not in html and "cdn." not in html.lower()
    assert "cad_submit_selection" in html and "cad_fetch_view" in html
