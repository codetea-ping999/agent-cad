"""MCP server with an MCP Apps 3D viewer: pick B-rep faces and box-select stress regions
in chat, and hand the selection back to the agent.

Tools the model sees
    cad_show_part(part, params)        build123d part -> viewer (click faces)
    cad_run_stress(part, fixed_faces, load_faces, force_N, ...)
                                       CalculiX run with BCs on face ids -> stress viewer
    cad_get_selection()                the last selection made in any viewer
Tools only the viewer calls (visibility "app")
    cad_fetch_view(view_id)            the mesh, so it stays out of the model's context
    cad_submit_selection(view_id, faces, region, note)

The viewer also pushes the selection text with ui/update-model-context, so on hosts
that render MCP Apps (Claude web/desktop, VS Code, Goose, ...) the next turn sees it
without a tool call. Hosts that do not render apps (Claude Code CLI) still get the text
results, and the selection is written to $AGENT_CAD_VIEWER_DIR/selection.json.

Run:  python -m agent_cad.viewer.server            (stdio)
      python -m agent_cad.viewer.server --http 8765 (streamable HTTP at /mcp)
"""
from __future__ import annotations

import json, os, time, uuid
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.apps import Apps, client_supports_apps
from mcp.server.mcpserver.context import Context
from mcp.server.mcpserver.exceptions import ToolError
import functools
from mcp.types import CallToolResult, TextContent

from . import scene, selection as sel_mod
from .parts import build_part, PARTS

UI_URI = "ui://agent-cad/viewer.html"
UI_HTML = Path(__file__).with_name("ui") / "dist" / "viewer.html"
OUT_DIR = Path(os.environ.get("AGENT_CAD_VIEWER_DIR", "out/viewer"))

_views: dict[str, dict] = {}
_last_selection: dict | None = None


def _user_errors(fn):
    """Bad ids / parameters / a failed solve: show the message to the model so it can fix
    the call (unexpected exceptions are otherwise reported without their text)."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except (ValueError, KeyError, RuntimeError, TypeError) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e
    return wrapper


def _ui_html() -> str:
    if UI_HTML.exists():
        return UI_HTML.read_text(encoding="utf-8")
    return ("<!doctype html><p>viewer not built: run <code>npm ci && npm run build</code> in "
            "agent_cad/viewer/ui</p>")


def _store(view: dict, part: str) -> str:
    vid = uuid.uuid4().hex[:10]
    view["view_id"], view["part"] = vid, part
    _views[vid] = view
    while len(_views) > 20:            # keep memory bounded
        _views.pop(next(iter(_views)))
    return vid


def _result(text: str, structured: dict) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


def _faces_table(view: dict, limit: int = 400) -> str:
    rows = []
    for b in view["bodies"]:
        for f in b["faces"][:limit]:
            extra = (f" d={f['diameter_mm']}{' hole' if f.get('concave') else ''}" if "diameter_mm" in f
                     else f" n={f['normal']}" if "normal" in f else "")
            rows.append(f"{f['id']} {f['type']} A={f['area_mm2']} c={f['center_mm']}{extra}")
    return "\n".join(rows)


apps = Apps()
apps.add_html_resource(UI_URI, _ui_html(), name="agent-cad 3D viewer",
                       description="three.js viewer: click B-rep faces, drag a box over stress results",
                       prefers_border=True)


@apps.tool(resource_uri=UI_URI, name="cad_show_part",
           description="Build a parametric part (stem, bracket, housing, test_beam) with build123d and show it "
                       "in an interactive 3D viewer where the user can click B-rep faces. Returns the face table "
                       "(id, type, area, centre, normal/diameter). Face ids look like 'body/F12' and are "
                       "accepted by cad_run_stress. params: dataclass fields of the part, e.g. {\"length\": 110}.")
@_user_errors
def cad_show_part(part: str = "stem", params: dict | None = None, ctx: Context = None) -> CallToolResult:
    bodies, material = build_part(part, params)
    view = scene.brep_view(bodies, tol=0.08, ang=0.35)
    vid = _store(view, part)
    view["_shapes"] = bodies
    n = sum(len(b["faces"]) for b in view["bodies"])
    hint = ("The user can click faces in the viewer and press 'Claudeに送る'; read it with cad_get_selection."
            if ctx is None or client_supports_apps(ctx) else
            "This client does not render MCP Apps; pick faces from the table by id.")
    text = (f"view {vid}: {part} ({material}), bodies {[b['name'] for b in view['bodies']]}, {n} B-rep faces.\n"
            f"{hint}\nfaces:\n{_faces_table(view)}")
    return _result(text, {"view_id": vid, "kind": "brep", "part": part, "faces": n})


@apps.tool(resource_uri=UI_URI, name="cad_run_stress",
           description="Linear static stress analysis with CalculiX (C3D10). fixed_faces / load_faces are viewer "
                       "face ids of ONE body (e.g. from cad_show_part or a user's pick). force_N [Fx,Fy,Fz] is "
                       "spread as a uniform traction over the load faces. Shows the von Mises field in the viewer "
                       "where the user can box-select a high-stress region.")
@_user_errors
def cad_run_stress(part: str, fixed_faces: list[str], load_faces: list[str], force_N: list[float],
                   params: dict | None = None, material: str | None = None, mesh_size_mm: float = 2.5,
                   ctx: Context = None) -> CallToolResult:
    from . import ccx
    from ..materials import MATERIALS
    bodies, mat_name = build_part(part, params)
    body = {scene.parse_face_id(f)[0] for f in [*fixed_faces, *load_faces]}
    if len(body) != 1:
        raise ValueError(f"fixed and load faces must be on one body, got {sorted(body)}")
    body = body.pop()
    mat_name = material or mat_name
    mat = MATERIALS[mat_name]
    mat_ns = type("M", (), dict(E_MPa=mat.E_MPa, nu=mat.nu, name=mat_name))
    wd = OUT_DIR / f"ccx_{time.strftime('%Y%m%d_%H%M%S')}"
    t0 = time.time()
    res = ccx.run(bodies[body], body, mat_ns, fixed_faces, load_faces, force_N, h=mesh_size_mm, workdir=str(wd))
    view = ccx.fea_view(res)
    vid = _store(view, part)
    lo, p999, hi = view["range"]
    k = int(res.vm.argmax())
    text = (f"view {vid}: CalculiX {len(res.mesh.tets)} C3D10, {len(res.mesh.nodes)} nodes, {time.time() - t0:.1f} s, "
            f"material {mat_name} (yield {mat.yield_MPa} MPa).\n"
            f"von Mises max {hi:.1f} MPa at {[round(float(c), 2) for c in res.mesh.nodes[k]]}, "
            f"99.9th pct {p999:.1f} MPa; max |u| {float((res.disp ** 2).sum(1).max() ** 0.5):.4f} mm.\n"
            f"inputs: {json.dumps(res.inputs)}\njob files: {wd}\n"
            "The user can drag a box over the plot to send a region; read it with cad_get_selection.")
    return _result(text, {"view_id": vid, "kind": "fea", "part": part, "vm_max_MPa": hi, "vm_p999_MPa": p999})


@apps.tool(resource_uri=UI_URI, name="cad_fetch_view", visibility=["app"],
           description="Viewer-only: the mesh of a view.")
@_user_errors
def cad_fetch_view(view_id: str) -> CallToolResult:
    v = _views.get(view_id)
    if v is None:
        raise ValueError(f"unknown or expired view {view_id!r}; run the tool again")
    payload = {k: val for k, val in v.items() if not k.startswith("_")}
    return _result(f"view {view_id} mesh", payload)


@apps.tool(resource_uri=UI_URI, name="cad_submit_selection", visibility=["app"],
           description="Viewer-only: record the user's picked faces and/or box-selected stress region.")
@_user_errors
def cad_submit_selection(view_id: str, faces: list[str] | None = None, region: dict | None = None,
                         note: str = "") -> CallToolResult:
    global _last_selection
    v = _views.get(view_id)
    if v is None:
        raise ValueError(f"unknown or expired view {view_id!r}")
    s = sel_mod.summarize(v, faces, region, note)
    s["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _last_selection = s
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "selection.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return _result(sel_mod.as_text(s), s)


mcp = MCPServer("agent-cad-viewer", instructions=(
    "CAD viewer for agent-cad. Show a part with cad_show_part, let the user click faces, read the picks with "
    "cad_get_selection, use the face ids as boundary conditions in cad_run_stress, and read box-selected "
    "high-stress regions back with cad_get_selection."), extensions=[apps])


@mcp.tool(name="cad_get_selection",
          description="The last faces / stress region the user sent from a viewer (null if none yet).")
def cad_get_selection() -> str:
    if _last_selection is None:
        f = OUT_DIR / "selection.json"
        if f.exists():
            return sel_mod.as_text(json.loads(f.read_text(encoding="utf-8")))
        return "no selection yet: ask the user to pick faces or drag a box in the viewer and press 'Claudeに送る'"
    return sel_mod.as_text(_last_selection)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--http", type=int, metavar="PORT", help="serve streamable HTTP on this port instead of stdio")
    a = ap.parse_args(argv)
    if a.http:
        mcp.run("streamable-http", port=a.http)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
