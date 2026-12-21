"""Turn what the user picked in the viewer into text an agent can act on.

The viewer sends ids only (face ids, mesh node indices); everything said about them is
computed here from the stored view, so the model gets numbers from the B-rep and the
FE result, not from the browser.
"""
from __future__ import annotations

import json
import numpy as np


def _faces_by_id(view: dict) -> dict:
    return {f["id"]: f for b in view["bodies"] for f in b["faces"]}


def summarize(view: dict, faces: list[str] | None = None, region: dict | None = None,
              note: str = "") -> dict:
    """faces: picked face ids. region: {'body': name, 'nodes': [payload node indices],
    'rect': [x0, y0, x1, y1] in viewer pixels (for the record only)}."""
    out = {"view_id": view.get("view_id"), "kind": view["kind"], "part": view.get("part")}
    if note:
        out["note"] = note
    fmap = _faces_by_id(view)
    if faces:
        unknown = [f for f in faces if f not in fmap]
        if unknown:
            raise ValueError(f"face ids not in this view: {unknown}")
        out["faces"] = [fmap[f] for f in faces]
    if region and region.get("nodes"):
        if view["kind"] != "fea":
            raise ValueError("a stress region needs a stress view (cad_run_stress)")
        body = next(b for b in view["bodies"] if b["name"] == region.get("body", view["bodies"][0]["name"]))
        P = np.asarray(body["positions"], float).reshape(-1, 3)
        V = np.asarray(body["values"], float)
        idx = np.unique(np.asarray(region["nodes"], int))
        if idx.min() < 0 or idx.max() >= len(V):
            raise ValueError("region node index out of range")
        v = V[idx]; k = idx[int(np.argmax(v))]
        T = np.asarray(body["triangles"], int).reshape(-1, 3)
        tf = np.asarray(body["tri_face"], int)
        inreg = np.isin(T, idx).any(axis=1)
        per_face = []
        for fi in np.unique(tf[inreg]):
            nodes = np.unique(T[inreg & (tf == fi)])
            nodes = nodes[np.isin(nodes, idx)]
            if len(nodes):
                f = body["faces"][int(fi)]
                per_face.append({"id": f["id"], "type": f["type"], "vm_max_MPa": round(float(V[nodes].max()), 1),
                                 "nodes": int(len(nodes)),
                                 **({"radius_mm": f["radius_mm"]} if "radius_mm" in f else {})})
        per_face.sort(key=lambda d: -d["vm_max_MPa"])
        rng = view.get("range", [float(V.min()), float(V.max()), float(V.max())])
        out["stress_region"] = {
            "field": view.get("field", "von_mises_MPa"),
            "nodes": int(len(idx)),
            "vm_max_MPa": round(float(v.max()), 1), "vm_mean_MPa": round(float(v.mean()), 1),
            "vm_p95_MPa": round(float(np.percentile(v, 95)), 1),
            "vm_max_at_mm": [round(float(c), 2) for c in P[k]],
            "vm_max_ccx_node": int(body["node_ids"][k]) if "node_ids" in body else None,
            "bbox_mm": [[round(float(c), 2) for c in P[idx].min(0)], [round(float(c), 2) for c in P[idx].max(0)]],
            "model_vm_max_MPa": rng[2], "model_vm_p999_MPa": rng[1],
            "share_of_model_max": round(float(v.max()) / rng[2], 3) if rng[2] else None,
            "faces": per_face,
        }
        if "rect" in region:
            out["stress_region"]["screen_rect_px"] = region["rect"]
        if view.get("inputs"):
            out["fea_inputs"] = view["inputs"]
    if not out.get("faces") and not out.get("stress_region"):
        raise ValueError("empty selection: pick faces or drag a box over the stress plot")
    return out


def as_text(sel: dict) -> str:
    """Compact text for the model's context."""
    lines = [f"[agent-cad viewer selection] view {sel['view_id']} ({sel['kind']}, part {sel.get('part')})"]
    if sel.get("note"):
        lines.append(f"user note: {sel['note']}")
    for f in sel.get("faces", []):
        extra = ""
        if "diameter_mm" in f:
            extra = f" d={f['diameter_mm']} mm axis={f['axis_dir']} {'hole' if f.get('concave') else 'boss'}"
        elif "normal" in f:
            extra = f" normal={f['normal']}"
        lines.append(f"face {f['id']}: {f['type']} area={f['area_mm2']} mm2 center={f['center_mm']}{extra}")
    r = sel.get("stress_region")
    if r:
        lines.append(f"stress region: {r['nodes']} surface nodes, von Mises max {r['vm_max_MPa']} MPa "
                     f"at {r['vm_max_at_mm']} (model max {r['model_vm_max_MPa']}), mean {r['vm_mean_MPa']}, "
                     f"bbox {r['bbox_mm']}")
        for f in r["faces"][:8]:
            lines.append(f"  on face {f['id']} ({f['type']}): max {f['vm_max_MPa']} MPa over {f['nodes']} nodes")
    lines.append("full JSON: " + json.dumps(sel, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines)
