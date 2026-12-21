"""B-rep -> face-tagged triangle mesh for the in-chat viewer.

Every triangle carries the index of the B-rep face it came from, so a click in the
viewer names a real build123d face ("body/F12"), not a mesh triangle. The face table
holds what an agent needs to act on a pick without the viewer: surface type, area,
centre, normal (planes), radius and axis (cylinders), bounding box.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def face_id(body: str, index: int) -> str:
    return f"{body}/F{index}"


def parse_face_id(fid: str) -> tuple[str, int]:
    body, _, f = fid.rpartition("/")
    if not body or not f.startswith("F") or not f[1:].isdigit():
        raise ValueError(f"not a face id: {fid!r} (expected 'body/F<n>')")
    return body, int(f[1:])


def _r(x, n=3):
    return [round(float(v), n) for v in x]


def face_info(face, fid: str) -> dict:
    """Geometric description of one B-rep face (JSON-ready)."""
    from build123d import GeomType
    gt = face.geom_type
    c = face.center()
    bb = face.bounding_box()
    info = {"id": fid, "type": gt.name.lower(), "area_mm2": round(float(face.area), 2),
            "center_mm": _r(c), "bbox_mm": [_r(bb.min), _r(bb.max)]}
    if gt == GeomType.PLANE:
        info["normal"] = _r(face.normal_at(c), 4)
    elif gt in (GeomType.CYLINDER, GeomType.CONE):
        ax = face.axis_of_rotation
        if ax is not None:
            info["axis_dir"] = _r(ax.direction, 4)
            info["axis_point_mm"] = _r(ax.position)
        if gt == GeomType.CYLINDER and face.radius is not None and ax is not None:
            info["radius_mm"] = round(float(face.radius), 3)
            info["diameter_mm"] = round(2 * float(face.radius), 3)
            # a hole's surface normal points toward the axis, a boss's away from it
            n = np.array(_r(face.normal_at(c), 6))
            radial = np.array(_r(c)) - np.array(info["axis_point_mm"])
            radial -= np.dot(radial, info["axis_dir"]) * np.array(info["axis_dir"])
            info["concave"] = bool(np.dot(radial, n) < 0)
    return info


@dataclass
class BodyMesh:
    name: str
    positions: np.ndarray   # (n, 3) float32, mm
    triangles: np.ndarray   # (m, 3) int32
    tri_face: np.ndarray    # (m,) int32: index into faces
    faces: list             # face_info dicts, in build123d .faces() order


def tessellate(shape, name: str, tol: float = 0.05, ang: float = 0.3) -> BodyMesh:
    """Tessellate face by face, keeping the face index of every triangle."""
    pos, tris, tf, faces = [], [], [], []
    off = 0
    for i, f in enumerate(shape.faces()):
        fid = face_id(name, i)
        faces.append(face_info(f, fid))
        v, t = f.tessellate(tol, ang)
        if not t:
            continue
        pos.extend((p.X, p.Y, p.Z) for p in v)
        tris.extend((a + off, b + off, c + off) for a, b, c in t)
        tf.extend([i] * len(t))
        off += len(v)
    return BodyMesh(name, np.asarray(pos, np.float32).reshape(-1, 3), np.asarray(tris, np.int32).reshape(-1, 3),
                    np.asarray(tf, np.int32), faces)


def brep_view(bodies: dict, tol: float = 0.05, ang: float = 0.3) -> dict:
    """{name: build123d shape} -> viewer payload (kind 'brep')."""
    out = []
    for name, shape in bodies.items():
        m = tessellate(shape, name, tol, ang)
        out.append({"name": name, "positions": np.round(m.positions, 3).ravel().tolist(),
                    "triangles": m.triangles.ravel().tolist(), "tri_face": m.tri_face.tolist(),
                    "faces": m.faces})
    return {"kind": "brep", "units": "mm", "bodies": out}


def find_face(bodies: dict, fid: str):
    """The build123d Face named by a viewer face id."""
    body, i = parse_face_id(fid)
    if body not in bodies:
        raise KeyError(f"no body {body!r} (have {sorted(bodies)})")
    faces = bodies[body].faces()
    if not 0 <= i < len(faces):
        raise KeyError(f"{fid}: body {body!r} has {len(faces)} faces")
    return faces[i]
