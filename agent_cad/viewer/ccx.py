"""CalculiX (ccx) linear static run driven by B-rep face ids.

Boundary conditions name faces the way the viewer does ("body/F12"), so a face the
user clicked in chat can become the fixed support or the loaded face of the next run.

    mesh  : gmsh, quadratic tetrahedra (C3D10); each gmsh surface is matched to its
            build123d face by centre of mass and area
    solve : ccx -i job  (CalculiX is GPL; it is run as a separate program, not linked)
    read  : .frd nodal displacements and stresses -> von Mises at the nodes
    view  : boundary triangles of the mesh, each tagged with its B-rep face, plus
            nodal von Mises -> viewer payload (kind 'fea')
"""
from __future__ import annotations

import os, shutil, subprocess, tempfile
from dataclasses import dataclass, field
import numpy as np

from .scene import face_id, parse_face_id, face_info

# gmsh 10-node tet -> CalculiX C3D10 node order (gmsh swaps the last two mid-edge nodes)
_GMSH_TO_CCX_TET10 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]


def ccx_available() -> str | None:
    return shutil.which(os.environ.get("CCX", "ccx"))


@dataclass
class FeMesh:
    nodes: np.ndarray            # (n, 3) mm
    tets: np.ndarray             # (m, 10) 0-based, CalculiX order
    surf_tris: np.ndarray        # (k, 6) 0-based quadratic boundary triangles (gmsh order: 3 corners, 3 mids)
    surf_face: np.ndarray        # (k,) index into face_ids
    face_ids: list               # B-rep face id per surface entity
    faces: list = field(default_factory=list)   # face_info of each id


def mesh_brep(shape, body: str, h: float, curvature: int = 12) -> FeMesh:
    """Quadratic tet mesh of one solid with every boundary triangle tagged by its B-rep face."""
    import gmsh
    from build123d import export_brep
    bfaces = shape.faces()
    keys = np.array([[*f.center(), f.area] for f in bfaces], float)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "part.brep")
        export_brep(shape, path)
        gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
        try:
            gmsh.model.occ.importShapes(path); gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", h); gmsh.option.setNumber("Mesh.MeshSizeMin", h / 3)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
            gmsh.option.setNumber("Mesh.ElementOrder", 2)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
            gmsh.model.mesh.generate(3)
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            idx = -np.ones(int(tags.max()) + 1, np.int64); idx[tags.astype(np.int64)] = np.arange(len(tags))
            nodes = xyz.reshape(-1, 3)
            tets = []
            for et, _, conn in zip(*gmsh.model.mesh.getElements(3)):
                if et == 11:   # 10-node tetrahedron
                    tets.append(idx[np.asarray(conn, np.int64)].reshape(-1, 10))
            tets = np.vstack(tets)[:, _GMSH_TO_CCX_TET10]
            tris, tface = [], []
            for _, stag in gmsh.model.getEntities(2):
                c = gmsh.model.occ.getCenterOfMass(2, stag); a = gmsh.model.occ.getMass(2, stag)
                d = np.linalg.norm(keys[:, :3] - c, axis=1) + np.abs(keys[:, 3] - a) / max(a, 1e-9) * 10
                fi = int(np.argmin(d))
                for et, _, conn in zip(*gmsh.model.mesh.getElements(2, stag)):
                    if et == 9:   # 6-node triangle
                        t = idx[np.asarray(conn, np.int64)].reshape(-1, 6)
                        tris.append(t); tface.append(np.full(len(t), fi, np.int32))
        finally:
            gmsh.finalize()
    ids = [face_id(body, i) for i in range(len(bfaces))]
    return FeMesh(nodes, tets, np.vstack(tris), np.concatenate(tface), ids,
                  [face_info(f, i) for f, i in zip(bfaces, ids)])


def _face_index(fm: FeMesh, fid: str) -> int:
    try:
        return fm.face_ids.index(fid)
    except ValueError:
        body, i = parse_face_id(fid)
        raise KeyError(f"{fid}: not a face of this mesh (body {fm.face_ids[0].split('/')[0]!r}, "
                       f"{len(fm.face_ids)} faces)") from None


def nodal_traction_loads(fm: FeMesh, fids, force_N) -> dict:
    """Uniform traction over the faces, total = force_N, as consistent nodal loads.
    For a 6-node triangle under constant traction the corners take 0 and each
    mid-side node a third of the triangle's share."""
    sel = np.isin(fm.surf_face, [_face_index(fm, f) for f in fids])
    tri = fm.surf_tris[sel]
    if len(tri) == 0:
        raise ValueError(f"no mesh triangles on load faces {fids}")
    p = fm.nodes
    area = 0.5 * np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1)
    F = np.asarray(force_N, float)
    loads: dict[int, np.ndarray] = {}
    w = area / area.sum() / 3.0
    for k in range(3, 6):
        for n, wi in zip(tri[:, k], w):
            loads[int(n)] = loads.get(int(n), 0) + wi * F
    return loads


def write_inp(path, fm: FeMesh, E_MPa, nu, fixed_faces, load_faces, force_N):
    fixed = np.unique(fm.surf_tris[np.isin(fm.surf_face, [_face_index(fm, f) for f in fixed_faces])])
    if len(fixed) == 0:
        raise ValueError(f"no mesh nodes on fixed faces {fixed_faces}")
    loads = nodal_traction_loads(fm, load_faces, force_N)
    with open(path, "w") as f:
        f.write("*HEADING\nagent-cad viewer run\n*NODE, NSET=NALL\n")
        for i, (x, y, z) in enumerate(fm.nodes, 1):
            f.write(f"{i},{x:.6f},{y:.6f},{z:.6f}\n")
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for i, t in enumerate(fm.tets + 1, 1):
            f.write(f"{i}," + ",".join(map(str, t[:7])) + ",\n" + ",".join(map(str, t[7:])) + "\n")
        f.write("*NSET, NSET=FIXED\n")
        for k in range(0, len(fixed), 16):
            f.write(",".join(str(n + 1) for n in fixed[k:k + 16]) + "\n")
        f.write(f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E_MPa},{nu}\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n")
        f.write("*STEP\n*STATIC\n*BOUNDARY\nFIXED,1,3\n*CLOAD\n")
        for n, v in loads.items():
            for d in range(3):
                if v[d] != 0:
                    f.write(f"{n + 1},{d + 1},{v[d]:.6e}\n")
        f.write("*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")


def read_frd(path) -> dict:
    """Nodal result blocks of a CalculiX .frd (ASCII): {'DISP': (n,3), 'STRESS': (n,6)}
    indexed by node number - 1. Handles the short (i5) and long (i10) node formats."""
    out, name, vals = {}, None, {}
    with open(path) as f:
        for line in f:
            if line.startswith("    2C"):
                name = None
            elif line.startswith(" -4"):
                name = line.split()[1]; vals = {}
            elif line.startswith(" -1") and name:
                # " -1" + node id + 12-wide fields; node field width from line length
                rest = line[3:].rstrip("\n")
                nv = 6 if name == "STRESS" else 4 if name == "DISP" else None
                if nv is None:
                    continue
                w = len(rest) - 12 * nv
                if w <= 0:
                    nv = (len(rest) - 5) // 12; w = len(rest) - 12 * nv
                node = int(rest[:w])
                vals[node] = [float(rest[w + 12 * k: w + 12 * (k + 1)]) for k in range(nv)]
            elif line.startswith(" -3") and name:
                n = max(vals) if vals else 0
                ncomp = len(next(iter(vals.values()))) if vals else 0
                arr = np.zeros((n, ncomp))
                for k, v in vals.items():
                    arr[k - 1] = v
                out[name] = arr[:, :3] if name == "DISP" else arr
                name = None
    return out


def von_mises(s):
    sxx, syy, szz, sxy, syz, szx = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + syz ** 2 + szx ** 2))


@dataclass
class CcxResult:
    mesh: FeMesh
    vm: np.ndarray       # (n,) nodal von Mises, MPa
    disp: np.ndarray     # (n, 3) mm
    inputs: dict
    workdir: str


def run(shape, body: str, material, fixed_faces, load_faces, force_N, h=2.0, workdir=None, ccx=None) -> CcxResult:
    """Mesh, solve with CalculiX and read back nodal von Mises. material: .E_MPa, .nu"""
    exe = ccx or ccx_available()
    if not exe:
        raise RuntimeError("CalculiX 'ccx' not found on PATH (apt install calculix-ccx, or set CCX=...)")
    fm = mesh_brep(shape, body, h)
    wd = workdir or tempfile.mkdtemp(prefix="ccx_")
    os.makedirs(wd, exist_ok=True)
    write_inp(os.path.join(wd, "job.inp"), fm, material.E_MPa, material.nu, fixed_faces, load_faces, force_N)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
    p = subprocess.run([exe, "-i", "job"], cwd=wd, capture_output=True, text=True, env=env)
    frd = os.path.join(wd, "job.frd")
    if p.returncode != 0 or not os.path.exists(frd) or "*ERROR" in p.stdout:
        raise RuntimeError(f"ccx failed (rc={p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-1000:]}")
    r = read_frd(frd)
    n = len(fm.nodes)
    vm = np.zeros(n); s = r["STRESS"]; vm[:len(s)] = von_mises(s)
    u = np.zeros((n, 3)); d = r["DISP"]; u[:len(d)] = d
    return CcxResult(fm, vm, u, dict(body=body, fixed_faces=list(fixed_faces), load_faces=list(load_faces),
                                     force_N=list(map(float, force_N)), h_mm=h,
                                     material=getattr(material, "name", str(material))), wd)


def fea_view(res: CcxResult) -> dict:
    """Viewer payload: linear boundary triangles (corners only) with nodal von Mises."""
    fm = res.mesh
    tri = fm.surf_tris[:, :3]
    used = np.unique(tri)
    remap = -np.ones(len(fm.nodes), np.int64); remap[used] = np.arange(len(used))
    vm = res.vm[used]
    return {"kind": "fea", "units": "mm", "field": "von_mises_MPa",
            "range": [round(float(vm.min()), 2), round(float(np.percentile(vm, 99.9)), 2), round(float(vm.max()), 2)],
            "bodies": [{"name": res.inputs["body"],
                        "positions": np.round(fm.nodes[used], 3).ravel().tolist(),
                        "node_ids": (used + 1).tolist(),       # CalculiX node numbers
                        "triangles": remap[tri].ravel().tolist(),
                        "tri_face": fm.surf_face.tolist(),
                        "values": np.round(vm, 2).tolist(),
                        "faces": fm.faces}],
            "inputs": res.inputs}
