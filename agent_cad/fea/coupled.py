"""Solid FEA (P2 tetrahedra) of structural bicycle parts with rigid test-fixture couplings.

ISO 4210 tests load a part through fixtures: a dummy fork in the head tube, an axle in the
dropouts, a dummy crank in the BB shell. Each fixture is a rigid *master*: the facets it
grips follow its six rigid motions. Fixture kinematics (pivots, rollers, free steering)
are given as the masters' allowed motions, and forces act on masters at any point in space.

    m = Model(shape, "A6061-T6", h=5)
    m.grip("rear", lambda x: ..., point)          # facets -> master at `point`
    m.solve({"case": [("bb", F, at_point)]}, motions=[{"rear": (u, w)}, ...])

`motions` spans the allowed motion of the masters: every entry is one free generalised
coordinate, a dict master -> (translation, rotation) per unit of it. A master that no
entry names is held. Stress tensors are kept, so a fatigue cycle between two load cases is
the tensor difference (stress_range).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..materials import MATERIALS
from .static import mesh_shape


def free(name, axis=None):
    """All six motions of a master (its translations and rotations are free)."""
    out = []
    for i in range(3):
        e = np.eye(3)[i]
        out += [{name: (e, np.zeros(3))}, {name: (np.zeros(3), e)}]
    return out


_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))        # skfem's P2 edge order


def _grad_p2(L, dL):
    """Gradients (nel, 10, 3) of the P2 shape functions at barycentric point L."""
    return np.stack([(4 * L[i] - 1) * dL[:, i] for i in range(4)]
                    + [4 * (L[i] * dL[:, j] + L[j] * dL[:, i]) for i, j in _EDGES], axis=1)


def _factor(K):
    try:
        import pypardiso
        from scipy.sparse import triu
        s = pypardiso.PyPardisoSolver(mtype=2)            # symmetric positive definite: upper triangle
        U = triu(K, format="csr"); U.sort_indices()
        s.factorize(U)
        return lambda b: s.solve(U, b), lambda: s.free_memory(everything=True)
    except (ImportError, OSError):
        from scipy.sparse.linalg import splu
        lu = splu(K.tocsc())
        return lu.solve, lambda: None


class Model:
    def __init__(self, shape, material="A6061-T6", h=5.0, curvature=14, mesh=None):
        self.mesh = mesh if mesh is not None else mesh_shape(shape, h, curvature, algorithm=1)
        self.mat = MATERIALS[material]
        self.bf = self.mesh.boundary_facets()
        self.fc = self.mesh.p[:, self.mesh.facets[:, self.bf]].mean(axis=1)
        self.masters = {}

    def grip(self, name, selector, point):
        sel = self.bf[selector(self.fc)]
        if len(sel) == 0:
            raise ValueError(f"grip {name}: no facets selected")
        self.masters[name] = (sel, np.asarray(point, float))
        return len(sel)

    def _bary(self):
        """Gradients of the barycentric coordinates (nel, 4, 3) and element volumes."""
        p, t = self.mesh.p, self.mesh.t
        J = (p[:, t[1:]] - p[:, t[:1]]).transpose(2, 1, 0)                             # rows: edge vectors
        inv = np.linalg.inv(J).transpose(0, 2, 1)
        return np.concatenate([-inv.sum(axis=1, keepdims=True), inv], axis=1), np.abs(np.linalg.det(J)) / 6

    def _stiffness(self):
        """P2 basis and stiffness matrix; assembled once per model with batched matrix products
        (K = lam Ga_i Gb_k + mu Ga_k Gb_i + mu d_ik Ga.Gb), ~50x faster than the form language."""
        if hasattr(self, "_K"):
            return self._K
        from scipy.sparse import coo_matrix
        from skfem import Basis, ElementTetP2, ElementVector
        ib = Basis(self.mesh, ElementVector(ElementTetP2()), intorder=1)     # dof numbering only
        E, nu = self.mat.E_MPa, self.mat.nu
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        dL, vol = self._bary()
        ed = ib.element_dofs.T.astype(np.int32)                                       # (nel, 30)
        a_, b_ = 0.5854101966249685, 0.1381966011250105                               # 4-point rule, degree 2
        pts = np.full((4, 4), b_) + np.eye(4) * (a_ - b_)
        K = None
        for i0 in range(0, len(vol), 20000):                                          # chunks bound the memory
            sl = slice(i0, i0 + 20000)
            W = np.stack([_grad_p2(L, dL[sl]) for L in pts], axis=-1) * np.sqrt(vol[sl] / 4)[:, None, None, None]
            nel = W.shape[0]
            W = W.reshape(nel, 30, 4)
            GG = (W @ W.transpose(0, 2, 1)).reshape(nel, 10, 3, 10, 3)
            Ke = lam * GG + mu * GG.transpose(0, 1, 4, 3, 2)
            tr = mu * np.einsum("eakbk->eab", GG)
            for i in range(3):
                Ke[:, :, i, :, i] += tr
            e = ed[sl]
            Kc = coo_matrix((Ke.reshape(-1), (np.repeat(e, 30, axis=1).ravel(), np.tile(e, (1, 30)).ravel())),
                            shape=(ib.N, ib.N)).tocsr()
            K = Kc if K is None else K + Kc
        self._K, self.ib = (ib, K), ib
        return self._K

    def solve(self, cases, motions):
        from scipy.sparse import coo_matrix, identity, hstack, csr_matrix
        ib, K = self._stiffness()
        N = K.shape[0]
        comp = np.empty(N, int)
        for k in range(3):
            comp[ib.nodal_dofs[k]] = k
            comp[ib.edge_dofs[k]] = k
        X = ib.doflocs
        slave = np.zeros(N, bool)
        rows, cols, vals = [], [], []
        for name, (facets, P) in self.masters.items():
            d = np.setdiff1d(ib.get_dofs(facets).all(), np.nonzero(slave)[0])
            slave[d] = True
            for j, mo in enumerate(motions):
                if name not in mo:
                    continue
                t, w = (np.asarray(v, float) for v in mo[name])
                v = (t[:, None] + np.cross(w, (X[:, d].T - P)).T)[comp[d], np.arange(len(d))]
                rows.append(d); cols.append(np.full(len(d), j)); vals.append(v)
        Fd = np.nonzero(~slave)[0]
        nm = len(motions)
        Tm = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, nm)).tocsr() \
            if vals else csr_matrix((N, nm))
        Tf = identity(N, format="csr")[:, Fd]
        T = hstack([Tf, Tm]).tocsr()
        Kr = (T.T @ K @ T).tocsr()
        del Tf
        lin, release = _factor(Kr)
        out = {}
        for cn, loads in cases.items():
            q = np.zeros(nm)
            for name, F, at in loads:
                P = self.masters[name][1]
                F = np.asarray(F, float)
                M = np.cross(np.asarray(at, float) - P, F)
                for j, mo in enumerate(motions):
                    if name in mo:
                        t, w = (np.asarray(v, float) for v in mo[name])
                        q[j] += F @ t + M @ w
            b = np.r_[np.zeros(len(Fd)), q]
            x = np.asarray(lin(b)).ravel()
            nb = max(np.linalg.norm(b), 1e-30)
            r = np.linalg.norm(Kr @ x - b) / nb
            for _ in range(8):                          # iterative refinement: sliver elements cost digits
                if r < 1e-7:
                    break
                x = x + np.asarray(lin(b - Kr @ x)).ravel()
                r = np.linalg.norm(Kr @ x - b) / nb
            if not r < 1e-6:
                raise RuntimeError(f"{cn}: linear solve residual {r:.1e} (mechanism left in the fixture?)")
            out[cn] = Case(self, T @ x, x[len(Fd):], q)
        release()                                       # the factor is the largest block (~5 GB per 1M dofs)
        return out


@dataclass
class Case:
    model: Model
    u: np.ndarray
    q: np.ndarray            # generalised coordinates (per entry of motions)
    f: np.ndarray

    @property
    def work(self):
        return float(self.q @ self.f)

    def stress(self):
        """Stress at the element corners' nodes, (6, n_nodes): xx yy zz xy yz zx, volume-averaged
        over the elements at a node after evaluation at the quadrature points nearest to it."""
        if hasattr(self, "_s"):
            return self._s
        m = self.model
        dL, vol = m._bary()
        U = self.u[m.ib.element_dofs.T].reshape(-1, 10, 3)
        E, nu = m.mat.E_MPa, m.mat.nu
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        comps = np.empty((6, len(vol), 4))
        for c in range(4):                                    # P2: the stress is linear in the element
            H = np.einsum("eai,eaj->eij", U, _grad_p2(np.eye(4)[c], dL))
            tr = lam * np.trace(H, axis1=1, axis2=2)
            for j in range(3):
                comps[j, :, c] = 2 * mu * H[:, j, j] + tr
            for j, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
                comps[3 + j, :, c] = mu * (H[:, a, b] + H[:, b, a])
        t = m.mesh.t
        n = m.mesh.p.shape[1]
        w = np.bincount(t.ravel(), np.repeat(vol[None], 4, 0).ravel(), n)
        self._s = np.array([np.bincount(t.ravel(), (c.T * vol).ravel(), n) / w for c in comps])
        return self._s


def von_mises(s):
    return np.sqrt(0.5 * ((s[0] - s[1]) ** 2 + (s[1] - s[2]) ** 2 + (s[2] - s[0]) ** 2)
                   + 3 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2))


def principal_abs(s):
    """Largest absolute principal value of the tensors s (6, n): the principal stress range
    when s is the difference of two load cases."""
    A = np.empty((s.shape[1], 3, 3))
    A[:, 0, 0], A[:, 1, 1], A[:, 2, 2] = s[0], s[1], s[2]
    A[:, 0, 1] = A[:, 1, 0] = s[3]
    A[:, 1, 2] = A[:, 2, 1] = s[4]
    A[:, 0, 2] = A[:, 2, 0] = s[5]
    return np.abs(np.linalg.eigvalsh(A)).max(axis=1)


def concave_edge_nodes(mesh, angle_deg=35.0):
    """Nodes on re-entrant surface edges (dihedral > angle): the tube-to-tube intersections
    of a welded part modelled without its weld beads. The limit is above the facet angle of a
    meshed hole (360/14 = 26 deg), so bores and holes are not taken for welds."""
    bf = mesh.boundary_facets()
    tri = mesh.facets[:, bf]
    p = mesh.p
    # outward normals from the owning element
    own = mesh.f2t[0, bf]
    cen = p[:, mesh.t[:, own]].mean(axis=1)
    a, b, c = p[:, tri[0]], p[:, tri[1]], p[:, tri[2]]
    n = np.cross((b - a).T, (c - a).T)
    n /= np.linalg.norm(n, axis=1)[:, None]
    fc = ((a + b + c) / 3).T
    n[np.einsum("ij,ij->i", n, fc - cen.T) < 0] *= -1
    edges = {}
    for i in range(tri.shape[1]):
        v = tri[:, i]
        for e in ((v[0], v[1]), (v[1], v[2]), (v[2], v[0])):
            edges.setdefault((min(e), max(e)), []).append(i)
    lim = np.cos(np.radians(angle_deg))
    nodes = set()
    for (i, j), fs in edges.items():
        if len(fs) != 2:
            continue
        f, g = fs
        if n[f] @ n[g] < lim and n[f] @ (fc[g] - fc[f]) > 0:      # neighbour lies in front: concave
            nodes.update((i, j))
    return np.array(sorted(nodes)), np.unique(tri)
