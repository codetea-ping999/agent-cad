"""Rigid-fixture solid FEA (fea/coupled.py) against closed-form beam and torsion results."""
import math
import numpy as np
import pytest
from agent_cad.fea.coupled import Model, free, von_mises, concave_edge_nodes
from agent_cad.materials import MATERIALS


@pytest.fixture(scope="module")
def tube():
    from build123d import Cylinder, Align
    C3 = (Align.CENTER, Align.CENTER, Align.MIN)
    m = Model(Cylinder(15, 300, align=C3) - Cylinder(13, 300, align=C3), "A6061-T6", h=6, curvature=30)
    m.grip("root", lambda x: x[2] < 0.01, (0, 0, 0))
    m.grip("tip", lambda x: x[2] > 299.99, (0, 0, 300.0))
    return m


def test_cantilever_and_torsion(tube):
    E, nu = MATERIALS["A6061-T6"].E_MPa, MATERIALS["A6061-T6"].nu
    I = math.pi / 4 * (15 ** 4 - 13 ** 4)
    c = tube.solve({"b": [("tip", (100.0, 0, 0), (0, 0, 300.0))],
                    # a force 100 mm off the axis: the same bending plus torque
                    "t": [("tip", (100.0, 0, 0), (0, 100.0, 300.0))]}, free("tip"))
    d = 100 * 300 ** 3 / (3 * E * I)
    shear = 100 * 300 * 2 * (1 + nu) * 2 / (E * math.pi * (15 ** 2 - 13 ** 2))      # thin tube, factor 1/2
    assert c["b"].q[0] == pytest.approx(d + shear, rel=0.02)
    assert abs(c["t"].q[5]) == pytest.approx(100 * 100 * 300 / (E / (2 * (1 + nu)) * 2 * I), rel=0.02)
    # bending stress at mid length
    p = tube.mesh.p
    s = c["b"].stress()
    i = np.argmin(np.linalg.norm(p - np.array([[15.0], [0], [150.0]]), axis=0))
    assert s[2, i] == pytest.approx(-100 * (300 - p[2, i]) * p[0, i] / I, rel=0.06) or \
        abs(s[2, i]) == pytest.approx(100 * (300 - p[2, i]) * p[0, i] / I, rel=0.06)


def test_concave_edges_found():
    from build123d import Box, Pos
    m = Model(Box(40, 40, 10) + Pos(0, 0, 10) * Box(10, 40, 10), h=8)
    e, _ = concave_edge_nodes(m.mesh)
    p = m.mesh.p[:, e]
    assert len(e) and np.allclose(p[2], 5.0) and np.allclose(np.abs(p[0]), 5.0)
