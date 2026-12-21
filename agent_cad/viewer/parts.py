"""Parts the viewer can build by name, with parameters as a plain dict."""
from __future__ import annotations

from dataclasses import fields


def _params(cls, params: dict | None):
    params = dict(params or {})
    names = {f.name for f in fields(cls)}
    bad = sorted(set(params) - names)
    if bad:
        raise ValueError(f"unknown {cls.__name__} parameters {bad}; valid: {sorted(names)}")
    return cls(**params)


def build_part(part: str, params: dict | None = None) -> tuple[dict, str]:
    """{body name: build123d solid}, material name."""
    if part == "stem":
        from ..parts import stem
        p = _params(stem.StemParams, params)
        body, faceplate = stem.build(p)
        return {"body": body, "faceplate": faceplate}, p.material
    if part == "bracket":
        from ..parts import bracket
        p = _params(bracket.BracketParams, params)
        _, machined = bracket.build(p)
        return {"bracket": machined}, p.material
    if part == "housing":
        from ..parts import housing
        p = _params(housing.HousingParams, params)
        return {"housing": housing.build(p)}, p.material
    if part == "test_beam":   # 100 x 10 x 10 mm cantilever, for checks against beam theory
        from build123d import Box, Align
        return {"beam": Box(100, 10, 10, align=(Align.MIN, Align.CENTER, Align.CENTER))}, "A6061-T6"
    raise ValueError(f"unknown part {part!r}; one of stem, bracket, housing, test_beam")


PARTS = ("stem", "bracket", "housing", "test_beam")
