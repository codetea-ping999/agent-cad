"""Second-opinion manufacturability (DFM) check with text-to-cad's open rule engine.

agent-cad's own checks (stem_verify, molding_check, diecast_check, ...) judge each part
against the rules its process module was written with. This module runs an
*independent* rule set on the same B-rep: the DFM engine of the ``cad`` package
(text-to-cad, MIT, https://github.com/earthtojake/text-to-cad), whose rules are drawn
from published design guides (Protolabs / Protolabs Network (Hubs), Xometry, Fictiv)
plus its own feasibility floors. It measures the exact geometry and returns every
finding at a face/edge ref with value, limit and source.

The rules are general practice, not JIS and not any shop's limits: treat a finding as
a review item to accept, fix or justify, never as a verdict that overrides agent-cad's
own process checks or a supplier's specification.

The ``cad`` package is an optional dependency (``pip install -r requirements-dfm.txt``);
without it ``available()`` is False and ``crosscheck`` raises ImportError.

    rep = crosscheck(shape, "cnc", label="stem_body", material="aluminum", axes=5, tools=[3, 6, 10])
    rep["status"]          # "ok" | "failed" | "not_checked"
    rep["by_rule"]         # {rule: {severity, count, worst, limit, unit, source}}
"""
from __future__ import annotations

import importlib.util

__all__ = ["available", "crosscheck", "engine_version"]

MAX_FINDINGS = 40   # per report; by_rule always counts every failure


def available() -> bool:
    return importlib.util.find_spec("cad") is not None


def engine_version() -> str | None:
    if not available():
        return None
    from importlib.metadata import version
    return version("cad")


def _worst(failures, op):
    vals = [f["value"] for f in failures if f.get("value") is not None]
    if not vals:
        return None
    return min(vals) if op == "min" else max(vals)


def crosscheck(shape, process: str, label: str | None = None, **options) -> dict:
    """Run the cad DFM check on a build123d shape and return a JSON-ready report.

    process: "cnc", "molding", "sheet" or "printing"; options are that process's
    (cnc: material, axes, tools, stock, turning; molding: pull, material, cavities; ...).
    The shape's label names the part in every ref; ``label`` sets it if given.
    """
    if not available():
        raise ImportError("the 'cad' package is not installed: pip install -r requirements-dfm.txt")
    import cad.build123d as cb

    if label:
        shape.label = label
    res = cb.dfm(shape, process=process, **options)
    rules = res.measurements.get("rules", {}) if res.measurements else {}
    sources = {s["id"]: f'{s["publisher"]}: {s["title"]}' for s in rules.get("sources", [])}

    by_rule, not_evaluated = {}, []
    for o in rules.get("outcomes", []):
        if o["status"] in ("failed", "partial"):
            fails = o.get("failures", [])
            by_rule[o["rule"]] = {
                "severity": o.get("severity"), "status": o["status"], "count": len(fails),
                "worst": _worst(fails, o.get("op")), "limit": o.get("limit"), "unit": o.get("unit"),
                "op": o.get("op"), "source": sources.get(o.get("source"), o.get("source")),
                "locations": [f.get("location") for f in fails][:8],
            }
        elif o["status"] == "not_evaluated":
            not_evaluated.append({"rule": o["rule"], "reason": o.get("reason")})

    findings, counts = [], {"error": 0, "warning": 0, "info": 0}
    for f in res.findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
        if len(findings) < MAX_FINDINGS:
            findings.append({k: getattr(f, k) for k in
                             ("severity", "code", "value", "limit", "unit", "location", "message", "hint")})

    return {
        "engine": f"cad {engine_version()} (text-to-cad DFM)",
        "rules_version": rules.get("version"),
        "rules_note": rules.get("note"),
        "process": process,
        "options": {k: v for k, v in options.items()},
        "part": getattr(shape, "label", None),
        "status": res.status,          # ok | failed | not_checked -- never treat not_checked as a pass
        "reason": res.reason,
        "summary": res.summary,
        "counts": counts,
        "by_rule": by_rule,
        "not_evaluated": not_evaluated,
        "findings": findings,
    }
