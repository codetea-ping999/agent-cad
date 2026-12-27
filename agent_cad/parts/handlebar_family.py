"""Size family of the drop handlebar: the widths a road bar is sold in, made on one set
of tools.

The bar is made the way parts/handlebar.py and process/tube_bending.py describe: swaged
ends, then three rotary-draw bends per side. Only the width changes across the family:
reach, drop, bend radii, diameters and walls stay, so the bend table differs only in the
feed to the first bend (L0) and the blank cut length. Everything that touches the tube
during bending (bend die, clamp pairs, pressure die, wiper, ball mandrel) and the swaging
die are then the same parts for every size; verify/family_check.py proves that on the
B-rep of each tool, not on the parameters. The swaging mandrel is made long enough for
the widest bar (TubeProcessParams.swage_mandrel_len).

The 380 and 360 bars are too short in the tops for the 110 mm clamp zone plus the swaged
taper and the butt before the shoulder bend, so their clamp zones are 100 and 80 mm. That
is a swaging stroke on the machine (where the taper starts), not a tool. The 360 (for
small riders, e.g. a 5th-percentile Japanese woman) leaves 20 mm per side beside a 40 mm
stem: room for a light or computer mount, not for clip-on bars.

Reach and drop are fixed by the tools: the hood straight L1 is already 0 at reach 80 with
R40 shoulder and hood bends, so a shorter ("compact") reach needs a smaller bend radius,
i.e. a second bend-die set (MIN_REACH below).

    for name, p in SIZES.items(): ...
"""
from dataclasses import dataclass, replace
from . import handlebar as hb
from ..process import tube_bending as tb

__all__ = ["SIZES", "REFERENCE", "PART_NO", "family_tp", "min_reach", "min_drop", "FamilyRow", "rows"]

BASE = hb.HandlebarParams()
REFERENCE = "drop420"                      # the size drawn in detail on AC-1301

# width -> (clamp zone, mass target); everything else from BASE
_SIZES = {360: (80.0, 270.0), 380: (100.0, 275.0), 400: (110.0, 280.0), 420: (110.0, 285.0), 440: (110.0, 290.0)}
SIZES = {f"drop{w}": replace(BASE, width=float(w), clamp_zone_w=cz, mass_target_g=m) for w, (cz, m) in _SIZES.items()}
PART_NO = {name: f"AC-1302-{int(p.width)}" for name, p in SIZES.items()}


def min_reach(p=BASE):
    """Shortest reach the shoulder and hood bend radii allow (hood straight L1 = 0)."""
    return p.r_shoulder + p.r_hood


def min_drop(p=BASE):
    """Shortest drop the hood and drop bend radii allow (front straight L2 = 0)."""
    return p.r_hood + p.r_drop


def family_tp(sizes=None):
    """Process parameters shared by the family: the swaging mandrel long enough for the
    widest bar (measured from its nose, so the working steps sit at the same place)."""
    sizes = sizes or SIZES
    need = 0.0
    for p in sizes.values():
        a, b, n, c, d = hb.zones(p)
        need = max(need, hb.solve(p).L0 + 40.0 - (b - 2.0))
    return replace(tb.TubeProcessParams(), swage_mandrel_len=round(need, 1))


@dataclass(frozen=True)
class FamilyRow:
    name: str
    part_no: str
    width: float
    clamp_zone: float
    L0: float                               # centre mark to the B1 tangent (the feed that differs)
    blank_cut: float
    centreline: float


def rows(sizes=None, tp=None):
    sizes = sizes or SIZES
    tp = tp or family_tp(sizes)
    out = []
    for name, p in sizes.items():
        sol = hb.solve(p)
        out.append(FamilyRow(name, PART_NO.get(name, name), p.width, p.clamp_zone_w, round(sol.L0, 3),
                             tb.blank(p, tp)["cut_length"], round(hb.centreline_length(p, sol), 2)))
    return out
