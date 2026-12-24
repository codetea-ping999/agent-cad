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

__all__ = ["ERGO", "ERGO_SIZES", "ERGO_REFERENCE", "ergo", "SIZES", "REFERENCE", "PART_NO", "family_tp", "min_reach", "min_drop", "FamilyRow", "rows"]

BASE = hb.HandlebarParams()
REFERENCE = "drop420"                      # the size drawn in detail on AC-1301

# width -> (clamp zone, mass target); everything else from BASE
_SIZES = {360: (80.0, 270.0), 380: (100.0, 275.0), 400: (110.0, 280.0), 420: (110.0, 285.0), 440: (110.0, 290.0)}
SIZES = {f"drop{w}": replace(BASE, width=float(w), clamp_zone_w=cz, mass_target_g=m) for w, (cz, m) in _SIZES.items()}
PART_NO = {name: f"AC-1302-{int(p.width)}" for name, p in SIZES.items()}


# ------------------------------------------------------------------ the ergonomic bar (AC-1303)
#
# What the hand and the forearm ask for, on round tube that the same machines can bend:
#   tops    kept at the 31.8 clamp diameter as far out as the swaged taper and butt allow, so the
#           palm rests on a thick grip (36 mm with tape) and not on a 28 mm one; the taper ends the
#           same 7 mm before the shoulder bend in every width, so all widths share the outer part
#   hoods   toed in 3 deg, in line with the forearms of the design posture (posture.wrist)
#   drops   one long R74 curve under the hood, flared 4 deg and with ends falling 8 deg
#   width   centre to centre at the hoods, where the hands are fitted; the drop ends come out wider
# Walls 1.3 / butt 1.55 bring every load case to <= 85 % of the allowable (solid FEA).
ERGO_TAPER_GAP = 280.0                     # width - clamp zone


def _ergo_base():
    q = replace(BASE, width=400.0, width_at="hoods", clamp_zone_w=400.0 - ERGO_TAPER_GAP, sweep_deg=3.0, flare_deg=4.0,
                r_drop=74.0, drop_end_deg=8.0, drop_len=55.0, wall_butt=1.55, wall_grip=1.3, mass_target_g=290.0)
    return replace(q, reach=round(hb.min_reach(q), 2))


ERGO = _ergo_base()


def ergo(width=400.0, **kw):
    """The ergonomic bar at a width (c-c at the hoods)."""
    return replace(ERGO, **{**dict(width=float(width), clamp_zone_w=float(width) - ERGO_TAPER_GAP), **kw})


ERGO_REFERENCE = "ergo400"                 # the size drawn in detail on AC-1303
ERGO_SIZES = {f"ergo{w}": ergo(w, mass_target_g=m) for w, m in {360: 270.0, 380: 280.0, 400: 290.0, 420: 300.0, 440: 310.0}.items()}
PART_NO.update({name: f"AC-1303-{int(p.width)}" for name, p in ERGO_SIZES.items()})


def min_reach(p=BASE):
    """Shortest reach the shoulder and hood bend radii allow (hood straight L1 = 0)."""
    return hb.min_reach(p)


def min_drop(p=BASE):
    """Shortest drop the hood and drop bend radii allow (front straight L2 = 0)."""
    return p.r_hood + p.r_drop


def family_tp(sizes=None, **kw):
    """Process parameters shared by the family: the swaging mandrel long enough for the
    widest bar (measured from its nose, so the working steps sit at the same place)."""
    sizes = sizes or SIZES
    need = 0.0
    for p in sizes.values():
        a, b, n, c, d = hb.zones(p)
        need = max(need, hb.solve(p).L0 + 40.0 - (b - 2.0))
    return replace(tb.TubeProcessParams(), swage_mandrel_len=round(need, 1), **kw)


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


def ergo_tp():
    """The ergonomic bar's set-ups: one pressure die long enough for the R74 bend, and drop ends
    left 76 mm long so that the bend still has straight tube in it (cut off afterwards)."""
    return family_tp(ERGO_SIZES, end_allow=76.0, pd_len=130.0)
