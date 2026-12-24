"""Skeleton (master geometry) of the bicycle: the single source of every hard point.

Top-down / skeletal modelling (Autodesk Inventor skeletal modelling, RattleCAD and
BikeCAD's geometry-first approach): the frame designer fixes fit and handling numbers;
everything else -- tube end points, axle positions, the steering axis, saddle and bar
positions -- is solved here and every part reads it from here. Changing a size means
changing this one object.

Inputs follow modern frame-geometry practice: stack and reach fix the head-tube top
relative to the bottom bracket; head and seat angles, chainstay length, BB drop, fork
offset and axle-to-crown fix the rest. Head-tube length is derived (and checked).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from build123d import Location, Plane, Vector
from .standards import RoadStandards, ROAD_DISC


@dataclass(frozen=True)
class FrameGeometry:
    stack: float = 555.0
    reach: float = 383.0
    head_angle: float = 73.0          # deg from horizontal
    seat_angle: float = 73.5
    chainstay: float = 410.0          # BB centre to rear axle
    bb_drop: float = 70.0             # axle line above BB centre
    fork_offset: float = 45.0         # rake
    fork_a2c: float = 370.0           # axle to crown-race seat, along the steering axis
    seat_tube_c_top: float = 520.0    # BB centre to seat tube top (seat-clamp top), along the seat tube
    top_tube_drop: float = 40.0       # top tube's head end above its seat end (sloping, measured at axes)
    tt_head_offset: float = 28.0      # top tube axis meets the head axis this far below the head tube top
    dt_head_offset: float = 47.0      # down tube axis meets the head axis this far above the head tube bottom
    # rider fit (cockpit)
    saddle_height: float = 725.0      # BB centre to saddle top, along the seat tube
    spacer_stack: float = 10.0        # headset spacers under the stem
    stem_length: float = 90.0
    stem_angle: float = 6.0           # stem rise (deg vs. perpendicular to the steerer); -6 when flipped
    stem_flip: bool = True            # mount the stem rise downward (-6 deg), the usual road position


@dataclass
class Skeleton:
    g: FrameGeometry
    std: RoadStandards
    u: Vector                 # steering axis, unit, pointing up
    n: Vector                 # perpendicular to u in the XZ plane, pointing forward
    s: Vector                 # seat-tube axis, unit, pointing up
    head_top: Vector
    head_bottom: Vector
    head_tube_len: float
    crown: Vector             # crown-race seat on the steering axis
    front_axle: Vector
    rear_axle: Vector
    seat_top: Vector
    tt_head: Vector
    tt_seat: Vector
    dt_head: Vector
    saddle_top: Vector
    steerer_top_d: float      # stem bottom along u from head top (headset cover + spacers)

    # ---- frames (ports) ------------------------------------------------------------
    @staticmethod
    def _axis_y(p: Vector) -> Location:
        """Frame at p with Z along +Y (an axle or the BB spindle axis), X forward."""
        return Location(Plane(origin=p, x_dir=(1, 0, 0), z_dir=(0, 1, 0)))

    def steer_frame(self, along: float = 0.0) -> Location:
        """Frame on the steering axis, `along` mm above the head-tube top; Z = u, X = n."""
        return Location(Plane(origin=self.head_top + self.u * along, x_dir=self.n, z_dir=self.u))

    @property
    def bb(self) -> Location:
        return self._axis_y(Vector(0, 0, 0))

    @property
    def front_axle_frame(self) -> Location:
        return self._axis_y(self.front_axle)

    @property
    def rear_axle_frame(self) -> Location:
        return self._axis_y(self.rear_axle)

    # ---- derived handling / fit numbers -------------------------------------------
    @property
    def wheel_r(self):
        return self.std.wheel.tyre_od / 2

    @property
    def trail(self):
        a = math.radians(self.g.head_angle)
        return (self.wheel_r * math.cos(a) - self.g.fork_offset) / math.sin(a)

    @property
    def wheelbase(self):
        return self.front_axle.X - self.rear_axle.X

    @property
    def front_center(self):
        return math.hypot(self.front_axle.X, self.front_axle.Z)

    @property
    def effective_top_tube(self):
        return self.g.reach + self.g.stack / math.tan(math.radians(self.g.seat_angle))

    def toe_overlap(self, toe_ahead=95.0):
        """Overlap (mm, > 0 = toe can touch the tyre with the bar turned) between the
        circle the shoe's toe sweeps (crank + toe ahead of the pedal axle) and the
        front tyre, in side view -- BikeCAD's toe-overlap check."""
        r_toe = self.std.drive.crank_l + toe_ahead
        return r_toe + self.wheel_r - self.front_center

    def report(self):
        return {"head_tube_len": round(self.head_tube_len, 1), "trail": round(self.trail, 1),
                "wheelbase": round(self.wheelbase, 1), "front_center": round(self.front_center, 1),
                "effective_top_tube": round(self.effective_top_tube, 1),
                "toe_overlap": round(self.toe_overlap(), 1), "inputs": asdict(self.g)}


def solve(g: FrameGeometry = FrameGeometry(), std: RoadStandards = ROAD_DISC) -> Skeleton:
    ha, sa = math.radians(g.head_angle), math.radians(g.seat_angle)
    u = Vector(-math.cos(ha), 0, math.sin(ha))
    n = Vector(math.sin(ha), 0, math.cos(ha))
    s = Vector(-math.cos(sa), 0, math.sin(sa))
    head_top = Vector(g.reach, 0, g.stack)
    ls = std.headset.lower_stack
    # front axle height = bb_drop fixes the head-tube length
    L = (g.stack - g.bb_drop + g.fork_offset * math.cos(ha)) / math.sin(ha) - ls - g.fork_a2c
    if L < 90:
        raise ValueError(f"head tube {L:.1f} mm too short for these stack / fork numbers")
    head_bottom = head_top - u * L
    crown = head_bottom - u * ls
    front_axle = crown - u * g.fork_a2c + n * g.fork_offset
    rear_axle = Vector(-math.sqrt(g.chainstay ** 2 - g.bb_drop ** 2), 0, g.bb_drop)
    seat_top = s * g.seat_tube_c_top
    tt_head = head_top - u * g.tt_head_offset
    # top-tube seat end: on the seat tube, top_tube_drop below the head end
    z_seat = tt_head.Z - g.top_tube_drop
    tt_seat = s * (z_seat / s.Z)
    dt_head = head_bottom + u * g.dt_head_offset
    saddle_top = s * g.saddle_height
    steerer_top_d = std.headset.top_cover_h + g.spacer_stack
    return Skeleton(g, std, u, n, s, head_top, head_bottom, L, crown, front_axle, rear_axle, seat_top,
                    tt_head, tt_seat, dt_head, saddle_top, steerer_top_d)
