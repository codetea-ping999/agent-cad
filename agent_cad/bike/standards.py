"""Interface standards of a road bicycle, as data (one place, referenced by every part).

Values are the published nominal dimensions of open industry standards (ISO 5775 tyre
and rim designation, BSA/ISO bottom bracket thread, integrated headset bearing seats,
thru-axle widths, flat-mount brake mounts). Purchased parts are modelled to these
interface dimensions only; their outer shape is a simplified envelope and copies no
manufacturer's product.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Wheel:
    bsd: float = 622.0            # ISO 5775 bead seat diameter (700C)
    tyre_w: float = 28.0          # nominal tyre width (28-622)
    rim_inner_w: float = 21.0     # tubeless, hooked bead walls
    rim_outer_w: float = 24.0
    rim_h: float = 26.0           # depth from bead seat to spoke bed
    spokes: int = 24

    @property
    def tyre_od(self):            # tyre outer diameter; tyre height ~ 0.95 x width on a 21c rim
        return self.bsd + 2 * 0.95 * self.tyre_w


@dataclass(frozen=True)
class Axle:
    d: float = 12.0               # thru-axle diameter
    old: float = 100.0            # over-locknut dimension = dropout inner spacing


FRONT_AXLE = Axle(12.0, 100.0)
REAR_AXLE = Axle(12.0, 142.0)


@dataclass(frozen=True)
class BottomBracket:
    name: str = "BSA 68"          # ISO 6696-style English thread, 1.37" x 24 TPI
    shell_w: float = 68.0
    thread_d: float = 34.925      # 1.375 in major diameter
    shell_id: float = 33.6        # tap drill before threading
    shell_od: float = 40.0
    spindle_d: float = 24.0
    q_factor_ref: float = 146.0   # pedal-face to pedal-face of a road crankset (reference)


@dataclass(frozen=True)
class Headset:
    upper: str = "IS42/28.6"      # integrated: 41.8 mm bearing, 45x45 deg, 1-1/8" steerer
    lower: str = "IS52/40"        # 52 mm bearing, 1.5" crown race
    upper_bearing_od: float = 41.8
    upper_bearing_id: float = 30.15
    upper_bearing_h: float = 8.0
    lower_bearing_od: float = 52.0
    lower_bearing_id: float = 40.0
    lower_bearing_h: float = 7.0
    steerer_upper_d: float = 28.6   # 1-1/8" (stem clamp)
    steerer_lower_d: float = 38.1   # 1.5" at the crown
    top_cover_h: float = 8.0      # top cover + compression ring above the head tube
    lower_stack: float = 1.0      # crown race seat below the head tube


@dataclass(frozen=True)
class Brake:
    mount: str = "flat-mount"
    rotor_front: float = 160.0
    rotor_rear: float = 140.0
    rotor_t: float = 1.8
    rotor_bcd: float = 44.0       # 6-bolt interface (ISO 4210 does not fix it; open de-facto)
    # flat mount (SRAM "2024 road frame fit specifications" and "Disc brake caliper mounting
    # specifications"): bolts 70 mm apart on the fork, 34 mm on the chainstay. (A, B) = the mount
    # face behind / above the axle, and the nearer bolt along the face from the axle.
    fm_pitch_front: float = 70.0
    fm_pitch_rear: float = 34.0
    fm_front: tuple = (11.0, 23.5)       # fork for 140/160 rotors, caliper on the front bracket
    fm_rear: tuple = (16.0, 36.5)        # chainstay, 140 rotor, caliper direct
    fm_caliper_front: tuple = (21.0, 45.0)   # the caliper itself at a 160 rotor
    fm_from_rotor: float = 12.2          # bolt line outboard of the rotor's inner face (P. Verdone, 2026)
    fm_boss_d: float = 14.0              # smallest boss under a bolt head
    fm_slot: tuple = (7.2, 8.7)          # through hole in the stay: along the mount, across (lateral setting)
    fm_stay_t: float = 25.0              # thickness clamped at the rear (10-40 in steps of 5)


@dataclass(frozen=True)
class Drivetrain:
    speeds: int = 12
    rings: tuple = (50, 34)
    cogs: tuple = (11, 12, 13, 14, 15, 16, 17, 19, 21, 24, 27, 30)
    crank_l: float = 172.5
    chainline: float = 43.5       # road, mid between the two rings
    ring_spacing: float = 7.0     # outer-to-inner ring centre (12-speed road, approx.)
    cog_pitch: float = 3.84       # cassette cog centre-to-centre (12-speed road, approx.)
    chain_pitch: float = 12.7     # 1/2 in
    roller_d: float = 7.75
    chain_inner_w: float = 2.2    # 12-speed inner width (approx.)
    chain_outer_w: float = 5.3
    freehub_len: float = 36.75
    pedal_thread: str = "9/16x20UNF"


@dataclass(frozen=True)
class SeatPost:
    d: float = 27.2
    min_insert: float = 80.0      # minimum insertion (safety mark)
    rail_d: float = 7.0           # saddle rails


@dataclass(frozen=True)
class RoadStandards:
    wheel: Wheel = Wheel()
    front_axle: Axle = FRONT_AXLE
    rear_axle: Axle = REAR_AXLE
    bb: BottomBracket = BottomBracket()
    headset: Headset = Headset()
    brake: Brake = Brake()
    drive: Drivetrain = Drivetrain()
    seatpost: SeatPost = SeatPost()
    bar_clamp_d: float = 31.8


ROAD_DISC = RoadStandards()
