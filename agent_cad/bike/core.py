"""Components with named interfaces (ports), mating by port, and the BOM.

Ideas taken from open-source CAD practice (see docs/bike.md):
  * build123d Joints / CadQuery Assembly constraints / cqparts: a part publishes the
    coordinate frames where other parts attach; an assembly connects frames, it does
    not hard-code where a part sits in space.
  * NopSCADlib / OpenSCAD Machine Design Framework: purchased parts ("vitamins") and
    made parts carry their BOM data with the model; the BOM is generated from the
    assembly, never typed by hand.

Conventions: millimetres; bicycle axes X forward, Y to the rider's right (drive side),
Z up, origin at the bottom-bracket centre. A port's Z axis is the interface axis
(e.g. the steerer axis pointing up, a hub axle pointing to +Y). Two mated ports end
up with coincident frames.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from build123d import Location, Shape, Vector


@dataclass(frozen=True)
class Port:
    loc: Location             # in the component's own frame
    kind: str                 # interface standard, e.g. "steerer_1-1/8", "axle_12x100"
    size: float = 0.0         # characteristic size (mm) checked on mating, 0 = not checked


@dataclass
class Bom:
    number: str               # drawing number (proposal) or "" for purchased parts
    name: str
    make: bool                # True = made in house, False = purchased
    material: str = ""
    process: str = ""
    standard: str = ""        # purchase specification / interface standard
    mass_g: float | None = None   # None -> volume x density
    density_g_cm3: float = 0.0


@dataclass
class Component:
    name: str
    shape: Shape
    bom: Bom
    ports: dict = field(default_factory=dict)
    color: tuple = (0.7, 0.7, 0.72)
    loc: Location = field(default_factory=Location)   # placement in the bicycle frame
    group: str = ""           # sub-assembly name in the STEP tree

    def port_world(self, name) -> Location:
        return self.loc * self.ports[name].loc

    def placed(self) -> Shape:
        return self.shape.moved(self.loc)

    def mass_g(self) -> float:
        if self.bom.mass_g is not None:
            return self.bom.mass_g
        return self.shape.volume * self.bom.density_g_cm3 / 1000.0


class MateError(ValueError):
    pass


def compatible(a: Port, b: Port, tol=0.05) -> bool:
    return a.kind == b.kind and (a.size == 0 or b.size == 0 or abs(a.size - b.size) <= tol)


def mate(child: Component, child_port: str, parent: Component, parent_port: str, offset: Location | None = None):
    """Place `child` so that its port frame coincides with the parent's port frame
    (optionally offset in the parent port's frame, e.g. a spacer stack height)."""
    a, b = child.ports[child_port], parent.ports[parent_port]
    if not compatible(a, b):
        raise MateError(f"{child.name}.{child_port} [{a.kind} {a.size}] does not fit "
                        f"{parent.name}.{parent_port} [{b.kind} {b.size}]")
    target = parent.port_world(parent_port)
    if offset is not None:
        target = target * offset
    child.loc = target * a.loc.inverse()
    return child


@dataclass
class Assembly:
    name: str
    components: list = field(default_factory=list)
    mates: list = field(default_factory=list)      # (child, port, parent, port)

    def add(self, c: Component, group: str = ""):
        if group:
            c.group = group
        if any(x.name == c.name for x in self.components):
            raise ValueError(f"duplicate component name {c.name}")
        self.components.append(c)
        return c

    def __getitem__(self, name) -> Component:
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(name)

    def mate(self, child, cport, parent, pport, offset=None):
        mate(self[child], cport, self[parent], pport, offset)
        self.mates.append((child, cport, parent, pport))

    def bom(self):
        """Grouped bill of materials: one row per (number, name) with quantity."""
        rows = {}
        for c in self.components:
            k = (c.bom.number, c.bom.name)
            r = rows.setdefault(k, {"number": c.bom.number, "name": c.bom.name, "qty": 0,
                                    "make": "内製" if c.bom.make else "購入", "material": c.bom.material,
                                    "process": c.bom.process, "standard": c.bom.standard,
                                    "group": c.group, "mass_g": 0.0})
            r["qty"] += 1
            r["mass_g"] += c.mass_g()
        out = sorted(rows.values(), key=lambda r: (r["group"], r["number"] or "~", r["name"]))
        for r in out:
            r["unit_mass_g"] = round(r["mass_g"] / r["qty"], 1)     # mean: a row can hold unlike items (cogs)
            r["mass_g"] = round(r["mass_g"], 1)
        return out

    def mass_g(self):
        return sum(c.mass_g() for c in self.components)


def bbox_center(shape: Shape) -> Vector:
    return shape.bounding_box().center()
