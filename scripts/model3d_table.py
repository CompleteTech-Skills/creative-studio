"""Strictly parsed, editable table assemblies built from native primitives.

Dimensions are canonical meters in the subsystem's Y-up coordinate system.
The supported description is intentionally small and never infers missing
dimensions, units, materials, or furniture features.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
import numpy as np
from model3d_primitives import primitive
from rig_errors import require
from rig_models import Geometry, Mesh, validate_geometry

_DESCRIPTION = re.compile(
    r"\s*tabletop\s+(?P<width>\d+(?:\.\d+)?)\s*(?P<u1>mm|cm|m)\s*[x×]\s*"
    r"(?P<depth>\d+(?:\.\d+)?)\s*(?P<u2>mm|cm|m)\s*[x×]\s*"
    r"(?P<thickness>\d+(?:\.\d+)?)\s*(?P<u3>mm|cm|m)\s*[,;]\s*"
    r"height\s+(?P<height>\d+(?:\.\d+)?)\s*(?P<u4>mm|cm|m)\s*[,;]\s*"
    r"leg\s+width\s+(?P<leg_width>\d+(?:\.\d+)?)\s*(?P<u5>mm|cm|m)\s*[,;]\s*"
    r"top\s+material\s+(?P<top_material>[a-z]+)\s*[,;]\s*"
    r"leg\s+material\s+(?P<leg_material>[a-z]+)\s*\.?\s*", re.IGNORECASE)
_UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001}
_MATERIALS = {
    "oak": (0.52, 0.31, 0.14, 1.0), "walnut": (0.30, 0.16, 0.09, 1.0),
    "maple": (0.78, 0.63, 0.40, 1.0), "pine": (0.68, 0.48, 0.25, 1.0),
    "steel": (0.48, 0.52, 0.56, 1.0), "aluminum": (0.72, 0.75, 0.78, 1.0),
    "plastic": (0.18, 0.28, 0.40, 1.0),
}

@dataclass(frozen=True)
class TableParameters:
    width: float
    depth: float
    thickness: float
    height: float
    leg_width: float
    top_material: str
    leg_material: str

@dataclass(frozen=True)
class Attachment:
    """A named top-of-leg attachment point in assembly coordinates (meters)."""
    id: str
    position: tuple[float, float, float]

@dataclass(frozen=True)
class TableAssembly:
    geometry: Geometry
    attachments: tuple[Attachment, ...]
    parameters: TableParameters

def _dimension(value: str, unit: str) -> float:
    result = float(value) * _UNIT_SCALE[unit.lower()]
    require(math.isfinite(result) and 1e-4 <= result <= 1e4,
            "MODEL3D_PARAMETER", "Table dimensions must be within [0.0001, 10000] meters.")
    return result

def parse_table_description(description: str) -> TableParameters:
    """Parse `tabletop W unit x D unit x T unit, height H unit, leg width L unit,
    top material NAME, leg material NAME`. Each unit is mm, cm, or m. Materials
    are oak, walnut, maple, pine, steel, aluminum, or plastic; extra language
    and omitted values are rejected.
    """
    require(isinstance(description, str), "MODEL3D_PARAMETER", "Description must be text.")
    match = _DESCRIPTION.fullmatch(description)
    require(match is not None, "MODEL3D_PARAMETER",
            "Use: tabletop W unit x D unit x T unit, height H unit, leg width L unit, top material NAME, leg material NAME.")
    values = match.groupdict()
    dimensions = [_dimension(values[key], values[unit]) for key, unit in (
        ("width", "u1"), ("depth", "u2"), ("thickness", "u3"),
        ("height", "u4"), ("leg_width", "u5"))]
    width, depth, thickness, height, leg_width = dimensions
    top_material, leg_material = values["top_material"].lower(), values["leg_material"].lower()
    require(top_material in _MATERIALS and leg_material in _MATERIALS,
            "MODEL3D_PARAMETER", "Choose oak, walnut, maple, pine, steel, aluminum, or plastic.")
    require(width > 2 * leg_width and depth > 2 * leg_width,
            "MODEL3D_PARAMETER", "Leg width must leave a positive tabletop span on both axes.")
    require(height > thickness and height - thickness >= 1e-4,
            "MODEL3D_PARAMETER", "Table height must exceed tabletop thickness by a positive amount.")
    return TableParameters(width, depth, thickness, height, leg_width, top_material, leg_material)

def _placed(source: Mesh, identifier: str, position: tuple[float, float, float], material: int) -> Mesh:
    coordinates = np.array(source.positions, dtype=np.float64, copy=True)
    coordinates += np.asarray(position, dtype=np.float64)
    attributes = {name: np.array(data, copy=True) for name, data in source.attributes.items()}
    return Mesh(identifier, coordinates, np.array(source.triangles, copy=True), material,
                attributes=attributes, name=identifier)

def build_table(description: str | TableParameters) -> TableAssembly:
    """Build a named top and four individually editable legs."""
    parameters = parse_table_description(description) if isinstance(description, str) else description
    require(isinstance(parameters, TableParameters), "MODEL3D_PARAMETER",
            "Expected a table description or validated TableParameters.")
    numeric = (parameters.width, parameters.depth, parameters.thickness, parameters.height, parameters.leg_width)
    require(all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and 1e-4 <= value <= 1e4 for value in numeric),
            "MODEL3D_PARAMETER", "Table dimensions must be finite positive meter values.")
    require(parameters.width > 2 * parameters.leg_width and parameters.depth > 2 * parameters.leg_width
            and parameters.height > parameters.thickness
            and parameters.height - parameters.thickness >= 1e-4,
            "MODEL3D_PARAMETER", "Table dimensions cannot form a stable four-leg table.")
    require(parameters.top_material in _MATERIALS and parameters.leg_material in _MATERIALS,
            "MODEL3D_PARAMETER", "Unsupported table material.")
    materials = [
        {"name": parameters.top_material,
         "pbrMetallicRoughness": {"baseColorFactor": list(_MATERIALS[parameters.top_material]),
                                  "metallicFactor": 0.0, "roughnessFactor": 0.72}},
        {"name": parameters.leg_material,
         "pbrMetallicRoughness": {"baseColorFactor": list(_MATERIALS[parameters.leg_material]),
                                  "metallicFactor": 0.65 if parameters.leg_material in ("steel", "aluminum") else 0.0,
                                  "roughnessFactor": 0.48}},
    ]
    leg_height = parameters.height - parameters.thickness
    top = primitive("box", {"width": parameters.width, "depth": parameters.depth,
                            "height": parameters.thickness}, name="table_top").mesh
    meshes = [_placed(top, "table.top", (0.0, leg_height + parameters.thickness / 2.0, 0.0), 0)]
    inset_x, inset_z = parameters.width / 2.0 - parameters.leg_width / 2.0, parameters.depth / 2.0 - parameters.leg_width / 2.0
    attachments = []
    for label, x, z in (("front_left", -inset_x, inset_z), ("front_right", inset_x, inset_z),
                        ("back_left", -inset_x, -inset_z), ("back_right", inset_x, -inset_z)):
        identifier = "table.leg." + label
        leg = primitive("box", {"width": parameters.leg_width, "depth": parameters.leg_width,
                                 "height": leg_height}, name=identifier).mesh
        meshes.append(_placed(leg, identifier, (x, leg_height / 2.0, z), 1))
        attachments.append(Attachment(label, (x, leg_height, z)))
    geometry = Geometry(meshes, materials)
    validate_geometry(geometry)
    return TableAssembly(geometry, tuple(attachments), parameters)
