"""Validate and attach the data-only VRM 1.0 MToon material extension.

The caller is responsible for document-level extension declarations and export.
Only the scalar and color controls supported here are accepted.
"""

import copy
import math


_EXTENSION = "VRMC_materials_mtoon"
_COLORS = frozenset({"shadeColorFactor", "matcapFactor", "parametricRimColorFactor",
                     "outlineColorFactor"})
_RANGES = {"shadingShiftFactor": (None, None), "shadingToonyFactor": (0, 1),
           "giEqualizationFactor": (0, 1), "outlineWidthFactor": (0, None)}
_MODES = frozenset({"none", "worldCoordinates", "screenCoordinates"})


def _number(value, name, lower, upper):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (lower is not None and value < lower) or (upper is not None and value > upper):
        raise ValueError(f"{name} is outside its allowed range")


def serialize_mtoon_material(material, controls):
    """Return a deep-copied glTF material with validated MToon controls attached.

    Controls use VRM 1.0 JSON field names. Omitted fields use the consuming
    implementation's VRM defaults. An existing MToon extension is replaced;
    other material properties and extensions are preserved.
    """
    if not isinstance(material, dict) or not isinstance(controls, dict):
        raise ValueError("material and controls must be objects")
    if "extensions" in material and not isinstance(material["extensions"], dict):
        raise ValueError("material extensions must be an object")
    for name, value in controls.items():
        if name in _COLORS:
            if not isinstance(value, list) or len(value) != 3:
                raise ValueError(f"{name} must be an RGB array")
            for component in value:
                _number(component, name, 0, 1)
        elif name in _RANGES:
            _number(value, name, *_RANGES[name])
        elif name == "outlineWidthMode":
            if not isinstance(value, str) or value not in _MODES:
                raise ValueError("invalid outlineWidthMode")
        else:
            raise ValueError(f"unsupported MToon control: {name}")
    result = copy.deepcopy(material)
    result.setdefault("extensions", {})[_EXTENSION] = {"specVersion": "1.0", **copy.deepcopy(controls)}
    return result
