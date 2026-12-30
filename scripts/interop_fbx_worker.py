"""Fixed Blender worker for converting one staged FBX file to GLB.

The command line contains paths and a numeric vertex budget only. It never
accepts Python expressions or Blender operator settings from the caller.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import bpy


def _arguments() -> dict[str, str]:
    args = sys.argv[sys.argv.index("--") + 1:]
    if len(args) != 8:
        raise ValueError("Expected --input, --output, --report and --max-vertices options.")
    options = dict(zip(args[::2], args[1::2]))
    if set(options) != {"--input", "--output", "--report", "--max-vertices"}:
        raise ValueError("Unknown or missing worker option.")
    return {key[2:]: value for key, value in options.items()}


def _report(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    args = _arguments()
    source = Path(args["input"]).resolve(strict=True)
    output = Path(args["output"]).resolve()
    report_path = Path(args["report"]).resolve()
    budget = int(args["max-vertices"])
    if source.suffix.lower() != ".fbx" or not source.is_file():
        raise ValueError("Worker input must be a staged FBX file.")
    if output.exists() or report_path.exists() or output.parent != report_path.parent:
        raise ValueError("Worker output paths must be fresh files in one private directory.")
    if bpy.app.autoexec_fail or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise RuntimeError("Blender auto-execution must be disabled.")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(source), use_anim=True)
    if any(image.source == "FILE" and not image.packed_file for image in bpy.data.images):
        raise ValueError("External texture references are not allowed.")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    vertex_count = sum(len(obj.data.vertices) for obj in meshes)
    # The API independently checks this reported count before publication. The
    # worker also has a hard ceiling so malformed or forged jobs stay bounded.
    if budget < 1 or vertex_count > budget:
        raise ValueError("Imported FBX exceeds the admitted vertex budget.")

    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    actions = list(bpy.data.actions)
    material_count = len(bpy.data.materials)
    shape_key_count = sum(
        max(0, len(obj.data.shape_keys.key_blocks) - 1)
        for obj in meshes if obj.data.shape_keys is not None
    )
    bpy.ops.export_scene.gltf(
        filepath=str(output), export_format="GLB", export_yup=True,
        export_skins=True, export_animations=True, export_morph=True,
        export_morph_animation=True, export_extras=True,
    )
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Blender did not produce a GLB file.")
    _report(report_path, {
        "vertex_count": vertex_count,
        "observed": {
            "mesh_count": len(meshes),
            "armature_count": len(armatures),
            "bone_count": sum(len(arm.data.bones) for arm in armatures),
            "action_count": len(actions),
            "material_count": material_count,
            "shape_key_count": shape_key_count,
            "blender_version": bpy.app.version_string,
            "glb_written": True,
        },
        "unverified": ["animation_fidelity", "material_fidelity", "texture_fidelity", "skin_fidelity"],
    })


if __name__ == "__main__":
    main()
