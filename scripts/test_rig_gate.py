#!/usr/bin/env python3
"""Run one named release gate; inherited failures stay visible."""
import argparse
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
GROUPS={
 'schema-math': [
     'test_rig_terrain_drainage_confluence_regression.py',
     'test_rig_robotics_mjcf_sdf.py',
     'test_rig_robotics_sim_bridge_acceptance.py',
     'test_rig_vrm_humanoid.py',
     'test_rig_acoustic_raytrace.py',
     'test_rig_audio_spatial_3d.py',
     'test_rig_audio_spatial_mirror_regression.py',
     'test_rig_director_capabilities.py',
     'test_rig_continuity_capabilities.py',
     'test_rig_math.py',
     'test_rig_vfx_volume_fields.py',
     'test_rig_vfx_volumetrics_acceptance.py',
     'test_rig_godray_placement.py',
     'test_rig_contracts.py',
     'test_rig_compatibility.py',
     'test_rig_camera3d_contracts.py',
     'test_rig_camera3d_lens_forward_oracle.py',
     'test_rig_camera3d_optics.py',
     'test_rig_camera3d_vr360_acceptance.py',
     'test_rig_camera3d_shifted_orthographic_rays.py',
     'test_rig_scene3d_math.py',
     'test_rig_scene3d_track_conversion.py',
     'test_rig_physics_timing_cache.py',
     'test_rig_landmarks.py',
     'test_rig_editor3d_contracts.py',
     'test_rig_editor3d_commands.py',
     'test_rig_editor3d_outliner.py',
     'test_render3d_contracts.py',
     'test_render3d_independent.py',
     'test_animation3d_contracts.py',
     'test_animation3d_independent.py',
     'test_animation3d_poses.py',
     'test_rig_cinematics3d_contracts.py',
     'test_rig_cinematics3d_glare.py',
     'test_rig_cinematics3d_masked_grade_composite.py',
     'test_rig_pbr_library_contracts.py',
     'test_rig_wardrobe_contracts.py',
     'test_rig_wardrobe_loadout.py',
 ],
 'skinning':['test_rig_skinning.py', 'test_rig_weight_input_boundaries.py', 'test_rig_load_limits.py', 'test_rig_jpeg_work.py'],
 'animation-ik':['test_rig_constraint_circle.py', 'test_rig_controls.py', 'test_rig_ik_scale.py', 'test_rig_fold_matching_boundaries.py', 'test_rig_near_closed_matching.py', 'test_rig_tiny_chain_matching.py', 'test_rig_nested_fold.py', 'test_rig_fold_pole_precision.py', 'test_rig_fold_match_precision.py', 'test_rig_fold_world_precision.py', 'test_rig_fold_parent_frames.py', 'test_rig_fold_parent_translation.py', 'test_rig_fold_review_boundaries.py', 'test_rig_fold_asymmetric_rounding.py', 'test_rig_fold_finite_pole_range.py', 'test_rig_contact_orientation_validation.py', 'test_rig_animation.py', 'test_rig_loop_trim.py', 'test_rig_nla_evaluator.py', 'test_rig_facial_idle.py', 'test_rig_specializations.py', 'test_rig_eyelid_final_pose.py', 'test_rig_eyelid_local_pitch.py', 'test_rig_morph_authoring.py', 'test_rig_psd.py'],
 'interoperability':['test_rig_quantized_cubic_interpolation.py', 'test_rig_vrm_springbone.py', 'test_rig_interop.py', 'test_rig_import_transforms.py', 'test_rig_material_validation.py', 'test_rig_material_extension_import_roundtrip.py', 'test_rig_texture_integrity.py', 'test_rig_jpeg.py', 'test_rig_scene3d_service.py', 'test_rig_scene3d_capture.py', 'test_rig_scene3d_evaluate.py', 'test_rig_scene3d_environment.py', 'test_rig_scene3d_materials.py', 'test_rig_scene3d_catalog.py', 'test_rig_continuity_gltf_preflight.py', 'test_rig_asset_library_import.py', 'test_rig_asset_library_validation.py', 'test_rig_continuity_inspection.py', 'test_rig_continuity_rig_comparison.py', 'test_rig_continuity_landmark_distance_geometry.py'],
 'operations-archive':['test_rig_offline_bundle_gate.py', 'test_rig_studio_offline_bundle.py', 'test_rig_package_portability.py', 'test_rig_restore_errors.py', 'test_rig_directory_capability.py', 'test_rig_correction_validation.py', 'test_rig_workflow.py', 'test_rig_http.py', 'test_rig_render.py', 'test_rig_director_assets.py', 'test_rig_director_scene.py', 'test_rig_director_scene_binding.py', 'test_director_budget_native.py', 'test_director_budget_recovery.py', 'test_production_receipt_paths.py', 'test_rig_2d_bridge.py'],
 'studio-pack':['test_rig_studio_pack_measurements.py'],
}


def compatibility_files():
    return sorted(p.name for p in (ROOT/'tests').glob('test_*.py')
                  if not p.name.startswith(('test_rig_', 'test_model3d_', 'test_render3d_', 'test_animation3d_')))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('gate',choices=['compatibility',*GROUPS]);args=parser.parse_args()
    sys.path.insert(0,str(ROOT/'tests'));sys.path.insert(0,str(ROOT/'scripts'))
    files=compatibility_files() if args.gate=='compatibility' else GROUPS[args.gate]
    suite=unittest.TestSuite()
    for filename in files:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=filename))
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main())
