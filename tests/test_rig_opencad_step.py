"""Offline handoff from tessellated CAD parts to native geometry."""
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from model3d_interchange import export_mesh
from rig_import import load_character_model
from rig_models import validate_geometry
from rig_errors import RigError
from opencad_step import TessellatedPart, prepare_parts
from opencad_contracts import LIMITS, validate_contract
from rig_contracts import COORDINATES


def part(name, offset=0, scale=1):
    return TessellatedPart(name, np.array([[offset, 0, 0], [offset + scale, 0, 0],
                                           [offset, scale, scale]], dtype=float),
                           np.array([[0, 1, 2]], dtype=int))


class TessellationHandoffTests(unittest.TestCase):
    def test_conversion_records_and_export(self):
        for unit, scale in [('mm', 1000), ('m', 1)]:
            with self.subTest(unit=unit), tempfile.TemporaryDirectory() as tmp:
                inputs = [part('Bracket', 0, scale), part('Bracket', 2 * scale, scale)]
                result = prepare_parts(inputs, unit=unit, linear_deflection=0.01, angular_deflection=0.5)
                validate_geometry(result.geometry)
                self.assertEqual([m.name for m in result.geometry.meshes], ['Bracket', 'Bracket'])
                ids = [m.id for m in result.geometry.meshes]
                self.assertEqual(len(set(ids)), 2)
                self.assertEqual(ids, [m.id for m in prepare_parts(inputs, unit=unit, linear_deflection=0.01, angular_deflection=0.5).geometry.meshes])
                self.assertEqual(result.tessellation, {'deflection': 0.01, 'angular': 0.5})
                for record, mesh, lower, upper in zip(result.parts, result.geometry.meshes,
                        ([0, 0, -1], [2, 0, -1]), ([1, 1, 0], [3, 1, 0])):
                    self.assertEqual((record['id'], record['name'], record['vertices'], record['triangles']),
                                     (mesh.id, mesh.name, 3, 1))
                    np.testing.assert_allclose(record['bounds_m']['minimum'], lower)
                    np.testing.assert_allclose(record['bounds_m']['maximum'], upper)
                source = dict(path='input.step', sha256='a' * 64, bytes=10)
                artifact = dict(path='model.glb', sha256='b' * 64, bytes=10)
                receipt = dict(schema_version=1, kind='opencad-build', id='build', version='1.0.0',
                               spec=None, source=dict(format='step', file=source), dependencies=[],
                               coordinates=dict(source_basis='right-handed-z-up',
                                                unit='meter' if unit == 'm' else unit, target=COORDINATES),
                               parameters={}, tessellation=result.tessellation,
                               tools=[dict(name='synthetic', version=None)],
                               artifacts=[dict(format='glb', file=artifact)], parts=result.parts,
                               limits=LIMITS.copy())
                validate_contract(receipt)
                destination = Path(tmp) / 'out'
                export_mesh(result.geometry, destination, format='glb')
                imported = load_character_model(destination / 'model.glb').geometry
                self.assertEqual([m.name for m in imported.meshes], ['Bracket', 'Bracket'])
                for actual, expected in zip(imported.meshes, result.geometry.meshes):
                    np.testing.assert_allclose(actual.positions, expected.positions)
                    np.testing.assert_array_equal(actual.triangles, expected.triangles)

    def test_invalid_input(self):
        for bad in (0, -1, float('nan'), float('inf'), True, 1e10, Fraction(1, 10**400), 10**400):
            for key in ('linear_deflection', 'angular_deflection'):
                args = dict(unit='mm', linear_deflection=0.01, angular_deflection=0.5)
                args[key] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(RigError):
                    prepare_parts([part('A')], **args)
        for indices in ([[0, 1, 3]], [[0, -1, 2]], [[0., 1., 2.]]):
            with self.subTest(indices=indices), self.assertRaises(RigError):
                prepare_parts([TessellatedPart('A', part('A').points, indices)], unit='m', linear_deflection=1, angular_deflection=1)
        with self.assertRaises(RigError):
            prepare_parts([part('A')], unit='in', linear_deflection=1, angular_deflection=1)

    def test_rows_rejected_before_numpy_conversion(self):
        valid_points = [[0, 0, 0], [1, 0, 0], [0, 1, 1]]
        valid_faces = [[0, 1, 2]]
        malformed = [([[0] * 100000] * 100000, valid_faces),
                     (valid_points, [[0] * 100000] * 10),
                     ([[[0], 0, 0]], valid_faces),
                     (valid_points, [[0, [1], 2]]),
                     (np.zeros((3, 3, 3)), valid_faces),
                     (valid_points, np.zeros((1, 3, 1), dtype=int)),
                     (np.zeros((3, 3), dtype=object), valid_faces)]
        for points, faces in malformed:
            with self.subTest(shape=(type(points), type(faces))), patch('opencad_step.np.asarray', side_effect=AssertionError('converted too early')):
                with self.assertRaises(RigError):
                    prepare_parts([TessellatedPart('A', points, faces)], unit='m', linear_deflection=1, angular_deflection=1)

    def test_sequence_rows_are_accepted(self):
        result = prepare_parts([TessellatedPart('A', [[0, 0, 0], [1, 0, 0], [0, 1, 1]],
                                                  [(0, 1, 2)])],
                               unit='m', linear_deflection=Fraction(1, 10), angular_deflection=1)
        self.assertEqual(result.tessellation, {'deflection': 0.1, 'angular': 1.0})

    def test_cumulative_limits(self):
        for limits in ({'parts': 1}, {'vertices': 5}, {'triangles': 1}):
            with self.subTest(limits=limits), self.assertRaises(RigError):
                prepare_parts([part('A'), part('B')], unit='mm', linear_deflection=1, angular_deflection=1, limits=limits)
