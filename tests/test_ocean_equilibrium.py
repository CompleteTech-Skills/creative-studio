import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ocean_buoyancy import hydrostatics
import ocean_equilibrium
from ocean_equilibrium import solve_equilibrium


def square_frustum(origin=(0.0, 0.0, 0.0), height=2.0,
                   bottom_side=2.0, top_side=2.0):
    """Closed square hull with canonical Y up and XZ cross-sections."""
    ox, oy, oz = origin
    vertices = []
    for y, side in ((oy, bottom_side), (oy + height, top_side)):
        half = side / 2
        vertices.extend((ox + x, y, oz + z) for x, z in
                        ((-half, -half), (half, -half),
                         (half, half), (-half, half)))
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((i, j, 4 + j), (i, 4 + j, 4 + i)))
    return vertices, faces


class OceanEquilibriumTests(unittest.TestCase):
    def check_balance(self, vertices, faces, mass, density, center, expected_draft,
                      gravity=9.81):
        result = solve_equilibrium(vertices, faces, mass, density, center,
                                   gravity=gravity)
        self.assertLess(abs(result.draft - expected_draft) / expected_draft, 0.01)

        # Independently rotate canonical Y-up coordinates into hydrostatics' Z-up
        # frame with the proper rotation (x, y, z) -> (x, -z, y).
        rotated_vertices = [(x, -z, y) for x, y, z in vertices]
        rotated_center = (center[0], -center[2], center[1])
        bottom = min(v[1] for v in vertices)
        water_level = bottom + result.draft
        displaced = hydrostatics(rotated_vertices, faces, water_level, density,
                                 rotated_center, gravity=gravity)
        weight = mass * gravity
        residual = weight - displaced.force[2]
        self.assertAlmostEqual(result.force_residual, residual, delta=max(weight, 1) * 1e-9)
        self.assertLess(abs(residual), max(weight, 1) * 1e-8)
        for actual, expected in zip(result.center_of_buoyancy,
                                    (displaced.center_of_buoyancy[0],
                                     displaced.center_of_buoyancy[2],
                                     -displaced.center_of_buoyancy[1])):
            self.assertAlmostEqual(actual, expected, places=8)
        return result

    def test_rectangular_hull_and_translated_off_center_mass(self):
        vertices, faces = square_frustum(origin=(10.0, 7.0, -4.0), height=3.0)
        density, gravity, draft = 1000.0, 10.0, 1.2
        mass = density * 4.0 * draft
        # An offset center of mass must not change the statically solved draft.
        center = (10.3, 8.1, -3.8)
        result = self.check_balance(vertices, faces, mass, density, center, draft,
                                    gravity)
        self.assertAlmostEqual(result.draft, draft, places=7)

    def test_tapered_hull_known_equilibrium(self):
        vertices, faces = square_frustum(height=2.0, bottom_side=2.0, top_side=1.0)
        density, gravity, draft = 850.0, 9.81, 1.0
        # Integrate (2 - y/2)^2 from y=0 to y=1.
        mass = density * (4 - 1 + 1 / 12)
        center = (0.12, 0.9, -0.08)
        result = self.check_balance(vertices, faces, mass, density, center, draft,
                                    gravity)
        self.assertAlmostEqual(result.draft, 1.0, places=7)

    def test_unresolved_force_precision_is_reported(self):
        vertices, faces = square_frustum(height=2.0)

        def unresolved_hydrostatics(vertices, faces, water_level, density, center, gravity):
            force = 2000.0 if water_level >= 2.0 else 500.0
            return SimpleNamespace(force=(0.0, 0.0, force),
                                   center_of_buoyancy=(0.0, 0.0, 0.0))

        with patch.object(ocean_equilibrium, 'hydrostatics', unresolved_hydrostatics):
            with self.assertRaisesRegex(ValueError, 'precision unresolved'):
                solve_equilibrium(vertices, faces, 100.0, 1000.0, (0, 1, 0))

    def test_impossible_load_and_invalid_hull_are_reported(self):
        vertices, faces = square_frustum(height=2.0)
        with self.assertRaisesRegex(ValueError, 'mass|load|displace|equilibrium'):
            solve_equilibrium(vertices, faces, 9000.0, 1000.0, (0, 1, 0))
        with self.assertRaisesRegex(ValueError, 'hull|mesh|closed|valid'):
            solve_equilibrium(vertices, faces[:-1], 100.0, 1000.0, (0, 1, 0))


if __name__ == '__main__':
    unittest.main()
