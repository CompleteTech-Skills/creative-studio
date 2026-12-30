"""Deterministic watershed labels and grid-index stream reaches."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from terrain_drainage import d8_flow_accumulation, extract_stream_network
from terrain_hydrology_contracts import validate


def request(*, threshold=2, orders=True, width=7, height=7):
    return validate({
        'schema_version': 1,
        'kind': 'hydrology-watershed-spec',
        'grid_width': width,
        'grid_height': height,
        'pit_fill_tolerance': 0,
        'min_stream_accumulation': threshold,
        'export_strahler_order': orders,
    })


def y_network():
    """Two unequal tributaries meet, then join a third branch downstream."""
    dem = np.zeros((7, 7), dtype=float)
    receivers = np.full((7, 7, 2), -1, dtype=np.int64)
    # Default every cell to a valid boundary outlet. The directed paths below
    # override those edges to form two nested confluences.
    for z in range(1, 6):
        for x in range(1, 6):
            receivers[z, x] = (0, x)
    # Long branch and short branch meet at (3, 3); a third branch meets later.
    edges = {
        (1, 1): (2, 2), (2, 2): (3, 3),
        (1, 3): (2, 4), (2, 4): (3, 3),
        (1, 5): (2, 5), (2, 5): (3, 5), (3, 5): (4, 4),
        (3, 3): (4, 3), (4, 4): (4, 3), (4, 3): (5, 3), (5, 3): (6, 3),
    }
    for source, target in edges.items():
        receivers[source] = target
    return dem, receivers, accumulated(receivers)


def accumulated(receivers):
    """Compute exact upstream cell counts for this acyclic receiver fixture."""
    rows, cols = receivers.shape[:2]
    indegree = np.zeros((rows, cols), dtype=np.int64)
    counts = np.ones((rows, cols), dtype=np.int64)
    for z in range(rows):
        for x in range(cols):
            nz, nx = map(int, receivers[z, x])
            if nz >= 0:
                indegree[nz, nx] += 1
    queue = [(z, x) for z in range(rows) for x in range(cols) if indegree[z, x] == 0]
    cursor = 0
    while cursor < len(queue):
        z, x = queue[cursor]
        cursor += 1
        nz, nx = map(int, receivers[z, x])
        if nz >= 0:
            counts[nz, nx] += counts[z, x]
            indegree[nz, nx] -= 1
            if indegree[nz, nx] == 0:
                queue.append((nz, nx))
    return counts


class StreamNetworkTest(unittest.TestCase):
    def test_validated_request_threshold_equality_and_grid_edges(self):
        dem, receivers, counts = y_network()
        threshold = int(counts[2, 2])
        result = extract_stream_network(dem, receivers, counts, request(threshold=threshold))
        self.assertTrue(result['stream_mask'][2, 2])  # exactly at threshold
        self.assertFalse(result['stream_mask'][1, 1])
        self.assertEqual(result['stream_mask'].shape, dem.shape)
        self.assertTrue(result['covered'][1, 1])
        self.assertTrue(result['unresolved_mask'][1, 2])
        for reach in result['reaches']:
            self.assertIn('points', reach)
            self.assertGreaterEqual(len(reach['points']), 2)
            for a, b in zip(reach['points'], reach['points'][1:]):
                self.assertEqual(tuple(receivers[tuple(a)]), tuple(b))
                self.assertLessEqual(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 1)

    def test_strahler_increases_only_at_equal_order_merge(self):
        dem, receivers, counts = y_network()
        result = extract_stream_network(dem, receivers, counts, request(threshold=1))
        # The first two order-1 tributaries make order 2 at the Y; the unequal
        # order-1 side branch does not raise it again at the next merge.
        self.assertEqual(result['strahler_order'][2, 2], 1)
        self.assertEqual(result['strahler_order'][2, 4], 1)
        self.assertEqual(result['strahler_order'][3, 3], 2)
        self.assertEqual(result['strahler_order'][4, 3], 2)

    def test_strahler_can_be_omitted(self):
        dem, receivers, counts = y_network()
        result = extract_stream_network(dem, receivers, counts, request(threshold=1, orders=False))
        self.assertIsNone(result['strahler_order'])
        self.assertTrue(all('strahler_order' not in reach for reach in result['reaches']))

    def test_basin_ids_are_outlet_sorted_and_totals_cover_resolved_grid(self):
        dem = np.zeros((5, 5), dtype=float)
        receivers, counts = d8_flow_accumulation(dem)
        result = extract_stream_network(dem, receivers, counts, request(width=5, height=5, threshold=1))
        outlets = sorted(result['outlet_totals'])
        self.assertGreater(len(outlets), 1)
        self.assertEqual([result['basin_ids'][p] for p in outlets], list(range(len(outlets))))
        self.assertEqual(sum(result['outlet_totals'].values()), dem.size)
        self.assertTrue(result['covered'].all())

    def test_disconnected_drainage_is_reported_unresolved(self):
        dem = np.zeros((4, 4), dtype=float)
        receivers = np.full((4, 4, 2), -1, dtype=np.int64)
        receivers[1, 1] = (1, 2)
        receivers[1, 2] = (1, 1)  # disconnected cycle
        counts = np.zeros((4, 4), dtype=np.int64)
        counts[1, 1:3] = 1
        result = extract_stream_network(dem, receivers, counts, request(width=4, height=4, threshold=1))
        self.assertTrue(result['unresolved_mask'][1, 1:3].all())
        self.assertFalse(result['covered'][1, 1:3].any())
        self.assertEqual(result['basin_ids'][1, 1], -1)

    def test_long_reach_uses_no_recursion(self):
        rows = 1200
        dem = np.zeros((rows, 3), dtype=float)
        receivers = np.full((rows, 3, 2), -1, dtype=np.int64)
        for row in range(1, rows - 1):
            receivers[row, 1] = (row + 1, 1)
        counts = accumulated(receivers)
        result = extract_stream_network(dem, receivers, counts,
                                        request(width=3, height=rows, threshold=1))
        self.assertTrue(result['covered'].all())
        self.assertTrue(any(len(reach['points']) >= rows - 2 for reach in result['reaches']))

    def test_invalid_request_rejected_and_bad_receiver_reported(self):
        dem, receivers, counts = y_network()
        with self.assertRaises(ValueError):
            extract_stream_network(dem, receivers, counts, dict(request(), min_stream_accumulation=0))
        receivers[2, 2] = (5, 5)  # not a D8 neighbor
        result = extract_stream_network(dem, receivers, counts, request())
        self.assertTrue(result['unresolved_mask'][2, 2])


if __name__ == '__main__':
    unittest.main()
