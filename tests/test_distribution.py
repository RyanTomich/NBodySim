"""Final-state marginal CDF comparisons, independent of particle identity."""

import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import common


def state(values):
    return [[float(i + 1), value, value, value, 0, 0, 0, value, value, value]
            for i, value in enumerate(values)]


class DistributionTests(unittest.TestCase):
    def test_known_distances_and_ties(self):
        for a, b, expected in (([1, 1, 2], [1, 1, 2], 0),
                               ([0, 0], [1, 1], 1),
                               ([0, 0, 1, 2], [0, 1, 1, 3], 0.25),
                               ([0], [0], 0), ([0], [1], 1)):
            with self.subTest(a=a, b=b):
                rows = common.distribution_errors(state(a), state(b))
                self.assertEqual(len(rows), 6)
                self.assertEqual([row["ks_distance"] for row in rows], [expected] * 6)

    def test_order_and_mass_do_not_weight_particle_distributions(self):
        reference = state([0, 1, 2])
        actual = list(reversed(reference))
        actual = [[row[0] * 100] + row[1:] for row in actual]
        self.assertEqual(common.distribution_summary(common.distribution_errors(actual, reference)),
                         {"position_ks_max": 0, "acceleration_ks_max": 0})

    def test_components_are_independent_and_velocity_is_unused(self):
        reference = state([0, 0])
        for field, component, column in common.DISTRIBUTION_COMPONENTS:
            actual = [row[:] for row in reference]
            actual[0][column] = 1
            actual[0][4:7] = [100, 200, 300]
            rows = common.distribution_errors(actual, reference)
            self.assertEqual([(row["component"], row["ks_distance"]) for row in rows],
                             [(name, 0.5 if name == component else 0)
                              for _, name, _ in common.DISTRIBUTION_COMPONENTS])
            summary = common.distribution_summary(rows)
            self.assertEqual(summary[field + "_ks_max"], 0.5)
            self.assertEqual(sum(summary.values()), 0.5)

    def test_matches_independent_cdf_counts(self):
        rng = random.Random(42)
        for n in (1, 2, 7, 32):
            for _ in range(20):
                a, b = [[rng.randrange(-4, 5) for _ in range(n)] for _ in range(2)]
                expected = max(abs(sum(x <= v for x in a) - sum(x <= v for x in b))
                               for v in set(a + b)) / n
                self.assertEqual(common.distribution_errors(state(a), state(b))[0]["ks_distance"], expected)
                self.assertEqual(common.distribution_errors(state(b), state(a))[0]["ks_distance"], expected)

    def test_rejects_empty_mismatched_malformed_and_nonfinite_states(self):
        for a, b in (([], []), (state([1]), state([1, 2])),
                     ([[1, 2]], state([1])), (state([math.nan]), state([1])),
                     (state([math.inf]), state([1])), ([[0] + [0] * 9], state([1]))):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                common.distribution_errors(a, b)


if __name__ == "__main__":
    unittest.main()
