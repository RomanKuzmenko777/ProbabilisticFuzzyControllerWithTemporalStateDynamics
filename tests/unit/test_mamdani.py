import math
import unittest

from src.fuzzy.mamdani import mamdani_output


def spec(kind, *parameters):
    return {"kind": kind, "parameters": list(parameters)}


def run(confidences, terms, grid, implication="min", aggregation="max", defuzz="centroid"):
    return mamdani_output(
        confidences, terms, grid,
        implication_operator=implication,
        aggregation_operator=aggregation,
        defuzzification=defuzz,
    )


class MamdaniOutputTests(unittest.TestCase):
    def test_symmetric_triangle_centroid_and_area(self):
        grid = [i / 100 for i in range(-200, 201)]
        result = run({"triangle": 1}, [("triangle", spec("trimf", -2, 0, 2))], grid)
        self.assertAlmostEqual(result.crisp_value, 0, places=14)
        self.assertAlmostEqual(result.area, 2, places=14)

    def test_asymmetric_sampled_profile_has_manual_trapezoid_centroid(self):
        # trimf [0,1,3] samples to [0,1,0.5] at [0,1,2]. Composite
        # trapezoids for mu and x*mu give area=5/4 and moment=3/2.
        result = run({"asym": 1}, [("asym", spec("trimf", 0, 1, 3))], [0, 1, 2])
        self.assertAlmostEqual(result.area, 1.25)
        self.assertAlmostEqual(result.crisp_value, 6 / 5)

    def test_shoulder_breakpoints_and_inclusive_grid_endpoints(self):
        result = run({"shoulder": 1}, [("shoulder", spec("trapmf", 0, 0, 1, 2))], [0, 1, 2, 3])
        self.assertEqual(result.grid, (0.0, 1.0, 2.0, 3.0))
        self.assertEqual(result.aggregated_membership, (1.0, 1.0, 0.0, 0.0))

    def test_min_clipping_and_product_scaling_differ(self):
        terms = [("t", spec("trimf", 0, 1, 2))]
        clipped = run({"t": 0.5}, terms, [0, .5, 1, 1.5, 2], "min")
        scaled = run({"t": 0.5}, terms, [0, .5, 1, 1.5, 2], "product")
        self.assertNotEqual(clipped.aggregated_membership, scaled.aggregated_membership)
        self.assertEqual(clipped.aggregated_membership, (0.0, 0.5, 0.5, 0.5, 0.0))
        self.assertEqual(scaled.aggregated_membership, (0.0, 0.25, 0.5, 0.25, 0.0))

    def test_max_aggregation_of_multiple_terms(self):
        result = run({"a": .6, "b": .8}, [
            ("a", spec("trimf", 0, 1, 2)), ("b", spec("trimf", 1, 2, 3)),
        ], [0, 1, 2, 3])
        self.assertEqual(result.aggregated_membership, (0, .6, .8, 0))

    def test_zero_area_rejected(self):
        with self.assertRaisesRegex(ValueError, "zero.*area"):
            run({"t": 0}, [("t", spec("trimf", 0, 1, 2))], [0, 1, 2])

    def test_grid_refinement_determinism_and_immutable_diagnostics(self):
        terms = [("t", spec("trimf", -1, 0, 1))]
        coarse = run({"t": .7}, terms, [-1, 0, 1])
        fine = run({"t": .7}, terms, [i / 100 for i in range(-100, 101)])
        self.assertEqual(coarse.crisp_value, 0)
        self.assertAlmostEqual(fine.crisp_value, 0, places=14)
        self.assertEqual(fine, run({"t": .7}, terms, [i / 100 for i in range(-100, 101)]))
        self.assertIsInstance(fine.aggregated_membership, tuple)

    def test_large_offset_narrow_grid_centroid_is_finite_and_stable(self):
        left = 1e308
        right = 1.0000000000000002e308
        result = run({"flat": 1}, [("flat", spec("trapmf", left, left, right, right))],
                     [left, right])
        self.assertTrue(math.isfinite(result.crisp_value))
        self.assertEqual(result.crisp_value, left + (right - left) / 2)

    def test_wide_symmetric_grid_uses_scaled_spatial_fallback(self):
        edge = 1e308
        result = run({"flat": 1}, [("flat", spec("trapmf", -edge, -edge, edge, edge))],
                     [-edge, edge])
        self.assertEqual(result.crisp_value, 0.0)

    def test_overflowing_total_span_with_finite_adjacent_steps(self):
        edge = 1e308
        result = run({"flat": 1}, [("flat", spec("trapmf", -edge, -edge, edge, edge))],
                     [-edge, 0.0, edge])
        self.assertEqual(result.crisp_value, 0.0)

    def test_min_and_product_can_change_two_term_centroid(self):
        terms = [("left", spec("trimf", 0, 1, 3)),
                 ("right", spec("trimf", 1, 2, 4))]
        grid = [i / 100 for i in range(401)]
        clipped = run({"left": .6, "right": .8}, terms, grid, "min")
        scaled = run({"left": .6, "right": .8}, terms, grid, "product")
        self.assertNotAlmostEqual(clipped.crisp_value, scaled.crisp_value, places=4)
        self.assertAlmostEqual(clipped.crisp_value, 1.8901960784313725, places=12)
        self.assertAlmostEqual(scaled.crisp_value, 1.9195200312565743, places=12)

    def test_operator_method_and_membership_configuration_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "implication_operator"):
            mamdani_output({"t": 1}, [("t", spec("trimf", 0, 1, 2))], [0, 1],
                           implication_operator=None, aggregation_operator="max", defuzzification="centroid")
        with self.assertRaisesRegex(ValueError, "aggregation_operator"):
            run({"t": 1}, [("t", spec("trimf", 0, 1, 2))], [0, 1, 2], aggregation="sum")
        with self.assertRaisesRegex(ValueError, "defuzzification"):
            run({"t": 1}, [("t", spec("trimf", 0, 1, 2))], [0, 1, 2], defuzz="bisector")
        for malformed in ({}, {"kind": "trimf", "parameters": [0, 1]},
                          {"kind": "unknown", "parameters": [0, 1, 2]}, None):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                run({"t": 1}, [("t", malformed)], [0, 1, 2])

    def test_exact_confidence_terms_required(self):
        terms = [("t", spec("trimf", 0, 1, 2))]
        for confidences in ({}, {"t": 1, "extra": 0}, {"t": True}, {"t": "1"},
                            {"t": -0.1}, {"t": 1.1}, {"t": float("nan")}, {"t": 10**400}):
            with self.subTest(confidences=confidences), self.assertRaises(ValueError):
                run(confidences, terms, [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "confidence keys must be strings"):
            run({"t": 1, 1: 0}, terms, [0, 1, 2])

    def test_invalid_grids_and_unordered_inputs_rejected(self):
        terms = [("t", spec("trimf", 0, 1, 2))]
        for grid in ([], [1], [0, 0], [0, 2, 1], [0, float("inf")], [False, 1], {0, 1}):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                run({"t": 1}, terms, grid)
        for bad_terms in (set(), frozenset(), "t"):
            with self.subTest(bad_terms=bad_terms), self.assertRaises(ValueError):
                run({"t": 1}, bad_terms, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
