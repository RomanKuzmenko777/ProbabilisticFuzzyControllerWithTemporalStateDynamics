import json
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments import tank_play_reset_factorial as factorial


class TankPlayResetFactorialTests(unittest.TestCase):
    def test_factorial_is_exactly_s0_on_saved_confirmation_cases(self):
        cfg = factorial._load_config()
        self.assertEqual(len(cfg["cases"]), 12)
        self.assertEqual(len(factorial._roster(cfg)), 12)
        self.assertEqual(cfg["arms"], ["stationary_banks_no_reset"])
        self.assertEqual(cfg["cases"], factorial.confirmation._load_config()["cases"])
        self.assertEqual(factorial.CONTRASTS["temporal_without_reset_D0_minus_S0"],
                         ("dynamic_v1_no_reset", "stationary_banks_no_reset"))
        self.assertEqual(factorial.CONTRASTS["temporal_with_reset_D1_minus_S1"],
                         ("dynamic_v1_play_reset", "stationary_banks_play_reset"))

    def test_interaction_is_per_case_absolute_and_matches_both_identities(self):
        d1, d0, s1, s0 = 8.0, 10.0, 12.0, 15.0
        expected = (d1 - d0) - (s1 - s0)
        self.assertEqual(factorial._interaction(d1, d0, s1, s0), expected)
        self.assertEqual(expected, (d1 - s1) - (d0 - s0))
        self.assertEqual(factorial._change(2.0, 0.0), {"absolute": 2.0, "relative": None})

    def test_stationary_factory_and_no_reset_single_play_under_would_reset_guard(self):
        confirmation = factorial.confirmation
        profile = confirmation.fixed._load_profile()
        controller = confirmation._make_controller(confirmation.STATIONARY_ARM, profile)
        self.assertEqual(controller.base.mean_field.step_index, 0)
        q, old, observed_error, width = 1.0, -2.0, 1.0, 1.5
        self.assertEqual(confirmation._reset_previous_play(observed_error, old, q), (0.0, True))
        calls = []
        original = confirmation.fast.wave20_play_step

        def spy(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        with patch.object(confirmation.fast, "wave20_play_step", side_effect=spy):
            _, _, used, did_reset = confirmation._apply_play(q, old, observed_error, width, False)
        self.assertEqual((used, did_reset), (old, False))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], old)
        self.assertEqual(controller.base.mean_field.step_index, 0)

    def test_interaction_median_is_aggregated_after_per_case_differencing(self):
        # These asymmetric vectors distinguish median(I) from median(A)-median(B).
        a = [0.0] * 6 + [10.0] * 6
        b = [0.0] * 4 + [10.0] * 8
        interactions = [factorial._interaction(ai, 0.0, bi, 0.0) for ai, bi in zip(a, b)]
        self.assertEqual(statistics.median(interactions), 0.0)
        self.assertEqual(statistics.median(a) - statistics.median(b), -5.0)

    def test_run_preflight_reaches_mocked_s0_boundary_without_simulation(self):
        cfg = factorial._load_config()
        baseline, baseline_protocol = factorial._load_baseline(cfg)
        del baseline
        protocol = factorial._plan_payload(cfg)
        protocol["baseline_protocol_sha256"] = factorial._sha256(
            factorial.BASELINE_DIR / "protocol_frozen.json")
        protocol["baseline_row_keys_sha256"] = factorial._canonical_sha([
            [entry["case"]["case_id"], entry["arm"]] for entry in baseline_protocol["roster"]])
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            protocol_path = output / "protocol.json"
            protocol_path.write_text(json.dumps(protocol, sort_keys=True), encoding="utf-8")
            with patch.object(factorial, "PROTOCOL_PATH", protocol_path), \
                    patch.object(factorial, "RAW_PATH", output / "raw.jsonl"), \
                    patch.object(factorial, "REPORT_PATH", output / "report.json"), \
                    patch.object(factorial, "CSV_PATH", output / "comparison.csv"), \
                    patch.object(factorial, "PAIRED_CSV_PATH", output / "paired.csv"), \
                    patch.object(factorial, "_run_case",
                                 side_effect=RuntimeError("stop before physical simulation")) as run_case:
                with self.assertRaisesRegex(RuntimeError, "stop before physical simulation"):
                    factorial.run()
            run_case.assert_called_once()
            self.assertFalse((output / "raw.jsonl").exists())
            self.assertFalse((output / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
