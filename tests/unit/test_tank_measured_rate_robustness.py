import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.experiments import tank_measured_rate_robustness as study


class MeasuredRateEstimatorTests(unittest.TestCase):
    def test_delayed_channel_has_no_early_delivery_and_first_maturity_is_tick_six(self):
        channel = study.CausalDelayedMeasurementChannel(2)
        estimator = study.FiveSampleRateEstimator()
        mature_ticks = []
        for tick in range(8):
            channel.enqueue(tick, tick * 0.1, 0.2 + 0.03 * tick, tick)
            delivered = channel.release(tick)
            if tick < 2:
                self.assertEqual(delivered, [])
            for sample in delivered:
                estimator.receive(sample["sample_id"], sample["timestamp_seconds"],
                                  sample["measured_level"])
            estimate = estimator.estimate()
            if estimate["mature"]:
                mature_ticks.append(tick)
                self.assertEqual(estimate["sample_ids"], list(range(tick - 6, tick - 1)))
                self.assertAlmostEqual(estimate["velocity"], 0.3, places=12)
        self.assertEqual(mature_ticks, [6, 7])

    def test_estimator_api_accepts_only_delivered_measurement_fields(self):
        import inspect
        self.assertEqual(list(inspect.signature(study.FiveSampleRateEstimator.receive).parameters),
                         ["self", "sample_id", "timestamp_seconds", "measured_level"])
        estimator = study.FiveSampleRateEstimator()
        for i in range(5):
            estimator.receive(i, i * 0.1, 0.4 - 0.02 * i)
        self.assertAlmostEqual(estimator.estimate()["velocity"], -0.2, places=12)

    def test_raw_level_sensor_sign_and_driver_preserve_error(self):
        self.assertAlmostEqual(study._raw_noisy_level(0.5, 0.01, -0.02), 0.51)
        original = (0.25, -0.4, 0.4)
        self.assertEqual(study._driver_observation(original, -0.3), (0.25, 0.3, -0.3))

    def test_trace_roster_is_unique_and_includes_validation_inputs(self):
        self.assertEqual(len(study.TRACE_NAMES), len(set(study.TRACE_NAMES)))
        required = {"state_before", "observation", "driver_observation", "measurement_raw_level",
                    "sensor_noise", "sensor_outlier", "true_v_pre_step", "rate_estimate_raw",
                    "reset_applied", "dynamic_step_index", "stationary_residuals"}
        self.assertTrue(required.issubset(set(study.TRACE_NAMES)))
        tree = ast.parse(Path(study.__file__).read_text(encoding="utf-8"))
        value_keys = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "values"
                            for target in node.targets)
                    and isinstance(node.value, ast.Dict)):
                value_keys.update(key.value for key in node.value.keys
                                  if isinstance(key, ast.Constant) and isinstance(key.value, str))
        self.assertEqual(value_keys, set(study.TRACE_NAMES))

    def test_reset_is_strict_and_one_play_update_is_called_once(self):
        self.assertEqual(study._reset_previous_play(0.0, -2.0, 1.0), (-2.0, False))
        self.assertEqual(study._reset_previous_play(1.0, -2.0, 0.0), (0.0, True))
        self.assertEqual(study._reset_previous_play(1.0, -2.0, -0.1), (-2.0, False))
        with mock.patch.object(study.fast, "wave20_play_step", return_value=(0.0, 0.5, "inside")) as play:
            post, branch, used, reset = study._play_once(0.5, -0.4, 1.0, 1.5)
        self.assertEqual((post, branch, used, reset), (0.5, "inside", 0.0, True))
        play.assert_called_once_with(0.5, 0.0, 1.5, (-85.0, 85.0))

    def test_config_novelty_authority_and_descriptive_criterion_are_frozen(self):
        cfg = study._load_config()
        self.assertTrue(study._novelty_audit(cfg)["seed_and_descriptor_disjoint"])
        self.assertEqual(len(study._physical_authority_audit(cfg)["cases"]), 3)
        criterion = cfg["analysis"]["primary_descriptive_comparison"]
        self.assertIn("EACH of MR1, MR2, and MR3", criterion)
        self.assertIn("BOTH estimated-rate methods", cfg["analysis"]["physical_admissibility"])

    def test_controller_factories_keep_stationary_clock_at_zero(self):
        profile = study.fixed._load_profile()
        controller = study._make_controller("stationary_banks_same_play", profile)
        self.assertEqual(controller.base.mean_field.step_index, 0)

    def test_run_entry_stops_at_mocked_case_boundary_without_physical_step(self):
        cfg = study._load_config()
        first_case = cfg["cases"][0]
        first_arm, method, rate_source = study.ARMS[0]
        protocol = {"roster": [{"case": first_case, "arm": first_arm,
                                  "method": method, "rate_source": rate_source}],
                    "provenance_sha256": "frozen"}
        class StopBeforePlant(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(study, "OUTPUT_DIR", root), \
                    mock.patch.object(study, "RAW_PATH", root / "raw.jsonl"), \
                    mock.patch.object(study, "REPORT_PATH", root / "report.json"), \
                    mock.patch.object(study, "CSV_PATH", root / "table.csv"), \
                    mock.patch.object(study, "_load_config", return_value=cfg), \
                    mock.patch.object(study, "_validate_protocol", return_value=protocol), \
                    mock.patch.object(study, "_source_map", return_value={"frozen": "hash"}), \
                    mock.patch.object(study.fixed, "_load_profile", return_value=object()), \
                    mock.patch.object(study, "_run_case", side_effect=StopBeforePlant):
                with self.assertRaises(StopBeforePlant):
                    study._run()
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
