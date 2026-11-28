import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments import tank_play_reset as reset


class TankPlayResetTests(unittest.TestCase):
    def test_reset_guard_uses_strict_documented_sign_conditions(self):
        self.assertEqual(reset._reset_previous_play(1.0, -2.0, 0.0), (0.0, True))
        self.assertEqual(reset._reset_previous_play(-1.0, 2.0, 0.1), (2.0, False))
        self.assertEqual(reset._reset_previous_play(0.0, -2.0, 1.0), (-2.0, False))
        self.assertEqual(reset._reset_previous_play(1.0, 0.0, 1.0), (0.0, False))
        self.assertEqual(reset._reset_previous_play(1.0, -2.0, -1e-300), (-2.0, False))

    def test_reset_is_only_before_one_existing_play_step(self):
        q, old, e, width = 10.0, -5.0, 1.0, 1.5
        calls = []
        original = reset.fast.wave20_play_step

        def spy(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        reset.fast.wave20_play_step = spy
        try:
            post, branch, used, did_reset = reset._apply_play(q, old, e, width)
        finally:
            reset.fast.wave20_play_step = original
        self.assertTrue(did_reset)
        self.assertEqual(used, 0.0)
        self.assertEqual(len(calls), 1)
        expected = original(q, 0.0, width, (-85.0, 85.0))[1]
        self.assertEqual(post, expected)
        self.assertIsInstance(branch, str)

    def test_feedforward_correction_clip_preserves_original_operation_order(self):
        u_ff, correction = 0.08217283950617285, -3.141592653589793
        raw = 85.0 * u_ff + correction
        target = min(85.0, max(0.0, raw))
        got_raw, got_normalized, got_target = reset._conditioned_target_request(u_ff, correction)
        self.assertEqual(got_raw, raw)
        self.assertEqual(got_target, target)
        self.assertEqual(got_normalized, raw / 85.0)
        with reset._safe_path_resolution():
            reset.CommonOutputConditioner()

    def test_legacy_metric_builder_smoke_has_required_projection_arrays(self):
        traces = {"state": [0.65] * 600, "latent_state": [0.65] * 600,
                  "normalized_command": [0.1] * 600, "projection_applied": [False] * 600}
        metrics = reset.legacy._metrics(traces, 0.65, 0.1, 0, 0, 0.65, 0.65, 0, 0)
        self.assertTrue(metrics["finite"])
        self.assertEqual(metrics["coverage_projection_count"], 0)
        self.assertEqual(metrics["whole_horizon_true_state_iae"], 0.0)

    def test_roster_and_baseline_replays_are_exact_and_read_only(self):
        cfg = reset._load_config()
        self.assertEqual(len(reset._roster(cfg)), 6)
        baselines, _ = reset._validate_baselines(cfg, {})
        for case in cfg["cases"]:
            cid = case["case_id"]
            self.assertTrue(reset._replay_saved_no_reset(baselines[("v1", cid)], "v1"))
            self.assertTrue(reset._replay_saved_no_reset(baselines[("conditional", cid)], "conditional"))

    def test_readiness_controller_upstream_matches_saved_q_for_short_prefix(self):
        cfg = reset._load_config()
        baselines, _ = reset._validate_baselines(cfg, {})
        profile = reset.fixed._load_profile()
        cid = "CAL1"
        for kind, expected_name in (("v1", "upstream_correction"), ("conditional", "q_dynamic")):
            row = baselines[(kind, cid)]
            controller = reset.fixed._fresh_dynamic_controller(profile)
            with reset.legacy.base._isolated_projection_cache():
                for step, (observation, expected) in enumerate(zip(row["traces"]["observation"][:16],
                                                                   row["traces"][expected_name][:16]), 1):
                    q = float(controller.command(tuple(observation)))
                    self.assertEqual(q, float(expected))
                    _, _, _, reset_flag = reset._apply_play(q, -1.0, float(observation[0]), 1.5)
                    self.assertEqual(controller.mean_field.step_index, step)
                    self.assertIsInstance(reset_flag, bool)

    def test_reset_does_not_change_dynamic_step_clock_or_input_sources(self):
        path = Path(reset.__file__)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = [alias.name for node in ast.walk(tree) for alias in getattr(node, "names", [])]
        modules.extend(node.module for node in ast.walk(tree)
                       if isinstance(node, ast.ImportFrom) and node.module)
        self.assertIn("r29f_fast_search", modules)
        self.assertNotIn("tank_play_reset", modules)
        cfg = reset._load_config()
        self.assertEqual(cfg["model"]["steps"], 600)
        self.assertEqual(cfg["invariants"]["play_operator_calls_per_physical_step"], 1)
        with reset._safe_path_resolution():
            reset.CommonOutputConditioner()

    def test_run_preflight_reaches_runner_without_entering_a_simulation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            with patch.object(reset, "RAW_PATH", output / "raw_traces.jsonl"), \
                    patch.object(reset, "REPORT_PATH", output / "report.json"), \
                    patch.object(reset, "CSV_PATH", output / "comparison.csv"), \
                    patch.object(reset, "_run_case", side_effect=RuntimeError("stop before simulation")) as run_case:
                with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
                    reset.run()
            run_case.assert_called_once()
            self.assertFalse((output / "raw_traces.jsonl").exists())
            self.assertFalse((output / "report.json").exists())
            self.assertFalse((output / "comparison.csv").exists())


if __name__ == "__main__":
    unittest.main()
