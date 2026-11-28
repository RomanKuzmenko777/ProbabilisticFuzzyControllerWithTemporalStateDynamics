import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.experiments import tank_mamdani_reset_comparison as study


class StopBeforePhysicalStep(Exception):
    pass


class MamdaniResetComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = study._load_config()

    def test_exact_18_case_family_gamma_roster_and_disabled_confirmation(self):
        roster = study._roster(self.cfg)
        self.assertEqual(len(roster), 18)
        self.assertEqual({entry["family"] for entry in roster}, set(study.FAMILIES))
        self.assertEqual({entry["gamma"] for entry in roster}, set(study.GAMMAS))
        self.assertEqual({entry["case"]["case_id"] for entry in roster}, {"CAL1", "CAL2", "CAL3"})
        self.assertFalse(self.cfg["confirmation_preparation_only"]["enabled_for_execution"])
        self.assertTrue(self.cfg["confirmation_preparation_only"]["requires_new_user_and_root_authorization"])
        self.assertIn("proposed_primary_gate", self.cfg["confirmation_preparation_only"]["proposed_factorial"])

    def test_confirmation_roster_novel_seeds_and_case_order_are_frozen_as_data_only(self):
        future = self.cfg["confirmation_preparation_only"]["proposed_factorial"]
        self.assertEqual(len(future["seed_roster"]), 12)
        self.assertEqual(future["seed_roster"], list(range(2026101481, 2026101493)))
        self.assertIn("outermost", future["case_order"])
        self.assertEqual(future["pump_delay_steps"], [6, 8, 10])
        self.assertEqual(len(future["case_roster"]), 12)
        self.assertEqual([row["control_delay_steps"] for row in future["case_roster"]],
                         [6, 8, 10, 6, 8, 10, 6, 8, 10, 6, 8, 10])
        self.assertFalse(hasattr(study, "run_confirmation"))

    def test_saved_pfc_reset_rows_authenticate_readonly_and_match_case_descriptors(self):
        rows = study._load_pfc_reset_rows(self.cfg)
        self.assertEqual(set(rows), {"CAL1", "CAL2", "CAL3"})
        for case in self.cfg["cases"]:
            row = rows[case["case_id"]]
            self.assertEqual(row["case"], case)
            self.assertEqual(row["arm"], "full_dynamic_v1_play_reset")
            self.assertEqual(row["gamma"], 0.25)
            self.assertEqual(len(row["traces"]["state"]), study.STEPS)

    def test_candidate_factories_are_same_profile_and_it2_width_is_fixed_without_simulation(self):
        with study._safe_path_resolution():
            profile = study.candidate._profile()
            profile = study.legacy._MemoizedProfile(profile)
            t1, _ = study.candidate._fresh_controller("type1_mamdani", profile)
            it2, _ = study.candidate._fresh_controller("it2_bare", profile)
        self.assertEqual(len(profile.rules), 49)
        self.assertIs(t1.profile, profile)
        self.assertIs(it2.profile, profile)
        self.assertEqual(it2.fou_width, 0.05)
        self.assertEqual(t1.command((0.1, -0.05, 0.05)), profile.evaluate(
            {"Speed": 8.5, "Angle": -2.25, "Acceleration": 6.0}).crisp_output)
        with study.candidate._isolated_projection_cache():
            q = study.candidate._method_controller_command(it2, "it2_bare", (0.1, -0.05, 0.05))
        self.assertTrue(-85.0 <= q <= 85.0)
        self.assertEqual(it2.diagnostics["method"], "interval_type2_mamdani")
        self.assertEqual(len(it2.diagnostics["rule_firing_intervals"]), 49)
        self.assertEqual(it2.diagnostics["fou_width"], 0.05)

    def test_strict_reset_boundaries_and_single_play_call(self):
        self.assertEqual(study._strict_reset(1.0, -0.1, 0.1), (0.0, True))
        self.assertEqual(study._strict_reset(1.0, 0.0, 0.1), (0.0, False))
        self.assertEqual(study._strict_reset(1.0, -0.1, -0.1), (-0.1, False))
        with mock.patch.object(study.fast, "wave20_play_step", return_value=(0.1, 0.2, "hold")) as play:
            result = study._guarded_play(0.1, -0.1, 1.0, 1.5)
        play.assert_called_once_with(0.1, 0.0, 1.5, (-85.0, 85.0))
        self.assertEqual(result, (0.2, "hold", 0.0, True))

    def test_admissibility_selection_no_fallback_and_deterministic_ties(self):
        rows = []
        for gamma, iae, tv, good in ((0.25, 2.0, 3.0, True), (0.5, 2.0, 2.0, True),
                                     (1.0, 1.0, 1.0, False)):
            for i, case in enumerate(self.cfg["cases"]):
                rows.append({"family": "type1_mamdani_reset", "gamma": gamma, "case": case,
                             "metrics": {"whole_horizon_true_state_iae": iae + i * 0.1,
                                         "whole_horizon_normalized_command_tv": tv + i * 0.1,
                                         "finite": True, "latent_out_of_range_updates": 0,
                                         "plant_clipping_count": 0,
                                         "tail100_in_band_count": 100 if good else 99}})
        selected = study._select_gamma(rows, "type1_mamdani_reset")
        self.assertEqual(selected["selected_gamma"], 0.5)
        failed = study._select_gamma([row for row in rows if row["gamma"] == 1.0], "type1_mamdani_reset")
        self.assertIsNone(failed["selected_gamma"])
        self.assertEqual(failed["selection_status"], "no_eligible_gamma")
        exact_tie = []
        for gamma in study.GAMMAS:
            for case in self.cfg["cases"]:
                exact_tie.append({"family": "it2_mamdani_reset", "gamma": gamma, "case": case,
                                  "metrics": {"whole_horizon_true_state_iae": 1.0,
                                              "whole_horizon_normalized_command_tv": 2.0,
                                              "finite": True, "latent_out_of_range_updates": 0,
                                              "plant_clipping_count": 0,
                                              "tail100_in_band_count": 100}})
        self.assertEqual(study._select_gamma(exact_tie, "it2_mamdani_reset")["selected_gamma"], 0.25)

    def test_pairwise_adverse_ties_dominance_and_relative_gate(self):
        def row(iae, tv):
            return {"case": {"case_id": "CAL1"}, "metrics": {
                "whole_horizon_true_state_iae": iae,
                "whole_horizon_normalized_command_tv": tv,
                "finite": True, "latent_out_of_range_updates": 0,
                "plant_clipping_count": 0, "tail100_in_band_count": 100}}
        pair = study._pair_summary(row(8.0, 7.0), row(10.0, 10.0))
        self.assertTrue(pair["pfc_pareto_dominates_on_iae_and_tv"])
        self.assertTrue(pair["strictly_lower_on_both"])
        tie = study._pair_summary(row(10.0, 10.0), row(10.0, 10.0))
        self.assertTrue(tie["exact_tie_on_both"])
        self.assertFalse(tie["pfc_pareto_dominates_on_iae_and_tv"])
        gate = study._comparison_gate([pair] * 3)
        self.assertTrue(gate["overall_gate_pass"])
        self.assertAlmostEqual(gate["median_paired_relative_full_iae_change"], -0.2)

    def test_trace_roster_has_no_duplicates_and_contains_offline_it2_audit_fields(self):
        names = ("state latent_state sensor_innovation sensor_outlier observation observed_error normalized_rate"
                 " requested_inputs effective_inputs projection_applied controller_q reset_guard_product"
                 " reset_command_product previous_play_state previous_play_used reset_applied play_branch"
                 " post_play_correction gamma_correction unbounded_controller_units unbounded_normalized_request"
                 " target_command conditioned_command normalized_command delayed_command inflow outflow"
                 " controller_rule_firing_intervals controller_left_centroid controller_right_centroid"
                 " controller_km_iterations").split()
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("controller_rule_firing_intervals", names)
        self.assertIn("controller_left_centroid", names)

    def test_entry_reaches_mock_case_boundary_using_temp_outputs_without_plant_step(self):
        with tempfile.TemporaryDirectory(prefix="mamdani-reset-preflight-") as temporary:
            root = Path(temporary)
            paths = {
                "OUTPUT_DIR": root,
                "PROTOCOL_PATH": root / "protocol_frozen.json",
                "RAW_PATH": root / "raw_traces.jsonl",
                "REPORT_PATH": root / "report.json",
                "CSV_PATH": root / "comparison.csv",
            }
            with mock.patch.multiple(study, **paths):
                study.freeze_protocol()
                with mock.patch.object(study, "_run_case", side_effect=StopBeforePhysicalStep):
                    with self.assertRaises(StopBeforePhysicalStep):
                        study._run()
            self.assertFalse(paths["RAW_PATH"].exists())
            self.assertFalse(paths["REPORT_PATH"].exists())
            protocol = json.loads(paths["PROTOCOL_PATH"].read_text(encoding="utf-8"))
            self.assertEqual(protocol["run_count"], 18)
            self.assertFalse(protocol["future_confirmation_execution_enabled"])


if __name__ == "__main__":
    unittest.main()
