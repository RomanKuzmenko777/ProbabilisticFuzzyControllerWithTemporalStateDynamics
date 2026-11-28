import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.experiments import tank_mamdani_reset_confirmation as study


class StopBeforePhysicalStep(Exception):
    pass


class MamdaniResetConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = study._load_config()

    def test_frozen_roster_is_exactly_36_with_common_gamma(self):
        roster = study._roster(self.cfg)
        self.assertEqual(len(roster), 36)
        self.assertEqual({row["method"] for row in roster}, set(study.METHODS))
        self.assertEqual({row["gamma"] for row in roster}, {0.25})
        self.assertEqual([case["case_id"] for case in self.cfg["cases"]],
                         ["MAMD{:02d}".format(i) for i in range(1, 13)])
        self.assertTrue(self.cfg["revision_timing"].find("before any new holdout outcomes") >= 0)

    def test_novelty_scan_finds_no_prior_physical_holdout(self):
        scan = study._novelty_scan(self.cfg)
        self.assertEqual(scan["result"], "PASS_NO_PRIOR_HOLDOUT_EXECUTION")
        self.assertEqual(scan["prior_holdout_execution_rows"], [])

    def test_pfc_only_physical_gate_reports_three_metric_effects_and_tradeoff(self):
        by_case = {case["case_id"]: {} for case in self.cfg["cases"]}
        for cid, methods in by_case.items():
            for method in study.METHODS:
                base = {study.METRICS[0]: 10.0, study.METRICS[1]: 4.0,
                        study.METRICS[2]: 6.0, "finite": True,
                        "latent_out_of_range_updates": 0, "plant_clipping_count": 0,
                        "tail100_in_band_count": 100}
                if method == study.METHODS[0]:
                    base[study.METRICS[0]] = 9.0
                    base[study.METRICS[1]] = 1.0
                    base[study.METRICS[2]] = 3.0
                else:
                    base["tail100_in_band_count"] = 99
                methods[method] = {"method": method, "metrics": base, "case": {"case_id": cid}}
        rows = [row for case_rows in by_case.values() for row in case_rows.values()]
        summary, metric_rows, paired_rows = study._summarize(rows, self.cfg)
        self.assertEqual(len(metric_rows), 36)
        self.assertEqual(len(paired_rows), 24)
        self.assertTrue(summary["per_rival_comparisons"][study.FAMILIES[0]]["tv_gate_pass"])
        self.assertTrue(summary["per_rival_comparisons"][study.FAMILIES[0]]["iae_gate_pass"])
        self.assertTrue(summary["per_rival_comparisons"][study.FAMILIES[0]]["pfc_physical_gate_pass"])
        self.assertFalse(summary["per_method"][study.FAMILIES[0]]["physical_failures"] == [])
        self.assertTrue(summary["per_rival_comparisons"][study.FAMILIES[0]]["overall_gate_pass"])
        self.assertTrue(summary["overall_both_rivals_pass"])
        self.assertEqual(summary["paired_outcome_counts"][study.FAMILIES[0]]["strict_both_better"], 12)
        effects = summary["per_rival_comparisons"][study.FAMILIES[0]]["effects"]
        self.assertEqual(effects[study.METRICS[2]]["median_paired_relative_effect"], -0.5)
        self.assertEqual(effects[study.METRICS[1]]["median_paired_relative_effect"], -0.75)
        self.assertTrue(study._passes_primary(-0.20, 0.10))
        self.assertFalse(study._passes_primary(-0.199999, 0.10))
        self.assertFalse(study._passes_primary(-0.20, 0.100001))
        passing = {family: {"both_metric_gates_pass": True} for family in study.FAMILIES}
        failing = {family: {"both_metric_gates_pass": family != study.FAMILIES[0]} for family in study.FAMILIES}
        self.assertTrue(study._overall_gate_pass(passing, 12))
        self.assertFalse(study._overall_gate_pass(passing, 11))
        self.assertFalse(study._overall_gate_pass(failing, 12))

    def test_freeze_and_preflight_do_not_enter_a_plant_step(self):
        with tempfile.TemporaryDirectory(prefix="mamdani-confirmation-preflight-") as temporary:
            directory = Path(temporary)
            with mock.patch.multiple(study,
                                     OUTPUT_DIR=directory,
                                     PROTOCOL_PATH=directory / "protocol_frozen.json",
                                     FROZEN_CONFIG_PATH=directory / "config_frozen.json",
                                     RAW_PATH=directory / "raw_traces.jsonl",
                                     REPORT_PATH=directory / "report.json",
                                     CSV_PATH=directory / "metrics.csv",
                                     PAIRED_CSV_PATH=directory / "paired_effects.csv"):
                study.freeze_protocol()
                result = study.preflight()
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["physical_steps"], 0)
                self.assertFalse((directory / "raw_traces.jsonl").exists())
                with mock.patch.object(study.pfc, "_run_case", side_effect=StopBeforePhysicalStep):
                    with self.assertRaises(RuntimeError):
                        study.run(root_go=False)
                    with self.assertRaises(StopBeforePhysicalStep):
                        study.run(root_go=True)
                self.assertFalse((directory / "raw_traces.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
