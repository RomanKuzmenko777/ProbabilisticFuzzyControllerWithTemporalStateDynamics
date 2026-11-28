"""Frozen, bounded 12-case confirmation batch for PFC reset vs Mamdani reset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
from contextlib import contextmanager
from pathlib import Path

from src.experiments import tank_mamdani_reset_comparison as rivals
from src.experiments import tank_play_reset as pfc

ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config/tank_mamdani_reset_confirmation_20261015.json"
OUTPUT_DIR = ROOT / "results/tank_mamdani_reset_confirmation_20261015"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
FROZEN_CONFIG_PATH = OUTPUT_DIR / "config_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "metrics.csv"
PAIRED_CSV_PATH = OUTPUT_DIR / "paired_effects.csv"
STEPS = 600
METHODS = ("full_dynamic_v1_play_reset", "type1_mamdani_reset", "it2_mamdani_reset")
FAMILIES = METHODS[1:]
GAMMA = 0.25
BOOTSTRAP_SEED = 2026101498
BOOTSTRAP_N = 10000
METRICS = ("whole_horizon_true_state_iae", "post_event_true_state_iae",
           "whole_horizon_normalized_command_tv")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-mamdani-reset-confirmation-v1":
        raise ValueError("confirmation schema mismatch")
    if tuple(case["case_id"] for case in cfg.get("cases", [])) != tuple("MAMD{:02d}".format(i) for i in range(1, 13)):
        raise ValueError("confirmation requires the frozen MAMD01-MAMD12 case order")
    if tuple(method["id"] for method in cfg.get("methods", [])) != METHODS:
        raise ValueError("confirmation method roster mismatch")
    if tuple(int(case["seed"]) for case in cfg["cases"]) != tuple(range(2026101481, 2026101493)):
        raise ValueError("confirmation seed roster mismatch")
    if any(float(method["gamma"]) != GAMMA for method in cfg["methods"]):
        raise ValueError("all methods must use the fixed common gamma .25")
    if int(cfg["model"]["steps"]) != STEPS or float(cfg["model"]["target"]) != 0.65:
        raise ValueError("confirmation model horizon/target changed")
    return cfg


def _source_map(cfg):
    result = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing confirmation provenance input: {}".format(relative))
        result[relative] = _sha256(path)
    return result


def _roster(cfg):
    return [{"case": case, "method": method, "gamma": GAMMA}
            for case in cfg["cases"] for method in METHODS]


def _novelty_scan(cfg):
    seeds = {str(case["seed"]) for case in cfg["cases"]}
    case_ids = {case["case_id"] for case in cfg["cases"]}
    own_metadata = {
        "config/tank_mamdani_reset_confirmation_prepared_20261015.json",
        "config/tank_mamdani_reset_comparison_20261015.json",
        "config/tank_mamdani_reset_confirmation_20261015.json",
        "results/tank_mamdani_reset_comparison_20261015/config_frozen.json",
        "results/tank_mamdani_reset_comparison_20261015/protocol_frozen.json",
        "results/tank_mamdani_reset_comparison_20261015/report.json",
        "results/tank_mamdani_reset_comparison_20261015/independent_audit.json",
        "results/tank_mamdani_reset_comparison_20261015/comparison.csv",
    }
    matches, holdout_rows = [], []
    for folder in (ROOT / "config", ROOT / "results"):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in (".json", ".jsonl", ".csv"):
                continue
            relative = path.relative_to(ROOT).as_posix()
            if relative in own_metadata or relative.startswith("results/tank_mamdani_reset_confirmation_20261015/"):
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            hits = sorted({token for token in seeds | case_ids if token in content})
            if hits:
                matches.append({"path": relative, "tokens": hits})
            if path.name == "raw_traces.jsonl":
                for line in content.splitlines():
                    if any(token in line for token in seeds | case_ids):
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if row.get("case", {}).get("case_id") in case_ids or int(row.get("case", {}).get("seed", -1)) in {int(x) for x in seeds}:
                            holdout_rows.append({"path": relative, "case_id": row.get("case", {}).get("case_id"),
                                                 "method": row.get("method", row.get("family", row.get("arm")))})
    if holdout_rows:
        raise ValueError("prior holdout physical rows found: {}".format(holdout_rows))
    return {"scanned_roots": ["config", "results"], "excluded_own_proposal_metadata": sorted(own_metadata),
            "metadata_matches": matches, "prior_holdout_execution_rows": holdout_rows,
            "result": "PASS_NO_PRIOR_HOLDOUT_EXECUTION"}


def _plan_payload(cfg):
    provenance = _source_map(cfg)
    return {
        "schema": "tank-mamdani-reset-confirmation-protocol-v1",
        "config": cfg,
        "config_sha256": _sha256(CONFIG_PATH),
        "roster": _roster(cfg),
        "run_count": 36,
        "checkpoint_policy": "Exactly one unique validated 600-step physical checkpoint for each of 3 methods x 12 cases. Append once, retain completed rows, and never rerun or replace a completed row.",
        "provenance": provenance,
        "provenance_sha256": _canonical_sha(provenance),
        "novelty_scan": _novelty_scan(cfg),
        "python": platform.python_version(),
        "physical_execution_enabled_by_protocol": False,
        "authorization_note": "Execution requires independently verified Sol preflight PASS and an explicit root go; runtime requires --run --root-go.",
    }


def freeze_protocol():
    cfg = _load_config()
    # Authenticate the existing PFC reset machinery and CAL reference without running a step.
    pfc_cfg = pfc._load_config()
    pfc_protocol = pfc._validate_protocol(pfc_cfg)
    old_cfg = rivals._load_config()
    old_report = json.loads((rivals.OUTPUT_DIR / "report.json").read_text(encoding="utf-8"))
    for family in FAMILIES:
        if old_report["summary"]["gamma_selection"][family]["selection_status"] != "no_eligible_gamma":
            raise ValueError("historical CAL no-eligible-gamma status changed")
    if old_cfg["confirmation_preparation_only"]["enabled_for_execution"] is not False:
        raise ValueError("historical prepared confirmation artifact status changed")
    payload = _plan_payload(cfg)
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        if PROTOCOL_PATH.is_file() and FROZEN_CONFIG_PATH.is_file():
            frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
            frozen_cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
            if frozen == payload and frozen_cfg == cfg:
                return payload
        raise RuntimeError("confirmation result path exists without the exact recognized freeze; refusing reuse/overwrite")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(FROZEN_CONFIG_PATH, cfg)
    _write_json(PROTOCOL_PATH, payload)
    return payload


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file() or not FROZEN_CONFIG_PATH.is_file():
        raise RuntimeError("confirmation protocol is not frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if frozen != _plan_payload(cfg) or json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8")) != cfg:
        raise RuntimeError("confirmation config/source hashes changed after freeze")
    return frozen


def preflight():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    pfc_cfg = pfc._load_config()
    pfc_protocol = pfc._validate_protocol(pfc_cfg)
    # Pure controller probes only; no plant instance or physical step is entered.
    with rivals._safe_path_resolution():
        profile = rivals.legacy._MemoizedProfile(rivals.candidate._profile())
        t1, _ = rivals.candidate._fresh_controller("type1_mamdani", profile)
        it2, _ = rivals.candidate._fresh_controller("it2_bare", profile)
        dynamic = pfc.fixed._fresh_dynamic_controller(profile)
        with rivals.candidate._isolated_projection_cache():
            q1 = rivals.candidate._method_controller_command(t1, "type1_mamdani", (0.1, -0.05, 0.05))
            q2 = rivals.candidate._method_controller_command(it2, "it2_bare", (0.1, -0.05, 0.05))
            q3 = float(dynamic.command((0.1, -0.05, 0.05)))
    if not all(math.isfinite(float(q)) and -85.0 <= float(q) <= 85.0 for q in (q1, q2, q3)):
        raise ValueError("controller probe returned invalid command")
    if len(it2.diagnostics.get("rule_firing_intervals", ())) != 49 or float(it2.fou_width) != 0.05:
        raise ValueError("IT2 probe did not expose the frozen 49-rule / .05 footprint configuration")
    for e, old, q, expect in ((1.0, -0.1, 0.1, (0.0, True)), (1.0, 0.0, 0.1, (0.0, False)),
                              (1.0, -0.1, -0.1, (-0.1, False))):
        if pfc._reset_previous_play(e, old, q) != expect:
            raise ValueError("strict reset boundary probe mismatch")
    if len(protocol["roster"]) != 36 or len({(x["case"]["case_id"], x["method"]) for x in protocol["roster"]}) != 36:
        raise ValueError("frozen physical roster is not exactly 36 unique rows")
    return {"status": "PASS", "physical_steps": 0, "controller_probe_outputs": [q1, q2, q3],
            "it2_firing_interval_count": 49, "frozen_roster_rows": len(protocol["roster"]),
            "pfc_source_protocol_sha256": _sha256(pfc.PROTOCOL_PATH),
            "pfc_source_provenance_sha256": pfc_protocol["provenance_sha256"],
            "novelty_scan": protocol["novelty_scan"]}


def _validate_row(row, protocol):
    case_id, method = row.get("case", {}).get("case_id"), row.get("method")
    roster = {(x["case"]["case_id"], x["method"]) for x in protocol["roster"]}
    if (case_id, method) not in roster or row.get("status") != "ok" or float(row.get("gamma", -1)) != GAMMA:
        raise ValueError("invalid/out-of-roster confirmation checkpoint")
    expected_case = next(x["case"] for x in protocol["roster"]
                         if x["case"]["case_id"] == case_id and x["method"] == method)
    if row.get("case") != expected_case or row.get("provenance_sha256") != protocol["provenance_sha256"]:
        raise ValueError("checkpoint case/provenance mismatch")
    traces = row.get("traces", {})
    required = ["state", "latent_state", "observation", "normalized_command", "delayed_command",
                "reset_applied", "previous_play_state", "previous_play_used", "reset_guard_product",
                "reset_command_product", "sensor_innovation", "sensor_outlier"]
    if method == METHODS[0]:
        required += ["q_before_play", "dynamic_step_index", "dynamic_bank_mass"]
    else:
        required += ["controller_q", "controller_rule_firing_intervals"]
    if any(not isinstance(traces.get(k), list) or len(traces[k]) != STEPS for k in required):
        raise ValueError("checkpoint lacks required full-length audit traces")
    if not row.get("metrics", {}).get("finite"):
        raise ValueError("checkpoint metrics are not finite")
    for k in range(STEPS):
        q = float(traces["q_before_play"][k] if method == METHODS[0] else traces["controller_q"][k])
        e, old = float(traces["observed_error"][k]), float(traces["previous_play_state"][k])
        used, did_reset = pfc._reset_previous_play(e, old, q)
        if bool(traces["reset_applied"][k]) != did_reset or float(traces["previous_play_used"][k]) != used:
            raise ValueError("checkpoint violates strict reset semantics")
        if float(traces["reset_guard_product"][k]) != e * old or float(traces["reset_command_product"][k]) != e * q:
            raise ValueError("checkpoint reset audit products mismatch")
    if method == METHODS[0] and any(int(x) != i + 1 for i, x in enumerate(traces["dynamic_step_index"])):
        raise ValueError("PFC dynamic bank must advance once per physical step")
    return (case_id, method)


def _validate_rows(rows, protocol):
    seen = set()
    for row in rows:
        key = _validate_row(row, protocol)
        if key in seen:
            raise ValueError("duplicate physical checkpoint row")
        seen.add(key)
    return seen


def _admissibility(row):
    m = row["metrics"]
    return {"finite": bool(m.get("finite")),
            "zero_latent_out_of_range_updates": m.get("latent_out_of_range_updates") == 0,
            "zero_plant_clips": m.get("plant_clipping_count") == 0,
            "tail100_all_in_band": m.get("tail100_in_band_count") == 100,
            "admissible": bool(m.get("finite") and m.get("latent_out_of_range_updates") == 0
                                and m.get("plant_clipping_count") == 0 and m.get("tail100_in_band_count") == 100)}


def _effect(pfc_value, rival_value):
    absolute = float(pfc_value) - float(rival_value)
    return {"absolute": absolute,
            "relative": None if float(rival_value) == 0.0 else absolute / float(rival_value)}


def _passes_primary(median_relative_tv, median_relative_full_iae):
    return bool(median_relative_tv is not None and median_relative_tv <= -0.20
                and median_relative_full_iae is not None and median_relative_full_iae <= 0.10)


def _overall_gate_pass(comparisons, pfc_admissible_case_count):
    return bool(pfc_admissible_case_count == 12
                and all(comparisons[family]["both_metric_gates_pass"] for family in FAMILIES))


def _bootstrap_summary(by_case, rival_method):
    cases = sorted(by_case)
    pairs = [{"pfc": by_case[c][METHODS[0]], "rival": by_case[c][rival_method]} for c in cases]
    rng = random.Random(BOOTSTRAP_SEED)
    indices = [[rng.randrange(len(cases)) for _ in cases] for _ in range(BOOTSTRAP_N)]
    output = {}
    for metric in METRICS:
        effects = [_effect(x["pfc"]["metrics"][metric], x["rival"]["metrics"][metric]) for x in pairs]
        abs_samples, rel_samples = [], []
        for sample in indices:
            abs_samples.append(statistics.median(effects[i]["absolute"] for i in sample))
            if all(effects[i]["relative"] is not None for i in sample):
                rel_samples.append(statistics.median(effects[i]["relative"] for i in sample))
        output[metric] = {
            "case_absolute_effects": [x["absolute"] for x in effects],
            "case_relative_effects": [x["relative"] for x in effects],
            "median_paired_absolute_effect": statistics.median(x["absolute"] for x in effects),
            "median_paired_relative_effect": (statistics.median(x["relative"] for x in effects)
                                               if all(x["relative"] is not None for x in effects) else None),
            "bootstrap_95pct_median_absolute_effect": [sorted(abs_samples)[250], sorted(abs_samples)[9750]],
            "bootstrap_95pct_median_relative_effect": ([sorted(rel_samples)[250], sorted(rel_samples)[9750]]
                                                       if len(rel_samples) == BOOTSTRAP_N else None),
        }
    return output


def _summarize(rows, cfg):
    by_case = {case["case_id"]: {} for case in cfg["cases"]}
    for row in rows:
        by_case[row["case"]["case_id"]][row["method"]] = row
    if any(set(by_case[c]) != set(METHODS) for c in by_case):
        raise ValueError("cannot summarize an incomplete 36-row batch")
    method_summary = {}
    metric_rows, paired_rows = [], []
    for cid, methods in by_case.items():
        for method in METHODS:
            row = methods[method]
            item = {"case_id": cid, "method": method, "gamma": GAMMA, **row["metrics"],
                    **{"physical_" + k: v for k, v in _admissibility(row).items()}}
            metric_rows.append(item)
        for family in FAMILIES:
            p, r = methods[METHODS[0]], methods[family]
            full_iae = _effect(p["metrics"][METRICS[0]], r["metrics"][METRICS[0]])
            post_iae = _effect(p["metrics"][METRICS[1]], r["metrics"][METRICS[1]])
            tv = _effect(p["metrics"][METRICS[2]], r["metrics"][METRICS[2]])
            iae_p, iae_r = p["metrics"][METRICS[0]], r["metrics"][METRICS[0]]
            post_p, post_r = p["metrics"][METRICS[1]], r["metrics"][METRICS[1]]
            tv_p, tv_r = p["metrics"][METRICS[2]], r["metrics"][METRICS[2]]
            paired_rows.append({"case_id": cid, "rival": family, "pfc_full_iae": iae_p, "rival_full_iae": iae_r,
                                "absolute_full_iae_change": full_iae["absolute"], "relative_full_iae_change": full_iae["relative"],
                                "pfc_post_event_iae": post_p, "rival_post_event_iae": post_r,
                                "absolute_post_event_iae_change": post_iae["absolute"], "relative_post_event_iae_change": post_iae["relative"],
                                "pfc_tv": tv_p, "rival_tv": tv_r, "absolute_tv_change": tv["absolute"],
                                "relative_tv_change": tv["relative"],
                                "outcome": "strict_both_better" if iae_p < iae_r and tv_p < tv_r else
                                "strict_both_worse" if iae_p > iae_r and tv_p > tv_r else
                                "exact_tie" if iae_p == iae_r and tv_p == tv_r else
                                "tradeoff" if (iae_p < iae_r and tv_p > tv_r) or (iae_p > iae_r and tv_p < tv_r)
                                else "partial_tie",
                                "pfc_admissibility": _admissibility(p), "rival_admissibility": _admissibility(r)})
    for method in METHODS:
        rows_m = [case[method] for case in by_case.values()]
        method_summary[method] = {
            "admissible_case_count": sum(_admissibility(r)["admissible"] for r in rows_m),
            "physical_failures": [{"case_id": r["case"]["case_id"], "admissibility": _admissibility(r)}
                                  for r in rows_m if not _admissibility(r)["admissible"]],
        }
    comparisons = {}
    for family in FAMILIES:
        boot = _bootstrap_summary(by_case, family)
        tv = boot[METRICS[2]]["median_paired_relative_effect"]
        iae = boot[METRICS[0]]["median_paired_relative_effect"]
        comparisons[family] = {"effects": boot, "tv_gate_pass": tv is not None and tv <= -0.20,
                               "iae_gate_pass": iae is not None and iae <= 0.10,
                               "both_metric_gates_pass": _passes_primary(tv, iae),
                               "pfc_physical_gate_pass": method_summary[METHODS[0]]["admissible_case_count"] == 12,
                               "rival_physical_gate_is_not_a_pfc_gate": True}
        comparisons[family]["overall_gate_pass"] = bool(comparisons[family]["both_metric_gates_pass"]
                                                         and comparisons[family]["pfc_physical_gate_pass"])
    counts = {}
    for family in FAMILIES:
        rows_f = [row for row in paired_rows if row["rival"] == family]
        counts[family] = {name: sum(row["outcome"] == name for row in rows_f)
                          for name in ("strict_both_better", "strict_both_worse", "tradeoff", "exact_tie", "partial_tie")}
    return {"per_method": method_summary, "per_rival_comparisons": comparisons,
            "paired_outcome_counts": counts,
            "overall_both_rivals_pass": _overall_gate_pass(
                comparisons, method_summary[METHODS[0]]["admissible_case_count"]),
            "interpretation_limit": "Results describe these 12 frozen cases and fixed gamma .25; sensor rate is the original ideal current plant rate, so this does not establish practical noisy-rate observability."}, metric_rows, paired_rows


def run(root_go=False):
    if not root_go:
        raise RuntimeError("physical execution is gated; pass --root-go only after Sol PASS and explicit root go")
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists() or CSV_PATH.exists() or PAIRED_CSV_PATH.exists():
        raise RuntimeError("final output exists; refusing overwrite")
    existing = []
    if RAW_PATH.exists():
        existing = [json.loads(line) for line in RAW_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        _validate_rows(existing, protocol)
    done = {(row["case"]["case_id"], row["method"]) for row in existing}
    if len(done) != len(existing):
        raise ValueError("duplicate checkpoint rows found")
    with rivals._safe_path_resolution():
        profile = rivals.legacy._MemoizedProfile(rivals.candidate._profile())
    for entry in protocol["roster"]:
        key = (entry["case"]["case_id"], entry["method"])
        if key in done:
            continue
        case, method = entry["case"], entry["method"]
        if method == METHODS[0]:
            with rivals._safe_path_resolution():
                row = pfc._run_case(case, pfc.ARMS[0], cfg, profile, protocol["provenance_sha256"])
            row["method"] = method
            model = cfg["model"]
            regime = rivals.legacy._regime({"model": {
                "target": model["target"], "error_delay_steps": model["error_delay_steps"],
                "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
                "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
            sensor_plant = rivals.legacy._LongHorizonTank(regime, int(case["seed"]), STEPS)
            if rivals.legacy._json_hash(sensor_plant.observation_corruption) != row["sensor_wave_sha256"]:
                raise ValueError("PFC reproduced sensor innovation stream hash mismatch")
            row["traces"]["sensor_innovation"] = [float(x[0]) for x in sensor_plant.observation_corruption]
            row["traces"]["sensor_outlier"] = [float(x[1]) for x in sensor_plant.observation_corruption]
            row["metrics"]["play_operator_calls"] = STEPS
        else:
            row = rivals._run_case(case, method, GAMMA, cfg, profile, protocol["provenance_sha256"])
            row["method"] = method
        _validate_row(row, protocol)
        if any(old["case"]["case_id"] == case["case_id"] and old.get("sensor_wave_sha256") != row.get("sensor_wave_sha256") for old in existing):
            raise ValueError("shared case innovation stream mismatch across methods")
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        existing.append(row)
        done.add(key)
    if _source_map(cfg) != protocol["provenance"]:
        raise RuntimeError("source/config hashes changed during physical batch")
    seen = _validate_rows(existing, protocol)
    if len(seen) != 36:
        raise ValueError("expected exactly 36 completed unique physical checkpoints")
    summary, metric_rows, paired_rows = _summarize(existing, cfg)
    report = {"schema": "tank-mamdani-reset-confirmation-report-v1",
              "protocol_sha256": _sha256(PROTOCOL_PATH), "config_sha256": protocol["config_sha256"],
              "provenance_sha256": protocol["provenance_sha256"], "metrics": summary,
              "run_count": len(existing), "source_hashes_unchanged_after_run": True,
              "gamma_scope": "All three methods used exactly gamma .25, fixed before holdout execution.",
              "physical_rows": [{"case_id": r["case"]["case_id"], "method": r["method"], "metrics": r["metrics"]}
                                for r in existing]}
    _write_json(REPORT_PATH, report)
    _write_csv(CSV_PATH, metric_rows)
    _write_csv(PAIRED_CSV_PATH, paired_rows)
    return report


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--root-go", action="store_true", help="explicit execution gate; requires prior independent Sol PASS and root go")
    args = parser.parse_args(argv)
    if args.freeze:
        freeze_protocol()
    elif args.preflight:
        print(json.dumps(preflight(), indent=2, sort_keys=True))
    else:
        run(root_go=args.root_go)


if __name__ == "__main__":
    main()
