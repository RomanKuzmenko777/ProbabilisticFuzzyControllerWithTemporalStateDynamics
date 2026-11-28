"""Post-experimental S0 ablation completing the frozen RCONF factorial.

Freeze and obtain independent review plus explicit authorization before --run.
Only the twelve stationary-bank/no-reset cases are simulated; the earlier 36
confirmation rows are validated and consumed read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
from pathlib import Path

from src.experiments import tank_play_reset_confirmation as confirmation

ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_play_reset_factorial_20261014.json"
OUTPUT_DIR = ROOT / "results" / "tank_play_reset_factorial_20261014"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
PAIRED_CSV_PATH = OUTPUT_DIR / "paired_comparisons.csv"
BASELINE_DIR = ROOT / "results" / "tank_play_reset_confirmation_20261014"
ARM = "stationary_banks_no_reset"
STEPS = 600
METRICS = tuple(confirmation.COMPARISON_METRICS)
CONTRASTS = {
    "reset_dynamic_D1_minus_D0": ("dynamic_v1_play_reset", "dynamic_v1_no_reset"),
    "reset_stationary_S1_minus_S0": ("stationary_banks_play_reset", ARM),
    "temporal_without_reset_D0_minus_S0": ("dynamic_v1_no_reset", ARM),
    "temporal_with_reset_D1_minus_S1": ("dynamic_v1_play_reset", "stationary_banks_play_reset"),
}
BASE_CELLS = ("dynamic_v1_no_reset", "dynamic_v1_play_reset", "stationary_banks_play_reset", ARM)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode("utf-8")).hexdigest()


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    reference = json.loads((ROOT / cfg["cases_source"]).read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-play-reset-factorial-v1" or cfg.get("arms") != [ARM]:
        raise ValueError("factorial schema or S0-only arm roster mismatch")
    if cfg.get("cases") != reference.get("cases") or cfg.get("expected_existing_arms") != reference.get("arms"):
        raise ValueError("factorial case descriptors differ from saved confirmation roster")
    model = cfg.get("model", {})
    if int(model.get("steps", -1)) != STEPS or float(model.get("correction_gain", -1)) != 0.25:
        raise ValueError("factorial is frozen at 600 steps and gamma=.25")
    if len(cfg["cases"]) != 12 or len({case["case_id"] for case in cfg["cases"]}) != 12:
        raise ValueError("factorial requires exactly the twelve saved RCONF cases")
    for key in ("target", "dt_seconds", "error_delay_steps", "gain", "effectiveness_loss",
                "external_flow_event_steps", "nominal_feedforward_normalized", "play"):
        if model[key] != reference["model"][key]:
            raise ValueError("factorial model changed from confirmation field {}".format(key))
    if not cfg.get("provenance_paths"):
        raise ValueError("factorial provenance ledger is empty")
    return cfg


def _source_map(cfg):
    result = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing frozen factorial provenance input: {}".format(relative))
        result[relative] = _sha256(path)
    return result


def _roster(cfg):
    return [{"case": case, "arm": ARM} for case in cfg["cases"]]


def _plan_payload(cfg):
    sources = _source_map(cfg)
    return {
        "schema": "tank-play-reset-factorial-protocol-v1",
        "config": cfg,
        "config_sha256": _sha256(CONFIG_PATH),
        "roster": _roster(cfg),
        "provenance": sources,
        "provenance_sha256": _canonical_sha(sources),
        "python": platform.python_version(),
        "new_run_count": 12,
        "read_only_baseline_row_count": 36,
        "comparison_row_count": 48,
        "cells": list(BASE_CELLS),
        "contrasts": {name: list(arms) for name, arms in CONTRASTS.items()},
        "bootstrap": {"replicates": 10000, "seed": 2026101499,
                       "same_case_indices_for_all_metrics_and_contrasts": True,
                       "sorted_zero_based_order_statistics": [250, 9750]},
        "checkpoint_policy": "Exactly one valid 600-step S0 row per RCONF case; preserve checkpoints on failure; validate saved baseline rows and all frozen hashes before resume/report.",
    }


def freeze_protocol():
    cfg = _load_config()
    baseline_rows, baseline_protocol = _load_baseline(cfg)
    del baseline_rows
    payload = _plan_payload(cfg)
    payload["baseline_protocol_sha256"] = _sha256(BASELINE_DIR / "protocol_frozen.json")
    payload["baseline_row_keys_sha256"] = _canonical_sha([
        [entry["case"]["case_id"], entry["arm"]] for entry in baseline_protocol["roster"]])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("existing factorial protocol differs; refusing overwrite")
        return payload
    if any(OUTPUT_DIR.iterdir()):
        raise RuntimeError("nonempty factorial output directory lacks its frozen protocol")
    (OUTPUT_DIR / "config_frozen.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                             encoding="utf-8")
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("factorial protocol is not frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    expected = _plan_payload(cfg)
    rows, baseline_protocol = _load_baseline(cfg)
    del rows
    expected["baseline_protocol_sha256"] = _sha256(BASELINE_DIR / "protocol_frozen.json")
    expected["baseline_row_keys_sha256"] = _canonical_sha([
        [entry["case"]["case_id"], entry["arm"]] for entry in baseline_protocol["roster"]])
    if frozen != expected:
        raise RuntimeError("factorial config/source/baseline hashes changed after freeze")
    return frozen


def _load_baseline(cfg):
    """Validate and load saved D0/D1/S1 rows without modifying their files."""
    old_cfg = confirmation._load_config()
    if old_cfg["cases"] != cfg["cases"]:
        raise ValueError("saved confirmation descriptor roster differs from factorial")
    protocol = confirmation._validate_protocol(old_cfg)
    with (BASELINE_DIR / "raw_traces.jsonl").open("r", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    keys = confirmation._validate_rows(rows, protocol)
    expected = {(case["case_id"], arm) for case in cfg["cases"] for arm in BASE_CELLS[:3]}
    if keys != expected or len(rows) != 36:
        raise ValueError("saved confirmation baseline must contain exactly the 36 D0/D1/S1 rows")
    for case in cfg["cases"]:
        waves = {next(row for row in rows if row["case"]["case_id"] == case["case_id"]
                      and row["arm"] == arm)["sensor_wave_sha256"] for arm in BASE_CELLS[:3]}
        if len(waves) != 1:
            raise ValueError("saved baseline arms do not share sensor innovations for {}".format(case["case_id"]))
    return rows, protocol


def _run_case(case, cfg, profile, provenance_sha256):
    """Run only S0; copied step semantics use unchanged original helpers."""
    model = cfg["model"]
    regime = confirmation.legacy._regime({"model": {
        "target": model["target"], "error_delay_steps": model["error_delay_steps"],
        "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
        "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
    plant = confirmation.legacy._LongHorizonTank(regime, int(case["seed"]), STEPS)
    sensor_wave_sha256 = confirmation.legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    with confirmation._safe_path_resolution():
        controller = confirmation.candidate._fresh_controller("stationary_banks_same_play",
                                                                profile)[0]
        conditioner = confirmation.CommonOutputConditioner()
    deadband = confirmation.candidate._deadband(profile)
    play_state = 0.0
    gamma = float(model["correction_gain"])
    u_ff = float(model["nominal_feedforward_normalized"])
    dt, target = float(model["dt_seconds"]), float(model["target"])
    traces = {name: [] for name in confirmation.TRACE_NAMES}
    latent_outside = plant_clips = command_saturations = conditioner_saturations = 0
    latent_min, latent_max = float("inf"), float("-inf")
    stationary_min_mass, stationary_max_mass_error, stationary_max_residual = float("inf"), 0.0, 0.0

    for _ in range(STEPS):
        observation = tuple(float(value) for value in plant.observe())
        observed_error = observation[0]
        requested_inputs = confirmation._requested_inputs(observation)
        q_steady = float(controller.command(observation))
        _, fis_result, projection = confirmation.fast._wave17_effective_evaluate(
            requested_inputs, controller.profile, controller.coverage_knobs)
        confidence = {term: float(mu) for term, mu in fis_result.term_confidences}
        effective_inputs = projection.get("effective_inputs", requested_inputs)
        stationary_masses = controller.last_stationary
        _, stationary_residuals = confirmation._stationary_residuals(
            stationary_masses, confidence, controller.terms)
        stationary_mass_trace = [[float(stationary_masses[term][state])
                                  for state in confirmation.mf.MICROSTATES]
                                 for term in controller.terms]
        stationary_min_mass = min(stationary_min_mass,
            min(float(mass) for bank in stationary_masses.values() for mass in bank.values()))
        mass_error = max(abs(sum(float(x) for x in bank.values()) - 1.0)
                         for bank in stationary_masses.values())
        stationary_max_mass_error = max(stationary_max_mass_error, mass_error)
        stationary_max_residual = max(stationary_max_residual,
                                      max(stationary_residuals.values(), default=0.0))
        dynamic_step_index = int(controller.base.mean_field.step_index)
        if dynamic_step_index != 0:
            raise ValueError("stationary S0 unexpectedly advanced dynamic source banks")

        previous_play = float(play_state)
        # Reset is disabled: preserve y_prev exactly, then make one original play call.
        post, branch, previous_used, reset_applied = confirmation._apply_play(
            q_steady, previous_play, observed_error, deadband, False)
        play_state = post
        correction = gamma * post
        _, unbounded_normalized, requested = confirmation.prior_reset._conditioned_target_request(
            u_ff, correction)
        unbounded_controller_units = 85.0 * u_ff + correction
        command_saturations += int(requested != unbounded_controller_units)
        conditioned = conditioner.condition(
            confirmation.ControllerProposal(requested, False, None, ()), dt)
        conditioner_saturations += int(conditioned.command != requested)
        normalized = min(1.0, max(0.0, conditioned.command / 85.0))
        delay = int(case["control_delay_steps"])
        delayed = (normalized if delay == 0 else
                   plant.command_delay[plant.i - delay] if plant.i >= delay else 0.0)
        disturbance = float(case["external_flow"]) if 120 <= plant.i < 240 else 0.0
        latent = plant.x + dt * (0.9 * math.sqrt(max(0.0, delayed))
                                 - 0.32 * math.sqrt(max(0.0, plant.x)) + disturbance)
        latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
        latent_outside += int(latent < 0.0 or latent > 1.0)
        inflow = 0.9 * math.sqrt(max(0.0, delayed))
        outflow = 0.32 * math.sqrt(max(0.0, plant.x))
        before_violations = plant.violations
        state, _ = plant.step(normalized)
        plant_clips += plant.violations - before_violations
        values = {
            "state": state, "latent_state": latent, "observation": list(observation),
            "observed_error": observed_error, "previous_play_state": previous_play,
            "reset_guard_product": observed_error * previous_play,
            "reset_command_product": observed_error * q_steady,
            "reset_enabled": False, "reset_applied": reset_applied,
            "previous_play_used": previous_used, "q_before_play": q_steady,
            "q_dynamic": None, "q_steady": q_steady, "beta_absent": True,
            "selected_beta": None, "post_play_correction": post, "play_branch": branch,
            "gamma_correction": correction, "unbounded_normalized_request": unbounded_normalized,
            "target_command": requested, "conditioned_command": conditioned.command,
            "normalized_command": normalized, "delayed_command": delayed,
            "inflow": inflow, "outflow": outflow, "dynamic_step_index": dynamic_step_index,
            "dynamic_bank_mass": None, "stationary_bank_mass": stationary_mass_trace,
            "stationary_residuals": [float(stationary_residuals[term]) for term in controller.terms],
            "requested_inputs": requested_inputs, "effective_inputs": effective_inputs,
            "projection_applied": effective_inputs != requested_inputs,
            "term_confidences": [float(confidence[term]) for term in controller.terms],
        }
        for name in confirmation.TRACE_NAMES:
            traces[name].append(values[name])

    metrics = confirmation.legacy._metrics(traces, target, dt, plant_clips, latent_outside,
        latent_min, latent_max, command_saturations, conditioner_saturations)
    commands = [float(value) for value in traces["normalized_command"]]
    posts = [float(value) for value in traces["post_play_correction"]]
    requests = [float(value) for value in traces["unbounded_normalized_request"]]
    delayed_values = [float(value) for value in traces["delayed_command"]]
    preplay_request = [(85.0 * u_ff + gamma * float(q)) / 85.0
                       for q in traces["q_before_play"]]
    maximum_jump = lambda values: max(abs(values[i] - values[i - 1]) for i in range(1, STEPS))
    metrics.update({
        "reset_count": 0,
        "pre_play_normalized_request_tv": sum(abs(preplay_request[i] - preplay_request[i - 1])
                                                for i in range(1, STEPS)),
        "maximum_executed_final_normalized_command_step_jump": maximum_jump(commands),
        "maximum_post_play_correction_step_jump_controller_units": maximum_jump(posts),
        "maximum_unbounded_normalized_request_step_jump": maximum_jump(requests),
        "maximum_applied_pump_command_step_jump": maximum_jump(delayed_values),
        "startup_zero_to_first_final_command_jump_sensitivity": abs(commands[0]),
        "startup_zero_to_first_post_play_jump_controller_units_sensitivity": abs(posts[0]),
        "terminal_signed_state_bias": float(traces["state"][-1]) - target,
        "dynamic_bank_minimum_mass": None, "dynamic_bank_max_mass_sum_error": None,
        "stationary_bank_minimum_mass": stationary_min_mass,
        "stationary_bank_max_mass_sum_error": stationary_max_mass_error,
        "stationary_bank_max_piP_residual": stationary_max_residual,
        "maximum_true_absolute_level_error": max(abs(float(x) - target) for x in traces["state"]),
        "play_operator_calls": STEPS,
        "finite": bool(metrics["finite"] and all(math.isfinite(value)
                         for value in confirmation.legacy._numeric_values(traces))),
    })
    return {"case": case, "arm": ARM, "gamma": gamma, "status": "ok", "metrics": metrics,
            "traces": traces, "sensor_wave_sha256": sensor_wave_sha256,
            "provenance_sha256": provenance_sha256}


def _validate_new_rows(rows, protocol):
    expected = {entry["case"]["case_id"]: entry["case"] for entry in protocol["roster"]}
    seen = set()
    deadband = confirmation.candidate._deadband(confirmation.fixed._load_profile())
    for row in rows:
        cid = row.get("case", {}).get("case_id")
        if cid not in expected or cid in seen or row.get("arm") != ARM or row.get("status") != "ok":
            raise ValueError("failed, duplicate, or out-of-roster S0 checkpoint")
        if row["case"] != expected[cid] or row.get("provenance_sha256") != protocol["provenance_sha256"]:
            raise ValueError("S0 case descriptor or frozen provenance mismatch")
        traces = row.get("traces", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS
               for name in confirmation.TRACE_NAMES):
            raise ValueError("S0 checkpoint lacks a required 600-step trace")
        if row["metrics"].get("reset_count") != 0 or any(traces["reset_enabled"]):
            raise ValueError("S0 must have reset disabled for all steps")
        if any(traces["reset_applied"]) or any(value is not True for value in traces["beta_absent"]):
            raise ValueError("S0 contains a reset or beta blend")
        if not row["metrics"].get("finite"):
            raise ValueError("S0 checkpoint contains nonfinite values")
        replay_state = 0.0
        for index in range(STEPS):
            if float(traces["previous_play_state"][index]) != replay_state:
                raise ValueError("S0 play memory is discontinuous")
            if float(traces["previous_play_used"][index]) != replay_state:
                raise ValueError("S0 failed to preserve y_prev before original play")
            _, post, branch = confirmation.fast.wave20_play_step(
                float(traces["q_before_play"][index]), replay_state, deadband, (-85.0, 85.0))
            if float(traces["post_play_correction"][index]) != float(post) or traces["play_branch"][index] != branch:
                raise ValueError("S0 one-play trajectory does not replay exactly")
            if int(traces["dynamic_step_index"][index]) != 0:
                raise ValueError("S0 must not advance dynamic banks")
            banks, residuals = traces["stationary_bank_mass"][index], traces["stationary_residuals"][index]
            if len(banks) != 7 or len(residuals) != 7 or max(abs(sum(map(float, bank)) - 1.0)
                    for bank in banks) > 1e-10 or max(map(float, residuals)) > 1e-9:
                raise ValueError("S0 stationary-bank mass or piP check failed")
            replay_state = float(post)
        seen.add(cid)
    return seen


def _change(new, old):
    absolute = float(new) - float(old)
    return {"absolute": absolute, "relative": None if float(old) == 0.0 else absolute / float(old)}


def _interaction(d1, d0, s1, s0):
    """Return the per-case absolute 2x2 interaction and its equivalent identity."""
    left = (float(d1) - float(d0)) - (float(s1) - float(s0))
    right = (float(d1) - float(s1)) - (float(d0) - float(s0))
    if not math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError("factorial interaction identities disagree")
    return left


def _row_table(row, source):
    result = {"case_id": row["case"]["case_id"], "arm": row["arm"], "source": source}
    result.update(row["case"])
    result.update(row["metrics"])
    return result


def _summarize(new_rows, baseline_rows, cfg):
    cells = {(row["case"]["case_id"], row["arm"]): row for row in baseline_rows + new_rows}
    rows48 = [_row_table(cells[(case["case_id"], arm)], "new" if arm == ARM else "saved_read_only")
              for case in cfg["cases"] for arm in BASE_CELLS]
    per_case = []
    per_contrast = {name: {metric: [] for metric in METRICS} for name in CONTRASTS}
    interaction_abs = {metric: [] for metric in METRICS}
    interaction_rel = {metric: [] for metric in METRICS}
    for case in cfg["cases"]:
        cid = case["case_id"]
        record = {"case_id": cid}
        for name, (new_arm, old_arm) in CONTRASTS.items():
            for metric in METRICS:
                change = _change(cells[(cid, new_arm)]["metrics"][metric],
                                 cells[(cid, old_arm)]["metrics"][metric])
                per_contrast[name][metric].append(change)
                record[name + "__" + metric + "__absolute"] = change["absolute"]
                record[name + "__" + metric + "__relative"] = change["relative"]
        for metric in METRICS:
            d1d0 = per_contrast["reset_dynamic_D1_minus_D0"][metric][-1]["absolute"]
            s1s0 = per_contrast["reset_stationary_S1_minus_S0"][metric][-1]["absolute"]
            d1s1 = per_contrast["temporal_with_reset_D1_minus_S1"][metric][-1]["absolute"]
            d0s0 = per_contrast["temporal_without_reset_D0_minus_S0"][metric][-1]["absolute"]
            interaction = _interaction(
                cells[(cid, "dynamic_v1_play_reset")]["metrics"][metric],
                cells[(cid, "dynamic_v1_no_reset")]["metrics"][metric],
                cells[(cid, "stationary_banks_play_reset")]["metrics"][metric],
                cells[(cid, ARM)]["metrics"][metric])
            common = float(cells[(cid, ARM)]["metrics"][metric])
            interaction_abs[metric].append(interaction)
            interaction_rel[metric].append(None if common == 0.0 else interaction / common)
            record["interaction__" + metric + "__absolute"] = interaction
            record["interaction__" + metric + "__relative_to_S0"] = interaction_rel[metric][-1]
        per_case.append(record)

    rng = random.Random(2026101499)
    samples = [[rng.randrange(12) for _ in range(12)] for _ in range(10000)]
    def summarize_values(values):
        boot = [statistics.median(values[i] for i in indices) for indices in samples]
        return {"per_case": values, "median": statistics.median(values),
                "bootstrap_95pct_median": [sorted(boot)[250], sorted(boot)[9750]]}
    comparison_summary = {}
    for name, metrics in per_contrast.items():
        comparison_summary[name] = {metric: {
            "absolute": summarize_values([item["absolute"] for item in changes]),
            "relative": summarize_values([item["relative"] for item in changes])
                if all(item["relative"] is not None for item in changes) else None,
        } for metric, changes in metrics.items()}
    interaction_summary = {metric: {
        "absolute": summarize_values(interaction_abs[metric]),
        "relative_to_common_S0": summarize_values(interaction_rel[metric])
            if all(value is not None for value in interaction_rel[metric]) else None,
    } for metric in METRICS}
    unfavorable = {}
    for name, metrics in per_contrast.items():
        unfavorable[name] = {metric: [cfg["cases"][i]["case_id"] for i, change in enumerate(changes)
                                       if change["absolute"] > 0.0]
                             for metric, changes in metrics.items()
                             if metric in ("whole_horizon_true_state_iae", "post_event_true_state_iae",
                                           "pre_play_normalized_request_tv", "whole_horizon_normalized_command_tv")}
    failures = []
    for row in baseline_rows + new_rows:
        m = row["metrics"]
        flags = []
        if not m["finite"]: flags.append("nonfinite")
        if m["latent_out_of_range_updates"] != 0: flags.append("latent_out_of_range_updates")
        if m["plant_clipping_count"] != 0: flags.append("plant_clipping_count")
        if m["tail100_in_band_count"] != 100: flags.append("tail100_not_fully_in_band")
        if flags: failures.append({"case_id": row["case"]["case_id"], "arm": row["arm"],
                                   "source": "new" if row["arm"] == ARM else "saved_read_only",
                                   "failures": flags})
    tv_focus = {name: {metric: comparison_summary[name][metric] for metric in
                       ("pre_play_normalized_request_tv", "whole_horizon_normalized_command_tv")}
                for name in ("temporal_without_reset_D0_minus_S0", "temporal_with_reset_D1_minus_S1")}
    return {
        "forty_eight_row_comparison_table": rows48,
        "per_case_four_contrasts_and_interaction": per_case,
        "paired_contrasts": comparison_summary,
        "per_case_interaction_summary": interaction_summary,
        "temporal_tv_magnitude_and_spread": tv_focus,
        "interaction_identity": "For each case and metric, (D1-D0)-(S1-S0) equals (D1-S1)-(D0-S0); computed in absolute metric units before aggregation.",
        "unfavorable_cases_positive_absolute_change": unfavorable,
        "physical_admissibility_failures_all_48_rows": failures,
        "new_S0_count": len(new_rows), "saved_read_only_baseline_count": len(baseline_rows),
        "scope_interpretation": "Post-experimental factorial ablation completion only; not a new independent confirmation and no new performance gate.",
        "bootstrap": {"replicates": 10000, "seed": 2026101499, "shared_case_indices": True,
                      "zero_based_order_statistics": [250, 9750], "gate": False},
    }, per_case


def run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists():
        raise RuntimeError("factorial report already exists; refusing overwrite")
    baseline_rows, _ = _load_baseline(cfg)
    baseline_hashes_before = _source_map(cfg)
    existing = []
    if RAW_PATH.exists():
        with RAW_PATH.open("r", encoding="utf-8") as stream:
            existing = [json.loads(line) for line in stream if line.strip()]
        _validate_new_rows(existing, protocol)
    by_case = {row["case"]["case_id"]: row for row in existing}
    profile = confirmation.fixed._load_profile()
    for entry in protocol["roster"]:
        cid = entry["case"]["case_id"]
        if cid in by_case:
            continue
        with confirmation.candidate._isolated_projection_cache():
            row = _run_case(entry["case"], cfg, profile, protocol["provenance_sha256"])
        # Test seam may replace this case function to stop before any physical step.
        _validate_new_rows([row], protocol)
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_case[cid] = row
    new_rows = [by_case[case["case_id"]] for case in cfg["cases"]]
    _validate_new_rows(new_rows, protocol)
    baseline_by_case = {(row["case"]["case_id"], row["arm"]): row for row in baseline_rows}
    for row in new_rows:
        if row["sensor_wave_sha256"] != baseline_by_case[(row["case"]["case_id"],
                                                           "dynamic_v1_no_reset")]["sensor_wave_sha256"]:
            raise ValueError("new S0 sensor innovation hash differs from saved arms")
    current_hashes = _source_map(cfg)
    if current_hashes != baseline_hashes_before or current_hashes != protocol["provenance"]:
        raise RuntimeError("a frozen factorial source or read-only baseline changed during run")
    summary, paired = _summarize(new_rows, baseline_rows, cfg)
    report = {"schema": "tank-play-reset-factorial-report-v1",
              "protocol_sha256": _sha256(PROTOCOL_PATH), "config_sha256": protocol["config_sha256"],
              "provenance_sha256": protocol["provenance_sha256"],
              "unchanged_source_and_baseline_hashes_before_and_after": current_hashes,
              "summary": summary, "new_run_metrics": [
                  {"case_id": row["case"]["case_id"], "arm": ARM, "metrics": row["metrics"]}
                  for row in new_rows],
              "scope": ["Exactly 12 new S0 stationary-bank/no-reset 600-step trajectories.",
                        "The earlier D0/D1/S1 36 rows are validated and reused read-only.",
                        "Post-experimental factorial ablation completion; not a new confirmation."]}
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary["forty_eight_row_comparison_table"][0]))
        writer.writeheader(); writer.writerows(summary["forty_eight_row_comparison_table"])
    with PAIRED_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    freeze_protocol() if args.freeze else run()


if __name__ == "__main__":
    main()
