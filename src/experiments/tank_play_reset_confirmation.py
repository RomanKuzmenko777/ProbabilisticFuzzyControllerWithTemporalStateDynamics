"""Frozen independent confirmation for a strict pre-play memory reset.

Run only after the frozen protocol has received independent review and explicit
authorization. The runner preserves one checkpoint per case/arm and never edits
the earlier calibration, reset, controller, or plant files.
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
from contextlib import contextmanager
from pathlib import Path

_ORIGINAL_RESOLVE = Path.resolve


def _resolve_fallback(path, *args, **kwargs):
    try:
        return _ORIGINAL_RESOLVE(path, *args, **kwargs)
    except PermissionError:
        return path.absolute()


@contextmanager
def _safe_path_resolution():
    previous = Path.resolve
    Path.resolve = _resolve_fallback
    try:
        yield
    finally:
        Path.resolve = previous


Path.resolve = _resolve_fallback
try:
    from src.experiments import mean_field_pfc as mf
    from src.experiments import r29f_fast_search as fast
    from src.experiments import tank_49rule_candidate as candidate
    from src.experiments import tank_49rule_two_stage as legacy
    from src.experiments import tank_parallel_steady_channel as fixed
    from src.experiments import tank_play_reset as prior_reset
    from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
    from src.stochastic.source_virtual_actuator import csharp_cf_to_probability
finally:
    Path.resolve = _ORIGINAL_RESOLVE


ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_play_reset_confirmation_20261014.json"
OUTPUT_DIR = ROOT / "results" / "tank_play_reset_confirmation_20261014"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
PAIRED_CSV_PATH = OUTPUT_DIR / "paired_comparisons.csv"
ARMS = ("dynamic_v1_no_reset", "dynamic_v1_play_reset", "stationary_banks_play_reset")
PRIMARY_BASELINE = ARMS[0]
PRIMARY_ARM = ARMS[1]
STATIONARY_ARM = ARMS[2]
STEPS = 600
MASS_TOL = 1e-12
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 2026101499
COMPARISON_METRICS = (
    "whole_horizon_true_state_iae", "event_true_state_iae", "post_event_true_state_iae",
    "pre_play_normalized_request_tv", "whole_horizon_normalized_command_tv", "reset_count",
    "terminal_signed_state_bias", "tail100_state_bias", "tail100_in_band_count",
    "maximum_executed_final_normalized_command_step_jump",
    "maximum_post_play_correction_step_jump_controller_units",
    "maximum_unbounded_normalized_request_step_jump",
    "maximum_applied_pump_command_step_jump",
)
TRACE_NAMES = (
    "state latent_state observation observed_error previous_play_state reset_guard_product"
    " reset_command_product reset_enabled reset_applied previous_play_used q_before_play q_dynamic"
    " q_steady beta_absent selected_beta post_play_correction play_branch gamma_correction"
    " unbounded_normalized_request target_command conditioned_command normalized_command delayed_command"
    " inflow outflow dynamic_step_index dynamic_bank_mass stationary_bank_mass stationary_residuals"
    " requested_inputs effective_inputs projection_applied term_confidences"
).split()
REQUIRED_PROVENANCE = {
    "config/tank_play_reset_confirmation_20261014.json",
    "src/experiments/tank_play_reset_confirmation.py",
    "src/experiments/tank_play_reset.py",
    "results/tank_49rule_two_stage_20261013/confirmation/raw_traces.jsonl",
    "results/tank_play_reset_20261013/raw_traces.jsonl",
    "results/tank_play_reset_20261013/report.json",
    "results/tank_play_reset_20261013/protocol_frozen.json",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _expected_cases():
    cases = []
    delays = (6, 8, 10)
    index = 0
    for initial_state in (0.25, 0.65, 0.85):
        for external_flow in (0.07, -0.05):
            for sensor_noise_std in (0.008, 0.025):
                index += 1
                cases.append({
                    "case_id": "RCONF{:02d}".format(index),
                    "initial_state": initial_state,
                    "external_flow": external_flow,
                    "sensor_noise_std": sensor_noise_std,
                    "control_delay_steps": delays[(index - 1) % len(delays)],
                    "seed": 2026101400 + index,
                })
    return cases


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-play-reset-confirmation-v1" or cfg.get("arms") != list(ARMS):
        raise ValueError("confirmation schema or arm roster mismatch")
    if cfg.get("cases") != _expected_cases():
        raise ValueError("confirmation factorial/order/seed/delay roster differs from preregistration")
    model = cfg.get("model", {})
    if int(model.get("steps", -1)) != STEPS or float(model.get("correction_gain", -1)) != 0.25:
        raise ValueError("confirmation is frozen at 600 steps and gamma=.25")
    if model.get("external_flow_event_steps") != [120, 240] or float(model.get("error_delay_steps", -1)) != 2:
        raise ValueError("confirmation event or observed-error delay differs from preregistration")
    if float(model.get("play", {}).get("alpha", -1)) != 0.75:
        raise ValueError("confirmation play alpha is frozen at .75")
    if float(model.get("play", {}).get("deadband_controller_units", -1)) != 1.5:
        raise ValueError("confirmation play half-width is frozen at 1.5")
    if not REQUIRED_PROVENANCE.issubset(set(cfg.get("provenance_paths", ()))):
        raise ValueError("confirmation provenance ledger omits required prior inputs")
    return cfg


def _source_map(cfg):
    sources = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing frozen confirmation provenance input: {}".format(relative))
        sources[relative] = _sha256(path)
    return sources


def _roster(cfg):
    return [{"case": case, "arm": arm} for case in cfg["cases"] for arm in ARMS]


def _plan_payload(cfg):
    sources = _source_map(cfg)
    return {
        "schema": "tank-play-reset-confirmation-protocol-v1",
        "config": cfg,
        "config_sha256": _sha256(CONFIG_PATH),
        "roster": _roster(cfg),
        "provenance": sources,
        "provenance_sha256": _canonical_sha(sources),
        "python": platform.python_version(),
        "run_count": 36,
        "case_count": 12,
        "arms": list(ARMS),
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                      "sorted_zero_based_order_statistics": [250, 9750]},
        "checkpoint_policy": "Exactly one unique ok 600-step row per case/arm; validate traces, sensor pairing, novelty, and frozen source hashes before resume/report.",
    }


def freeze_protocol():
    cfg = _load_config()
    _validate_novelty(cfg)
    payload = _plan_payload(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("existing confirmation protocol differs; refusing overwrite")
        return payload
    if any(OUTPUT_DIR.iterdir()):
        allowed_pre_run = {"protocol_pre_run_stationary_factory_path_resolution.json",
                           "config_pre_run_stationary_factory_path_resolution.json"}
        if any(path.name not in allowed_pre_run for path in OUTPUT_DIR.iterdir()):
            raise RuntimeError("nonempty confirmation output directory lacks a frozen protocol")
    (OUTPUT_DIR / "config_frozen.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                             encoding="utf-8")
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("confirmation protocol is not frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if frozen != _plan_payload(cfg):
        raise RuntimeError("confirmation configuration/source hashes changed after freeze")
    return frozen


def _case_signature(case):
    return (float(case["initial_state"]), int(case["control_delay_steps"]),
            float(case["external_flow"]), float(case["sensor_noise_std"]))


def _read_case_rows(raw_path, stage=None):
    found = []
    with (ROOT / raw_path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if stage is not None and row.get("stage") != stage:
                continue
            case = row.get("case")
            if not isinstance(case, dict) or "seed" not in case:
                raise ValueError("historical case descriptor missing at {}:{}".format(raw_path, line_number))
            found.append(case)
    return found


def _validate_novelty(cfg):
    novelty = cfg["novelty_inputs"]
    prior_cfg = json.loads((ROOT / novelty["prior_config_path"]).read_text(encoding="utf-8"))
    prior_reset_cfg = json.loads((ROOT / novelty["prior_reset_config_path"]).read_text(encoding="utf-8"))
    historical = list(prior_cfg["calibration"]["cases"])
    historical.extend(prior_cfg["confirmation_plan_frozen_before_calibration"]["cases"])
    historical.extend(prior_reset_cfg["cases"])
    historical.extend(_read_case_rows(novelty["prior_confirmation_raw_path"], "confirmation"))
    historical.extend(_read_case_rows(novelty["prior_reset_raw_path"]))
    old_seeds = {int(case["seed"]) for case in historical}
    old_descriptors = {_case_signature(case) for case in historical}
    new_seeds = [int(case["seed"]) for case in cfg["cases"]]
    new_descriptors = [_case_signature(case) for case in cfg["cases"]]
    if len(new_seeds) != 12 or len(set(new_seeds)) != 12 or old_seeds.intersection(new_seeds):
        raise ValueError("confirmation seeds are not 12 unique values disjoint from prior CAL/confirmation seeds")
    if len(set(new_descriptors)) != 12 or old_descriptors.intersection(new_descriptors):
        raise ValueError("confirmation physical descriptors overlap prior CAL/confirmation cases")
    return {"historical_case_rows_checked": len(historical), "historical_unique_seeds": len(old_seeds),
            "new_case_count": len(new_seeds), "new_seed_min": min(new_seeds), "new_seed_max": max(new_seeds),
            "new_descriptor_count": len(new_descriptors), "disjoint": True}


def _reset_previous_play(observed_error, previous_play, q_before_play):
    return prior_reset._reset_previous_play(observed_error, previous_play, q_before_play)


def _apply_play(q, previous_play, observed_error, width, reset_enabled):
    if reset_enabled:
        used, did_reset = _reset_previous_play(observed_error, previous_play, q)
    else:
        used, did_reset = float(previous_play), False
    _, post, branch = fast.wave20_play_step(float(q), float(used), width, (-85.0, 85.0))
    return float(post), branch, float(used), bool(did_reset)


def _requested_inputs(observation):
    return {"Speed": 85.0 * observation[0], "Angle": 45.0 * observation[1],
            "Acceleration": 120.0 * observation[2]}


def _stationary_residuals(masses, confidences, terms):
    residuals = {}
    probabilities = {}
    for term in terms:
        p_plus = csharp_cf_to_probability(2.0 * float(confidences[term]) - 1.0)
        probabilities[term] = p_plus
        advanced = {state: 0.0 for state in mf.MICROSTATES}
        for state, mass in masses[term].items():
            minus, plus = mf.TRANSITIONS[state]
            advanced[minus] += float(mass) * (1.0 - p_plus)
            advanced[plus] += float(mass) * p_plus
        residuals[term] = max(abs(advanced[state] - float(masses[term][state]))
                              for state in mf.MICROSTATES)
    return probabilities, residuals


def _make_controller(arm, profile):
    if arm == STATIONARY_ARM:
        with _safe_path_resolution():
            return candidate._fresh_controller("stationary_banks_same_play", profile)[0]
    return fixed._fresh_dynamic_controller(profile)


def _run_case(case, arm, cfg, profile, provenance_sha256):
    model = cfg["model"]
    regime = legacy._regime({"model": {
        "target": model["target"], "error_delay_steps": model["error_delay_steps"],
        "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
        "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
    plant = legacy._LongHorizonTank(regime, int(case["seed"]), STEPS)
    sensor_wave_sha256 = legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    stationary_arm = arm == STATIONARY_ARM
    controller = _make_controller(arm, profile)
    with _safe_path_resolution():
        conditioner = CommonOutputConditioner()
    deadband = candidate._deadband(profile)
    play_state = 0.0
    gamma = float(model["correction_gain"])
    u_ff = float(model["nominal_feedforward_normalized"])
    dt, target = float(model["dt_seconds"]), float(model["target"])
    reset_enabled = arm != PRIMARY_BASELINE
    traces = {name: [] for name in TRACE_NAMES}
    reset_count = latent_outside = plant_clips = command_saturations = conditioner_saturations = 0
    latent_min, latent_max = float("inf"), float("-inf")
    dynamic_min_mass, dynamic_max_mass_error = float("inf"), 0.0
    stationary_min_mass, stationary_max_mass_error, stationary_max_residual = float("inf"), 0.0, 0.0

    for _ in range(STEPS):
        observation = tuple(float(value) for value in plant.observe())
        observed_error = observation[0]
        requested_inputs = _requested_inputs(observation)
        if stationary_arm:
            q_dynamic, q_steady = None, float(controller.command(observation))
            # Read the same current memberships used by the original stationary controller.
            _, fis_result, projection = fast._wave17_effective_evaluate(
                requested_inputs, controller.profile, controller.coverage_knobs)
            confidence = {term: float(mu) for term, mu in fis_result.term_confidences}
            effective_inputs = projection.get("effective_inputs", requested_inputs)
            stationary_masses = controller.last_stationary
            probabilities, stationary_residuals = _stationary_residuals(
                stationary_masses, confidence, controller.terms)
            stationary_mass_trace = [[float(stationary_masses[term][state]) for state in mf.MICROSTATES]
                                      for term in controller.terms]
            dynamic_mass_trace = None
            dynamic_step_index = int(controller.base.mean_field.step_index)
            if dynamic_step_index != 0:
                raise ValueError("stationary arm unexpectedly advanced dynamic source banks")
            stationary_min_mass = min(stationary_min_mass,
                min(float(mass) for bank in stationary_masses.values() for mass in bank.values()))
            stationary_mass_error = max(abs(sum(float(x) for x in bank.values()) - 1.0)
                                        for bank in stationary_masses.values())
            stationary_max_mass_error = max(stationary_max_mass_error, stationary_mass_error)
            stationary_max_residual = max(stationary_max_residual,
                                          max(stationary_residuals.values(), default=0.0))
            q_before = q_steady
        else:
            q_dynamic = float(controller.command(observation))
            q_steady = None
            evidence = controller.mean_field.diagnostics["term_evidence"]
            confidence = {term: float(evidence[term]["mu"]) for term in controller.terms}
            projection = controller.diagnostics.get("coverage_projection", {})
            effective_inputs = projection.get("effective_inputs", requested_inputs)
            masses = controller.mean_field.mass
            dynamic_mass_trace = [[float(masses[term][state]) for state in mf.MICROSTATES]
                                  for term in controller.terms]
            stationary_mass_trace, stationary_residuals = None, None
            dynamic_min_mass = min(dynamic_min_mass,
                min(float(x) for bank in masses.values() for x in bank.values()))
            dynamic_mass_error = max(abs(sum(float(x) for x in bank.values()) - 1.0)
                                     for bank in masses.values())
            dynamic_max_mass_error = max(dynamic_max_mass_error, dynamic_mass_error)
            dynamic_step_index = int(controller.mean_field.step_index)
            if dynamic_step_index != plant.i + 1:
                raise ValueError("dynamic source banks must advance once per physical step")
            q_before = q_dynamic

        previous_play = float(play_state)
        reset_guard_product = observed_error * previous_play
        reset_command_product = observed_error * q_before
        post, branch, previous_used, reset_applied = _apply_play(
            q_before, previous_play, observed_error, deadband, reset_enabled)
        play_state = post
        reset_count += int(reset_applied)
        correction = gamma * post
        _, unbounded_normalized, requested = prior_reset._conditioned_target_request(u_ff, correction)
        unbounded_controller_units = 85.0 * u_ff + correction
        command_saturations += int(requested != unbounded_controller_units)
        conditioned = conditioner.condition(ControllerProposal(requested, False, None, ()), dt)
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
            "reset_guard_product": reset_guard_product, "reset_command_product": reset_command_product,
            "reset_enabled": reset_enabled, "reset_applied": reset_applied,
            "previous_play_used": previous_used, "q_before_play": q_before,
            "q_dynamic": q_dynamic, "q_steady": q_steady, "beta_absent": True,
            "selected_beta": None, "post_play_correction": post, "play_branch": branch,
            "gamma_correction": correction, "unbounded_normalized_request": unbounded_normalized,
            "target_command": requested, "conditioned_command": conditioned.command,
            "normalized_command": normalized, "delayed_command": delayed,
            "inflow": inflow, "outflow": outflow, "dynamic_step_index": dynamic_step_index,
            "dynamic_bank_mass": dynamic_mass_trace, "stationary_bank_mass": stationary_mass_trace,
            "stationary_residuals": ([float(stationary_residuals[term]) for term in controller.terms]
                                      if stationary_arm else None),
            "requested_inputs": requested_inputs, "effective_inputs": effective_inputs,
            "projection_applied": effective_inputs != requested_inputs,
            "term_confidences": [float(confidence[term]) for term in
                                 (controller.terms if stationary_arm else controller.terms)],
        }
        for name in TRACE_NAMES:
            traces[name].append(values[name])

    metrics = legacy._metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
                              command_saturations, conditioner_saturations)
    commands = [float(value) for value in traces["normalized_command"]]
    posts = [float(value) for value in traces["post_play_correction"]]
    q_before_values = [float(value) for value in traces["q_before_play"]]
    requests = [float(value) for value in traces["unbounded_normalized_request"]]
    delayed_values = [float(value) for value in traces["delayed_command"]]
    maximum_jump = lambda values: max(abs(values[index] - values[index - 1])
                                      for index in range(1, STEPS))
    preplay_request = [(85.0 * u_ff + gamma * q) / 85.0 for q in q_before_values]
    metrics.update({
        "reset_count": reset_count,
        "pre_play_normalized_request_tv": sum(abs(preplay_request[i] - preplay_request[i - 1])
                                               for i in range(1, STEPS)),
        "maximum_executed_final_normalized_command_step_jump": maximum_jump(commands),
        "maximum_post_play_correction_step_jump_controller_units": maximum_jump(posts),
        "maximum_unbounded_normalized_request_step_jump": maximum_jump(requests),
        "maximum_applied_pump_command_step_jump": maximum_jump(delayed_values),
        "startup_zero_to_first_final_command_jump_sensitivity": abs(commands[0]),
        "startup_zero_to_first_post_play_jump_controller_units_sensitivity": abs(posts[0]),
        "terminal_signed_state_bias": float(traces["state"][-1]) - target,
        "dynamic_bank_minimum_mass": dynamic_min_mass if not stationary_arm else None,
        "dynamic_bank_max_mass_sum_error": dynamic_max_mass_error if not stationary_arm else None,
        "stationary_bank_minimum_mass": stationary_min_mass if stationary_arm else None,
        "stationary_bank_max_mass_sum_error": stationary_max_mass_error if stationary_arm else None,
        "stationary_bank_max_piP_residual": stationary_max_residual if stationary_arm else None,
        "maximum_true_absolute_level_error": max(abs(float(x) - target) for x in traces["state"]),
        "play_operator_calls": STEPS,
        "finite": bool(metrics["finite"] and all(math.isfinite(value)
                                                   for value in legacy._numeric_values(traces))),
    })
    return {"case": case, "arm": arm, "gamma": gamma, "status": "ok", "metrics": metrics,
            "traces": traces, "sensor_wave_sha256": sensor_wave_sha256,
            "provenance_sha256": provenance_sha256}


def _numeric_values(value):
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numeric_values(item)]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numeric_values(item)]
    return []


def _validate_rows(rows, protocol):
    expected = {(entry["case"]["case_id"], entry["arm"]): entry["case"]
                for entry in protocol["roster"]}
    seen = set()
    deadband = candidate._deadband(fixed._load_profile())
    for row in rows:
        case_id, arm = row.get("case", {}).get("case_id"), row.get("arm")
        key = (case_id, arm)
        if key not in expected or key in seen or row.get("status") != "ok":
            raise ValueError("failed, duplicate, or out-of-roster confirmation checkpoint")
        if row.get("case") != expected[key] or row.get("provenance_sha256") != protocol["provenance_sha256"]:
            raise ValueError("confirmation case descriptor or provenance mismatch")
        traces = row.get("traces", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS for name in TRACE_NAMES):
            raise ValueError("confirmation checkpoint lacks a required 600-step trace")
        if not row.get("metrics", {}).get("finite") or not all(
                math.isfinite(value) for value in _numeric_values(traces)):
            raise ValueError("confirmation checkpoint is nonfinite")
        is_stationary = arm == STATIONARY_ARM
        is_reset = arm != PRIMARY_BASELINE
        if any(value is not True for value in traces["beta_absent"]):
            raise ValueError("a beta blend was introduced into the confirmation arms")
        replay_state = 0.0
        for index in range(STEPS):
            e = float(traces["observed_error"][index])
            old = float(traces["previous_play_state"][index])
            q = float(traces["q_before_play"][index])
            if is_reset:
                used, reset_applied = _reset_previous_play(e, old, q)
            else:
                used, reset_applied = old, False
            if bool(traces["reset_applied"][index]) != reset_applied:
                raise ValueError("reset trace differs from the strict frozen guard")
            if float(traces["previous_play_used"][index]) != used:
                raise ValueError("play used a previous state different from the frozen reset rule")
            if float(traces["previous_play_state"][index]) != replay_state:
                raise ValueError("saved play-memory trace is discontinuous")
            _, replay_post, replay_branch = fast.wave20_play_step(q, used, deadband, (-85.0, 85.0))
            if float(traces["post_play_correction"][index]) != float(replay_post):
                raise ValueError("play trace does not replay exactly")
            if traces["play_branch"][index] != replay_branch:
                raise ValueError("play branch trace does not replay exactly")
            replay_state = float(replay_post)
            expected_step = 0 if is_stationary else index + 1
            if int(traces["dynamic_step_index"][index]) != expected_step:
                raise ValueError("dynamic bank step count does not match arm architecture")
            if is_stationary:
                banks = traces["stationary_bank_mass"][index]
                residuals = traces["stationary_residuals"][index]
                if not isinstance(banks, list) or len(banks) != 7 or not isinstance(residuals, list) or len(residuals) != 7:
                    raise ValueError("stationary arm is missing its seven stationary bank checks")
                if max(abs(sum(float(x) for x in bank) - 1.0) for bank in banks) > 1e-10:
                    raise ValueError("stationary bank mass does not sum to one")
                if max(float(x) for x in residuals) > 1e-9:
                    raise ValueError("stationary piP residual exceeds tolerance")
            elif not isinstance(traces["dynamic_bank_mass"][index], list):
                raise ValueError("dynamic arm is missing its source-bank trace")
        seen.add(key)
    return seen


def _paired_change(new_value, old_value):
    absolute = float(new_value) - float(old_value)
    relative = None if float(old_value) == 0.0 else absolute / float(old_value)
    return {"absolute": absolute, "relative": relative}


def _quantile_order_statistic(values, index):
    ordered = sorted(float(value) for value in values)
    return ordered[index]


def _paired_bootstrap(case_rows, new_arm, old_arm, metrics, sample_indices):
    per_metric = {}
    for metric in metrics:
        absolute_changes, relative_changes = [], []
        for case in case_rows:
            new = float(case[new_arm]["metrics"][metric])
            old = float(case[old_arm]["metrics"][metric])
            change = _paired_change(new, old)
            absolute_changes.append(change["absolute"])
            relative_changes.append(change["relative"])
        bootstrap_abs, bootstrap_rel = [], []
        for indices in sample_indices:
            bootstrap_abs.append(statistics.median(absolute_changes[index] for index in indices))
            if all(value is not None for value in relative_changes):
                bootstrap_rel.append(statistics.median(relative_changes[index] for index in indices))
        per_metric[metric] = {
            "absolute_changes": absolute_changes,
            "relative_changes": relative_changes,
            "median_absolute_change": statistics.median(absolute_changes),
            "median_relative_change": (statistics.median(relative_changes)
                                       if all(value is not None for value in relative_changes) else None),
            "bootstrap_95pct_median_absolute_change": [
                _quantile_order_statistic(bootstrap_abs, 250),
                _quantile_order_statistic(bootstrap_abs, 9750)],
            "bootstrap_95pct_median_relative_change": ([
                _quantile_order_statistic(bootstrap_rel, 250),
                _quantile_order_statistic(bootstrap_rel, 9750)] if bootstrap_rel else None),
        }
    return per_metric


def _case_table_row(row):
    output = {"case_id": row["case"]["case_id"], "arm": row["arm"], "source": "new"}
    output.update(row["case"])
    output.update(row["metrics"])
    return output


def _passes_primary_gate(median_relative_iae, median_relative_tv, physical_failures):
    return (median_relative_iae is not None and median_relative_iae <= -0.10
            and median_relative_tv is not None and median_relative_tv <= 0.10
            and not physical_failures)


def _summarize(rows, cfg, novelty):
    by_case_arm = {(row["case"]["case_id"], row["arm"]): row for row in rows}
    cases = []
    for case in cfg["cases"]:
        cases.append({arm: by_case_arm[(case["case_id"], arm)] for arm in ARMS})
    rng = random.Random(BOOTSTRAP_SEED)
    sample_indices = [[rng.randrange(len(cases)) for _ in range(len(cases))]
                      for _ in range(BOOTSTRAP_REPLICATES)]
    pair_definitions = (
        ("dynamic_reset_minus_dynamic_no_reset", PRIMARY_ARM, PRIMARY_BASELINE),
        ("dynamic_reset_minus_stationary_reset", PRIMARY_ARM, STATIONARY_ARM),
    )
    comparisons, paired_rows = {}, []
    for name, new_arm, old_arm in pair_definitions:
        comparisons[name] = _paired_bootstrap(cases, new_arm, old_arm, COMPARISON_METRICS, sample_indices)
        for index, case in enumerate(cfg["cases"]):
            cell = cases[index]
            values = {"case_id": case["case_id"], "comparison": name, "new_arm": new_arm, "old_arm": old_arm}
            for metric in COMPARISON_METRICS:
                change = _paired_change(cell[new_arm]["metrics"][metric], cell[old_arm]["metrics"][metric])
                values[metric + "_absolute_change"] = change["absolute"]
                values[metric + "_relative_change"] = change["relative"]
            paired_rows.append(values)

    primary = comparisons["dynamic_reset_minus_dynamic_no_reset"]
    median_relative_iae = primary["whole_horizon_true_state_iae"]["median_relative_change"]
    median_relative_tv = primary["whole_horizon_normalized_command_tv"]["median_relative_change"]
    reset_rows = [by_case_arm[(case["case_id"], PRIMARY_ARM)] for case in cfg["cases"]]
    physical_failures = []
    for row in reset_rows:
        metrics = row["metrics"]
        failures = []
        if not metrics["finite"]:
            failures.append("nonfinite")
        if metrics["latent_out_of_range_updates"] != 0:
            failures.append("latent_out_of_range_updates")
        if metrics["plant_clipping_count"] != 0:
            failures.append("plant_clipping_count")
        if metrics["tail100_in_band_count"] != 100:
            failures.append("tail100_not_fully_in_band")
        if failures:
            physical_failures.append({"case_id": row["case"]["case_id"], "failures": failures})
    all_arm_physical_failures = []
    for row in rows:
        metrics = row["metrics"]
        failures = []
        if not metrics["finite"]:
            failures.append("nonfinite")
        if metrics["latent_out_of_range_updates"] != 0:
            failures.append("latent_out_of_range_updates")
        if metrics["plant_clipping_count"] != 0:
            failures.append("plant_clipping_count")
        if metrics["tail100_in_band_count"] != 100:
            failures.append("tail100_not_fully_in_band")
        if failures:
            all_arm_physical_failures.append({"case_id": row["case"]["case_id"],
                                              "arm": row["arm"], "failures": failures})
    individual_iae_misses, individual_tv_misses = [], []
    unfavorable = []
    unfavorable_architecture = []
    for index, case in enumerate(cfg["cases"]):
        comparison = cases[index]
        baseline, reset = comparison[PRIMARY_BASELINE]["metrics"], comparison[PRIMARY_ARM]["metrics"]
        iae_change = _paired_change(reset["whole_horizon_true_state_iae"], baseline["whole_horizon_true_state_iae"])
        tv_change = _paired_change(reset["whole_horizon_normalized_command_tv"], baseline["whole_horizon_normalized_command_tv"])
        post_change = _paired_change(reset["post_event_true_state_iae"], baseline["post_event_true_state_iae"])
        if iae_change["relative"] is not None and iae_change["relative"] > -0.10:
            individual_iae_misses.append(case["case_id"])
        if tv_change["relative"] is not None and tv_change["relative"] > 0.10:
            individual_tv_misses.append(case["case_id"])
        flags = []
        if iae_change["absolute"] > 0.0:
            flags.append("whole_horizon_iae_increased")
        if tv_change["absolute"] > 0.0:
            flags.append("final_tv_increased")
        if post_change["absolute"] > 0.0:
            flags.append("post_event_iae_increased")
        failure = next((entry["failures"] for entry in physical_failures
                        if entry["case_id"] == case["case_id"]), [])
        if failure:
            flags.append("physical_admissibility_failure")
        if flags:
            unfavorable.append({"case_id": case["case_id"], "indicators": flags,
                                "physical_failures": failure})
        stationary = comparison[STATIONARY_ARM]["metrics"]
        architecture_flags = []
        if reset["whole_horizon_true_state_iae"] - stationary["whole_horizon_true_state_iae"] > 0.0:
            architecture_flags.append("dynamic_reset_whole_horizon_iae_higher")
        if reset["whole_horizon_normalized_command_tv"] - stationary["whole_horizon_normalized_command_tv"] > 0.0:
            architecture_flags.append("dynamic_reset_final_tv_higher")
        if reset["post_event_true_state_iae"] - stationary["post_event_true_state_iae"] > 0.0:
            architecture_flags.append("dynamic_reset_post_event_iae_higher")
        for row in (comparison[PRIMARY_ARM], comparison[STATIONARY_ARM]):
            if any(entry["case_id"] == case["case_id"] and entry["arm"] == row["arm"]
                   for entry in all_arm_physical_failures):
                architecture_flags.append("physical_admissibility_failure_" + row["arm"])
        if architecture_flags:
            unfavorable_architecture.append({"case_id": case["case_id"],
                                             "indicators": architecture_flags})
    primary_pass = _passes_primary_gate(median_relative_iae, median_relative_tv, physical_failures)
    return {
        "thirty_six_row_table": [_case_table_row(row) for row in rows],
        "paired_comparisons": comparisons,
        "per_case_primary_changes": [paired_rows[index] for index in range(12)],
        "per_case_dynamic_reset_minus_stationary_reset_changes": paired_rows[12:],
        "primary_gate": {
            "median_relative_iae_change": median_relative_iae,
            "median_relative_final_tv_change": median_relative_tv,
            "all_12_dynamic_reset_rows_physically_admissible": not physical_failures,
            "physical_failure_cases": physical_failures,
            "all_arm_physical_failure_rows": all_arm_physical_failures,
            "individual_iae_10pct_threshold_misses": individual_iae_misses,
            "individual_tv_10pct_threshold_misses": individual_tv_misses,
            "passes_frozen_primary_gate": bool(primary_pass),
            "individual_case_thresholds_are_not_gates": True,
            "bootstrap_intervals_are_not_gates": True,
        },
        "unfavorable_dynamic_reset_cases": unfavorable,
        "unfavorable_dynamic_reset_vs_stationary_cases": unfavorable_architecture,
        "novelty_audit": novelty,
        "interpretation_limit": "The fixed 12-case factorial confirmation supports claims only for these tested conditions. Dynamic reset versus stationary reset is a descriptive architecture comparison; no temporal advantage is claimed unless the paired results support it.",
        "bootstrap_definition": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
            "same_case_index_resamples_across_metrics_and_comparisons": True,
            "confidence": 0.95, "quantile_order_statistics_zero_based": [250, 9750],
            "interval_gate": False},
    }, paired_rows


def run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists():
        raise RuntimeError("confirmation report already exists; refusing overwrite")
    novelty = _validate_novelty(cfg)
    existing = []
    if RAW_PATH.exists():
        with RAW_PATH.open("r", encoding="utf-8") as stream:
            existing = [json.loads(line) for line in stream if line.strip()]
        _validate_rows(existing, protocol)
    by_key = {(row["case"]["case_id"], row["arm"]): row for row in existing}
    profile = fixed._load_profile()
    for entry in protocol["roster"]:
        key = (entry["case"]["case_id"], entry["arm"])
        if key in by_key:
            continue
        with candidate._isolated_projection_cache():
            row = _run_case(entry["case"], entry["arm"], cfg, profile,
                            protocol["provenance_sha256"])
        _validate_rows([row], protocol)
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_key[key] = row
    rows = [by_key[(case["case_id"], arm)] for case in cfg["cases"] for arm in ARMS]
    _validate_rows(rows, protocol)
    for case in cfg["cases"]:
        hashes = {by_key[(case["case_id"], arm)]["sensor_wave_sha256"] for arm in ARMS}
        if len(hashes) != 1:
            raise ValueError("arms do not share the saved sensor innovation stream for {}".format(case["case_id"]))
    current_sources = _source_map(cfg)
    if current_sources != protocol["provenance"]:
        raise RuntimeError("a frozen confirmation source or historical input changed during the run")
    summary, paired_rows = _summarize(rows, cfg, novelty)
    report = {
        "schema": "tank-play-reset-confirmation-report-v1",
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "config_sha256": protocol["config_sha256"],
        "provenance_sha256": protocol["provenance_sha256"],
        "unchanged_source_and_historical_input_hashes_before_and_after": current_sources,
        "summary": summary,
        "new_run_metrics": [{"case_id": row["case"]["case_id"], "arm": row["arm"],
                             "metrics": row["metrics"]} for row in rows],
        "scope": ["Exactly 36 new 600-step trajectories: 12 factorial cases x three arms.",
                  "All arms within case reuse the same sensor innovation stream.",
                  "Dynamic arms advance the original banks once per physical step; stationary arm does not advance dynamic banks.",
                  "Each arm has one original alpha=.75 play update per physical step; two reset arms use the strict pre-play guard.",
                  "No tuning, confirmation retuning, or modification of old controller, plant, config, or results."],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    rows_for_csv = summary["thirty_six_row_table"]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_for_csv[0]))
        writer.writeheader()
        writer.writerows(rows_for_csv)
    with PAIRED_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true", help="freeze the confirmation protocol without simulation")
    group.add_argument("--run", action="store_true", help="execute the 36 frozen confirmation rows")
    args = parser.parse_args(argv)
    freeze_protocol() if args.freeze else run()


if __name__ == "__main__":
    main()
