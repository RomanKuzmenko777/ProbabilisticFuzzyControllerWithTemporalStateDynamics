"""Causal noisy-level rate-estimation diagnostic on three frozen tank cases.

Freeze and obtain independent review plus explicit authorization before
``--run``. The estimator consumes only delayed raw level measurements; exactly
twelve new 600-step trajectories are permitted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
from collections import deque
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
    from src.experiments import tank_parallel_steady_channel as fixed
    from src.experiments import tank_49rule_two_stage as legacy
    from src.experiments import tank_49rule_candidate as candidate
    from src.experiments import r29f_fast_search as fast
    from src.experiments import mean_field_pfc as mf
    from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
    from src.stochastic.source_virtual_actuator import csharp_cf_to_probability
finally:
    Path.resolve = _ORIGINAL_RESOLVE


ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_measured_rate_robustness_20261014.json"
OUTPUT_DIR = ROOT / "results" / "tank_measured_rate_robustness_20261014"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
STEPS = 600
WINDOW = 5
RATE_SCALE = 0.8
MEASUREMENT_DELAY_STEPS = 2
METHODS = ("dynamic_v1", "stationary_banks_same_play")
RATE_SOURCES = ("estimated", "ideal_reference")
ARMS = (
    ("dynamic_v1_estimated_rate", "dynamic_v1", "estimated"),
    ("dynamic_v1_ideal_rate", "dynamic_v1", "ideal_reference"),
    ("stationary_estimated_rate", "stationary_banks_same_play", "estimated"),
    ("stationary_ideal_rate", "stationary_banks_same_play", "ideal_reference"),
)
NOVELTY_INPUTS = (
    "config/tank_play_reset_20261013.json",
    "config/tank_49rule_two_stage_20261013.json",
    "config/tank_play_reset_confirmation_20261014.json",
)
TRACE_NAMES = ("state state_before latent_state observation driver_observation observed_error ideal_rate_original"
               " true_v_pre_step controller_rate_source controller_rate_input rate_estimate_raw"
               " rate_estimate_normalized_unclipped rate_estimate_clipped rate_estimate_mature"
               " rate_estimator_buffer_count rate_estimator_buffer_sample_ids"
               " rate_estimator_buffer_timestamps rate_estimator_buffer_levels"
               " measurement_sample_id_generated measurement_generated_timestamp"
               " measurement_generated_tick measurement_raw_level sensor_noise sensor_outlier"
               " measurement_sample_id_delivered measurement_delivered_timestamp"
               " measurement_delivery_tick previous_play_state reset_guard_previous_product"
               " reset_guard_command_product reset_applied previous_play_used q_before_play q_dynamic"
               " q_steady post_play_correction play_branch gamma_correction unbounded_normalized_request"
               " target_command conditioned_command normalized_command delayed_command inflow outflow"
               " dynamic_step_index dynamic_bank_mass stationary_bank_mass stationary_residuals"
               " requested_inputs effective_inputs projection_applied term_confidences").split()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _descriptor(case):
    return (float(case["initial_state"]), float(case["external_flow"]),
            float(case["sensor_noise_std"]), int(case["control_delay_steps"]))


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    original = json.loads((ROOT / "config/tank_play_reset_20261013.json").read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-measured-rate-robustness-v1":
        raise ValueError("measured-rate schema mismatch")
    if not (cfg["cases"] == [
        {"case_id":"MR1","initial_state":0.30,"external_flow":0.065,"sensor_noise_std":0.012,"control_delay_steps":6,"seed":2026101471},
        {"case_id":"MR2","initial_state":0.65,"external_flow":-0.045,"sensor_noise_std":0.022,"control_delay_steps":8,"seed":2026101472},
        {"case_id":"MR3","initial_state":0.80,"external_flow":0.095,"sensor_noise_std":0.030,"control_delay_steps":10,"seed":2026101473},
    ]):
        raise ValueError("measured-rate roster/seed assignment changed")
    model, base = cfg["model"], original["model"]
    for key in ("target", "dt_seconds", "steps", "error_delay_steps", "gain", "effectiveness_loss",
                "external_flow_event_steps", "nominal_feedforward_normalized", "correction_gain"):
        if model[key] != base[key]:
            raise ValueError("measured-rate study changed original model parameter {}".format(key))
    if (int(model["steps"]) != STEPS or float(model["correction_gain"]) != 0.25
            or float(model["play_alpha"]) != 0.75 or float(model["play_deadband_controller_units"]) != 1.5
            or model["conditioner"] != base["conditioner"]):
        raise ValueError("measured-rate play/conditioner/model parameter mismatch")
    expected_arms = [{"arm": name, "method": method, "rate_source": source}
                     for name, method, source in ARMS]
    if (cfg.get("arms") != expected_arms or cfg.get("methods") != list(METHODS)
            or cfg.get("rate_sources") != list(RATE_SOURCES)):
        raise ValueError("measured-rate four-arm roster mismatch")
    estimator = cfg["sensor_and_estimator"]
    if (int(estimator["delivery_delay_steps"]) != MEASUREMENT_DELAY_STEPS
            or int(estimator["window_samples"]) != WINDOW
            or float(estimator["sample_dt_seconds"]) != float(model["dt_seconds"])):
        raise ValueError("measured-rate causal delivery/window parameters changed")
    return cfg


def _historical_cases(path):
    data = json.loads((ROOT / path).read_text(encoding="utf-8"))
    if data.get("schema") == "tank-play-reset-v1":
        return list(data["cases"])
    if data.get("schema") == "tank-49rule-two-stage-v1":
        return (list(data["calibration"]["cases"])
                + list(data["confirmation_plan_frozen_before_calibration"]["cases"]))
    if data.get("schema") == "tank-play-reset-confirmation-v1":
        return list(data["cases"])
    raise ValueError("unexpected novelty-audit config schema: {}".format(path))


def _novelty_audit(cfg):
    historical = []
    for path in cfg["novelty_inputs"]:
        historical.extend(_historical_cases(path))
    old_seeds = {int(case["seed"]) for case in historical}
    old_descriptors = {_descriptor(case) for case in historical}
    new_seeds = [int(case["seed"]) for case in cfg["cases"]]
    new_descriptors = [_descriptor(case) for case in cfg["cases"]]
    if (len(set(new_seeds)) != 3 or old_seeds.intersection(new_seeds)
            or len(set(new_descriptors)) != 3 or old_descriptors.intersection(new_descriptors)):
        raise ValueError("new measured-rate seeds/descriptors overlap historical CAL/RCONF designs")
    return {"historical_config_case_entries_checked_for_novelty_only": len(historical),
            "historical_unique_seeds": len(old_seeds), "new_case_count": 3,
            "new_seed_min": min(new_seeds), "new_seed_max": max(new_seeds),
            "new_descriptor_count": len(new_descriptors), "seed_and_descriptor_disjoint": True,
            "historical_outcomes_read": False}


def _physical_authority_audit(cfg):
    target = float(cfg["model"]["target"])
    outflow = 0.32 * math.sqrt(target)
    result = []
    for case in cfg["cases"]:
        flow = float(case["external_flow"])
        required = ((outflow - flow) / 0.9) ** 2
        if not 0.0 < required < 1.0:
            raise ValueError("MR case lacks strict physical actuator authority at target")
        result.append({"case_id": case["case_id"], "external_flow": flow,
                       "equilibrium_normalized_command": required,
                       "strict_actuator_margin": min(required, 1.0 - required)})
    return {"target": target, "target_outflow": outflow, "cases": result,
            "scope_limit": "Target equilibrium flow authority only; not a closed-loop stability proof."}


def _source_map(cfg):
    sources = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing frozen measured-rate provenance input: {}".format(relative))
        sources[relative] = _sha256(path)
    return sources


def _roster(cfg):
    return [{"case": case, "arm": arm, "method": method, "rate_source": source}
            for case in cfg["cases"] for arm, method, source in ARMS]


class CausalDelayedMeasurementChannel:
    """Tick-indexed transport; it never reads plant state or estimator state."""
    def __init__(self, delay_steps):
        self.delay_steps = int(delay_steps)
        self.pending = []

    def enqueue(self, sample_id, timestamp_seconds, measured_level, generated_tick):
        self.pending.append({"sample_id": int(sample_id), "timestamp_seconds": float(timestamp_seconds),
                             "measured_level": float(measured_level),
                             "delivery_tick": int(generated_tick) + self.delay_steps})

    def release(self, tick):
        due = [row for row in self.pending if row["delivery_tick"] == int(tick)]
        if any(row["delivery_tick"] < int(tick) for row in self.pending):
            raise ValueError("measurement delivery queue skipped a due tick")
        self.pending = [row for row in self.pending if row["delivery_tick"] > int(tick)]
        return due


class FiveSampleRateEstimator:
    """OLS slope over only five explicitly received noisy-level measurements."""
    def __init__(self, window=WINDOW, scale=RATE_SCALE):
        self.window = int(window)
        self.scale = float(scale)
        self.samples = deque(maxlen=self.window)
        self.last_sample_id = None

    def receive(self, sample_id, timestamp_seconds, measured_level):
        sample_id = int(sample_id)
        if self.last_sample_id is not None and sample_id <= self.last_sample_id:
            raise ValueError("delivered measurement sample IDs must increase")
        self.samples.append((sample_id, float(timestamp_seconds), float(measured_level)))
        self.last_sample_id = sample_id

    def estimate(self):
        if len(self.samples) < self.window:
            return {"mature": False, "sample_count": len(self.samples), "velocity": 0.0,
                    "normalized_unclipped": 0.0, "normalized_clipped": 0.0,
                    "clipped": False, "sample_ids": [sample[0] for sample in self.samples],
                    "timestamps": [sample[1] for sample in self.samples],
                    "levels": [sample[2] for sample in self.samples]}
        timestamps = [sample[1] for sample in self.samples]
        levels = [sample[2] for sample in self.samples]
        mean_t = sum(timestamps) / len(timestamps)
        mean_m = sum(levels) / len(levels)
        numerator = sum((t - mean_t) * (m - mean_m) for t, m in zip(timestamps, levels))
        denominator = sum((t - mean_t) ** 2 for t in timestamps)
        if denominator <= 0.0:
            raise ValueError("OLS slope requires distinct delivered sample timestamps")
        velocity = numerator / denominator
        normalized = velocity / self.scale
        clipped = min(1.0, max(-1.0, normalized))
        return {"mature": True, "sample_count": len(self.samples), "velocity": velocity,
                "normalized_unclipped": normalized, "normalized_clipped": clipped,
                "clipped": clipped != normalized,
                "sample_ids": [sample[0] for sample in self.samples],
                "timestamps": list(timestamps), "levels": list(levels)}


def _raw_noisy_level(plant_level, noise, outlier):
    """Sensor sign follows e=(target - level + noise + outlier)/scale."""
    return float(plant_level) - float(noise) - float(outlier)


def _driver_observation(original_observation, rate_input):
    """Preserve e and replace only the paired rate components."""
    return (float(original_observation[0]), -float(rate_input), float(rate_input))


def _reset_previous_play(observed_error, previous_play, q_before_play):
    e, old, q = float(observed_error), float(previous_play), float(q_before_play)
    reset = e * old < 0.0 and e * q >= 0.0
    return (0.0 if reset else old), reset


def _play_once(q, previous_play, observed_error, width):
    used, reset = _reset_previous_play(observed_error, previous_play, q)
    _, post, branch = fast.wave20_play_step(float(q), used, width, (-85.0, 85.0))
    return float(post), branch, float(used), bool(reset)


def _stationary_residuals(masses, confidences, terms):
    residuals = {}
    for term in terms:
        p_plus = csharp_cf_to_probability(2.0 * float(confidences[term]) - 1.0)
        advanced = {state: 0.0 for state in mf.MICROSTATES}
        for state, mass in masses[term].items():
            minus, plus = mf.TRANSITIONS[state]
            advanced[minus] += float(mass) * (1.0 - p_plus)
            advanced[plus] += float(mass) * p_plus
        residuals[term] = max(abs(advanced[state] - float(masses[term][state]))
                              for state in mf.MICROSTATES)
    return residuals


def _plan_payload(cfg):
    sources = _source_map(cfg)
    novelty = _novelty_audit(cfg)
    authority = _physical_authority_audit(cfg)
    return {"schema": "tank-measured-rate-robustness-protocol-v1", "config": cfg,
            "config_sha256": _sha256(CONFIG_PATH), "roster": _roster(cfg),
            "provenance": sources, "provenance_sha256": _canonical_sha(sources),
            "novelty_audit": novelty, "physical_authority_audit": authority,
            "python": platform.python_version(), "new_run_count": 12,
            "case_count": 3, "arms_per_case": 4,
            "sensor_channel": {"delay_steps": MEASUREMENT_DELAY_STEPS,
                               "mature_first_physical_tick_zero_based": 6,
                               "mature_samples_per_run": 594,
                               "startup_samples_per_run": 6,
                               "rate_window_samples": WINDOW,
                               "slope": "OLS on delivered raw measured level vs original sample timestamps",
                               "estimator_api_excludes_plant_state_and_velocity": True},
            "checkpoint_policy": "Exactly one validated 600-step row per case/method/rate source; preserve rows on technical failure; no replacement cases."}


def freeze_protocol():
    cfg = _load_config()
    payload = _plan_payload(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("existing measured-rate protocol differs; refusing overwrite")
        return payload
    if any(OUTPUT_DIR.iterdir()):
        raise RuntimeError("nonempty measured-rate directory lacks frozen protocol")
    (OUTPUT_DIR / "config_frozen.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                             encoding="utf-8")
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("measured-rate protocol is not frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if frozen != _plan_payload(cfg):
        raise RuntimeError("measured-rate config/source/novelty/authority changed after freeze")
    return frozen


def _make_controller(method, profile):
    if method == "dynamic_v1":
        return fixed._fresh_dynamic_controller(profile)
    if method == "stationary_banks_same_play":
        with _safe_path_resolution():
            return candidate._fresh_controller("stationary_banks_same_play", profile)[0]
    raise ValueError("unknown measured-rate controller method")


def _run_case(case, arm, cfg, profile, provenance_sha256):
    arm_spec = next(entry for entry in ARMS if entry[0] == arm)
    _, method, rate_source = arm_spec
    model = cfg["model"]
    regime = legacy._regime({"model": {
        "target": model["target"], "error_delay_steps": model["error_delay_steps"],
        "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
        "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
    plant = legacy._LongHorizonTank(regime, int(case["seed"]), STEPS)
    sensor_wave_sha256 = legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    controller = _make_controller(method, profile)
    with _safe_path_resolution():
        conditioner = CommonOutputConditioner()
    deadband = candidate._deadband(profile)
    gamma = float(model["correction_gain"])
    u_ff = float(model["nominal_feedforward_normalized"])
    dt, target = float(model["dt_seconds"]), float(model["target"])
    measurement_channel = CausalDelayedMeasurementChannel(MEASUREMENT_DELAY_STEPS)
    estimator = FiveSampleRateEstimator(WINDOW, RATE_SCALE)
    play_state = 0.0
    traces = {name: [] for name in TRACE_NAMES}
    reset_count = latent_outside = plant_clips = command_saturations = conditioner_saturations = 0
    estimator_clip_count = 0
    latent_min, latent_max = float("inf"), float("-inf")
    dynamic_min_mass, dynamic_max_mass_error = float("inf"), 0.0
    stationary_min_mass, stationary_max_mass_error, stationary_max_residual = float("inf"), 0.0, 0.0

    for _ in range(STEPS):
        tick = int(plant.i)
        state_before, true_v_pre_step = float(plant.x), float(plant.v)
        sensor_noise, sensor_outlier = (float(value) for value in plant.observation_corruption[tick])
        raw_level = _raw_noisy_level(state_before, sensor_noise, sensor_outlier)
        measurement_channel.enqueue(tick, tick * dt, raw_level, tick)
        delivered = measurement_channel.release(tick)
        if len(delivered) > 1:
            raise ValueError("unexpected multiple measurement arrivals in one physical tick")
        for sample in delivered:
            estimator.receive(sample["sample_id"], sample["timestamp_seconds"], sample["measured_level"])
        estimate = estimator.estimate()

        original_observation = tuple(float(value) for value in plant.observe())
        observed_error, ideal_rate = original_observation[0], original_observation[2]
        rate_input = estimate["normalized_clipped"] if rate_source == "estimated" else ideal_rate
        driver_observation = _driver_observation(original_observation, rate_input)
        requested_inputs = {"Speed": 85.0 * driver_observation[0],
                            "Angle": 45.0 * driver_observation[1],
                            "Acceleration": 120.0 * driver_observation[2]}
        if method == "dynamic_v1":
            q_dynamic = float(controller.command(driver_observation))
            q_steady = None
            evidence = controller.mean_field.diagnostics["term_evidence"]
            confidences = {term: float(evidence[term]["mu"]) for term in controller.terms}
            projection = controller.diagnostics.get("coverage_projection", {})
            effective_inputs = projection.get("effective_inputs", requested_inputs)
            masses = controller.mean_field.mass
            dynamic_mass_trace = [[float(masses[term][micro]) for micro in mf.MICROSTATES]
                                  for term in controller.terms]
            stationary_mass_trace, residuals = None, None
            dynamic_min_mass = min(dynamic_min_mass,
                min(float(value) for bank in masses.values() for value in bank.values()))
            mass_error = max(abs(sum(float(value) for value in bank.values()) - 1.0)
                             for bank in masses.values())
            dynamic_max_mass_error = max(dynamic_max_mass_error, mass_error)
            q_before = q_dynamic
            step_index = int(controller.mean_field.step_index)
            if step_index != plant.i + 1:
                raise ValueError("dynamic bank and plant clocks diverged")
        else:
            q_dynamic = None
            q_steady = float(controller.command(driver_observation))
            _, fis_result, projection = fast._wave17_effective_evaluate(
                requested_inputs, controller.profile, controller.coverage_knobs)
            confidences = {term: float(mu) for term, mu in fis_result.term_confidences}
            effective_inputs = projection.get("effective_inputs", requested_inputs)
            banks = controller.last_stationary
            residuals = _stationary_residuals(banks, confidences, controller.terms)
            stationary_mass_trace = [[float(banks[term][micro]) for micro in mf.MICROSTATES]
                                     for term in controller.terms]
            stationary_min_mass = min(stationary_min_mass,
                min(float(value) for bank in banks.values() for value in bank.values()))
            mass_error = max(abs(sum(float(value) for value in bank.values()) - 1.0)
                             for bank in banks.values())
            stationary_max_mass_error = max(stationary_max_mass_error, mass_error)
            stationary_max_residual = max(stationary_max_residual, max(residuals.values(), default=0.0))
            dynamic_mass_trace = None
            step_index = int(controller.base.mean_field.step_index)
            if step_index != 0:
                raise ValueError("stationary banks unexpectedly advanced dynamic clock")
            q_before = q_steady

        previous_play = float(play_state)
        guard_previous_product = observed_error * previous_play
        guard_command_product = observed_error * q_before
        post, branch, previous_used, reset = _play_once(q_before, previous_play, observed_error, deadband)
        play_state = post
        reset_count += int(reset)
        correction = gamma * post
        raw_target = 85.0 * u_ff + correction
        unbounded_normalized = raw_target / 85.0
        requested = min(85.0, max(0.0, raw_target))
        command_saturations += int(requested != raw_target)
        conditioned = conditioner.condition(ControllerProposal(requested, False, None, ()), dt)
        conditioner_saturations += int(conditioned.command != requested)
        normalized_command = min(1.0, max(0.0, conditioned.command / 85.0))
        delay = int(case["control_delay_steps"])
        delayed_command = (normalized_command if delay == 0 else
                           plant.command_delay[plant.i - delay] if plant.i >= delay else 0.0)
        disturbance = float(case["external_flow"]) if 120 <= plant.i < 240 else 0.0
        latent = state_before + dt * (0.9 * math.sqrt(max(0.0, delayed_command))
                                      - 0.32 * math.sqrt(max(0.0, state_before)) + disturbance)
        latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
        latent_outside += int(latent < 0.0 or latent > 1.0)
        before_violations = plant.violations
        state, _ = plant.step(normalized_command)
        plant_clips += plant.violations - before_violations
        estimator_clip_count += int(estimate["clipped"])
        values = {
            "state": state, "state_before": state_before, "latent_state": latent,
            "observation": list(original_observation),
            "driver_observation": list(driver_observation), "observed_error": observed_error,
            "ideal_rate_original": ideal_rate, "true_v_pre_step": true_v_pre_step,
            "controller_rate_source": rate_source, "controller_rate_input": rate_input,
            "rate_estimate_raw": estimate["velocity"],
            "rate_estimate_normalized_unclipped": estimate["normalized_unclipped"],
            "rate_estimate_clipped": estimate["normalized_clipped"],
            "rate_estimate_mature": estimate["mature"],
            "rate_estimator_buffer_count": estimate["sample_count"],
            "rate_estimator_buffer_sample_ids": estimate["sample_ids"],
            "rate_estimator_buffer_timestamps": estimate["timestamps"],
            "rate_estimator_buffer_levels": estimate["levels"],
            "measurement_sample_id_generated": tick,
            "measurement_generated_timestamp": tick * dt,
            "measurement_generated_tick": tick, "measurement_raw_level": raw_level,
            "sensor_noise": sensor_noise, "sensor_outlier": sensor_outlier,
            "measurement_sample_id_delivered": delivered[0]["sample_id"] if delivered else None,
            "measurement_delivered_timestamp": delivered[0]["timestamp_seconds"] if delivered else None,
            "measurement_delivery_tick": delivered[0]["delivery_tick"] if delivered else None,
            "previous_play_state": previous_play,
            "reset_guard_previous_product": guard_previous_product,
            "reset_guard_command_product": guard_command_product,
            "reset_applied": bool(reset), "previous_play_used": previous_used,
            "q_before_play": q_before, "q_dynamic": q_dynamic, "q_steady": q_steady,
            "post_play_correction": post, "play_branch": branch, "gamma_correction": correction,
            "unbounded_normalized_request": unbounded_normalized, "target_command": requested,
            "conditioned_command": conditioned.command, "normalized_command": normalized_command,
            "delayed_command": delayed_command,
            "inflow": 0.9 * math.sqrt(max(0.0, delayed_command)),
            "outflow": 0.32 * math.sqrt(max(0.0, state_before)),
            "dynamic_step_index": step_index, "dynamic_bank_mass": dynamic_mass_trace,
            "stationary_bank_mass": stationary_mass_trace,
            "stationary_residuals": ([float(residuals[term]) for term in controller.terms]
                                      if method == "stationary_banks_same_play" else None),
            "requested_inputs": requested_inputs, "effective_inputs": effective_inputs,
            "projection_applied": effective_inputs != requested_inputs,
            "term_confidences": [float(confidences[term]) for term in controller.terms],
        }
        for name in TRACE_NAMES:
            traces[name].append(values[name])

    metrics = legacy._metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
                              command_saturations, conditioner_saturations)
    raw_errors = [float(traces["rate_estimate_raw"][i]) - float(traces["true_v_pre_step"][i])
                  for i in range(STEPS)]
    normalized_errors = [float(traces["rate_estimate_clipped"][i]) - float(traces["ideal_rate_original"][i])
                         for i in range(STEPS)]
    mature_start = MEASUREMENT_DELAY_STEPS + WINDOW - 1
    metrics.update({
        "reset_count": reset_count,
        "pre_play_normalized_request_tv": sum(abs(
            (85.0 * u_ff + gamma * float(traces["q_before_play"][i])) / 85.0
            - (85.0 * u_ff + gamma * float(traces["q_before_play"][i - 1])) / 85.0)
            for i in range(1, STEPS)),
        "maximum_executed_final_normalized_command_step_jump": _max_jump(traces["normalized_command"]),
        "maximum_post_play_correction_step_jump_controller_units": _max_jump(traces["post_play_correction"]),
        "maximum_applied_pump_command_step_jump": _max_jump(traces["delayed_command"]),
        "terminal_signed_state_bias": float(traces["state"][-1]) - target,
        "rate_estimator_first_mature_tick": mature_start,
        "rate_estimator_mature_sample_count": STEPS - mature_start,
        "rate_estimator_clip_count_all_steps": estimator_clip_count,
        "rate_velocity_error_mature": _error_metrics(raw_errors[mature_start:]),
        "rate_velocity_error_all_600": _error_metrics(raw_errors),
        "rate_normalized_clipped_error_mature_vs_original_rate": _error_metrics(normalized_errors[mature_start:]),
        "rate_normalized_clipped_error_all_600_vs_original_rate": _error_metrics(normalized_errors),
        "dynamic_bank_minimum_mass": dynamic_min_mass if method == "dynamic_v1" else None,
        "dynamic_bank_max_mass_sum_error": dynamic_max_mass_error if method == "dynamic_v1" else None,
        "stationary_bank_minimum_mass": stationary_min_mass if method != "dynamic_v1" else None,
        "stationary_bank_max_mass_sum_error": stationary_max_mass_error if method != "dynamic_v1" else None,
        "stationary_bank_max_piP_residual": stationary_max_residual if method != "dynamic_v1" else None,
        "play_operator_calls": STEPS,
        "finite": bool(metrics["finite"] and all(math.isfinite(value)
                         for value in _numeric_values(traces))),
    })
    return {"case": case, "arm": arm, "method": method, "rate_source": rate_source,
            "gamma": gamma, "status": "ok", "metrics": metrics, "traces": traces,
            "sensor_wave_sha256": sensor_wave_sha256,
            "provenance_sha256": provenance_sha256}


def _max_jump(values):
    return max(abs(float(values[i]) - float(values[i - 1])) for i in range(1, len(values)))


def _error_metrics(errors):
    if not errors:
        return {"count": 0, "rmse": None, "mae": None, "signed_bias": None}
    errors = [float(x) for x in errors]
    return {"count": len(errors), "rmse": math.sqrt(sum(x * x for x in errors) / len(errors)),
            "mae": sum(abs(x) for x in errors) / len(errors),
            "signed_bias": sum(errors) / len(errors)}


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
    expected = {(entry["case"]["case_id"], entry["arm"]): entry for entry in protocol["roster"]}
    seen = set()
    deadband = candidate._deadband(fixed._load_profile())
    for row in rows:
        case, arm = row.get("case", {}), row.get("arm")
        key = (case.get("case_id"), arm)
        if key not in expected or key in seen or row.get("status") != "ok":
            raise ValueError("failed, duplicate, or out-of-roster measured-rate checkpoint")
        spec = expected[key]
        if (case != spec["case"] or row.get("method") != spec["method"]
                or row.get("rate_source") != spec["rate_source"]
                or row.get("provenance_sha256") != protocol["provenance_sha256"]):
            raise ValueError("measured-rate row descriptor/method/source/provenance mismatch")
        traces = row.get("traces", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS for name in TRACE_NAMES):
            raise ValueError("measured-rate row lacks a full 600-step trace")
        if not row.get("metrics", {}).get("finite"):
            raise ValueError("measured-rate row reports nonfinite values")
        previous_play = 0.0
        expected_buffer = deque(maxlen=WINDOW)
        raw_noise_levels = {}
        for tick in range(STEPS):
            generated_id = int(traces["measurement_sample_id_generated"][tick])
            if generated_id != tick or int(traces["measurement_generated_tick"][tick]) != tick:
                raise ValueError("measurement generation tick/sample ID is not physical-tick aligned")
            timestamp = float(traces["measurement_generated_timestamp"][tick])
            if timestamp != tick * 0.1:
                raise ValueError("measurement source timestamp does not match original sample time")
            level_expected = _raw_noisy_level(float(traces["state_before"][tick]),
                                               float(traces["sensor_noise"][tick]),
                                               float(traces["sensor_outlier"][tick]))
            if float(traces["measurement_raw_level"][tick]) != level_expected:
                raise ValueError("raw measured level is not x-noise-outlier")
            raw_noise_levels[tick] = level_expected
            expected_delivery = tick - MEASUREMENT_DELAY_STEPS
            delivered_id = traces["measurement_sample_id_delivered"][tick]
            if expected_delivery < 0:
                if delivered_id is not None:
                    raise ValueError("measurement delivered before strict two-step latency")
            else:
                if int(delivered_id) != expected_delivery:
                    raise ValueError("delivered measurement sample ID violates fixed two-step delay")
                if float(traces["measurement_delivered_timestamp"][tick]) != expected_delivery * 0.1:
                    raise ValueError("delivered timestamp was replaced by delivery time")
                if int(traces["measurement_delivery_tick"][tick]) != tick:
                    raise ValueError("measurement delivery tick mismatch")
                expected_buffer.append((expected_delivery, expected_delivery * 0.1,
                                        raw_noise_levels[expected_delivery]))
            ids = list(expected_buffer)
            if traces["rate_estimator_buffer_sample_ids"][tick] != [entry[0] for entry in ids]:
                raise ValueError("estimator buffer contains padding/future/current-undelivered IDs")
            if traces["rate_estimator_buffer_timestamps"][tick] != [entry[1] for entry in ids]:
                raise ValueError("estimator buffer timestamps are not original sample times")
            if traces["rate_estimator_buffer_levels"][tick] != [entry[2] for entry in ids]:
                raise ValueError("estimator buffer measurement mismatch")
            mature = len(ids) == WINDOW
            if bool(traces["rate_estimate_mature"][tick]) != mature:
                raise ValueError("rate estimator maturity differs from five real delayed samples")
            if int(traces["rate_estimator_buffer_count"][tick]) != len(ids):
                raise ValueError("rate estimator buffer count mismatch")
            if mature:
                mean_t = sum(item[1] for item in ids) / WINDOW
                mean_m = sum(item[2] for item in ids) / WINDOW
                vhat = sum((t - mean_t) * (m - mean_m) for _, t, m in ids) / sum(
                    (t - mean_t) ** 2 for _, t, _ in ids)
            else:
                vhat = 0.0
            r_unclipped = vhat / RATE_SCALE
            rhat = min(1.0, max(-1.0, r_unclipped))
            if (float(traces["rate_estimate_raw"][tick]) != vhat
                    or float(traces["rate_estimate_normalized_unclipped"][tick]) != r_unclipped
                    or float(traces["rate_estimate_clipped"][tick]) != rhat):
                raise ValueError("OLS/rate normalization trace differs from frozen operation order")
            ideal = float(traces["ideal_rate_original"][tick])
            expected_rate = rhat if spec["rate_source"] == "estimated" else ideal
            if float(traces["controller_rate_input"][tick]) != expected_rate:
                raise ValueError("controller rate input does not match selected source")
            driver = traces["driver_observation"][tick]
            original = traces["observation"][tick]
            if (float(driver[0]) != float(original[0])
                    or float(driver[1]) != -expected_rate or float(driver[2]) != expected_rate
                    or float(traces["observed_error"][tick]) != float(original[0])):
                raise ValueError("driver observation changed original e or rate component mapping")
            e, old, q = (float(traces[n][tick]) for n in
                         ("observed_error", "previous_play_state", "q_before_play"))
            used, reset = _reset_previous_play(e, old, q)
            if old != previous_play or bool(traces["reset_applied"][tick]) != reset or float(
                    traces["previous_play_used"][tick]) != used:
                raise ValueError("play reset violates original strict guard or memory continuity")
            if float(traces["reset_guard_previous_product"][tick]) != e * old or float(
                    traces["reset_guard_command_product"][tick]) != e * q:
                raise ValueError("reset guard product trace mismatch")
            _, post, branch = fast.wave20_play_step(q, used, deadband, (-85.0, 85.0))
            if (float(traces["post_play_correction"][tick]) != float(post)
                    or traces["play_branch"][tick] != branch):
                raise ValueError("one original play update does not replay exactly")
            dynamic = spec["method"] == "dynamic_v1"
            expected_clock = tick + 1 if dynamic else 0
            if int(traces["dynamic_step_index"][tick]) != expected_clock:
                raise ValueError("controller bank clock differs from selected architecture")
            if not dynamic and max(float(x) for x in traces["stationary_residuals"][tick]) > 1e-9:
                raise ValueError("stationary piP residual exceeds tolerance")
            previous_play = float(post)
        seen.add(key)
    return seen


def _case_row(row, source):
    metrics = row["metrics"]
    return {"case_id": row["case"]["case_id"], "arm": row["arm"], "method": row["method"],
            "rate_source": row["rate_source"], "source": source,
            "whole_horizon_true_state_iae": metrics["whole_horizon_true_state_iae"],
            "event_true_state_iae": metrics["event_true_state_iae"],
            "post_event_true_state_iae": metrics["post_event_true_state_iae"],
            "pre_play_normalized_request_tv": metrics["pre_play_normalized_request_tv"],
            "whole_horizon_normalized_command_tv": metrics["whole_horizon_normalized_command_tv"],
            "reset_count": metrics["reset_count"], "terminal_signed_state_bias": metrics["terminal_signed_state_bias"],
            "tail100_state_bias": metrics["tail100_state_bias"],
            "tail100_in_band_count": metrics["tail100_in_band_count"],
            "latent_out_of_range_updates": metrics["latent_out_of_range_updates"],
            "plant_clipping_count": metrics["plant_clipping_count"], "finite": metrics["finite"],
            "rate_estimator_mature_sample_count": metrics["rate_estimator_mature_sample_count"],
            "rate_estimator_clip_count_all_steps": metrics["rate_estimator_clip_count_all_steps"],
            "rate_velocity_rmse_mature": metrics["rate_velocity_error_mature"]["rmse"],
            "rate_velocity_mae_mature": metrics["rate_velocity_error_mature"]["mae"],
            "rate_velocity_bias_mature": metrics["rate_velocity_error_mature"]["signed_bias"],
            "rate_velocity_rmse_all600": metrics["rate_velocity_error_all_600"]["rmse"],
            "rate_normalized_rmse_mature": metrics[
                "rate_normalized_clipped_error_mature_vs_original_rate"]["rmse"],
            "maximum_executed_final_normalized_command_step_jump": metrics[
                "maximum_executed_final_normalized_command_step_jump"]}


def _admissibility(metrics):
    return bool(metrics["finite"] and metrics["latent_out_of_range_updates"] == 0
                and metrics["plant_clipping_count"] == 0 and metrics["tail100_in_band_count"] == 100)


def _summarize(rows, cfg):
    by_key = {(row["case"]["case_id"], row["arm"]): row for row in rows}
    table = [_case_row(row, "new") for case in cfg["cases"] for arm, _, _ in ARMS
             for row in [by_key[(case["case_id"], arm)]]]
    cases, rate_replacements, method_gaps = [], [], []
    strict_tv_wins, estimated_admissible = [], []
    for case in cfg["cases"]:
        cid = case["case_id"]
        de = by_key[(cid, "dynamic_v1_estimated_rate")]
        di = by_key[(cid, "dynamic_v1_ideal_rate")]
        se = by_key[(cid, "stationary_estimated_rate")]
        si = by_key[(cid, "stationary_ideal_rate")]
        de_tv = float(de["metrics"]["whole_horizon_normalized_command_tv"])
        se_tv = float(se["metrics"]["whole_horizon_normalized_command_tv"])
        ratio = de_tv / se_tv if se_tv != 0.0 else None
        diff = de_tv - se_tv
        strict_win = de_tv < se_tv
        strict_tv_wins.append(strict_win)
        eligible = {arm: _admissibility(by_key[(cid, arm)]["metrics"])
                    for arm in ("dynamic_v1_estimated_rate", "stationary_estimated_rate")}
        estimated_admissible.extend(eligible.values())
        cases.append({"case_id": cid, "dynamic_estimated_final_tv": de_tv,
                      "stationary_estimated_final_tv": se_tv,
                      "dynamic_estimated_minus_stationary_estimated_final_tv": diff,
                      "dynamic_to_stationary_estimated_final_tv_ratio": ratio,
                      "dynamic_estimated_strict_final_tv_win": strict_win,
                      "estimated_arm_admissibility": eligible,
                      "both_estimated_arms_admissible": all(eligible.values()),
                      "ideal_method_gap_dynamic_minus_stationary_final_tv":
                          float(di["metrics"]["whole_horizon_normalized_command_tv"])
                          - float(si["metrics"]["whole_horizon_normalized_command_tv"])})
        method_gaps.append(cases[-1]["ideal_method_gap_dynamic_minus_stationary_final_tv"])
        for method, est, ideal in (("dynamic_v1", de, di), ("stationary_banks_same_play", se, si)):
            rate_replacements.append({"case_id": cid, "method": method,
                "estimated_minus_ideal_iae": float(est["metrics"]["whole_horizon_true_state_iae"])
                    - float(ideal["metrics"]["whole_horizon_true_state_iae"]),
                "estimated_minus_ideal_post_event_iae": float(est["metrics"]["post_event_true_state_iae"])
                    - float(ideal["metrics"]["post_event_true_state_iae"]),
                "estimated_minus_ideal_preplay_tv": float(est["metrics"]["pre_play_normalized_request_tv"])
                    - float(ideal["metrics"]["pre_play_normalized_request_tv"]),
                "estimated_minus_ideal_final_tv": float(est["metrics"]["whole_horizon_normalized_command_tv"])
                    - float(ideal["metrics"]["whole_horizon_normalized_command_tv"]),
                "estimated_minus_ideal_reset_count": int(est["metrics"]["reset_count"])
                    - int(ideal["metrics"]["reset_count"])})
    ratios = [case["dynamic_to_stationary_estimated_final_tv_ratio"] for case in cases]
    ratios = [value for value in ratios if value is not None]
    all_rows_physical = all(_admissibility(row["metrics"]) for row in rows)
    return {"twelve_row_comparison_table": table,
            "per_case_estimated_final_tv_comparison": cases,
            "median_dynamic_to_stationary_estimated_final_tv_ratio": statistics.median(ratios) if ratios else None,
            "dynamic_estimated_final_tv_lower_in_all_three_cases": all(strict_tv_wins),
            "both_estimated_methods_admissible_in_all_three_cases": all(estimated_admissible),
            "primary_descriptive_criterion_passes": bool(all(strict_tv_wins) and all(estimated_admissible)),
            "all_twelve_rows_physically_admissible": all_rows_physical,
            "all_row_physical_admissibility": {row["case"]["case_id"] + "/" + row["arm"]:
                _admissibility(row["metrics"]) for row in rows},
            "ideal_method_gap_by_case_final_tv_dynamic_minus_stationary": method_gaps,
            "rate_replacement_effects_estimated_minus_ideal_by_method_and_case": rate_replacements,
            "interpretation": "Three prespecified cases only; descriptive noisy-rate robustness, not a formal stability proof.",
            "metrics": ["whole_horizon_true_state_iae", "post_event_true_state_iae",
                        "pre_play_normalized_request_tv", "whole_horizon_normalized_command_tv",
                        "reset_count", "tail100_in_band_count", "finite",
                        "latent_out_of_range_updates", "plant_clipping_count"]}


def _run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists():
        raise RuntimeError("measured-rate report exists; refusing overwrite")
    existing = []
    if RAW_PATH.exists():
        with RAW_PATH.open("r", encoding="utf-8") as stream:
            existing = [json.loads(line) for line in stream if line.strip()]
        _validate_rows(existing, protocol)
    by_key = {(row["case"]["case_id"], row["arm"]): row for row in existing}
    profile = fixed._load_profile()
    sources_before = _source_map(cfg)
    for entry in protocol["roster"]:
        key = (entry["case"]["case_id"], entry["arm"])
        if key in by_key:
            continue
        with legacy.base._isolated_projection_cache():
            row = _run_case(entry["case"], entry["arm"], cfg, profile,
                            protocol["provenance_sha256"])
        _validate_rows([row], protocol)
        wave_hashes = {candidate_row["sensor_wave_sha256"] for candidate_row in by_key.values()
                       if candidate_row["case"]["case_id"] == entry["case"]["case_id"]}
        if wave_hashes and wave_hashes != {row["sensor_wave_sha256"]}:
            raise ValueError("four rate/method arms must reuse one sensor innovation stream per case")
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_key[key] = row
    rows = [by_key[(case["case_id"], arm)] for case in cfg["cases"] for arm, _, _ in ARMS]
    _validate_rows(rows, protocol)
    for case in cfg["cases"]:
        hashes = {by_key[(case["case_id"], arm)]["sensor_wave_sha256"] for arm, _, _ in ARMS}
        if len(hashes) != 1:
            raise ValueError("saved arms do not share same-case innovations for {}".format(case["case_id"]))
    sources_after = _source_map(cfg)
    if sources_after != sources_before or sources_after != protocol["provenance"]:
        raise RuntimeError("frozen measured-rate source inputs changed during run")
    report = {"schema": "tank-measured-rate-robustness-report-v1",
              "protocol_sha256": _sha256(PROTOCOL_PATH), "config_sha256": protocol["config_sha256"],
              "provenance_sha256": protocol["provenance_sha256"],
              "unchanged_source_hashes_before_and_after": sources_after,
              "sensor_wave_hashes_by_case": {case["case_id"]: by_key[(case["case_id"], ARMS[0][0])][
                  "sensor_wave_sha256"] for case in cfg["cases"]},
              "summary": _summarize(rows, cfg),
              "new_run_metrics": [{"case_id": row["case"]["case_id"], "arm": row["arm"],
                                   "metrics": row["metrics"]} for row in rows],
              "scope": ["Exactly twelve new trajectories: three cases x two methods x estimated/ideal rate sources.",
                        "The original error observation, physical plant, one-play reset, feedforward and conditioner are unchanged.",
                        "The causal estimator consumes only delayed raw noisy-level samples; ideal rate is a reference arm.",
                        "No alpha/controller tuning or formal stability claim."]}
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    table = report["summary"]["twelve_row_comparison_table"]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    return report


def run():
    return _run()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    freeze_protocol() if args.freeze else run()


if __name__ == "__main__":
    main()
