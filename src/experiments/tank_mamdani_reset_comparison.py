"""Frozen CAL comparison of 49-rule PFC-reset against Type-1 and IT2-reset.

This runner reuses the three saved PFC-reset CAL rows read-only and executes
only the two Mamdani families over the frozen three gains. It does not offer a
confirmation execution path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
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
    from src.experiments import tank_play_reset as reset
    from src.experiments import tank_49rule_two_stage as legacy
    from src.experiments import tank_49rule_candidate as candidate
    from src.experiments import r29f_fast_search as fast
    from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
finally:
    Path.resolve = _ORIGINAL_RESOLVE


ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_mamdani_reset_comparison_20261015.json"
OUTPUT_DIR = ROOT / "results" / "tank_mamdani_reset_comparison_20261015"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
FAMILIES = ("type1_mamdani_reset", "it2_mamdani_reset")
METHODS = {"type1_mamdani_reset": "type1_mamdani", "it2_mamdani_reset": "it2_bare"}
GAMMAS = (0.25, 0.5, 1.0)
STEPS = 600


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-mamdani-reset-comparison-v1":
        raise ValueError("Mamdani reset comparison schema mismatch")
    if tuple(case["case_id"] for case in cfg.get("cases", [])) != ("CAL1", "CAL2", "CAL3"):
        raise ValueError("Mamdani reset comparison requires exact CAL1-CAL3")
    if tuple(float(x) for x in cfg["model"]["rival_correction_gains"]) != GAMMAS:
        raise ValueError("rival gamma roster changed")
    if float(cfg["model"]["pfc_correction_gain"]) != 0.25:
        raise ValueError("PFC reference gamma is frozen at .25")
    if float(cfg["model"]["it2_fou_width"]) != 0.05:
        raise ValueError("IT2 width is frozen at .05")
    if cfg["confirmation_preparation_only"].get("enabled_for_execution") is not False:
        raise ValueError("confirmation execution must remain disabled")
    if tuple(x["id"] for x in cfg["arms"]) != FAMILIES:
        raise ValueError("frozen Mamdani family roster mismatch")
    prior = reset._load_config()
    if cfg["cases"] != prior["cases"]:
        raise ValueError("comparison CAL descriptors differ from saved PFC-reset protocol")
    for key in ("target", "dt_seconds", "steps", "error_delay_steps", "gain",
                "effectiveness_loss", "external_flow_event_steps", "nominal_feedforward_normalized"):
        source_key = "model"
        if cfg["model"][key] != prior[source_key][key]:
            raise ValueError("model field differs from frozen CAL reset protocol: {}".format(key))
    return cfg


def _source_map(cfg):
    sources = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing frozen Mamdani comparison provenance input: {}".format(relative))
        sources[relative] = _sha256(path)
    return sources


def _roster(cfg):
    return [{"case": case, "family": family, "gamma": gamma}
            for case in cfg["cases"] for family in FAMILIES for gamma in GAMMAS]


def _plan_payload(cfg):
    provenance = _source_map(cfg)
    return {
        "schema": "tank-mamdani-reset-comparison-protocol-v1",
        "config": cfg,
        "config_sha256": _sha256(CONFIG_PATH),
        "roster": _roster(cfg),
        "provenance": provenance,
        "provenance_sha256": _canonical_sha(provenance),
        "python": platform.python_version(),
        "run_count": 18,
        "pfc_reference_rows": 3,
        "future_confirmation_execution_enabled": False,
        "checkpoint_policy": "Exactly one unique validated 600-step row for every family/gamma/CAL tuple; keep all completed rows and never replace or retune a frozen row.",
    }


def _safe_write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def freeze_protocol():
    cfg = _load_config()
    baselines = _load_pfc_reset_rows(cfg)
    if set(baselines) != {case["case_id"] for case in cfg["cases"]}:
        raise ValueError("saved PFC reset CAL baseline set is incomplete")
    payload = _plan_payload(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists() or (OUTPUT_DIR / "config_frozen.json").exists():
        if not PROTOCOL_PATH.exists() or not (OUTPUT_DIR / "config_frozen.json").exists():
            raise RuntimeError("partial prior freeze exists; refusing overwrite")
        frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        frozen_config = json.loads((OUTPUT_DIR / "config_frozen.json").read_text(encoding="utf-8"))
        if frozen != payload or frozen_config != cfg:
            raise RuntimeError("existing frozen protocol differs; refusing overwrite")
        return payload
    if any(OUTPUT_DIR.iterdir()):
        raise RuntimeError("nonempty result directory has no recognized frozen protocol")
    _safe_write_json(OUTPUT_DIR / "config_frozen.json", cfg)
    _safe_write_json(PROTOCOL_PATH, payload)
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file() or not (OUTPUT_DIR / "config_frozen.json").is_file():
        raise RuntimeError("Mamdani reset protocol is not frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    frozen_config = json.loads((OUTPUT_DIR / "config_frozen.json").read_text(encoding="utf-8"))
    expected = _plan_payload(cfg)
    if frozen != expected or frozen_config != cfg:
        raise RuntimeError("Mamdani reset source/config hashes changed after freeze")
    return frozen


def _validate_prior_reset_audit(cfg):
    audit_path = ROOT / "results/tank_play_reset_20261013/independent_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("audit") != "PASS" or not audit.get("all_sources_and_baselines_preserved"):
        raise ValueError("prior PFC-reset independent audit is not PASS")
    hashes = audit.get("files_sha256", {})
    for name in ("config_frozen.json", "protocol_frozen.json", "raw_traces.jsonl", "report.json", "comparison.csv"):
        actual = _sha256(audit_path.parent / name)
        if hashes.get(name) != actual:
            raise ValueError("prior PFC-reset audited artifact hash mismatch: {}".format(name))
    old_cfg = reset._load_config()
    old_protocol = reset._validate_protocol(old_cfg)
    frozen_config = json.loads((ROOT / "results/tank_play_reset_20261013/config_frozen.json").read_text(encoding="utf-8"))
    if frozen_config != old_cfg:
        raise ValueError("prior reset frozen config content mismatch")
    return old_cfg, old_protocol, audit


def _load_pfc_reset_rows(cfg):
    old_cfg, old_protocol, _ = _validate_prior_reset_audit(cfg)
    no_reset_rows, _ = reset._validate_baselines(old_cfg, old_protocol)
    for case in old_cfg["cases"]:
        reset._replay_saved_no_reset(no_reset_rows[("v1", case["case_id"])], "v1")
        reset._replay_saved_no_reset(no_reset_rows[("conditional", case["case_id"])], "conditional")
    raw_path = ROOT / "results/tank_play_reset_20261013/raw_traces.jsonl"
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reset._validate_rows(rows, old_protocol)
    pfc = {}
    for row in rows:
        if row.get("arm") != "full_dynamic_v1_play_reset":
            continue
        case = row.get("case", {})
        cid = case.get("case_id")
        if cid in pfc or case != next(c for c in cfg["cases"] if c["case_id"] == cid):
            raise ValueError("saved PFC reset case descriptor/uniqueness mismatch")
        if float(row.get("gamma", -1)) != 0.25 or row.get("status") != "ok":
            raise ValueError("saved PFC reset row has incorrect gamma/status")
        traces, metrics = row.get("traces", {}), row.get("metrics", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS
               for name in ("state", "latent_state", "observation", "post_play_correction", "normalized_command")):
            raise ValueError("saved PFC reset row missing required 600-step traces")
        if not metrics.get("finite"):
            raise ValueError("saved PFC reset row is non-finite")
        pfc[cid] = row
    if set(pfc) != {case["case_id"] for case in cfg["cases"]}:
        raise ValueError("expected exactly three saved PFC reset CAL rows")
    return pfc


def _strict_reset(e, previous_play, q):
    return reset._reset_previous_play(e, previous_play, q)


def _guarded_play(q, previous_play, observed_error, deadband):
    """Apply the strict memory reset followed by exactly one existing play call."""
    used, did_reset = _strict_reset(observed_error, previous_play, q)
    _, post, branch = fast.wave20_play_step(float(q), used, deadband, (-85.0, 85.0))
    return float(post), branch, float(used), bool(did_reset)


def _run_case(case, family, gamma, cfg, profile, provenance_sha256):
    model = cfg["model"]
    regime = legacy._regime({"model": {
        "target": model["target"], "error_delay_steps": model["error_delay_steps"],
        "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
        "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
    plant = legacy._LongHorizonTank(regime, int(case["seed"]), STEPS)
    sensor_hash = legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    method = METHODS[family]
    with _safe_path_resolution():
        controller, _unused_internal_play = candidate._fresh_controller(method, profile)
    with _safe_path_resolution():
        conditioner = CommonOutputConditioner()
    deadband = candidate._deadband(profile)
    if not math.isclose(float(deadband), float(model["play"]["deadband_controller_units"]), abs_tol=1e-12):
        raise ValueError("source candidate deadband differs from reset comparison freeze")
    play_state = 0.0
    u_ff = float(model["nominal_feedforward_normalized"])
    dt, target = float(model["dt_seconds"]), float(model["target"])
    traces = {name: [] for name in (
        "state latent_state sensor_innovation sensor_outlier observation observed_error normalized_rate"
        " requested_inputs effective_inputs projection_applied controller_q reset_guard_product"
        " reset_command_product previous_play_state previous_play_used reset_applied play_branch"
        " post_play_correction gamma_correction unbounded_controller_units unbounded_normalized_request"
        " target_command conditioned_command normalized_command delayed_command inflow outflow"
        " controller_rule_firing_intervals controller_left_centroid controller_right_centroid"
        " controller_km_iterations").split()}
    latent_outside = plant_clips = command_saturations = conditioned_saturations = 0
    latent_min, latent_max = float("inf"), float("-inf")
    play_calls = 0
    with candidate._isolated_projection_cache():
        for _ in range(STEPS):
            tick = int(plant.i)
            observation = tuple(float(value) for value in plant.observe())
            observed_error, negative_rate, normalized_rate = observation
            requested_inputs = {"Speed": 85.0 * observed_error,
                                "Angle": 45.0 * negative_rate,
                                "Acceleration": 120.0 * normalized_rate}
            effective_inputs = fast._wave12_effective_inputs(requested_inputs, profile, controller.coverage_knobs)
            q = float(candidate._method_controller_command(controller, method, observation))
            if not math.isfinite(q) or not -85.0 <= q <= 85.0:
                raise ValueError("Mamdani controller returned a non-finite/out-of-range correction")
            diag = getattr(controller, "diagnostics", {})
            if family == "it2_mamdani_reset":
                if diag.get("method") != "interval_type2_mamdani" or float(diag.get("fou_width", -1)) != 0.05:
                    raise ValueError("IT2 implementation diagnostic/width mismatch")
                firing_intervals = diag.get("rule_firing_intervals")
                if not isinstance(firing_intervals, (list, tuple)) or len(firing_intervals) != 49:
                    raise ValueError("IT2 must expose all 49 rule firing intervals for offline audit")
                left_centroid, right_centroid = float(diag["left_centroid"]), float(diag["right_centroid"])
                km_iterations = list(diag["km_iterations"])
            else:
                result = profile.evaluate(effective_inputs)
                if not math.isclose(q, float(result.crisp_output), rel_tol=0.0, abs_tol=1e-10):
                    raise ValueError("Type-1 comparator and frozen candidate profile disagree")
                firing_intervals = [[int(index), float(firing), float(weighted), str(term)]
                                    for index, firing, weighted, term in result.rule_firings]
                left_centroid = right_centroid = None
                km_iterations = None
            prior_play = float(play_state)
            guard_product, command_product = observed_error * prior_play, observed_error * q
            post_play, branch, previous_used, reset_applied = _guarded_play(q, prior_play, observed_error, deadband)
            play_calls += 1
            play_state = float(post_play)
            correction = float(gamma) * float(post_play)
            unbounded = 85.0 * u_ff + correction
            requested = min(85.0, max(0.0, unbounded))
            command_saturations += int(requested != unbounded)
            conditioned = conditioner.condition(ControllerProposal(requested, False, None, ()), dt)
            conditioned_saturations += int(conditioned.command != requested)
            normalized = min(1.0, max(0.0, float(conditioned.command) / 85.0))
            delay = int(case["control_delay_steps"])
            delayed = (normalized if delay == 0 else
                       plant.command_delay[tick - delay] if tick >= delay else 0.0)
            disturbance = float(case["external_flow"]) if 120 <= tick < 240 else 0.0
            latent = plant.x + dt * (0.9 * math.sqrt(max(0.0, delayed))
                                     - 0.32 * math.sqrt(max(0.0, plant.x)) + disturbance)
            latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
            latent_outside += int(latent < 0.0 or latent > 1.0)
            inflow, outflow = 0.9 * math.sqrt(max(0.0, delayed)), 0.32 * math.sqrt(max(0.0, plant.x))
            before_clips = plant.violations
            state, _ = plant.step(normalized)
            plant_clips += plant.violations - before_clips
            noise, outlier = plant.observation_corruption[tick]
            values = {
                "state": state, "latent_state": latent,
                "sensor_innovation": float(noise), "sensor_outlier": float(outlier),
                "observation": list(observation), "observed_error": observed_error,
                "normalized_rate": normalized_rate, "requested_inputs": requested_inputs,
                "effective_inputs": effective_inputs, "projection_applied": effective_inputs != requested_inputs,
                "controller_q": q, "reset_guard_product": guard_product,
                "reset_command_product": command_product, "previous_play_state": prior_play,
                "previous_play_used": previous_used, "reset_applied": bool(reset_applied),
                "play_branch": branch, "post_play_correction": post_play,
                "gamma_correction": correction, "unbounded_controller_units": unbounded,
                "unbounded_normalized_request": unbounded / 85.0, "target_command": requested,
                "conditioned_command": float(conditioned.command), "normalized_command": normalized,
                "delayed_command": float(delayed), "inflow": inflow, "outflow": outflow,
                "controller_rule_firing_intervals": firing_intervals,
                "controller_left_centroid": left_centroid,
                "controller_right_centroid": right_centroid,
                "controller_km_iterations": km_iterations,
            }
            for name, value in values.items():
                traces[name].append(value)
    if play_calls != STEPS:
        raise ValueError("expected exactly one original play update per physical step")
    metrics = legacy._metrics(traces, target, dt, plant_clips, latent_outside,
                              latent_min, latent_max, command_saturations, conditioned_saturations)
    metrics.update({
        "reset_count": sum(bool(x) for x in traces["reset_applied"]),
        "play_operator_calls": play_calls,
        "terminal_signed_state_bias": float(traces["state"][-1]) - target,
        "maximum_executed_final_normalized_command_step_jump": max(
            abs(float(traces["normalized_command"][i]) - float(traces["normalized_command"][i - 1]))
            for i in range(1, STEPS)),
        "maximum_post_play_correction_step_jump_controller_units": max(
            abs(float(traces["post_play_correction"][i]) - float(traces["post_play_correction"][i - 1]))
            for i in range(1, STEPS)),
        "finite": bool(metrics["finite"] and all(math.isfinite(float(v)) for v in traces["unbounded_normalized_request"])),
    })
    return {"case": case, "family": family, "gamma": float(gamma), "metrics": metrics,
            "traces": traces, "sensor_wave_sha256": sensor_hash,
            "provenance_sha256": provenance_sha256, "status": "ok"}


def _validate_rows(rows, protocol):
    expected = {(item["case"]["case_id"], item["family"], float(item["gamma"])) for item in protocol["roster"]}
    seen = set()
    required = ("state latent_state sensor_innovation sensor_outlier observation observed_error normalized_rate"
                " requested_inputs effective_inputs projection_applied controller_q reset_guard_product"
                " reset_command_product previous_play_state previous_play_used reset_applied play_branch"
                " post_play_correction gamma_correction unbounded_normalized_request target_command"
                " conditioned_command normalized_command delayed_command inflow outflow").split()
    for row in rows:
        case_id = row.get("case", {}).get("case_id")
        key = (case_id, row.get("family"), float(row.get("gamma", -1)))
        if key not in expected or key in seen or row.get("status") != "ok":
            raise ValueError("failed, duplicate, or out-of-roster Mamdani checkpoint")
        if row.get("provenance_sha256") != protocol["provenance_sha256"]:
            raise ValueError("Mamdani checkpoint provenance mismatch")
        expected_case = next(item["case"] for item in protocol["roster"] if item["case"]["case_id"] == case_id)
        if row.get("case") != expected_case:
            raise ValueError("Mamdani checkpoint case descriptor mismatch")
        traces = row.get("traces", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS for name in required):
            raise ValueError("Mamdani checkpoint lacks a required 600-step trace")
        if not row.get("metrics", {}).get("finite"):
            raise ValueError("Mamdani checkpoint contains non-finite metrics")
        if row["metrics"].get("play_operator_calls") != STEPS:
            raise ValueError("Mamdani checkpoint did not apply exactly one play operator per step")
        for k in range(STEPS):
            e = float(traces["observed_error"][k])
            old = float(traces["previous_play_state"][k])
            q = float(traces["controller_q"][k])
            used, did_reset = _strict_reset(e, old, q)
            if bool(traces["reset_applied"][k]) != did_reset or float(traces["previous_play_used"][k]) != used:
                raise ValueError("Mamdani checkpoint violates strict reset semantics")
            if float(traces["reset_guard_product"][k]) != e * old or float(traces["reset_command_product"][k]) != e * q:
                raise ValueError("Mamdani reset products do not match observed e/q/memory")
        seen.add(key)
    if len(rows) and len(seen) != len(rows):
        raise ValueError("duplicate Mamdani checkpoint rows")
    return seen


def _admissible(row):
    metrics = row["metrics"]
    return bool(metrics["finite"] and metrics["latent_out_of_range_updates"] == 0
                and metrics["plant_clipping_count"] == 0 and metrics["tail100_in_band_count"] == 100)


def _select_gamma(rows, family):
    candidates = []
    for gamma in GAMMAS:
        cells = [row for row in rows if row["family"] == family and float(row["gamma"]) == gamma]
        if len(cells) != 3:
            continue
        admissible = all(_admissible(row) for row in cells)
        median_iae = statistics.median(float(row["metrics"]["whole_horizon_true_state_iae"]) for row in cells)
        median_tv = statistics.median(float(row["metrics"]["whole_horizon_normalized_command_tv"]) for row in cells)
        candidates.append({"family": family, "gamma": gamma, "admissible_all_three": admissible,
                           "median_full_iae": median_iae, "median_final_tv": median_tv,
                           "case_admissibility": {row["case"]["case_id"]: _admissible(row) for row in cells}})
    eligible = [row for row in candidates if row["admissible_all_three"]]
    selected = min(eligible, key=lambda row: (row["median_full_iae"], row["median_final_tv"], row["gamma"])) if eligible else None
    return {"family": family, "gamma_candidates": candidates,
            "selected_gamma": None if selected is None else selected["gamma"],
            "selection_status": "selected" if selected else "no_eligible_gamma"}


def _relative(pfc, rival):
    return None if float(rival) == 0.0 else float(pfc) / float(rival) - 1.0


def _pair_summary(pfc_row, rival_row):
    pfc_m, rival_m = pfc_row["metrics"], rival_row["metrics"]
    iae_p, iae_r = float(pfc_m["whole_horizon_true_state_iae"]), float(rival_m["whole_horizon_true_state_iae"])
    tv_p, tv_r = float(pfc_m["whole_horizon_normalized_command_tv"]), float(rival_m["whole_horizon_normalized_command_tv"])
    pareto = iae_p <= iae_r and tv_p <= tv_r and (iae_p < iae_r or tv_p < tv_r)
    return {
        "case_id": pfc_row["case"]["case_id"],
        "pfc_full_iae": iae_p, "rival_full_iae": iae_r,
        "pfc_final_tv": tv_p, "rival_final_tv": tv_r,
        "relative_full_iae_change_pfc_vs_rival": _relative(iae_p, iae_r),
        "relative_final_tv_change_pfc_vs_rival": _relative(tv_p, tv_r),
        "full_iae_outcome": "pfc_lower" if iae_p < iae_r else "exact_tie" if iae_p == iae_r else "pfc_higher",
        "final_tv_outcome": "pfc_lower" if tv_p < tv_r else "exact_tie" if tv_p == tv_r else "pfc_higher",
        "pfc_pareto_dominates_on_iae_and_tv": bool(pareto),
        "strictly_lower_on_both": bool(iae_p < iae_r and tv_p < tv_r),
        "strictly_higher_on_both": bool(iae_p > iae_r and tv_p > tv_r),
        "exact_tie_on_both": bool(iae_p == iae_r and tv_p == tv_r),
        "tradeoff": bool((iae_p < iae_r and tv_p > tv_r) or (iae_p > iae_r and tv_p < tv_r)),
        "both_methods_admissible": bool(_admissible(pfc_row) and _admissible(rival_row)),
    }


def _comparison_gate(pairs):
    med_iae = statistics.median([row["relative_full_iae_change_pfc_vs_rival"] for row in pairs]) if all(
        row["relative_full_iae_change_pfc_vs_rival"] is not None for row in pairs) else None
    med_tv = statistics.median([row["relative_final_tv_change_pfc_vs_rival"] for row in pairs]) if all(
        row["relative_final_tv_change_pfc_vs_rival"] is not None for row in pairs) else None
    physical = len(pairs) == 3 and all(row["both_methods_admissible"] for row in pairs)
    iae_pass = med_iae is not None and med_iae <= 0.10
    tv_pass = med_tv is not None and med_tv <= -0.20
    return {"median_paired_relative_full_iae_change": med_iae,
            "median_paired_relative_final_tv_change": med_tv,
            "physical_and_tail_all_three": bool(physical),
            "iae_gate_pass": bool(iae_pass), "tv_gate_pass": bool(tv_pass),
            "overall_gate_pass": bool(physical and iae_pass and tv_pass)}


def _summarize(new_rows, pfc_rows, cfg):
    selection = {family: _select_gamma(new_rows, family) for family in FAMILIES}
    comparison_rows = []
    for case in cfg["cases"]:
        cid = case["case_id"]
        pfc_row = pfc_rows[cid]
        comparison_rows.append(_table_row(cid, "full_dynamic_v1_play_reset", 0.25, pfc_row, "saved"))
        for row in (item for item in new_rows if item["case"]["case_id"] == cid):
            comparison_rows.append(_table_row(cid, row["family"], row["gamma"], row, "new"))
    comparisons, gates = {}, {}
    for family in FAMILIES:
        selections = [selection[family]["selected_gamma"], 0.25]
        gates[family] = {}
        for label, gamma in (("selected_gamma", selections[0]), ("common_gamma_0_25", selections[1])):
            if gamma is None:
                comparisons[family + ":" + label] = {"selected_gamma": None, "pairs": [],
                                                      "adverse_and_dominance_counts": {},
                                                      "status": "unselected_no_eligible_gamma"}
                gates[family][label] = {"status": "not_evaluated_no_eligible_gamma"}
                continue
            pairs = []
            for case in cfg["cases"]:
                cid = case["case_id"]
                pfc_row = pfc_rows[cid]
                rival_row = next(row for row in new_rows if row["case"]["case_id"] == cid
                                 and row["family"] == family and float(row["gamma"]) == float(gamma))
                pairs.append(_pair_summary(pfc_row, rival_row))
            counts = {
                "pfc_lower_full_iae": sum(pair["full_iae_outcome"] == "pfc_lower" for pair in pairs),
                "exact_ties_full_iae": sum(pair["full_iae_outcome"] == "exact_tie" for pair in pairs),
                "pfc_higher_full_iae": sum(pair["full_iae_outcome"] == "pfc_higher" for pair in pairs),
                "pfc_lower_final_tv": sum(pair["final_tv_outcome"] == "pfc_lower" for pair in pairs),
                "exact_ties_final_tv": sum(pair["final_tv_outcome"] == "exact_tie" for pair in pairs),
                "pfc_higher_final_tv": sum(pair["final_tv_outcome"] == "pfc_higher" for pair in pairs),
                "pareto_dominance_pfc": sum(pair["pfc_pareto_dominates_on_iae_and_tv"] for pair in pairs),
                "strictly_lower_on_both": sum(pair["strictly_lower_on_both"] for pair in pairs),
                "strictly_higher_on_both": sum(pair["strictly_higher_on_both"] for pair in pairs),
                "exact_tie_on_both": sum(pair["exact_tie_on_both"] for pair in pairs),
                "tradeoffs": sum(pair["tradeoff"] for pair in pairs),
            }
            comparisons[family + ":" + label] = {"selected_gamma": gamma, "pairs": pairs,
                                                  "adverse_and_dominance_counts": counts}
            gates[family][label] = _comparison_gate(pairs)
    return {"comparison_table": comparison_rows, "gamma_selection": selection,
            "pfc_vs_rival_comparisons": comparisons, "per_rival_gates": gates,
            "all_selected_gamma_gates_pass": all(
                selection[family]["selected_gamma"] is not None
                and gates[family]["selected_gamma"].get("overall_gate_pass") is True
                for family in FAMILIES),
            "all_common_gamma_0_25_gates_pass": all(
                gates[family]["common_gamma_0_25"].get("overall_gate_pass") is True for family in FAMILIES),
            "interpretation_limit": "Three previously inspected CAL conditions are descriptive calibration diagnostics, not independent confirmation, inferential evidence, or a general effectiveness/stability claim."}


def _table_row(case_id, arm, gamma, row, source):
    metrics = row["metrics"]
    return {"case_id": case_id, "arm": arm, "source": source, "gamma": float(gamma),
            "whole_horizon_true_state_iae": metrics["whole_horizon_true_state_iae"],
            "post_event_true_state_iae": metrics["post_event_true_state_iae"],
            "whole_horizon_normalized_command_tv": metrics["whole_horizon_normalized_command_tv"],
            "tail100_in_band_count": metrics["tail100_in_band_count"],
            "finite": metrics["finite"],
            "latent_out_of_range_updates": metrics["latent_out_of_range_updates"],
            "plant_clipping_count": metrics["plant_clipping_count"],
            "reset_count": metrics.get("reset_count", 0),
            "terminal_signed_state_bias": metrics.get("terminal_signed_state_bias")}


def _run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists() or CSV_PATH.exists():
        raise RuntimeError("report/CSV exists; refusing to replace frozen results")
    pfc_rows = _load_pfc_reset_rows(cfg)
    existing = []
    if RAW_PATH.exists():
        existing = [json.loads(line) for line in RAW_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        _validate_rows(existing, protocol)
    by_key = {(row["case"]["case_id"], row["family"], float(row["gamma"])): row for row in existing}
    with _safe_path_resolution():
        profile = legacy._MemoizedProfile(candidate._profile())
    for entry in protocol["roster"]:
        key = (entry["case"]["case_id"], entry["family"], float(entry["gamma"]))
        if key in by_key:
            continue
        with candidate._isolated_projection_cache():
            row = _run_case(entry["case"], entry["family"], entry["gamma"], cfg,
                            profile, protocol["provenance_sha256"])
        _validate_rows([row], protocol)
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_key[key] = row
    new_rows = [by_key[(entry["case"]["case_id"], entry["family"], float(entry["gamma"]))]
                for entry in protocol["roster"]]
    current_sources = _source_map(cfg)
    if current_sources != protocol["provenance"]:
        raise RuntimeError("source or saved baseline hashes changed during CAL runs")
    summary = _summarize(new_rows, pfc_rows, cfg)
    report = {"schema": "tank-mamdani-reset-comparison-report-v1",
              "protocol_sha256": _sha256(PROTOCOL_PATH),
              "config_sha256": protocol["config_sha256"],
              "provenance_sha256": protocol["provenance_sha256"],
              "unchanged_source_and_baseline_hashes_before_and_after": current_sources,
              "summary": summary,
              "new_run_metrics": [{"case_id": row["case"]["case_id"], "family": row["family"],
                                   "gamma": row["gamma"], "metrics": row["metrics"]}
                                  for row in new_rows],
              "pfc_saved_reset_reference_metrics": [{"case_id": cid, "metrics": pfc_rows[cid]["metrics"]}
                                                     for cid in (case["case_id"] for case in cfg["cases"])],
              "scope": ["Exactly 18 new CAL rival trajectories; three saved PFC-reset rows are read-only.",
                        "Both Mamdani variants receive one external strict reset and exactly one original play update per step.",
                        "No PFC reruns, tuning, confirmation runs, or changes to historical files.",
                        "The confirmation proposal in the frozen config is non-executable and requires separate authorization."]}
    _safe_write_json(REPORT_PATH, report)
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary["comparison_table"][0]))
        writer.writeheader()
        writer.writerows(summary["comparison_table"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    freeze_protocol() if args.freeze else _run()


if __name__ == "__main__":
    main()
