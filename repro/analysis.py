"""Independent saved-data analysis; no controller/plant modules are imported."""
import csv
import hashlib
import json
import math
import random
import statistics

from repro.paper import extract
from repro.storage import ROOT, digest, open_rows, read_json, verify_integrity, write_json

IAE = 'whole_horizon_true_state_iae'
TV = 'whole_horizon_normalized_command_tv'
DIRECTORIES = {
    'main': ['tank_mamdani_reset_confirmation_20261015'],
    'reset-ablation': ['tank_play_reset_confirmation_20261014', 'tank_play_reset_factorial_20261014'],
    'calibration': ['tank_mamdani_reset_comparison_20261015', 'tank_play_reset_20261013'],
    'measured-reference': ['tank_measured_rate_robustness_20261014'],
}


def identity(study, row):
    method = row['method'] if study == 'main' else row.get('family', row.get('arm'))
    return study, row['case']['case_id'], method, float(row.get('gamma', 0.25))


def references(studies=None):
    studies = list(DIRECTORIES) if studies is None else studies
    result = {}
    for study in studies:
        for directory in DIRECTORIES[study]:
            for row in open_rows('results/' + directory + '/raw_traces.jsonl'):
                if study == 'calibration' and directory == 'tank_play_reset_20261013' and row['arm'] != 'full_dynamic_v1_play_reset':
                    continue
                key = identity(study, row)
                if key in result:
                    raise ValueError('Duplicate reference trajectory: ' + str(key))
                result[key] = row
    return result


def recalculate(row):
    t, m = row['traces'], row['metrics']
    states, commands = t['state'], t['normalized_command']
    if len(states) != 600 or len(commands) != 600:
        raise ValueError('A direct article trajectory must have 600 samples')
    if not all(math.isfinite(x) for x in states + commands):
        raise ValueError('Nonfinite trajectory')
    values = {IAE: 0.1 * math.fsum(abs(x - 0.65) for x in states),
              TV: math.fsum(abs(y - x) for x, y in zip(commands, commands[1:])),
              'post_event_true_state_iae': 0.1 * math.fsum(abs(x - 0.65) for x in states[240:]),
              'tail100_in_band_count': sum(abs(x - 0.65) <= 0.05 for x in states[-100:])}
    for name, value in values.items():
        if not math.isclose(value, m[name], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Stored metric differs from independent recalculation: ' + name)
    if 'latent_state' in t:
        outside = sum(x < 0.0 or x > 1.0 for x in t['latent_state'])
        if outside != m['latent_out_of_range_updates']:
            raise ValueError('Physical-limit count mismatch')
    return values


def paired_summary(pairs, seed):
    indices = []
    rng = random.Random(seed)
    for _ in range(10000):
        indices.append([rng.randrange(len(pairs)) for _ in pairs])
    result = {}
    for metric in (IAE, TV):
        effects = []
        for new, old in pairs:
            denominator = old['metrics'][metric]
            if denominator == 0:
                raise ValueError('Undefined paired relative effect: zero denominator')
            effects.append(new['metrics'][metric] / denominator - 1.0)
        medians = sorted(statistics.median(effects[i] for i in sample) for sample in indices)
        result['iae' if metric == IAE else 'tv'] = [100 * statistics.median(effects),
                                                   100 * medians[250], 100 * medians[9750]]
    return result


def exact_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def verify(output, require_complete=False):
    integrity = verify_integrity()
    targets = read_json(ROOT / 'paper/expected_tables.json')
    if targets != extract():
        raise ValueError('Numeric targets differ from the supplied article manuscript')
    reference = references()
    expected_counts = {'main': 36, 'reset-ablation': 48, 'calibration': 21, 'measured-reference': 12}
    for study, count in expected_counts.items():
        if sum(k[0] == study for k in reference) != count:
            raise ValueError('Reference roster count mismatch: ' + study)
    for row in reference.values():
        recalculate(row)
    main = {(k[1], k[2]): r for k, r in reference.items() if k[0] == 'main'}
    table5 = []
    for target in targets['table5']:
        row = main[target['case_id'], target['method']]
        m = row['metrics']
        item = {**target, 'computed_iae': m[IAE], 'computed_tv': m[TV],
                'computed_tail': m['tail100_in_band_count']}
        item['matches'] = (round(m[IAE], 4) == target['iae'] and round(m[TV], 4) == target['tv']
                           and m['tail100_in_band_count'] == target['tail'])
        table5.append(item)
    cases = sorted({c for c, _ in main})
    table4 = []
    for method, target in zip(('type1_mamdani_reset', 'it2_mamdani_reset'), targets['table4']['A']):
        pairs = [(main[c, 'full_dynamic_v1_play_reset'], main[c, method]) for c in cases]
        actual = paired_summary(pairs, 2026101498)
        actual['both_better'] = [sum(p['metrics'][IAE] < r['metrics'][IAE] and p['metrics'][TV] < r['metrics'][TV]
                                     for p, r in pairs), 12]
        actual['competitor_band'] = [sum(r['metrics']['tail100_in_band_count'] == 100 for _, r in pairs), 12]
        match = all([round(x, 2) for x in actual[name]] == target[name] for name in ('iae', 'tv'))
        match = match and all(actual[name] == target[name] for name in ('both_better', 'competitor_band'))
        table4.append({'method': method, 'article': target, 'computed': actual, 'matches': match})
    ablation = {(k[1], k[2]): r for k, r in reference.items() if k[0] == 'reset-ablation'}
    ablation_cases = sorted({c for c, _ in ablation})
    contrasts = [('dynamic_v1_play_reset', 'dynamic_v1_no_reset'),
                 ('stationary_banks_play_reset', 'stationary_banks_no_reset'),
                 ('dynamic_v1_no_reset', 'stationary_banks_no_reset'),
                 ('dynamic_v1_play_reset', 'stationary_banks_play_reset')]
    table6 = []
    for (new, old), target in zip(contrasts, targets['table6']['A']):
        actual = paired_summary([(ablation[c, new], ablation[c, old]) for c in ablation_cases], 2026101499)
        table6.append({'article': target, 'computed': actual,
                       'matches': all([round(x, 2) for x in actual[n]] == target[n] for n in ('iae', 'tv'))})
    calibration = {}
    for method in ('type1_mamdani_reset', 'it2_mamdani_reset'):
        eligible = []
        gains = {}
        for gamma in (0.25, 0.5, 1.0):
            rows = [r for k, r in reference.items() if k[0] == 'calibration' and k[2] == method and k[3] == gamma]
            if len(rows) != 3:
                raise ValueError('Initial calibration roster mismatch')
            admissible = all(r['metrics']['finite'] and r['metrics']['latent_out_of_range_updates'] == 0
                             and r['metrics']['plant_clipping_count'] == 0
                             and r['metrics']['tail100_in_band_count'] == 100 for r in rows)
            gains[str(gamma)] = {'eligible': admissible,
                'tail100_counts': [r['metrics']['tail100_in_band_count'] for r in rows],
                'median_iae': statistics.median(r['metrics'][IAE] for r in rows),
                'median_tv': statistics.median(r['metrics'][TV] for r in rows)}
            if admissible:
                eligible.append(gamma)
        calibration[method] = {'grid': gains, 'eligible_gains': eligible,
                               'matches_article_no_eligible_gain': not eligible}
    coverage = read_json(ROOT / 'paper/coverage.json')
    missing = [s for s in coverage['series'] if s['status'] == 'missing_original_files']
    main_pfc = [r for (c, m), r in main.items() if m == 'full_dynamic_v1_play_reset']
    available_pass = all(x['matches'] for x in table4 + table5 + table6) and all(
        x['matches_article_no_eligible_gain'] for x in calibration.values())
    result = {'available_evidence_pass': available_pass, 'article_coverage_complete': not missing,
              'integrity': integrity, 'reference_trajectory_counts': expected_counts,
              'independently_recalculated_physical_steps': sum(expected_counts.values()) * 600,
              'table4_block_A': table4, 'table5': table5, 'table6_block_A': table6,
              'initial_calibration': calibration,
              'pfc_all_12_tail_bands_satisfied': all(r['metrics']['tail100_in_band_count'] == 100 for r in main_pfc),
              'missing_series': missing,
              'interpretation': 'Available evidence verified; missing series are not validated or reconstructed.'}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'verification.json', result)
    with (output / 'table5_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table5[0]))
        writer.writeheader()
        writer.writerows(table5)
    if not available_pass:
        raise ValueError('Available evidence does not match the article; see verification.json')
    if require_complete and missing:
        return result, 2
    return result, 0
