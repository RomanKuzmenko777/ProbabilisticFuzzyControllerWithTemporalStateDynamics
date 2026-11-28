"""Fresh simulations using unchanged legacy kernels and original scenarios."""
import csv
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

from repro.analysis import IAE, TV, exact_hash, identity, recalculate, references
from repro.storage import ROOT, digest, prepare, read_json, verify_integrity, write_json

CONFIGS = {'main': 'tank_mamdani_reset_confirmation_20261015',
           'reset-ablation': 'tank_play_reset_confirmation_20261014',
           'calibration': 'tank_mamdani_reset_comparison_20261015',
           'measured-reference': 'tank_measured_rate_robustness_20261014'}


def check_runtime():
    if sys.version_info[:3] != (3, 8, 5):
        raise RuntimeError('Fresh simulation requires actual CPython 3.8.5; see README/setup_windows.ps1')
    import numpy
    if numpy.__version__ != '1.24.4':
        raise RuntimeError('NumPy 1.24.4 is required')
    from src.experiments import wave12_fuzzy
    if 'sum' in wave12_fuzzy.__dict__ or sum([0.1] * 10) != 0.9999999999999999:
        raise RuntimeError('An arithmetic compatibility override was detected')
    return {'python': sys.version, 'numpy': numpy.__version__, 'platform': platform.platform(),
            'arithmetic_overrides': False}


def worker(job):
    check_runtime()
    study, case = job
    from src.experiments import tank_mamdani_reset_confirmation as main
    rivals, pfc = main.rivals, main.pfc
    with rivals._safe_path_resolution():
        profile = rivals.legacy._MemoizedProfile(rivals.candidate._profile())
    rows = []
    if study == 'main':
        cfg = main._load_config()
        signature = main._canonical_sha(main._source_map(cfg))
        for method in main.METHODS:
            if method == main.METHODS[0]:
                with rivals._safe_path_resolution():
                    row = pfc._run_case(case, pfc.ARMS[0], cfg, profile, signature)
                row['method'] = method
                m = cfg['model']
                regime = rivals.legacy._regime({'model': {k: m[k] for k in
                    ('target', 'error_delay_steps', 'gain', 'effectiveness_loss', 'external_flow_event_steps')}}, case)
                sensor = rivals.legacy._LongHorizonTank(regime, int(case['seed']), 600)
                if rivals.legacy._json_hash(sensor.observation_corruption) != row['sensor_wave_sha256']:
                    raise ValueError('Sensor innovation hash mismatch')
                row['traces']['sensor_innovation'] = [float(x[0]) for x in sensor.observation_corruption]
                row['traces']['sensor_outlier'] = [float(x[1]) for x in sensor.observation_corruption]
                row['metrics']['play_operator_calls'] = 600
            else:
                row = rivals._run_case(case, method, main.GAMMA, cfg, profile, signature)
                row['method'] = method
            main._validate_row(row, {'roster': main._roster(cfg), 'provenance_sha256': signature})
            rows.append(row)
    elif study == 'reset-ablation':
        from src.experiments import tank_play_reset_confirmation as conf
        from src.experiments import tank_play_reset_factorial as fact
        cfg = conf._load_config()
        signature = conf._canonical_sha(conf._source_map(cfg))
        for arm in conf.ARMS:
            rows.append(conf._run_case(case, arm, cfg, profile, signature))
        cfg = fact._load_config()
        rows.append(fact._run_case(case, cfg, profile, fact._canonical_sha(fact._source_map(cfg))))
    elif study == 'calibration':
        cfg = rivals._load_config()
        signature = rivals._canonical_sha(rivals._source_map(cfg))
        for method in rivals.FAMILIES:
            for gamma in rivals.GAMMAS:
                rows.append(rivals._run_case(case, method, gamma, cfg, profile, signature))
        cfg = pfc._load_config()
        with rivals._safe_path_resolution():
            rows.append(pfc._run_case(case, pfc.ARMS[0], cfg, profile, pfc._canonical_sha(pfc._source_map(cfg))))
    elif study == 'measured-reference':
        from src.experiments import tank_measured_rate_robustness as measured
        cfg = measured._load_config()
        signature = measured._canonical_sha(measured._source_map(cfg))
        for arm, _, _ in measured.ARMS:
            rows.append(measured._run_case(case, arm, cfg, profile, signature))
    else:
        raise ValueError('Unknown study: ' + study)
    if len({r['sensor_wave_sha256'] for r in rows}) != 1:
        raise ValueError('Paired case noise streams differ')
    for row in rows:
        recalculate(row)
    return study, rows


def reproduce(suite, workers):
    prepare()
    environment = check_runtime()
    integrity = verify_integrity()
    studies = list(CONFIGS) if suite == 'all-available' else [suite]
    reference = references(studies)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT / 'runs' / ('reproduce_' + suite + '_' + stamp)
    output.mkdir(parents=True, exist_ok=False)
    # A copy records precisely which publication file set was used for this execution.
    (output / 'manifest_used.json').write_bytes((ROOT / 'integrity/manifest.json').read_bytes())
    write_json(output / 'environment.json', {**environment, **integrity, 'suite': suite, 'workers': workers,
        'interpretation': 'New reproduction on original scenarios; not a new independent confirmation sample.'})
    jobs = [(study, case) for study in studies for case in
            read_json(ROOT / 'config' / (CONFIGS[study] + '.json'))['cases']]
    count, comparisons, metric_rows, seen = 0, [], [], set()
    start = time.perf_counter()
    print('OUTPUT=' + str(output), flush=True)
    with (output / 'raw_traces.jsonl').open('x', encoding='utf-8') as raw:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, job) for job in jobs]
            for future in as_completed(futures):
                study, rows = future.result()
                for row in rows:
                    key = identity(study, row)
                    if key in seen or key not in reference:
                        raise ValueError('Duplicate or unexpected fresh trajectory: ' + str(key))
                    seen.add(key)
                    old = reference[key]
                    comparison = {'study': study, 'case_id': key[1], 'method': key[2], 'gamma': key[3],
                        'all_traces_exact': exact_hash(row['traces']) == exact_hash(old['traces']),
                        'all_metrics_exact': exact_hash(row['metrics']) == exact_hash(old['metrics']),
                        'sensor_stream_exact': row['sensor_wave_sha256'] == old['sensor_wave_sha256']}
                    comparisons.append(comparison)
                    metric_rows.append({'study': study, 'case_id': key[1], 'method': key[2], 'gamma': key[3],
                                        **row['metrics']})
                    raw.write(json.dumps({'study': study, 'row': row}, sort_keys=True, allow_nan=False) + '\n')
                    count += 1
                raw.flush()
                print('%d/%d %s %s complete' % (count, len(reference), study, rows[0]['case']['case_id']), flush=True)
    if set(reference) != seen:
        raise ValueError('Incomplete fresh experiment roster')
    for filename, rows in [('metrics.csv', metric_rows), ('comparison.csv', comparisons)]:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output / filename).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    exact = all(r['all_traces_exact'] and r['all_metrics_exact'] and r['sensor_stream_exact'] for r in comparisons)
    report = {'environment': environment, 'suite': suite, 'fresh_simulations': count,
              'elapsed_seconds': time.perf_counter() - start, 'all_fresh_trajectories_exact': exact,
              'per_trajectory': comparisons, 'publication_manifest_used_sha256': integrity['manifest_sha256'],
              'article_coverage_complete': False,
              'note': 'Missing article studies are listed in paper/coverage.json and have not been recreated.'}
    write_json(output / 'report.json', report)
    if not exact:
        raise ValueError('Fresh results differ from original data; inspect ' + str(output / 'comparison.csv'))
    return output, report
