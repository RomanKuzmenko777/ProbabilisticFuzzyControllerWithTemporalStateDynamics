"""One portable entry point for the article's available evidence."""
import argparse
import io
import sys
import unittest
from pathlib import Path

# Also works with the isolated Windows embeddable Python distribution.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repro.storage import ROOT, prepare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare', help='Verify assets and restore original source/data offline; requires Git')
    verify = sub.add_parser('verify', help='Independent saved-data analysis; no model execution or NumPy needed')
    verify.add_argument('--require-complete-article', action='store_true', help='Return exit code 2 while original article studies are missing')
    sub.add_parser('test', help='Run the public suite of relevant computational tests on Python 3.8.5')
    run = sub.add_parser('run', help='Execute fresh simulations using unchanged kernels on actual Python 3.8.5')
    run.add_argument('--suite', choices=('main', 'reset-ablation', 'calibration', 'measured-reference', 'all-available'), default='main')
    run.add_argument('--workers', type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare())
    elif args.command == 'verify':
        from repro.analysis import verify as analyze
        result, code = analyze(ROOT / 'runs/saved_data_verification', args.require_complete_article)
        print('Available evidence:', 'PASS' if result['available_evidence_pass'] else 'FAIL')
        print('Complete article coverage:', result['article_coverage_complete'])
        print('Missing article series:', len(result['missing_series']))
        print('Report:', ROOT / 'runs/saved_data_verification/verification.json')
        return code
    elif args.command == 'test':
        prepare()
        from repro.run import check_runtime
        environment = check_runtime()
        from tests.public_suite import test_names
        log = io.StringIO()
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(test_names()))
        output = ROOT / 'runs/tests'
        output.mkdir(parents=True, exist_ok=True)
        (output / 'tests.log').write_text(log.getvalue(), encoding='utf-8')
        write_json(output / 'report.json', {'environment': environment, 'tests_run': result.testsRun,
                   'errors': len(result.errors), 'failures': len(result.failures), 'successful': result.wasSuccessful()})
        print(log.getvalue())
        return 0 if result.wasSuccessful() else 1
    else:
        from repro.run import reproduce
        output, report = reproduce(args.suite, args.workers)
        print('Fresh simulations:', report['fresh_simulations'])
        print('All trajectories/metrics match exactly:', report['all_fresh_trajectories_exact'])
        print('Report:', output / 'report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
