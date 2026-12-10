"""Offline suite for fresh clones; run_regressions.py stays the frozen historical runner."""
import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'config' / 'data' / 'offline_regression_data_v1.json'
SKIP_PREFIX = 'requires raw data bundle:'


def iter_tests(suite):
    if isinstance(suite, unittest.TestSuite):
        for test in suite:
            yield from iter_tests(test)
    else:
        yield suite


class DataBundleSkip(unittest.TestCase):
    def __init__(self, test, reason):
        super().__init__('runTest')
        self._offline_id = test.id()
        self._offline_text = str(test)
        self._offline_reason = reason

    def id(self):
        return self._offline_id

    def __str__(self):
        return self._offline_text

    def shortDescription(self):
        return self._offline_reason

    def runTest(self):
        self.skipTest(self._offline_reason)


def manifest_missing(manifest, root):
    missing = {}
    for test_id, spec in manifest.get('tests', {}).items():
        absent = [path for path in spec.get('files', {}) if not (root / path).is_file()]
        if absent:
            missing[test_id] = absent
    return missing


def build_failure_details(failures, errors):
    details = []
    for kind, entries in (('failure', failures), ('error', errors)):
        for test, traceback_text in entries:
            lines = [line.strip() for line in traceback_text.splitlines() if line.strip()]
            message = lines[-1] if lines else ''
            details.append({'test': test.id(), 'kind': kind, 'message': message[:300]})
    return details


def gate_suite(suite, manifest, root, require_data=False):
    root = Path(root)
    ids = {test.id() for test in iter_tests(suite)}
    unknown = sorted(set(manifest.get('tests', {})) - ids)
    if unknown:
        raise ValueError('manifest test id not found in discovered suite: ' + unknown[0])
    missing = manifest_missing(manifest, root)

    def rebuild(node):
        if not isinstance(node, unittest.TestSuite):
            absent = missing.get(node.id())
            if absent and not require_data:
                reason = (f'{SKIP_PREFIX} {len(absent)} missing files; '
                          f'first missing: {absent[0]}')
                return DataBundleSkip(node, reason)
            return node
        return unittest.TestSuite([rebuild(test) for test in node])

    return rebuild(suite), missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True,
                        help='required versioned results path; also redirects the FSM coverage JSON to a sibling versioned name')
    parser.add_argument('--require-data', action='store_true',
                        help='run data-bound tests without gating, so absent raw-bundle files remain failures')
    args = parser.parse_args()

    suffix = (args.out.stem[len('regressions'):] if args.out.stem.startswith('regressions')
              else '_' + args.out.stem)
    coverage = args.out.resolve().parent / f'fsm_unit_coverage{suffix}.json'
    historical = (ROOT / 'validation' / 'task' / 'fsm_unit_coverage.json').resolve()
    if coverage.resolve() == historical:
        parser.error(f'--out {args.out} would overwrite the historical coverage file')
    for target in (args.out, coverage):
        if target.exists():
            parser.error(f'--out {args.out} would overwrite existing evidence: {target}')
    os.environ['FSM_UNIT_COVERAGE_JSON'] = str(coverage)

    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    loader = unittest.TestLoader()
    tests = loader.discover(str(ROOT / 'scripts' / 'tests'))
    sys.path.insert(0, str(ROOT / 'scripts' / 'task'))
    tests.addTests(loader.loadTestsFromModule(importlib.import_module('test_cut_fsm')))
    try:
        tests, missing = gate_suite(tests, manifest, ROOT, require_data=args.require_data)
    except ValueError as exc:
        parser.error(str(exc))

    result = unittest.TextTestRunner(verbosity=2).run(tests)
    python_files = sorted((ROOT / 'scripts').rglob('*.py'))
    json_files = sorted((ROOT / 'config').rglob('*.json'))
    static_errors = []
    for path in python_files:
        try:
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        except Exception as exc:
            static_errors.append(f'{path}: {exc}')
    for path in json_files:
        try:
            json.loads(path.read_text(encoding='utf-8-sig'))
        except Exception as exc:
            static_errors.append(f'{path}: {exc}')
    sources = python_files + sorted((ROOT / 'src').rglob('*.lua')) + json_files
    packages = {}
    for name in ('numpy', 'scipy', 'pillow', 'trimesh', 'fast-simplification', 'coppeliasim-zmqremoteapi-client', 'pyzmq'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    skips_are_data_bound = all(reason.startswith(SKIP_PREFIX) for _, reason in result.skipped)
    data_bundle = dict(manifest=MANIFEST.relative_to(ROOT).as_posix(),
                       require_data=args.require_data,
                       complete=not missing,
                       missing=missing)
    evidence = dict(success=result.wasSuccessful() and not static_errors and skips_are_data_bound,
                    tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                    failure_details=build_failure_details(result.failures, result.errors),
                    skipped=[dict(test=str(test), reason=reason) for test, reason in result.skipped],
                    python=platform.python_version(), packages=packages,
                    static_checks=dict(python_files=len(python_files), config_json_files=len(json_files), errors=static_errors),
                    source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    scope='Offline unit/mocked regressions and real Lua interpreter with sim stubs; live scene results are separate reports.',
                    data_bundle=data_bundle)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    data_skips = sum(reason.startswith(SKIP_PREFIX) for _, reason in result.skipped)
    print(f'offline suite: {evidence["success"]} {result.testsRun} tests, {data_skips} skipped for missing raw data; {out}')
    return 0 if evidence['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
