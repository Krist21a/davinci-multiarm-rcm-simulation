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
EXTERNAL_SKIP_PREFIX = 'requires external build artifact:'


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


def manifest_module_missing(manifest):
    missing = {}
    for module, spec in manifest.get('modules', {}).items():
        absent = [path for path in spec.get('external_files', {}) if not Path(path).is_file()]
        if absent:
            missing[module] = absent
    return missing


def manifest_test_external_missing(manifest):
    missing = {}
    for test_id, spec in manifest.get('tests', {}).items():
        absent = [path for path in spec.get('external_files', {}) if not Path(path).is_file()]
        if absent:
            missing[test_id] = absent
    return missing


def module_test_match(test_id, module):
    return test_id.startswith(module + '.') or test_id == 'unittest.loader._FailedTest.' + module


def build_failure_details(failures, errors):
    details = []
    for kind, entries in (('failure', failures), ('error', errors)):
        for test, traceback_text in entries:
            lines = [line.strip() for line in traceback_text.splitlines() if line.strip()]
            message = lines[-1] if lines else ''
            details.append({'test': test.id(), 'kind': kind, 'message': message[:300]})
    return details


def gate_suite(suite, manifest, root, require_data=False, require_external=False):
    root = Path(root)
    ids = {test.id() for test in iter_tests(suite)}
    missing_external_modules = manifest_module_missing(manifest)
    missing_external_tests = manifest_test_external_missing(manifest)

    def inside_missing_module(test_id):
        return any(test_id.startswith(module + '.') for module in missing_external_modules)

    unknown = sorted(test_id for test_id in set(manifest.get('tests', {})) - ids
                     if not inside_missing_module(test_id))
    if unknown:
        raise ValueError('manifest test id not found in discovered suite: ' + unknown[0])
    stale_modules = sorted(
        module for module in manifest.get('modules', {})
        if not any(module_test_match(test_id, module) for test_id in ids)
    )
    if stale_modules:
        raise ValueError('manifest module not found in discovered suite: ' + stale_modules[0])
    missing = manifest_missing(manifest, root)
    missing_external = {**missing_external_modules, **missing_external_tests}

    def rebuild(node):
        if not isinstance(node, unittest.TestSuite):
            test_id = node.id()
            absent = missing.get(test_id)
            if absent and not require_data:
                reason = (f'{SKIP_PREFIX} {len(absent)} missing files; '
                          f'first missing: {absent[0]}')
                return DataBundleSkip(node, reason)
            test_external_absent = missing_external_tests.get(test_id)
            if test_external_absent and not require_external:
                reason = (f'{EXTERNAL_SKIP_PREFIX} {len(test_external_absent)} missing files; '
                          f'first missing: {test_external_absent[0]}')
                return DataBundleSkip(node, reason)
            for module, external_absent in missing_external_modules.items():
                if external_absent and module_test_match(test_id, module) and not require_external:
                    reason = (f'{EXTERNAL_SKIP_PREFIX} {len(external_absent)} missing files; '
                              f'first missing: {external_absent[0]}')
                    return DataBundleSkip(node, reason)
            return node
        return unittest.TestSuite([rebuild(test) for test in node])

    return rebuild(suite), missing, missing_external


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True,
                        help='required versioned results path; also redirects the FSM coverage JSON to a sibling versioned name')
    parser.add_argument('--require-data', action='store_true',
                        help='run data-bound tests without raw-bundle gating, so absent raw-bundle files remain failures')
    parser.add_argument('--require-external', action='store_true',
                        help='run external-artifact tests without gating, so absent external artifacts remain failures')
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
        tests, missing, missing_external = gate_suite(
            tests, manifest, ROOT, require_data=args.require_data, require_external=args.require_external)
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

    skip_prefixes = (SKIP_PREFIX, EXTERNAL_SKIP_PREFIX)
    skips_are_data_bound = all(reason.startswith(skip_prefixes) for _, reason in result.skipped)
    data_bundle = dict(manifest=MANIFEST.relative_to(ROOT).as_posix(),
                       require_data=args.require_data,
                       require_external=args.require_external,
                       complete=not missing and not missing_external,
                       missing=missing,
                       missing_external=missing_external)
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
