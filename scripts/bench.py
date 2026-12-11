"""Engineering command-line interface for sealed benchmark evidence and offline checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
EXTERNAL_COPY_NOTE = ('checking a copy verifies artifact bytes only; it is not verification of frozen execution '
                      'at F:/davinci_m5_learn')


def emit_json(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def marked_bench_replay():
    scripts = str(SCRIPTS)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from analysis import marked_bench_replay as replay
    return replay


def bench_external_module():
    data_dir = str(SCRIPTS / 'data')
    if data_dir not in sys.path:
        sys.path.insert(0, data_dir)
    import bench_external
    return bench_external


def external_root_argument(args):
    text = args.external_root if args.external_root is not None else os.environ.get('DAVINCI_M5_LEARN')
    return Path(text) if text else None


def command_list(args):
    emit_json(marked_bench_replay().list_blocks())
    return 0


def command_report(args):
    emit_json(marked_bench_replay().report())
    return 0


def command_score(args):
    emit_json(marked_bench_replay().score_block(args.block))
    return 0


def command_check_external(args):
    root = external_root_argument(args)
    if root is None:
        raise ValueError('supply --external-root or set DAVINCI_M5_LEARN to the artifact directory')
    bench_external = bench_external_module()
    result = bench_external.check_external(root)
    result['note'] = EXTERNAL_COPY_NOTE
    emit_json(result)
    return 0 if result['complete'] else 1


def command_run_offline(args):
    bench_external = bench_external_module()
    root = external_root_argument(args)
    out = args.out.resolve()
    command = [
        sys.executable,
        '-B',
        str(ROOT / 'scripts' / 'tests' / 'run_offline_suite.py'),
        '--out',
        str(out),
    ]
    if args.require_data:
        command.append('--require-data')
    if args.require_external:
        command.append('--require-external')
    with bench_external.mapped_external_root(root):
        completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode:
        print(f'bench.py: error: offline suite failed with exit code {completed.returncode}', file=sys.stderr)
    return completed.returncode


def command_fixed_identity(args):
    runner = SCRIPTS / 'task' / 'launch_marked_fixed_identity.py'
    return subprocess.run([sys.executable, '-B', str(runner), '--run-registered-batch'], cwd=ROOT).returncode


def command_fixed_identity_v2(args):
    runner = SCRIPTS / 'task' / 'launch_marked_fixed_identity_v2.py'
    return subprocess.run([sys.executable, '-B', str(runner), '--run-registered-batch'], cwd=ROOT).returncode


def external_root_help():
    return ('directory corresponding to F:/davinci_m5_learn, not the F:/ drive root; '
            'defaults to the DAVINCI_M5_LEARN environment variable when the option is omitted')


def build_parser():
    parser = argparse.ArgumentParser(
        prog='bench.py',
        description='Read sealed benchmark evidence, verify external artifacts, or run the write-once offline suite.',
    )
    subcommands = parser.add_subparsers(dest='command', required=True)

    list_parser = subcommands.add_parser('list', help='print the registered M7 block list as JSON')
    list_parser.set_defaults(func=command_list)

    report_parser = subcommands.add_parser('report', help='print the archived M7 receipt report as JSON')
    report_parser.set_defaults(func=command_report)

    score_parser = subcommands.add_parser('score', help='replay one sealed M7 block scorer offline')
    score_parser.add_argument('--block', type=int, required=True, help='zero-based registered block index')
    score_parser.set_defaults(func=command_score)

    check_parser = subcommands.add_parser(
        'check-external',
        help='verify pinned external artifact hashes without mounting a drive',
        description=('Verify pinned external artifact bytes below a directory corresponding to '
                     'F:/davinci_m5_learn. This never mounts or changes a drive; checking a copy is not '
                     'verification of frozen execution at that frozen path.'))
    check_parser.add_argument('--external-root', type=Path, help=external_root_help())
    check_parser.set_defaults(func=command_check_external)

    run_parser = subcommands.add_parser('run', help='run a fixed engineering check')
    run_subcommands = run_parser.add_subparsers(dest='run_command', required=True)
    offline_parser = run_subcommands.add_parser(
        'offline',
        help='run scripts/tests/run_offline_suite.py with only its strict requirement flags')
    offline_parser.add_argument('--out', type=Path, required=True,
                                help='fresh write-once report path; relative paths are resolved before invocation')
    offline_parser.add_argument('--require-data', action='store_true',
                                help='forward --require-data to the offline suite')
    offline_parser.add_argument('--require-external', action='store_true',
                                help='forward --require-external to the offline suite')
    offline_parser.add_argument('--external-root', type=Path, help=external_root_help())
    offline_parser.set_defaults(func=command_run_offline)
    identity = run_subcommands.add_parser('fixed-identity', help='launch the one-shot registered fixed-policy simulator batch (up to 13 attempts)')
    identity.add_argument('--run-registered-batch', action='store_true', required=True,
                          help='debit the engineering budget and launch fresh dedicated simulations')
    identity.set_defaults(func=command_fixed_identity)
    identity_v2 = run_subcommands.add_parser('fixed-identity-v2', help='launch the one-shot v2 engineering confirmation; up to 13 fresh simulations')
    identity_v2.add_argument('--run-registered-batch', action='store_true', required=True,
                             help='debit the engineering budget and launch fresh dedicated simulations')
    identity_v2.set_defaults(func=command_fixed_identity_v2)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
