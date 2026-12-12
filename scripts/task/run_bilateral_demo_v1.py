"""Run and independently verify the opt-in three-arm engineering demonstration."""
from pathlib import Path
import sys

import run_bilateral_motion_v2 as motion
from run_bilateral_motion_v2 import base, check, parent, pilot, study

sys.path.insert(0, str(study.ROOT/'scripts'/'analysis'))
import bilateral_replay as replay
import verify_bilateral_motion_v2 as audit

SPEC = study.ROOT/'config/task/bilateral_demo_v1.json'
RESULT = study.ROOT/'validation/task/bilateral_demo_v1/summary.json'


def manifest(profile):
    spec = base.load(SPEC)
    batch = motion.manifest()
    ref = base.load(motion.RESULT)
    reference = {r['name']: r for r in base.load(motion.motion.RESULT)['cases']}
    check(base.sha256(motion.RESULT) == spec['motion_sha256'] and ref['evidence_verified']
          and ref['batch_sha256'] == parent.digest(batch) and ref['target_met']
          and ref['verifier_sha256'] == base.sha256(Path(audit.__file__))
          and audit.summarize(ref['cases'], batch, reference)['target_met'], 'motion screen incomplete')
    check(profile in spec['profiles'], 'invalid profile')
    names = spec['profiles'][profile]
    check(names[0] == 'nominal' and len(set(names)) == len(names), 'profile needs unique cases and reference')
    for key in ('cases', 'offsets', 'placements'):
        batch[key] = {n: batch[key][n] for n in names}
    files = (Path(__file__), SPEC, Path(replay.__file__), replay.TEMPLATE)
    batch.update(stage='demo', demo=spec, profile=profile, demo_pins={p.name: base.sha256(p) for p in files})
    return batch


def summarize(rows, batch):
    refs = {s['name']: s for s in base.load(motion.RESULT)['cases']}
    check([r['name'] for r in rows] == list(batch['cases']), 'missing or changed demonstration case')
    matches, qualified = [], []
    for row in rows:
        name = row['name']
        original = refs[name]
        if audit.v1.valid_row(row) and row['history']['active_steps'] == 442:
            qualified.append(name)
        if all(row.get(k) == original.get(k) for k in (
                'support_sha256', 'centre_sha256', 'command_sha256', 'prefix', 'setup', 'feedback', 'fourth',
                'aim', 'transfer_mm', 'closures', 'history', 'hold', 'pre', 'primary', 'mechanics')):
            matches.append(name)
    ok = len(matches) == len(qualified) == len(rows)
    return dict(scheduled=len(rows), qualified=qualified, reproduced=matches,
                target_met=ok, milestone_verified=ok and batch['profile'] == 'milestone' and len(rows) == 8)


def verify(root, profile):
    batch = manifest(profile)
    _, pin = audit.v1.initial.sources(root, batch)
    rows = [audit.score(root/n, batch, pin) for n in batch['cases']]
    return dict(id=batch['demo']['id'], profile=profile, batch_sha256=pin, evidence_verified=True,
                motion_sha256=batch['demo']['motion_sha256'], **summarize(rows, batch), cases=rows)


def main():
    parser = pilot.parser()
    parser.description = __doc__
    parser.add_argument('--profile', choices=['nominal', 'recovery', 'milestone'], default='nominal')
    parser.add_argument('--verify-only', action='store_true',
                        help='recheck an existing demo directory without launching a simulator')
    args = parser.parse_args()
    root = args.out/'runs'
    report_path = args.out/'summary.json'
    view_path = args.out/'replay.html'
    if not args.verify_only:
        batch = manifest(args.profile)
        args.out.mkdir(parents=True, exist_ok=False)
        args.out = root
        pilot.collect(args, batch, motion.worker)
    report = verify(root, args.profile)
    if report['target_met']:
        html, viewer = replay.render(root, report)
        report['viewer'] = viewer
    if args.verify_only:
        saved = base.load(report_path)
        check(saved == report, 'summary differs from raw evidence')
        if report['target_met']:
            check(viewer['sha256'] == base.sha256(view_path), 'viewer differs from verified output')
    else:
        if report['target_met']:
            with view_path.open('x', encoding='utf-8', newline='\n') as out:
                out.write(html)
        base.write(report_path, report)
    print({key: report[key] for key in ('profile', 'scheduled', 'qualified', 'reproduced', 'milestone_verified')})
    print('Evidence', report_path)
    if report['target_met']:
        print('Offline replay', view_path)
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
