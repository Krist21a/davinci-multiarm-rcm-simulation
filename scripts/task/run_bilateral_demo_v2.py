"""Reproduce complete command streams across Lua hash-table iteration orders."""
from pathlib import Path

import run_bilateral_demo_v1 as first
from run_bilateral_demo_v1 import audit, base, check, motion, parent, pilot, replay, study

SPEC = first.SPEC.with_name('bilateral_demo_v2.json')
RESULT = study.ROOT/'validation/task/bilateral_demo_v2/summary.json'
FIELDS = {'arm', 'constraints', 't', 'from_angle', 'to_angle'}


def manifest(profile):
    spec = base.load(SPEC)
    batch = first.manifest(profile)
    saved = base.load(first.RESULT)
    check(base.sha256(first.RESULT) == spec['previous_sha256']
          and base.sha256(Path(first.__file__)) == spec['previous_source_sha256']
          and not saved['milestone_verified'] and not saved['reproduced']
          and len(saved['qualified']) == 8, 'unverified first repeat')
    batch.update(stage='demo_repeat', repeat=spec, repeat_pins={
        p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


def command_hashes(data, fields):
    events = data['tissue']['cut_events']
    check(len(fields) == len(FIELDS) and set(fields) == FIELDS
          and all(set(event) == FIELDS for event in events), 'cut event schema')
    values = dict(moves=data['moves'], decisions=data['decisions'], events=data['events'],
                  cut_events=events, approach_guard=data.get('approach_guard'))
    original = parent.digest(values)
    values['cut_events'] = [{k: event[k] for k in fields} for event in events]
    return original, parent.digest(values)


def verify(root, profile):
    batch = manifest(profile)
    _, pin = audit.v1.initial.sources(root, batch)
    rows = []
    for name in batch['cases']:
        row = audit.score(root/name, batch, pin)
        data = base.load(root/name/'result.json')
        raw, ordered = command_hashes(data, batch['repeat']['event_fields'][name])
        check(raw == row['command_sha256'], 'raw command digest')
        row.update(raw_command_sha256=raw, command_sha256=ordered)
        rows.append(row)
    return dict(id=batch['repeat']['id'], profile=profile, batch_sha256=pin, evidence_verified=True,
                motion_sha256=batch['demo']['motion_sha256'], **first.summarize(rows, batch), cases=rows)


def main():
    parser = pilot.parser()
    parser.description = __doc__
    parser.add_argument('--profile', choices=['nominal', 'recovery', 'milestone'], default='nominal')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    out, profile = args.out, args.profile
    root, result, view = out/'runs', out/'summary.json', out/'replay.html'
    if not args.verify_only:
        batch = manifest(profile)
        out.mkdir(parents=True, exist_ok=False)
        args.out = root
        pilot.collect(args, batch, motion.worker)
    report = verify(root, profile)
    if report['target_met']:
        html, report['viewer'] = replay.render(root, report)
        if args.verify_only:
            check(base.sha256(view) == report['viewer']['sha256'], 'viewer differs from raw captures')
        else:
            with view.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(html)
    if args.verify_only:
        check(base.load(result) == report, 'saved summary differs from raw evidence')
    else:
        base.write(result, report)
    print({k: report[k] for k in ('profile', 'scheduled', 'qualified', 'reproduced', 'milestone_verified')})
    print('Evidence', result)
    if report['target_met']:
        print('Offline replay', view)
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
