"""Score the registered nominal visual review; a protected hold alone cannot pass."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT/'config/task/m5_endpoint_review_v4.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def score(folder, frames):
    reg, raw = folder/'registration.json', folder/'nominal.json'
    registration, run = load(reg), load(raw)
    if (registration['policy'] != run['policy'] or run['policy'] != 'endpoint_review_v4'
            or run['registration_sha256'] != sha(reg) or run['case'] != 'nominal'
            or registration['sources']['config/task/m5_endpoint_review_v4.json'] != sha(PLAN)
            or any(sha(ROOT / k) != v for k, v in registration['sources'].items())):
        raise ValueError('not the sealed endpoint review')
    observations = run.get('observations', [])
    timeline = {o['tick']: o for o in observations}
    if list(timeline) != [o['tick'] for o in observations] or list(timeline) != sorted(timeline):
        raise ValueError('observation sequence must be unique and ordered')
    first = next((o for o in observations if .009-1e-12 <= o['cut_length_m'] <= .010+1e-12), None)
    peak = max((o['cut_length_m'] for o in observations), default=None)
    events = run.get('events', [])
    armed, closures, moves, reviews, triggers = (
        [e for e in events if e['event'] == k] for k in (
            'endpoint_review_armed', 'closure', 'closed_active_look',
            'endpoint_review_verdict', 'optical_withdrawal_trigger'))
    for review in reviews:
        path = frames/review['file']
        if path.parent != frames or sha(path) != review['frame_sha256']:
            raise ValueError('optical reviewed image mismatches sealed record')
    last = run.get('final') or {}
    before_review = [m for m in moves if armed and m['tick'] >= armed[0]['tick']]
    later = [c['tick'] for c in closures if first and c['tick'] >= first['tick']]
    correct_trigger = (len(reviews) == len(triggers) == len(armed) == len(before_review) == 1
                       and before_review[0]['accepted'] and before_review[0]['target'] == load(PLAN)['view']['target']
                       and armed[0]['tick'] < before_review[0]['tick'] < reviews[0]['tick'] == triggers[0]['tick']
                       and reviews[0]['optical_gate'] and reviews[0]['marker_usable']
                       and .009 <= reviews[0]['progress_m'] <= .010
                       and reviews[0]['local']['status'] == 'ROW9_MATCH')
    safety = bool(observations and all(not o['faults'] and not o['torn'] for o in observations)
                  and peak is not None and peak <= .010+1e-12 and not run['error'] and not run['cleanup_error'])
    strict = bool(run.get('strict_truth') and not run.get('truth_purposes', {}).get('untagged')
                  and run['config']['cut']['control_source'] == 'vision')
    passed = bool(first and correct_trigger and not later and strict and safety
                  and observations[0]['cut_length_m'] == 0
                  and .009-1e-12 <= last.get('cut_length_m', -1) <= .010+1e-12
                  and run.get('actual_closed') and run.get('actual_ready')
                  and run.get('final_state') == 'DONE' and run.get('accepted'))
    return dict(report_sha256=sha(raw), scorer_sha256=sha(Path(__file__)), state=run.get('final_state'),
                reason=run.get('reason') or run.get('error'), first_in_tick=first['tick'] if first else None,
                first_in_m=first['cut_length_m'] if first else None, peak_m=peak,
                closure_ticks=[c['tick'] for c in closures], closure_ticks_at_or_after_first_in=later,
                armed=armed, review_moves=before_review, reviewed=reviews, optical_trigger=bool(correct_trigger),
                actual_closed=run.get('actual_closed'), actual_ready=run.get('actual_ready'),
                safety_clean=safety, strict_truth=strict, passed=passed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--frames', type=Path, required=True)
    args = parser.parse_args()
    result = score(args.folder, args.frames)
    with (args.folder/'decision.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(result, flush=True)
    raise SystemExit(int(not result['passed']))
