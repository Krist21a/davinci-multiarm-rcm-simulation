"""Reconcile the marked baseline and the locked markerless development evidence."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT/'config/learn/phase4_entry_v1.json'
ARCHIVE = ROOT/'validation/task/markerless_stage2_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_files(files):
    for name, expected in files.items():
        path = (ROOT/name).resolve()
        require(path.is_relative_to(ROOT) and digest(path) == expected, 'input drift '+name)


def archive(name):
    folder = ARCHIVE/name
    manifest = read(folder/'delivery_manifest.json')
    verify_files(manifest['files'])
    return folder, len(manifest['files'])


def recount(protocol, lock, decision, bands):
    episodes = protocol['episodes']
    require(len(set(episodes)) == len(episodes) == 256 and lock['complete'] and not lock['error']
            and not lock['unprocessed'] and [e['ep'] for e in lock['rows']] == episodes, 'episode mismatch')
    rows = {(v['ep'], v['row']): v for v in decision['rows']}
    require(len(rows) == len(decision['rows']) == 3*len(episodes), 'missing or duplicate row')
    require(bands == [.0001, .0005, .0015, None], 'different guide schedule')
    tallies = [Counter() for _ in bands]
    elapsed = []
    for item in lock['rows']:
        ep, frames = item['ep'], item['frames']
        require(len(frames) == 4, 'incomplete reference or reviews')
        elapsed.extend(f['elapsed_ms'] for f in frames)
        bound = frames[0]['committed'] and frames[0]['elapsed_ms'] <= 200
        band = rows[ep, 9]['band']
        require(band in range(4), 'unknown guide')
        for n, f in zip((5, 7, 9), frames[1:], strict=True):
            label = rows[ep, n]
            call = f['call']
            require(call in ('clean', 'partial', 'unknown') and label['band'] == band
                    and (call, f['certificate'], f['elapsed_ms']) ==
                    (label['head'], label['certificate'], label['elapsed_ms']), 'locked call differs')
            require(bound or (call == 'unknown' and not f['certificate']), 'unbound call')
            require(not f['certificate'] or call == 'clean', 'permit without positive head')
        c, cls = tallies[band], rows[ep, 9]['cls']
        require(cls in ('clean', 'partial'), 'unexpected endpoint')
        c[cls] += 1
        c[cls+'_'+call] += 1
        c['raw_target_'+cls] += int(f['reply']['raw_action'] == 'TARGET_CERT')
        c['composed_target_'+cls] += int(f['certificate'])
        if not bound:
            c[cls+'_reference_unavailable'] += 1
    require(len(elapsed) == decision['n_timed'] == 1024 and all(isfinite(t) and t >= 0 for t in elapsed)
            and max(elapsed) == decision['p50_p95_max_ms'][-1], 'invalid timing')
    archived = [s for s in decision['strata'] if s['row'] == 9]
    require([s['band'] for s in archived] == list(range(4)), 'terminal bands changed')
    report = []
    for i, c in enumerate(tallies):
        observed = Counter({k: v for k, v in c.items() if not k.endswith('_reference_unavailable')})
        require(observed == Counter(archived[i]['counts']), 'terminal counts disagree')
        pairs = decision['matched'][str(i)]
        require(c['partial'] == c['clean'] == 32 and pairs >= 2, 'coverage inconclusive')
        gates = dict(no_false_clean=c['partial_clean'] == 0, clean_recall=c['clean_clean'] >= 26,
                     no_false_permit=c['composed_target_partial'] == 0)
        report.append(dict(guide_mm=None if bands[i] is None else bands[i]*1000,
                           archived_pairs=pairs, counts=dict(sorted(c.items())), gates=gates))
    passed = max(elapsed) <= 200 and all(all(r['gates'].values()) for r in report)
    require(not passed and decision['status'] == 'Q3_DEVELOPMENT_CRITERIA_NOT_MET'
            and decision['coverage'] and not decision['qualified'], 'different Q3 outcome')
    return dict(status=decision['status'], episodes=len(episodes), timed=len(elapsed),
                max_ms=max(elapsed), bands=report)


def audit():
    spec = read(SPEC)
    verify_files(spec['inputs'])
    q3, n = archive('s2q3_development_read_v1')
    entry, m = archive('s2q3_entry_near_v1')
    marked = read(ROOT/'validation/task/phase3_closed_loop_v1/summary.json')
    controls = read(ROOT/'validation/task/phase3_target_controls_v1/summary.json')
    require(marked['passed'] and marked['verified'] == len(marked['cases']) == 4
            and all(r['verified'] and all(r['gates'].values()) and r['progress'] == [0, 3, 5, 7, 9]
                    for r in marked['cases']) and controls['passed'] and
            (controls['positives'], controls['negatives']) == (4, 32), 'marked baseline drift')
    protocol = ROOT/'config/learn/s2q3_development_read_v1.json'
    lock, decision = read(q3/'predictions.json'), read(q3/'decision.json')
    require(digest(protocol) == lock['protocol'] == decision['protocol']
            and digest(q3/'predictions.json') == decision['predictions'], 'prediction lock drift')
    sheet = read(ROOT/'config/learn/markerless_stage2_d2_v1.json')['sheet']
    result = recount(read(protocol), lock, decision, sheet['guide_band_m'])
    near = read(entry/'decision.json')
    stats = near['stats']
    require(near['status'] == 'NEAR_COVERAGE_LIMITED' and not near['paired']
            and stats['near_failed']['n'] == stats['near_control']['n'] == 11, 'entry findings changed')
    return dict(id=spec['id'], protocol_sha256=digest(SPEC), audit_sha256=digest(Path(__file__)),
                manifest_entries=dict(q3=n, entry=m), marked_verified=marked['verified'], markerless=result,
                near=dict(status=near['status'], pairs=11, supported=len(near['paired'])),
                p2_screened=False, q4_authorized=False, new_simulations=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf8', newline='\n') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(report['markerless']['status'], 'archived episodes', report['markerless']['episodes'])
