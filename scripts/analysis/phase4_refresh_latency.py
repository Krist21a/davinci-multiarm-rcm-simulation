"""Test simulated handoff delay using only already published stationary-stage error curves."""
from pathlib import Path

import phase4_sag_refresh as source
from phase4_sag_refresh import read, require, sha, write, sag

ROOT = Path(__file__).resolve().parents[2]
ID = 'phase4_refresh_latency_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = '4d5295c3b1a6a4043a56ecdfcb4355b0130ddc8592ae224721095f58601e9a2a'
HOME = ROOT/'validation/task'/ID
ORIGINAL = source.HOME/'estimates'


def delayed(timing, eligible, ticks):
    require(type(ticks) is int and 0 <= ticks <= 4, 'invalid lag')
    if not eligible or not timing['complete']:
        return dict(passed=False, missing=True)
    first = sag.projection.array(timing['fixed_mm'], (16,))
    second = sag.projection.array(timing['updated_mm'], (8,))
    require(min(first) >= 0. and min(second) >= 0. and 0. <= timing['change_mm'] < float('inf'),
            'invalid distances')
    cut = 8+ticks
    a,b = first[:cut+1],second[ticks:]
    worst = float(max(max(a),max(b)))
    return dict(passed=bool(worst < .05 and timing['change_mm'] < .05), missing=False,
                boundary=cut, first_max_mm=float(max(a)), second_max_mm=float(max(b)), worst_mm=worst,
                first_peak=int(a.argmax()), second_peak=cut+int(b.argmax()))


def evaluate():
    cfg = read(SPEC)
    summary = read(ORIGINAL/'summary.json')
    require(sha(SPEC) == PIN and cfg['id'] == ID and cfg['source'] == sha(ORIGINAL/'summary.json')
            and cfg['ticks'] == list(range(5)) and cfg['milliseconds_per_step'] == 50
            and sha(ORIGINAL/'scores.json') == summary['scores'] and summary['passed']
            and not summary['online'] and not summary['proposed_stage_executed'], 'changed source')
    data = read(ORIGINAL/'scores.json')
    base = source.summarize(data)
    require(all(summary[k] == v for k,v in base.items()), 'source not reproducible')
    windows = {}
    for start in (30,38):
        items = []
        for slot, group in data.items():
            by_key = {r['key']:r for r in group['rows']}
            for entry in group['comparisons']:
                a,b = [by_key[entry[k]] for k in ('first','second')]
                if a['tick'] == start:
                    cases = [delayed(entry['timing'], a['ok'] and b['ok'], lag) for lag in cfg['ticks']]
                    items.append(dict(slot=slot, plateau=a['index'], first=a['key'], second=b['key'], cases=cases))
        require([(v['slot'],v['plateau']) for v in items] == [(s,i) for s in source.SLOTS for i in range(3)],
                'missing plateau')
        by_delay = []
        for lag in cfg['ticks']:
            samples = [v['cases'][lag] for v in items]
            held = sum(r['passed'] for r in samples)
            peak = max((r['worst_mm'] for r in samples if not r['missing']), default=None)
            by_delay.append(dict(ms=lag*50, held=held, max_mm=peak))
        baseline = base['windows'][str(start)]
        require(by_delay[0]['held'] == baseline['held'] and by_delay[0]['max_mm'] == baseline['max_mm'],
                'zero-lag mismatch')
        safe = None
        for item in by_delay:
            if item['held'] != 6:
                break
            safe = item['ms']
        windows[str(start)] = dict(items=items, by_delay=by_delay, contiguous_ms=safe)
    passed = windows[cfg['primary']]['contiguous_ms'] == 200
    inputs = [SPEC, Path(__file__), Path(source.__file__), ORIGINAL/'summary.json', ORIGINAL/'scores.json']
    return dict(windows=windows, passed=passed, status='PASS' if passed else 'FAIL',
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in inputs}, retrospective=True,
                new_families=0, online=False, qualification=False, motion_authority=False)


if __name__ == '__main__':
    result = evaluate()
    HOME.mkdir(exist_ok=False)
    write(HOME/'summary.json',result)
    print(sha(HOME/'summary.json'),result['status'])
    for name, window in result['windows'].items():
        print(name,window['contiguous_ms'],window['by_delay'])
