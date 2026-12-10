"""Seal the whole-face corridor readings, then join independent seam labels."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import DATA, ROOT, depths, digest, load, material_state, write
from m5_guided_bank_corridor_v1 import measure


SPEC = ROOT/'config/task/m5_guided_bank_corridor_v1.json'
LOOK = DATA/'seam_rim_look_v1'
GUIDED = DATA/'m5_guided_entry_clearance_v1'
CASES = ('near', 'b', 'c')
SOURCES = (SPEC, Path(__file__).resolve(), Path(__file__).with_name('replay_cell_v2.py'),
           Path(__file__).with_name('cell_v2_controls.py'),
           *(ROOT/'scripts/vision'/n for n in ('m5_guided_bank_corridor_v1.py',
                                               'ruler_readout.py', 'cell_certificate_v1.py')),
           ROOT/'scripts/task/seam_topology.py')


def controls():
    def render(n):
        rgb = np.zeros((156,38,3), dtype=np.uint8)
        z = np.full(rgb.shape[:2],.150,np.float32)
        for j in range(13):
            r,k = 32+48*(j%4),35+46*(j//4)
            row = slice(12*j,12*j+12)
            rgb[row,:10] = (r,235,k)
            rgb[row,28:] = (r,k,235)
            z[row,:10] = z[row,28:] = .100
            if j >= n:
                rgb[row,10:28] = (248,24+14*j,147)
                z[row,10:28] = .100
        return rgb,z

    tests = []
    for n in (0,7,8,9,10,11):
        expected = (('BELOW',n) if 1 <= n <= 8 else ('TARGET',n)
                    if n in (9,10) else ('UNKNOWN',None))
        tests.append((f'rows_{n}',render(n),expected))
    for name, pos, colour, depth_m in (
            ('entry_shutter',np.s_[:12,12:25],(64,64,64),.090),
            ('upstream_bridge',np.s_[75:78,14:23],(248,24+14*6,147),.100),
            ('invalid_first_row',np.s_[:12,10:28],(0,0,0),np.nan),
            ('terminal_shutter',np.s_[108:132,10:28],(64,64,64),.090)):
        rgb,z = render(9)
        rgb[pos],z[pos] = colour,depth_m
        tests.append((name,(rgb,z),('UNKNOWN',None)))
    rows = []
    for name,(rgb,z),expected in tests:
        for sigma,depth in depths(z):
            out = measure(rgb,depth,far=.3,sigma=sigma)
            observed = out['verdict'],out['prefix_mm']
            rows.append(dict(name=name,sigma=sigma,observed=observed,expected=expected,
                             passed=observed == expected))
    return rows


def sources():
    return {p.resolve().relative_to(ROOT).as_posix():digest(p) for p in SOURCES}


def predict(out, guided_dir):
    plan = load(SPEC)
    if any(digest(ROOT/p) != sha for p,sha in plan['pins'].items()):
        raise ValueError('historical preregistration pin changed')
    original = load(DATA/'cell_certificate_v2_dev/registration.json')['images']
    images = {p:expected for p,expected in original.items()
              if p.split('/')[:1] == [LOOK.name] and p.split('/')[1] in CASES}
    if len(images) != 15:
        raise ValueError('wrong historical image coverage')
    pair = load(GUIDED/'paired_review_diagnostic.json')['reviews']
    images.update({f'guided/{row["tick"]:03d}_certificate.npz':row['frame_sha256'] for row in pair})
    out.mkdir(exist_ok=False)
    registration = out/'registration.json'
    write(registration, dict(protocol=plan, sources=sources(), images=images))
    tests = controls()
    write(out/'synthetic.json', tests)
    if not all(r['passed'] for r in tests):
        raise ValueError('synthetic gate failed; no saved frame was scored')
    predictions = {}
    for key,expected in images.items():
        p = (guided_dir/Path(key).name) if key.startswith('guided/') else DATA/key
        if digest(p) != expected:
            raise ValueError('image source pin changed')
        if expected in predictions:
            continue
        with np.load(p, allow_pickle=False) as frame:
            im,z = frame['rgb'],frame['depth']
            if z.shape != (1920,2560) or im.shape != z.shape+(3,):
                raise ValueError('unregistered sensor dimensions')
            far = frame['far'].item() if key.startswith('guided/') else .3
            predictions[expected] = [dict(sigma=sigma,**measure(im,depth,far=far,sigma=sigma))
                                     for sigma,depth in depths(z)]
    write(out/'predictions.json',dict(registration_sha256=digest(registration),results=predictions))


def score(out):
    reg, frozen = (load(out/n) for n in ('registration.json','predictions.json'))
    if (frozen['registration_sha256'] != digest(out/'registration.json') or reg['sources'] != sources()
            or reg['protocol'] != load(SPEC) or set(reg['images'].values()) != set(frozen['results'])
            or any(digest(ROOT/p) != sha for p,sha in reg['protocol']['pins'].items())):
        raise ValueError('sealed prediction or source pin changed')
    rows, covered = [], set()

    def join(key, group, phase, mm, required):
        covered.add(key)
        target = 'BELOW' if 0 < mm < 9 else 'TARGET' if 9 <= mm <= 10 else 'UNKNOWN'
        for v in frozen['results'][reg['images'][key]]:
            optical = (v['verdict'],v['prefix_mm'])
            expected = (target,mm) if target != 'UNKNOWN' else ('UNKNOWN',None)
            wrong_known = v['verdict'] != 'UNKNOWN' and optical != expected
            rows.append(dict(path=key, group=group, phase=phase, actual_mm=mm,
                             sigma=v['sigma'], verdict=optical[0], prefix_mm=optical[1],
                             qualified=required is None or optical == required,
                             why=v['reason'],wrong_known=wrong_known))

    decision = load(LOOK/'decision.json')
    for item in decision['cases']:
        case = item['case']
        if case not in CASES:
            raise ValueError('unregistered archived trajectory')
        p = LOOK/case/'probe.json'
        o = load(p)
        if digest(p) != item['probe_sha256'] or not (o['qualified'] and o['matched']):
            raise ValueError('unmatched archived trajectory')
        for v in o['frames']:
            key = f'{LOOK.name}/{case}/high/{v["key"]}.npz'
            p = LOOK/case/'structure'/(v['key']+'.npz')
            if (digest(p) != v['structure_sha256'] or reg['images'][key] != v['high_sha256']
                    or not v['closed'] or not v['restored']):
                raise ValueError('unmatched structure or optics')
            with np.load(p,allow_pickle=False) as f:
                s = material_state(f['edges'])
                mm = s['prefix_rows']
                if mm != v['prefix_mm'] or not np.array_equal(s['faces'],f['faces']):
                    raise ValueError('archived structure label drift')
            expected = (('BELOW' if mm == 8 else 'TARGET'),mm) if v['phase']=='backoff' else None
            join(key,case,v['phase'],mm,expected)
    r = load(GUIDED/'nominal.json')
    mm = round(r['final']['cut_length_m']*1000)
    g = [x for x in r['events'] if x['event']=='guided_prefix_review']
    moves = [x for x in r['events'] if x['event']=='guided_entry_clearance' and x['accepted']]
    if len(g) != 2 or len(moves) != 1 or not r['actual_closed']:
        raise ValueError('guided acquisition not matched')
    for i,e in enumerate(g):
        key = f'guided/{e["file"]}'
        if reg['images'][key] != e['frame_sha256'] or not e['physically_closed']:
            raise ValueError('guided labels not matched')
        qualified = ('BELOW',mm) if i else ('UNKNOWN',None)
        join(key,'guided','cleared' if i else 'obstructed',mm,qualified)
    if covered != set(reg['images']):
        raise ValueError('incomplete coverage')
    gate = all(v['qualified'] and not v['wrong_known'] for v in rows)
    result = dict(predictions_sha256=digest(out/'predictions.json'), exposure_records=len(covered),
                  unique_images=len(frozen['results']), variants=len(rows),
                  wrong_known=sum(v['wrong_known'] for v in rows), passed=gate,
                  matching_guided_8_9_10_controls=False, authorizes_motion=False, rows=rows)
    write(out/'decision.json',result)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--guided-frames',type=Path)
    a = p.parse_args()
    if a.stage == 'predict':
        if a.guided_frames is None:
            p.error('--guided-frames is required for prediction')
        predict(a.out,a.guided_frames)
    else:
        score(a.out)


if __name__ == '__main__':
    main()
