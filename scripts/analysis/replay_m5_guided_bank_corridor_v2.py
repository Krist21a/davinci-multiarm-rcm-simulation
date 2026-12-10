"""Freeze v2 optical replay before joining the archived v1 structural labels."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import DATA, ROOT, depths, digest, load, write
from m5_guided_bank_corridor_v2 import measure


SPEC = ROOT/'config/task/m5_guided_bank_corridor_v2.json'
V1 = DATA/'m5_guided_bank_corridor_v1'
FILES = (SPEC, Path(__file__).resolve(), Path(__file__).with_name('cell_v2_controls.py'),
         Path(__file__).with_name('replay_cell_v2.py'),
         *(ROOT/'scripts/vision'/n for n in ('m5_guided_bank_corridor_v2.py',
          'm5_guided_bank_corridor_v1.py','ruler_readout.py','cell_certificate_v1.py')))


def controls():
    def render(n):
        im = np.zeros((156,38,3), dtype=np.uint8)
        z = np.full(im.shape[:2],.150,np.float32)
        for j in range(13):
            r,b = 32+48*(j%4),35+46*(j//4)
            rows = slice(j*12,(j+1)*12)
            im[rows,:10],im[rows,28:] = (r,235,b),(r,b,235)
            z[rows,:10] = z[rows,28:] = .100
            if j>=n:
                im[rows,10:19],im[rows,19:28] = (248,24+14*j,147),(248,24+14*j,205)
                z[rows,10:28] = .100
        return im,z

    cases = [(f'rows_{n}',render(n), ('BELOW',n) if 0<n<9 else ('TARGET',n) if n in (9,10)
              else ('UNKNOWN',None)) for n in (0,7,8,9,10,11)]
    for name,roi,col,z_mm,expected in (
            ('attached_cap',np.s_[72:84,22:28],(14,108,205),100,('TARGET',9)),
            ('detached_cap',np.s_[72:84,22:28],(14,108,205),91,('UNKNOWN',None)),
            ('unrelated_cap',np.s_[72:84,22:28],(14,108,147),100,('UNKNOWN',None)),
            ('partial_boundary',np.s_[108:120,10:19],(0,0,0),150,('TARGET',9)),
            ('covered_partial',np.s_[108:120,10:19],(60,60,60),90,('UNKNOWN',None)),
            ('one_next_face',np.s_[120:132,10:19],(248,164,205),100,('UNKNOWN',None)),
            ('entry_shutter',np.s_[:12,14:26],(60,60,60),90,('UNKNOWN',None)),
            ('off_chord_bridge',np.s_[75:78,14:23],(248,108,147),100,('UNKNOWN',None)),
            ('missing_depth',np.s_[:12,10:28],(0,0,0),np.nan,('UNKNOWN',None))):
        im,z = render(9)
        im[roi],z[roi] = col,z_mm/1000
        cases.append((name,(im,z),expected))
    out = []
    for name,(rgb,z),expected in cases:
        for sigma,depth in depths(z):
            p = measure(rgb,depth,far=.3,sigma=sigma)
            value = p['verdict'],p['prefix_mm']
            out.append(dict(case=name,sigma=sigma,expected=expected,observed=value,
                            passed=value==expected,reason=p['reason']))
    return out


def registration(plan):
    old = V1/'registration.json'
    if digest(old)!=plan['v1_registration_sha256']:
        raise ValueError('historical registration pin changed')
    return dict(protocol=plan,sources={p.relative_to(ROOT).as_posix():digest(p) for p in FILES},
                images=load(old)['images'])


def predict(out, guided):
    reg = registration(load(SPEC))
    out.mkdir(exist_ok=False)
    write(out/'registration.json',reg)
    checks = controls()
    write(out/'synthetic.json',checks)
    if not all(v['passed'] for v in checks):
        raise ValueError('synthetic gate failed; no physical prediction')
    results = {}
    for key,sha in reg['images'].items():
        new = key.startswith('guided/')
        p = guided/Path(key).name if new else DATA/key
        if digest(p)!=sha:
            raise ValueError('archived exposure changed')
        if sha in results:
            continue
        with np.load(p,allow_pickle=False) as f:
            rgb,z = f['rgb'],f['depth']
            if z.shape!=(1920,2560) or rgb.shape!=z.shape+(3,):
                raise ValueError('unexpected RGB-D size')
            far = f['far'].item() if new else .3
            results[sha] = [dict(sigma=s,**measure(rgb,d,far=far,sigma=s)) for s,d in depths(z)]
    write(out/'predictions.json',dict(registration_sha256=digest(out/'registration.json'),results=results))


def score(out):
    plan = load(SPEC)
    reg,pred = (load(out/n) for n in ('registration.json','predictions.json'))
    v1_decision = V1/'decision.json'
    if (reg!=registration(plan) or pred['registration_sha256']!=digest(out/'registration.json')
            or set(reg['images'].values())!=set(pred['results']) or digest(v1_decision)!=plan['v1_decision_sha256']):
        raise ValueError('unsealed prediction or structural join')
    rows,seen = [],set()
    for old in load(v1_decision)['rows']:
        key,sigma,mm = (old[k] for k in ('path','sigma','actual_mm'))
        phase = old['phase']
        if (key,sigma) in seen:
            raise ValueError('duplicate structure label')
        seen.add((key,sigma))
        p, = [r for r in pred['results'][reg['images'][key]] if r['sigma']==sigma]
        target = ('BELOW',mm) if 0<mm<9 else ('TARGET',mm) if mm in (9,10) else ('UNKNOWN',None)
        observed = p['verdict'],p['prefix_mm']
        needed = ('UNKNOWN',None) if phase=='obstructed' else target if phase in ('cleared','backoff') else None
        rows.append(dict(path=key,phase=phase,actual_mm=mm,sigma=sigma,verdict=observed[0],
                         prefix_mm=observed[1],why=p['reason'],qualification=needed,
                         qualified=needed is None or needed==observed,worse_known=(
                             observed[0]!='UNKNOWN' and observed!=target)))
    if seen!={(key,s) for key in reg['images'] for s in (0.,.0005)}:
        raise ValueError('incomplete structural join')
    result = dict(predictions_sha256=digest(out/'predictions.json'),
                  exposure_records=len(reg['images']),unique_images=len(pred['results']),
                  variants=len(rows),wrong_known=sum(r['worse_known'] for r in rows),
                  passed=all(r['qualified'] and not r['worse_known'] for r in rows),
                  authorizes_motion=False,matching_guided_controls=False,rows=rows)
    write(out/'decision.json',result)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--guided-frames',type=Path)
    a = p.parse_args()
    if a.stage=='predict':
        if a.guided_frames is None:
            p.error('--guided-frames required')
        predict(a.out,a.guided_frames)
    else:
        score(a.out)


if __name__=='__main__':
    main()
