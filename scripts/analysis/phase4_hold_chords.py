"""Post-lock, non-controlling comparison of measured and material spans at the same stops."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_hold_approach as live
from run_phase4_hold_approach import read,sha,check,emit,control
import phase4_hold_approach_audit as audit

ID = 'phase4_hold_chords_v1'
OUT = live.DATA/ID
RAW = live.OUT
ROWS = [4,5,6,7]
COLUMNS = [1,9,14,22]
PAIRS = [[1,22],[1,14],[9,22]]


def registration(pin):
    scan = RAW/'hold'
    start = read(scan/'start.json')
    lock = read(scan/'lock.json')
    check(sha(scan/'lock.json')==pin and sha(scan/'start.json')==lock['start']
          and list(lock['files'])==[n+'.json' for n in live.SLOTS]
          and all(sha(scan/k)==v for k,v in lock['files'].items()),'changed optical archive')
    batch = control.verify(live,start['lock'])
    paths = [Path(__file__),*(ROOT/'scripts/learn'/(s+'.py') for s in
             ('s2u3a1_protocol','s2u3a1_waist','s2u3a_outboard_reader_v2','s2b_m6a_online_observer'))]
    return dict(id=ID,motion=start['lock'],observer=pin,source=live.ID,slots=live.SLOTS,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                station=batch['station'],steps=batch['passive_hold']['steps'],roles=list(live.ROLES),
                rows=ROWS,columns=COLUMNS,pairs=PAIRS,
                design='Strictly post-lock mechanical diagnosis on known P1 data. Do not feed any labels '
                       'back into observation, action, reference selection or the prior scores. For each '
                       'listed exposure independently project the original 16 stations into the unmodified '
                       'noisy wide depth crop using the U3a.1 training rule: positive camera Z, central '
                       '512 square, measured depth positive, absolute difference <3 mm. Report foreground, '
                       'background and missing separately. Compare optical and material spans using '
                       'exactly the original chosen pair and rows. Also compute all three spans using all '
                       'four rows regardless of visibility. Each follow-up relative to arrival only. '
                       'Do not interpret depth consistency as proof of material point identity.',
                gates='Count all 24 follow-ups. Require predicted and measured support actions identical '
                      'for all 24 selected spans, and no reported optical correction for a mechanically '
                      'in-band span. No credit for missing. Classify using 0.12 mm median and 0.15 mm '
                      'unscaled MAD, unchanged. All later rows after any earlier failure diagnostic only.',
                authority=False,qualification=False,online=False)


def action(widths):
    check(len(widths) in (3,4) and np.isfinite(widths).all(),'bad span population')
    value = float(np.median(widths))
    mad = float(np.median(np.abs(np.asarray(widths)-value)))
    label = ('dispersion' if mad>.15 else 'would_pull' if value>.12 else
             'overstretch_veto' if value<-.12 else 'in_band')
    return dict(action=label,mm=value,mad=mad)


def delta(a,b,rows,pair):
    check(pair in PAIRS and len(set(rows))==len(rows) and set(rows)<=set(ROWS),'unexpected span')
    def lengths(points):
        left,right = points[rows,pair[0]],points[rows,pair[1]]
        return 1000.*np.linalg.norm(left-right,axis=1)
    return action(lengths(a)-lengths(b))


def project(points,meta,z):
    x = points[np.ix_(ROWS,COLUMNS)]
    camera = (x-np.asarray(meta['cam_t']))@np.asarray(meta['cam_R'])
    check(camera.shape==(4,4,3) and np.isfinite(camera).all() and z.shape==(960,1280),'invalid chart')
    depth = camera[...,2]
    with np.errstate(divide='ignore',invalid='ignore'):
        uv = 255.5-audit.host.K[2]*camera[...,:2]/depth[...,None]
    inside = (depth>0.)&(uv>=0.).all(2)&(uv<=511.).all(2)
    xx,yy = np.rint(np.where(inside[...,None],uv,0.)).astype(int).transpose(2,0,1)
    measured = z[yy+224,xx+384]
    valid = inside&(measured>0.)
    error = measured-depth
    masks = dict(outside=~inside,missing=inside&~valid,foreground=valid&(error<=-.003),
                 behind=valid&(error>=.003),consistent=valid&(abs(error)<.003))
    check((sum(v.astype(int) for v in masks.values())==1).all(),'unaccounted ray')
    return {k:v.sum(0).tolist() for k,v in masks.items()}


def review(name,batch):
    folder = RAW/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    _,nodes,_ = control.original.mechanics(folder,log,r,batch)
    frames = audit.images(live,name,batch)
    locked = read(RAW/'hold'/(name+'.json'))['rows']
    check(list(locked)==list(frames),'changed exposure count')
    results = {}
    for tag,(meta,(_,z)) in frames.items():
        item = locked[tag]
        i = meta['steps']-1
        check(r['monitor'][i]['time_s']==meta['stamp'],'misaligned physical comparison')
        obs = item['current'] if item['current'] is not None else item
        row = results[tag] = dict(ray_counts=project(nodes[i],meta,z),lifted=obs['facts']['by_column'])
        if tag=='reference':
            continue
        if tag=='arrival':
            arrival = nodes[i]
            continue
        m = obs['measurement']
        row.update(optical=m['action'],optical_mm=m['e_out_mm'],optical_mad=m['MAD_out_mm'],
                   pair=m['pair'],rows=m['rows'],selected=None,
                   full=[delta(arrival,nodes[i],ROWS,pair) for pair in PAIRS])
        if m['pair'] is not None:
            selected = delta(arrival,nodes[i],m['rows'],m['pair'])
            observed = action(np.array(m['ref_mm'])-m['cur_mm'])
            check(observed==dict(action=row['optical'],mm=row['optical_mm'],mad=row['optical_mad']),
                  'changed predicted width difference')
            row.update(selected=selected,bias_mm=observed['mm']-selected['mm'])
    return results


def summarize(data):
    check(list(data)==live.SLOTS and all(list(record)==list(live.ROLES[:len(record)])
          for record in data.values()),'missing trials or interior exposures')
    measures = [r for rec in data.values() for k,r in rec.items() if k in live.ROLES[2:]]
    active = [r for r in measures if r['selected'] is not None]
    matches = sum(r['selected']['action']==r['optical'] for r in active)
    over = sum(r['selected']['action']=='in_band' and r['optical'] in ('would_pull','overstretch_veto')
               for r in active)
    spans = [q for r in measures for q in r['full']]
    return dict(followups=len(measures),measured=len(active),matched=matches,false_corrections=over,
                material_in_band=sum(r['action']=='in_band' for r in spans),
                all_spans=len(spans),max_material_mm=max((abs(r['mm']) for r in spans),default=None),
                worst_error_mm=max((abs(r['bias_mm']) for r in active),default=None),
                passed=matches==24 and over==0,authority=False,qualification=False,online=False)


def main(pin):
    plan = registration(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    batch = read(RAW/'registration.json')
    results = {n:review(n,batch) for n in live.SLOTS}
    check(registration(pin)==plan,'changed inputs')
    emit(OUT/'scores.json',results)
    stats = summarize(results)
    emit(OUT/'summary.json',dict(stats,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock',required=True)
    main(parser.parse_args().lock)
