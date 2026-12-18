"""Separate measured ray displacement and depth contributions to post-relaxation width error."""
from math import comb
from pathlib import Path
import sys

import numpy as np

import phase4_direct_contours as prior
from phase4_direct_contours import ROOT,HOME,DATA,read,sha,emit,check,lock

ID = 'phase4_relax_depth_effect_v1'
OUT = DATA/ID
PIN = 'd2de9d74740ca2a4be89b505329d6126e3f246dd173fdf5aac435213e30cd40a'
LABELS = ('outer_ray','outer_depth','inner_ray','inner_depth')
P = HOME/prior.ID


def plan():
    summary = read(P/'summary.json')
    check(sha(P/'summary.json')==PIN and read(P/'start.json')==prior.plan()
          and sha(P/'lock.json')==summary['lock'] and read(P/'lock.json')==lock(prior.OUT)
          and sha(P/'scores.json')==summary['scores'] and sha(P/'start.json')==read(P/'lock.json')['start'],
          'different fused history')
    return dict(id=ID,parent=PIN,script=sha(Path(__file__)),labels=list(LABELS),
        design='Explanatory only. Keep all twelve original observations and the exact rows of the '
               'unvetoed equal-weight fused method. Missing rows remain missing. Reconstruct all '
               '16 combinations of measured reference/current ray and axial depth for the two '
               'columns. Average marginal signed width changes over all orders. Repeat separately '
               'for material locations after optical lock. The fixed-depth calculation is a '
               'sensitivity test only, never an estimate used to request motion.')


def attribution(before,after):
    a,b = (np.asarray(x,float) for x in (before,after))
    check(a.shape==b.shape and a.ndim==3 and a.shape[1:]==(2,3) and 3<=len(a)<=4
          and np.isfinite([a,b]).all() and min(a[:,:,2].min(),b[:,:,2].min())>0.,'unsupported correspondence')
    def width(x):
        return 1000.*np.linalg.norm(x[:,0]-x[:,1],axis=1)
    base = width(a)
    values = []
    for mask in range(16):
        selected = np.empty_like(a)
        for j in range(2):
            ray = (b if mask&(1<<(2*j)) else a)[:,j]
            depth = (b if mask&(2<<(2*j)) else a)[:,j,2:]
            selected[:,j] = ray/ray[:,2:]*depth
        values.append(float(np.median(base-width(selected))))
    effects = {}
    for bit,key in enumerate(LABELS):
        effects[key] = sum((values[i+(1<<bit)]-values[i])/(4*comb(3,i.bit_count()))
                           for i in range(16) if not i&(1<<bit))
    total = float(np.median(base-width(b)))
    check(abs(sum(effects.values())-total)<1.e-9 and abs(values[-1]-total)<1.e-9,
          'incomplete attribution')
    return dict(mm=total,fixed_depth_mm=values[5],fixed_ray_mm=values[10],effects_mm=effects,
                delta_z_mm=(1000.*np.median(b[:,:,2]-a[:,:,2],axis=0)).tolist())


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    predictions = read(prior.OUT/'predictions.json')
    rows = {}
    for key,packets in predictions.items():
        row = rows[key] = {}
        for tag,item in packets.items():
            pair = item['real']
            m = pair['values']['fused']
            selected = m['rows']
            result = None
            if selected:
                check(selected==sorted(set(selected)) and set(selected)<=set(range(4,8)),'changed row')
                idx = np.asarray(selected)-4
                result = attribution(*(np.asarray(pair[k])[idx][:,[0,2]] for k in ('reference','fused')))
                check(abs(result['mm']-m['e_out_mm'])<1.e-9,'different fused value')
            row[tag] = dict(rows=selected,measured=result)
    check(plan()==spec,'changed optical history')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    evidence = read(P/'scores.json')
    check(list(raw)==list(evidence),'incomplete histories')
    rows = {}
    for key,items in raw.items():
        check(list(items)==list(evidence[key]),'missing exposure')
        row = rows[key] = {}
        if not items:
            continue
        p,files,d,_ = prior.history(key)
        check(sha(p/'support.npz')==files[p.name+'/support.npz'],'changed support')
        with np.load(p/'support.npz',allow_pickle=False) as pack:
            nodes = pack['nodes']
        R,t = prior.previous.work.sensor.validate_camera(read(HOME/p.parent.name/'registration.json')['station'])
        for tag,v in items.items():
            ref = evidence[key][tag]
            fused = ref['real']['fused']
            check(v['rows']==fused['rows'] and (v['measured'] is None)==(fused['truth'] is None),
                  'changed support membership')
            physical = None
            if v['rows']:
                tick = d[tag]['before']['tick']
                physical = attribution(*((nodes[i,v['rows']][:,[1,14]]-t)@R for i in (143,tick-1)))
                check(abs(physical['mm']-fused['truth']['width_deficit_mm'])<1.e-8,
                      'different material measurement')
            row[tag] = dict(v,material=physical,expected=ref['expected'],reported=fused['action'])
    return rows


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in prior.PINS for s in prior.SLOTS],'unexpected cohort')
    all_rows = [v for r in rows.values() for v in r.values()]
    wrong = [v for v in all_rows if v['expected']=='would_pull' and v['reported']=='overstretch_veto']
    return dict(n=len(all_rows),measured=sum(bool(v['measured']) for v in all_rows),
                reversed=len(wrong),positive_with_reference_depth=sum(v['measured']['fixed_depth_mm']>0.
                    for v in wrong),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),
          'unsealed evidence')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
