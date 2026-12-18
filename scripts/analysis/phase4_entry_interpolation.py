"""Compare registered subpixel footprints on current reference rays, with real post-cut challenges."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_entry_witness as prior
from phase4_entry_witness import (ROOT,HOME,DATA,exp,sensor,WINDOW,paired,load_slot,read,sha,emit,check,
                                  SLOTS,TRIAL_NAMES,lock)
from phase4_chain_replay import chain
from phase4_entry_interpolation_worker import MODES

ID = 'phase4_entry_interpolation_v1'
OUT = DATA/ID
BASE = HOME/prior.ID
WORKER = prior.WORKER.with_name('phase4_entry_interpolation_worker.py')
PIN = '3d3237467f0a0b835ee8ae327e6c1aa0f8a0c2a45b91f7102df0ef5bc7b398bf'
VISITS = tuple(chain.VISITS)


def plan():
    s = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==prior.plan()
          and s['scores']==sha(BASE/'scores.json') and s['lock']==sha(BASE/'lock.json')
          and VISITS==('pair','second','third','fourth','fifth'),'unknown reference set')
    sources = [Path(__file__),WORKER,Path(prior.__file__),BASE/'scores.json',BASE/'summary.json']
    return dict(id=ID,prior=PIN,trials=TRIAL_NAMES,slots=SLOTS,stages=list(VISITS),modes=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        design='Retain actual nearest endpoint raster, bilateral validity and paths. Preserve each '
               'measured pixel and the surface estimator. Compare nearest, bilinear and dominant '
               'coordinate interpolation at every subsequent within-tile ray on a 3x3 homogeneous '
               'class-zero region. Require identical RGB on contributing pixels and at most 2 mm '
               'span before and after the original estimator. Never cross missing samples, change '
               'the first ray or consult the expected depth in choosing or weighting observations. '
               'Apply the same 2 mm residual limit. Lock all 44 initial observations and every '
               'available parked progression as a fresh reference. Require a gain, no lost intact '
               'calls, no post-cut intact calls, all original responses reproduced. Report stages '
               'separately. Prefer bilinear if both pass and gains tie. No live decision change, '
               'no qualification and no independent new states.')


def image(folder,files,d,key):
    if key in VISITS[:2]:
        return prior.image(folder,files,d,key)
    with patch.object(exp.sensor,'OUT',folder.parent),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        rgb,z,_ = exp.sensor.load(folder,'park',VISITS.index(key),'wide',d[key]['frames'],files)
    mapped = (paired.bind.response.mapped(rgb),z)
    return mapped,sensor.optics.fingerprint(mapped)


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        pending = []
        for name in TRIAL_NAMES:
            check(sha(DATA/name/'lock.json')==sha(HOME/name/'lock.json'),'changed source')
            for slot in SLOTS:
                folder,files,d,_ = load_slot(name,slot)
                row = rows[name+'/'+slot] = {}
                for key in VISITS:
                    if key!='pair' and key not in d:
                        continue
                    pixels,digest = image(folder,files,d,key)
                    pending.append((row,key,digest,pixels))
                    if len(pending)==2:
                        values = ask(WINDOW.FOCAL,[p[-1] for p in pending])
                        for (dest,kind,h,_),v in zip(pending,values,strict=True):
                            dest[kind] = dict(v,digest=h)
                        pending.clear()
        if pending:
            dest,kind,h,pixels = pending[0]
            a,b = ask(WINDOW.FOCAL,[pixels,pixels])
            check(a==b,'non-repeatable last trace')
            dest[kind] = dict(a,digest=h)
    check(info==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(name,items,earlier):
    study,slot = name.split('/')
    folder,files,d,_ = load_slot(study,slot)
    proof = read(HOME/study/'resume/scores.json')[slot]
    check(list(items)==list(proof['visits']),'missing stage')
    out = {}
    for key,r in items.items():
        _,digest = image(folder,files,d,key)
        check(r['digest']==digest,'changed sensor')
        if key in earlier:
            fixed = earlier[key]
            check(digest==fixed['digest'] and r['stage']==fixed['stage'] and r['reason']==fixed['reason']
                  and r['tests']['nearest']['intact']==fixed['accepted'] and r['rays']==fixed['samples'],
                  'different initial geometry')
        prefix = proof['visits'][key]['prefix']
        if key=='pair':
            check(prefix==0,'incorrect intact label')
        else:
            actual = proof['damage']['events'][VISITS.index(key)-1]['edges']['prefix_rows']
            check(actual>0 and prefix in (None,actual),'no confirmed cut')
            prefix = actual
        out[key] = dict(r,prefix=prefix)
    return out


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in TRIAL_NAMES for s in SLOTS],'missing case')
    by_key = {k:[v[k] for v in rows.values() if k in v] for k in VISITS}
    initial = by_key['pair']
    check(len(initial)==44 and len(by_key['second'])==39,'changed sample count')
    for group in rows.values():
        check(list(group)==list(VISITS[:len(group)]),'unexpected stage')
        for k,s in group.items():
            check((s['prefix']==0)==(k=='pair') and list(s['tests'])==list(MODES)
                  and all(0<=v['changed']<=s['rays'] and v['intact']==bool(s['rays'] and not v['bad'])
                          for v in s['tests'].values()),'invalid ray decision')
    stats = {}
    for mode in MODES:
        calls = [s['tests'][mode]['intact'] for s in initial]
        baseline = [s['tests']['nearest']['intact'] for s in initial]
        stats[mode] = dict(accepted=sum(calls),changed=sum(s['tests'][mode]['changed'] for s in initial),
            gained=sum(a and not b for a,b in zip(calls,baseline,strict=True)),
            lost=sum(not a and b for a,b in zip(calls,baseline,strict=True)),
            false_intact=sum(s['tests'][mode]['intact'] for k in VISITS[1:] for s in by_key[k]))
    candidates = [m for m,s in stats.items() if s['gained'] and not s['lost'] and not s['false_intact']]
    chosen = max(candidates,key=lambda m:stats[m]['gained'],default=None)
    return dict(counts={k:len(v) for k,v in by_key.items()},stats=stats,chosen=chosen,
                initial_rays=sum(s['rays'] for s in initial),authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    earlier = read(BASE/'scores.json')
    rows = {k:grade(k,r,earlier[k]) for k,r in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
