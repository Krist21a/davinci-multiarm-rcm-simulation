"""Locate intact-reference refusals across all resumed camera studies, using noisy RGB-D only."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import run_phase4_visual_resume_v12 as exp
from phase4_pair_heading_replay import ROOT,HOME,DATA,TRIALS,SLOTS,load_slot,read,sha,check,emit,lock
from phase4_chain_replay import paired
from phase4_intact_trace import sensor,WINDOW

ID = 'phase4_entry_witness_v1'
OUT = DATA/ID
TRIAL_NAMES = TRIALS+[exp.ID]
WORKER = ROOT/'scripts/learn/phase4_entry_witness_worker.py'
LATEST = '5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7'


def plan():
    files = [Path(__file__),WORKER,Path(exp.sensor.__file__),Path(paired.bind.response.__file__),
             Path(WINDOW.__file__)]
    files.extend(WORKER.with_name(k+'.py') for k in (
        'phase4_reference_paths','phase4_reference_canonical_worker','phase4_surface_reference_worker',
        'phase4_entry_raster_worker','s2u3b1_slit_reader_v5_1','s2q2_pipe_v1','s2q3_refdiag_tap_v1'))
    check(TRIAL_NAMES==['phase4_visual_resume_v'+str(i) for i in range(2,13)] and len(SLOTS)==4,
          'incomplete cohort')
    prior = LATEST
    for name in reversed(TRIAL_NAMES):
        base = HOME/name
        s = read(base/'resume/summary.json')
        check(sha(base/'resume/summary.json')==prior and s['physical']==sha(base/'lock.json')
              and s['scores']==sha(base/'resume/scores.json') and s['lock']==sha(base/'resume/lock.json')
              and sha(base/'registration.json')==read(base/'lock.json')['registration.json'],
              'changed evidence')
        cfg = read(base/'registration.json')['binding']['resume_protocol']
        prior = cfg['retired_v5'] if name=='phase4_visual_resume_v6' else cfg['previous']
        files.extend(base/(k+'.json') for k in ('registration','lock','resume/summary','resume/scores'))
    return dict(id=ID,trials=TRIAL_NAMES,slots=SLOTS,latest=LATEST,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Trace every arrival in V2 through V12. Use original wide optical packets, registered '
               'reference tile, bounded surface estimator and inward raster. Trace station visibility, '
               'cycle, labels and planes, bilateral bank paths and every centreline depth. Compare to '
               'each actual wide decision only after locking the traces. Apply that same intact test '
               'without a prior to every available first post-cut wide frame, reporting all false '
               'intact calls, with physical progress checked after the lock. Never substitute a missing '
               'post image. No threshold change, new action, timing or qualification claim.')


def image(folder,files,d,key):
    with patch.object(exp.sensor,'OUT',folder.parent),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        a,b,_ = exp.sensor.load(folder,'arrival' if key=='pair' else 'park',1,'wide',d[key]['frames'],files)
    mapped = (paired.bind.response.mapped(a),b)
    digest = sensor.optics.fingerprint(mapped)
    if key=='pair':
        check(digest==d[key]['wide_hash'],'changed optical packet')
    check(a.shape==(512,512,3) and b.shape==(512,512),'different sensor')
    return mapped,digest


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
                for key in ('pair','second'):
                    if key=='second' and key not in d:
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


def grade(key,record):
    name,slot = key.split('/')
    folder,files,d,_ = load_slot(name,slot)
    proof = read(HOME/name/'resume/scores.json')[slot]
    check(list(record)==[k for k in ('pair','second') if k in proof['visits']],'missing image')
    result = {}
    for kind,r in record.items():
        visit = proof['visits'][kind]
        (rgb,z),digest = image(folder,files,d,kind)
        check(r['digest']==digest,'different sensor')
        if kind=='pair':
            live = d[kind]['wide']
            check(live['reason']==r['reason'] and live['action']==visit['wide'] and
                  visit['wide'] in ('UNCUT','UNKNOWN') and (visit['wide']=='UNCUT')==r['accepted']
                  and visit['prefix']==0 and visit['matched']==(visit['wide']==visit['narrow']),'different intact decision')
        else:
            event = proof['damage']['events'][0]
            check(visit['matched'] and event['exact'] and event['target']==visit['prefix']==3,'unbound first closure')
        failed = []
        for point in r['path']:
            if not point['fail']:
                continue
            if 'rgb' in point:
                x,y = np.add(r['offset'],point['pixel'])
                area = np.s_[y-1:y+2,x-1:x+2]
                check(np.array_equal(rgb[area],point['rgb']) and np.array_equal(z[area],point['raw']),
                      'changed neighbourhood')
            failed.append(point)
        result[kind] = dict(digest=digest,accepted=r['accepted'],reason=r['reason'],stage=r['stage'],
                            samples=len(r['path']),stations=r.get('stations',[]),failed=failed)
    return result


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in TRIAL_NAMES for s in SLOTS],'missing attempt')
    arrivals = [v['pair'] for v in rows.values()]
    controls = [v['second'] for v in rows.values() if 'second' in v]
    for v in arrivals+controls:
        check(v['accepted']==(v['stage']=='intact') and
              (not v['accepted'] or (v['samples']>=6 and not v['failed'] and v['reason']=='intact_bilateral'))
              and bool(v['failed'])==(v['stage'] in ('depth','mask','outside')),'inconsistent trace')
    return dict(arrivals=len(arrivals),intact=sum(v['accepted'] for v in arrivals),
                stages=dict(Counter(v['stage'] for v in arrivals)),post=len(controls),
                false_intact=sum(v['accepted'] for v in controls),missing_post=len(arrivals)-len(controls),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed trace')
    rows = {k:grade(k,r) for k,r in read(OUT/'predictions.json').items()}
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
