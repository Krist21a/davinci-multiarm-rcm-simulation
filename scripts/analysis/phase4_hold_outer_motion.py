"""Can a coarse two-feature registration recover the outer stations after actual relaxation?"""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_self_flow as prior
from phase4_hold_self_flow import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,base,source,
                                   io,CHOICE,SHAPE,span,physical)
import phase4_hold_alignment_worker as field
import phase4_hold_outer_motion as motion
import phase4_hold_face as face
import phase4_work_hold as work

ID = 'phase4_hold_outer_motion_v1'
OUT = DATA/ID
CURRENT = 'phase4_relax_probe_v7'
PINS = {**prior.earlier.PINS,CURRENT:'891b4ea9bb043b59f9d894cb6d528441c13d0b1f2f8970dd873acee5d275bf4e'}
WORKER = ROOT/'scripts/learn/phase4_hold_calibrated_worker.py'
K = np.array(field.intrinsics(CHOICE),float)
METHODS = ('direct','registered')


def plan():
    paths = [Path(__file__),Path(motion.__file__),Path(prior.__file__),prior.WORKER,WORKER,
             Path(work.__file__),Path(field.__file__),face.WORKER,ROOT/'scripts/vision/phase4_plain_read.py']
    for name,pin in PINS.items():
        p = HOME/name/'recovery'
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p.parent/'lock.json')==s['physical'] and sha(p/'lock.json')==s['lock'],
              'changed rehearsal')
        paths.extend([p/'summary.json',p/'scores.json',p/'lock.json',p.parent/'lock.json'])
    return dict(id=ID,sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},parents=PINS,
        design='Exploratory comparison on all available recovery exposures in six development runs. '
               'Include every refusal. Infer direct V7 and local optical registration separately. '
               'Estimate first-to-current translation using mean brightness and the sheet face in a '
               '33 pixel square around the observed outer anchor. Require agreement within 1.5 px, '
               'no border peak. Shift current RGB-D by an integer only. Re-evaluate all HD checks, '
               'undo the shift in 3-D for column 1 and retain direct column 14. Verify measured '
               'depth at the original ray. No bridge or fallback. Seal before grading positions, '
               'visibility, signed deficit and full four-row material changes. No use for control.')


def replay(ask,key):
    p,files,d = base.history(key)
    tags = d.get('recovery',{}).get('observed',[])
    check(tags==['recovery_'+str(i) for i in range(len(tags))]
          and set(tags)=={k for k in d if k.startswith('recovery_')},'missing exposure')
    if not tags:
        return {}
    ref = prior.frame(p,files,'arrival',d['observations']['arrival'])
    record = {}
    for tag in tags:
        now = prior.frame(p,files,tag,d[tag])
        event = d[tag]['event']
        ids = [source.sensor.optics.fingerprint(f) for f in (ref,now)]
        check(ids==event['ids'],'changed recovery pair')
        reply = ask(CHOICE,(ref,now))
        if key.split('/')[0]==CURRENT:
            check(reply==event['reply'],'different live result')
        check(reply['alignment']==CHOICE and reply['current'] is not None,'lost comparison')
        measure = reply['current']['measurement']
        check(measure==span(reply,reply['current']),'changed native span')
        info = motion.estimate(ref,now,reply,K)
        shifted = registered = None
        if info and info['accepted']:
            offset = info['joint']['shift']
            shifted = ask(CHOICE,(ref,motion.align(now,offset)))
            check(shifted['alignment']==CHOICE and shifted['current'] is not None,'missing aligned pair')
            registered = span(reply,motion.combine(reply,shifted,now,offset,K))
        record[tag] = dict(ids=ids,native=reply,features=info,aligned=shifted,direct=measure,registered=registered)
    return record


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),face.warm(
            source.sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in PINS:
            for s in SLOTS:
                key = name+'/'+s
                raw[key] = replay(ask,key)
    check(spec==plan(),'changed input')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def ground(nodes,pose,rgb):
    rotation,centre = pose
    xyz = (nodes[4:8,1]-centre)@rotation
    uv = (np.array(rgb.shape[1::-1])-1)*.5-work.work.FOCAL*xyz[:,:2]/xyz[:,2:]
    u,v = np.rint(uv).astype(int).T
    check((u>=0).all() and (u<rgb.shape[1]).all() and (v>=0).all() and (v<rgb.shape[0]).all(),
          'outside camera')
    visible = motion.face(rgb)[v,u]
    return uv,visible.tolist()


def grade(raw):
    check(list(raw)==[n+'/'+s for n in PINS for s in SLOTS],'omitted history')
    results = {}
    for key,packets in raw.items():
        p,files,d = base.history(key)
        check(list(packets)==d.get('recovery',{}).get('observed',[]),'different recovery set')
        row = results[key] = {}
        if not packets:
            continue
        for file in ('support.npz','result.json','arrival.npz'):
            check(sha(p/file)==files[p.name+'/'+file],'unbound evidence')
        with np.load(p/'support.npz',allow_pickle=False) as a:
            nodes = a['nodes']
        times = read(p/'result.json')['monitor']
        check(nodes.shape==(len(times),14,24,3) and np.isfinite(nodes).all(),'bad material history')
        pose = work.sensor.validate_camera(read(HOME/p.parent.name/'registration.json')['station'])
        def projection(tag,i):
            path = p/(tag+'.npz')
            check(sha(path)==files[p.name+'/'+path.name],'changed exposure')
            with np.load(path,allow_pickle=False) as pack:
                return ground(nodes[i],pose,pack['rgb'])
        def width(i):
            return 1000.*np.linalg.norm(nodes[i,4:8,1]-nodes[i,4:8,14],axis=1)
        start,ref_face = projection('arrival',143)
        for tag,r in packets.items():
            f = d[tag]
            i = f['before']['tick']-1
            check(f['stamp']==times[i]['time_s'] and r['ids']==f['event']['ids'],'wrong timestamp')
            end,face_now = projection(tag,i)
            delta = width(143)-width(i)
            value = float(np.median(delta))
            expected = physical.action(value,float(np.median(abs(delta-value))))
            shift = np.median(end-start,axis=0)*K[0]/work.work.FOCAL
            info = r['features']
            entry = row[tag] = dict(features=info,projected_shift=shift.tolist(),reference_face=ref_face,
                 current_face=face_now,expected=expected,material_mm=value,rows_mm=delta.tolist(),
                 filters={k:r[k]['filter'] if r[k] else None for k in ('native','aligned')})
            for method in METHODS:
                m = r[method]
                actual = None if m is None else physical.grade(m,nodes[143],nodes[i])
                a = m['action'] if m else 'no_registration'
                entry[method] = dict(action=a,measured_mm=m and m['e_out_mm'],actual=actual,
                    correct=bool(actual and actual['agrees'] and a==expected))
    return results


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'different cohort')
    all_rows = [r for group in rows.values() for r in group.values()]
    def counts(subset):
        return {k:dict(actions=dict(Counter(r[k]['action'] for r in subset)),
                       correct=sum(r[k]['correct'] for r in subset)) for k in METHODS}
    return dict(n=len(all_rows),episodes=sum(bool(v) for v in rows.values()),
        classes={label:counts([r for r in all_rows if r['expected']==label])
                 for label in sorted({r['expected'] for r in all_rows})},
        authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed comparison')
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
