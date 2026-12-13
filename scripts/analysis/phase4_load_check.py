"""P1 traction screen. Lock image-only measurements, then audit actual grips and bonds."""
import argparse
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import verify_phase4_plain_pairs as score
from verify_phase4_plain_pairs import ROOT,base,check,lock
import run_phase4_load_screen as live
import phase4_span as span


def registration():
    files = [Path(__file__),Path(score.__file__),Path(span.__file__),Path(lock.__file__)]
    return dict(sources={f.relative_to(ROOT).as_posix():base.sha256(f) for f in files},
                scope='P1 physical loads plus independent two-bank chord. Locked narrow reader. '
                      'Require 8 complete exposure sequences, <=200 ms combined sensor time, every '
                      'reference present, all original narrow calls correct. Report the metric chord '
                      'on all visible images including ambiguous partial walls, never authorize motion.',
                primary=lock.register())


def predict(root,out):
    reg = registration()
    out.mkdir(parents=True,exist_ok=False)
    lock.write(out/'registration.json',reg)
    responses = {}
    for d in sorted(root.glob('probe_*')):
        frames = responses[d.name] = {}
        ref,metric = None,None
        for path in sorted(d.glob('[0-9][0-9][0-9]_*.npz')):
            with np.load(path,allow_pickle=False) as z:
                check(z.files==['rgb','depth','valid'],'channels changed')
                inputs = tuple(z[k] for k in z.files)
            key = path.stem
            check(key in score.KEYS,'unscheduled exposure')
            start = perf_counter_ns()
            if key.endswith('_review'):
                item = lock.reader.read(*inputs,ref)
                aux = span.observe(*inputs,metric)
                if key=='001_review':
                    ref,metric = item,aux
            else:
                item,aux = lock.work.work(*inputs),None
            ms = (perf_counter_ns()-start)*1e-6
            frames[key] = dict(result=item,span=aux,ms=ms,sha256=base.sha256(path))
    lock.write(out/'predictions.json',responses)
    lock.write(out/'lock.json',{n:base.sha256(out/n) for n in ('registration.json','predictions.json')})
    print('sealed',len(responses),sum(map(len,responses.values())))


def measured(tcp,u,loads):
    check(tcp.shape==(672,2,3,4) and abs(np.linalg.norm(u)-1)<1e-6,'unexpected probe geometry')
    records = {}
    for i,(arm,sign) in enumerate(score.cut.SIDES.items()):
        v = tcp[:,i,:,3]
        # The common first 50 um are the same transfer test for all trials.
        delta = (v-v[1])*(-sign)*1e6
        expected = np.linspace(50,loads[arm],4)
        plateaus = (1,3,5,7)
        observed = 50+delta[list(plateaus)]@u
        err = np.linalg.norm(delta[list(plateaus)]-np.outer(expected-50,u),axis=1)
        drift = np.linalg.norm(delta[7:]-delta[7],axis=1).max()
        records[arm] = dict(observed_um=observed.tolist(),expected_um=expected.tolist(),
                            max_error_um=float(err.max()),postload_drift_um=float(drift),
                            passed=bool(err.max()<=2 and drift<=2))
    return records


def inspect(root,build,height,out):
    check(base.load(out/'registration.json')==registration(),'prediction changes')
    reg = live.registration(build,height)
    check(base.load(root/'registration.json')==reg,'changed inputs')
    seal = base.load(out/'lock.json')
    check(seal=={n:base.sha256(out/n) for n in ('registration.json','predictions.json')},'seal')
    pred = base.load(out/'predictions.json')
    check(list(pred)==list(reg['probes']),'missing starts')
    with patch.object(score,'LOCK',out),patch.object(score,'loaded',lambda:pred),\
         patch.object(score.live,'registration',lambda:reg):
        result = score.verify(root)
    ok,spans = [],[]
    for item in result['episodes']:
        name = item['name']
        d = root/name
        if item['outcome']!='completed':
            ok.append(False)
            continue
        r = base.load(d/'result.json')
        check(base.sha256(d/'support.npz')==r['support_sha256'],'support changed')
        with np.load(d/'support.npz') as z:
            audit = measured(z['tcp'],z['u'],reg['probes'][name]['actual_um'])
        item['plateaus'] = audit
        ok.append(all(a['passed'] for a in audit.values()))
        item['observations'] = []
        for q in item['reviews']:
            obs = pred[name][q['key']]['span']
            spans.append(obs['status']==('BASELINE' if q['key']=='001_review' else 'OBSERVED'))
            item['observations'].append(obs.get('progress_mm'))
    result.update(id=reg['stage'],verification_source=base.sha256(Path(__file__)),
                  measured_loads_passed=all(ok) and len(ok)==8,
                  span_available=sum(spans),span_scheduled=40,
                  passed=all(ok) and len(ok)==8 and result['review_screen'] and sum(spans)==40)
    lock.write(out/'summary.json',result)
    print('physical',ok,'review',result['review_screen'],'measured',sum(spans),'passed',result['passed'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','inspect'))
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--build',type=Path)
    p.add_argument('--height',type=Path)
    a=p.parse_args()
    if a.stage=='predict':
        predict(a.root,a.out)
    else:
        inspect(a.root,a.build,a.height,a.out)
