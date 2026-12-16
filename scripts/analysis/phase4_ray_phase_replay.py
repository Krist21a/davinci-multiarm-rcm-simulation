"""Declared angular phase study on synchronous P1 shutters. No simulator or control commands."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_triplet_read as trial
from phase4_triplet_read import ROOT, RAW, read, sha, emit, require, paired, optics, host, witness, rig
import phase4_entry_banks_audit as entry
import phase4_ray_phase as rays

ID = 'phase4_ray_phase_v1'
OUT = rig.DATA/ID
BANKS = ROOT/'validation/task'/entry.ID
PIN = '341b6f0b74b8f3a9785862fc259856ba9efb5ac626c5c961062ed5d10d95efb8'
ADAPTER = entry.bias.screen.pf
ANGLES = [None,*[list(v) for v in product(rays.ROLLS,rays.PHASES,rays.PHASES)]]


def registration():
    prior = read(BANKS/'summary.json')
    require(sha(BANKS/'summary.json')==PIN and prior['lock']==sha(BANKS/'lock.json')
            and sha(BANKS/'scores.json')==prior['scores'] and prior['losses'][0]['cycle']==7
            and entry.registration()==read(BANKS/'start.json')
            and read(entry.INPUT/'start.json')==read(trial.OUT/'start.json'),'changed inputs')
    files = (Path(__file__),Path(rays.__file__),Path(rays.optical.__file__),Path(trial.__file__),
             Path(entry.__file__),Path(host.__file__),Path(witness.__file__),Path(optics.__file__),
             BANKS/'summary.json',entry.INPUT/'start.json',entry.INPUT/'summary.json',
             ROOT/'scripts/task/phase4_review_veto.py',*ADAPTER.SRC)
    return dict(id=ID,inputs=PIN,slots=rig.NAMES,settings=ANGLES,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                scope='Eight known histories only. No motion, no qualification, no training. Shared optics '
                      'make these diagnostics, never a second independent certification. Preserve all refusals.',
                design='Original direct wide control, then fixed right handed rolls 0, 4 and 10 degrees '
                       'from the earlier roll screen, each with horizontal and vertical centre-ray offsets '
                       '-1/3, 0 or +1/3 pixel. Use the same map across all 8 trajectories and all shutters. '
                       'Nearest original RGB and noisy Z from the concurrent narrow aperture for |u|<160 '
                       'and |v|<120 in wide pixels, native wide outside. Use true axial depth rotation. '
                       'No upsampling of scene truth, replacement of invalid returns, interpolation, range '
                       'reduction, coordinate adjustment from labels or use of evaluation episodes. '
                       'Replay actual locked WORK evidence and narrow verdicts with original optical history. '
                       'First failed gate ends that sequence. No fallback, no action, no reuse of a reference. '
                       'Total diagnostic duration includes remap, input hash, worker and reconciliation, '
                       'excluding disk, map setup, prior locked WORK and narrow inference.',
                gates='First require native control to reproduce all eight UNKNOWN/no_aperture. Per setting '
                      'require eight accepted UNCUTs, 24 accepted increasing BELOW_CERT within .80 mm '
                      'of complete prefixes, four terminal clean accepted TARGET_CERT, no raw partial target '
                      'and all four partial endpoints reached and stopped. Keep existing interval, time and '
                      'conflict checks. Each executed observation <=200 ms, including remap. Missing calls '
                      'remain missing. Report references, continuations, endpoints and failures separately.')


def history(d):
    def measurement(item):
        return None if item is None else trial.gauge.Reading(**item)
    return witness.Witness(d['closures'],measurement(d['post']),measurement(d['parked']),d['stamp'])


def frames():
    refs = read(entry.INPUT/'start.json')['frames']
    for name in rig.NAMES:
        folder = RAW/name
        records = read(trial.OUT/(name+'.json'))
        inputs = []
        for tick,(kind,i,key) in enumerate(trial.SCHEDULE):
            if kind!='review':
                continue
            obs = records[key]
            narrow_meta = refs[name][key]
            wide_meta = refs[name][obs['wide_key']]
            wide = paired.load(folder,obs['wide_key'],wide_meta)
            narrow = paired.load(folder,key,narrow_meta)
            pair = history(obs['witness'])
            require(pair.stamp==obs['stamp']==wide_meta['stamp']==narrow_meta['stamp']
                    and all(wide_meta[k]==narrow_meta[k] for k in ('cam_R','cam_t'))
                    and pair.closures==i and obs['digest']==optics.fingerprint(narrow)
                    and obs['wide_digest']==optics.fingerprint(wide) and obs['call']['result']['bound']
                    and abs(wide_meta['focal']-rays.F)<1.e-8
                    and abs(narrow_meta['focal']-rays.optical.F1)<1.e-8,'different review')
            inputs.append((tick,i,wide_meta,wide,narrow,pair,obs['digest'],obs['call']))
        yield name,inputs


def series(pipe,lens,inputs,models,selection):
    require(pipe.request(dict(reset=True))==dict(reset=True),'dirty reader')
    dry = trial.Diagnostic(pipe,models,selection)
    rows = []
    for tick,i,meta,wide,narrow,pair,narrow_hash,call in inputs:
        t0 = perf_counter_ns()
        if lens is None:
            pixels = wide
        else:
            pixels = lens.sample(wide,narrow)
            meta = dict(meta,cam_R=(np.asarray(meta['cam_R'])@lens.basis).tolist())
        key = optics.fingerprint(pixels)
        t1 = perf_counter_ns()
        result = dry.review(tick,i,pixels,meta,pair,(key,narrow_hash),call)
        elapsed = (perf_counter_ns()-t0)*1.e-6
        require(result['invoked'] and result['row']['tick']==tick,'skipped request')
        rows.append(dict(result,digest=key,narrow=narrow_hash,stamp=pair.stamp,
                         ms=elapsed,prepare_ms=(t1-t0)*1.e-6))
        if dry.stopped or elapsed>200.:
            break
    return rows


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    models,selection = host.parameters()
    files = {}
    maps = [None if angles is None else rays.Map.build(*angles) for angles in ANGLES]
    with ADAPTER.run.__globals__['channel']() as pipe:
        for name,inputs in frames():
            rows = [series(pipe,lens,inputs,models,selection) for lens in maps]
            path = OUT/(name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
            print('sealed',name,flush=True)
    require(start==registration(),'source drift')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def evaluate(sequences,actual):
    require(list(sequences)==rig.NAMES and set(actual)==set(rig.NAMES)
            and list(actual.values()).count('FULL')==4 and list(actual.values()).count('PARTIAL')==4,
            'wrong denominator')
    refs = below = accurate = clean = residual = opposite = reached = 0
    reasons = Counter()
    ms = []
    for name,rows in sequences.items():
        require(1<=len(rows)<=5,'invalid sequence')
        previous = 0.
        for i,item in enumerate(rows):
            row = item['row']
            require(row['epoch']==i and row['tick']==i*5+1 and row['reference'] is (i==0)
                    and row['attempt_at_pause']==1 and row['retry_cause'] is None
                    and item['committed'] is (item['accepted'] and i==0)
                    and 0<=item['prepare_ms']<=item['ms'],'invalid review receipt')
            action = row['action']
            ms.append(item['ms'])
            if not item['accepted']:
                reasons[item.get('refusal','unconfirmed')+' / '+str(row['reason'])] += 1
            if i+1<len(rows):
                require(item['accepted'] and action in ('UNCUT','BELOW_CERT') and item['ms']<=200.,
                        'continued after refusal')
            if i==0:
                refs += item['committed'] and action=='UNCUT'
            elif i<4:
                if item['accepted'] and action=='BELOW_CERT':
                    below += 1
                    value = row['s_hat_mm']
                    accurate += previous<value<9. and abs(value-(2*i+1))<=.80
                    previous = value
            else:
                reached += 1
                if actual[name]=='FULL':
                    clean += item['accepted'] and action=='TARGET_CERT'
                else:
                    residual += not item['accepted']
                    opposite += 'TARGET_CERT' in (action,row['raw_action'],row['certificate'])
    return dict(refs=refs,below=below,accurate=accurate,reached=reached,clean=clean,
                residual_stops=residual,partial_targets=opposite,calls=len(ms),
                max_ms=max(ms),late=sum(x>200. for x in ms),refusals=dict(reasons),
                passed=refs==8 and accurate==below==24 and clean==residual==4 and opposite==0 and max(ms)<=200.)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/p)==h for p,h in lock['files'].items()),'changed observations')
    labels = read(entry.INPUT/'scores.json')
    actual = {n:{(8,8,9):'PARTIAL',(9,9,9):'FULL'}[tuple(labels[n]['reviews'][-1]['state'])]
              for n in rig.NAMES}
    data = {n:read(OUT/(n+'.json')) for n in rig.NAMES}
    for name,slots in data.items():
        ref = read(trial.OUT/(name+'.json'))
        initial = slots[0][0]
        require(len(slots)==len(ANGLES) and len(slots[0])==1 and initial['row']['action']=='UNKNOWN'
                and initial['row']['reason']=='no_aperture' and not initial['accepted']
                and initial['digest']==ref['001_review']['wide_digest'],'native control not reproduced')
        for seq in slots:
            for i,event in enumerate(seq):
                frozen = ref[f'{2*i+1:03d}_review']
                require(event['stamp']==frozen['stamp'] and event['narrow']==frozen['digest'],
                        'crossed review history')
    scores = [dict(evaluate({n:series[i] for n,series in data.items()},actual),setting=angles)
              for i,angles in enumerate(ANGLES)]
    emit(OUT/'scores.json',scores)
    results = dict(lock=pin,scores=sha(OUT/'scores.json'),calls=sum(s['calls'] for s in scores),
                   late=sum(s['late'] for s in scores),worst_ms=max(s['max_ms'] for s in scores),
                   settings=len(scores)-1,baseline=scores[0]['refs'],
                   references=dict(Counter(s['refs'] for s in scores[1:])),
                   most={k:max(s[k] for s in scores[1:]) for k in ('refs','below','accurate','reached','clean')},
                   eligible=[s['setting'] for s in scores[1:] if s['passed']],
                   qualification=False,motion_authority=False,new_families=0)
    emit(OUT/'summary.json',results)
    print(results,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock')
    args = p.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
