"""Compare the same two HD readers on identical closed-stage images, without actuation."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import phase4_stage_conflict as first
from phase4_stage_conflict import (GROUP,LARGE,SLOTS,HD,TICKS,WIDE,DATA,HOME,ROOT,sha,read,lock,
    emit,check,detector,dual,memory,exp,support)
import phase4_calibrated_wall as flow

ID = 'phase4_stage_conflict_v2'
OUT = DATA/ID
ORIGINAL = {GROUP:'base',LARGE:'calibrated'}
PRECHECK = '7e8f32e6db4ef8bdf694588c7b7178f1ad0e0db74b8916fe55c3b0bcde0a9725'


def plan():
    p = first.OUT/'start.json'
    check(sha(p)==PRECHECK and read(p)==first.plan() and not (first.OUT/'lock.json').exists()
          and sha(flow.WORKER)==flow.PIN,'changed precheck or calibrated source')
    sources = [Path(__file__),Path(flow.__file__),flow.WORKER,flow.CALIBRATED,
               flow.WORKER.with_name('phase4_hold_self_flow_worker.py')]
    return dict(id=ID,prior=PRECHECK,variants=ORIGINAL,authority=False,qualification=False,
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in sources},
        design='First precheck stopped at a different reference receipt. Keep its six original '
        'checks and eight additional views. Reconstruct each original branch exactly with its own '
        'worker and apply the other optical worker to the identical HD images. The calibrated '
        'reader must provide its original flow receipt. Compare only the HD effect, using identical '
        'synchronous secondary evidence for both. The early near-only retry is outside this stage. '
        'Score reinspection and disagreement only. Do not change a veto or infer a successful cut.')


def alternate(ask,g,n,files,calibrated):
    folder = DATA/g/n
    d = read(dual.evidence(folder,files,'run.json'))
    def image(tag):
        x = d['observations'][tag] if tag=='arrival' else d[tag]
        return dual.image(folder,files,tag,x['digest'])
    origin,loaded = exp.adjacent.PRIMARY(ask,None,image('arrival'))
    orig = d['hold']['arrival']
    def core(item):
        return {k:v for k,v in item.items() if k!='flow_receipt'}
    check(loaded['ids']==orig['ids'] and core(loaded['reply'])==core(orig['reply'])
          and ('flow_receipt' in loaded['reply'])==calibrated,'different underlying reference')
    prev = detector.source.select(image('third_confirm')[:2],detector.source.axes(detector.CHOICE))
    rows = []
    for tag in (HD if g==GROUP else HD[:1]):
        _,_,event = detector.read(ask,origin,prev,image(tag),True)
        check(('flow_receipt' in event['reply'])==calibrated,'wrong worker')
        rows.append(first.evidence(event))
    return rows


def measurements(calibrated):
    hd = exp.hd
    batch = {}
    worker = patch.object(hd.hold,'WORKER',flow.CALIBRATED) if calibrated else nullcontext()
    calibration = flow.development() if calibrated else nullcontext()
    with (exp.wall.development(),worker,calibration,
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for g,names in ((GROUP,SLOTS),(LARGE,SLOTS[2:])):
            files = read(DATA/g/'lock.json')
            original = (ORIGINAL[g]=='calibrated')==calibrated
            batch[g] = {n:first.repeat(ask,g,n,files) if original else alternate(ask,g,n,files,calibrated)
                        for n in names}
            print('replayed',g,'calibrated',calibrated,'original',original,flush=True)
    return batch


def combine(batches):
    motion = read(support.OUT/'predictions.json')['rows'][GROUP]
    active = read(memory.OUT/'predictions.json')['series'][LARGE]
    views = read(exp.REPORT/'predictions.json')
    prior = read(DATA/LARGE/'dual/predictions.json')
    radii = read(exp.SPEC)['radii']
    rows = {}
    for g,original in ORIGINAL.items():
        result = rows[g] = {}
        other = 'base' if original=='calibrated' else 'calibrated'
        for n,seq in batches[original][g].items():
            entries = result[n] = []
            for i,(r,alt) in enumerate(zip(seq,batches[other][g][n],strict=True)):
                check(r['ids']==alt['ids'] and not r['authority'] and not alt['authority'],'unmatched pair')
                row = dict(r,alternate=alt)
                if g==GROUP and i:
                    v = motion[n][i-1]
                    check(v['tick']==r['tick']==TICKS[i] and v['wide'][1]==r['wide']
                          and v['hd'][1]==r['hd'],'unpaired challenge')
                    view = views[n]['frames'][r['tag']]['view']
                    prefix = [x['sides'] for x in motion[n][:i]]
                    z = memory.eye.observe(prefix,v['local'],view['uncertainty']['labels']['combined'])
                    check(z['tests']['current']==v['tests']['combined'],'different contour')
                    row = first.assess(row,view,v['local'],z['tests']['current'],z['tests']['outward'],radii)
                    check(row['tests']['outline']==v['tests']['conservative'],'different interval')
                if g==LARGE:
                    v = active[n][-1]
                    view = prior[n][HD[0]]['view']
                    check(v['images']==view['images'] and v['tick']==r['tick']==515,'different stop')
                    row = first.assess(row,view,v['local'],v['tests']['current'],v['tests']['outward'],radii)
                if 'tests' in row:
                    row['alternate']['recheck'] = {k:first.propose(alt['accepted'],alt['cause'],x)
                                                   for k,x in row['tests'].items()}
                entries.append(row)
    return rows


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = combine(dict(base=measurements(False),calibrated=measurements(True)))
    check(cfg==plan(),'changed observations')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict',action='store_true',required=True)
    parser.parse_args()
    predict()
