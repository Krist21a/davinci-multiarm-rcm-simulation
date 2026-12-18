"""Depth-only sensitivity on native exposure pairs at the same exact tool and tissue poses."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_recovery_crossed as prior
from phase4_recovery_crossed import (ROOT,HOME,DATA,SLOTS,KEYS,read,check,sha,emit,lock,
                                     trial,physical,source,io,SHAPE,CHOICE)
import phase4_camera_packet as packet

ID = 'phase4_recovery_noise_v1'
OUT = DATA/ID
PIN = '5709e851fabfad43782bf4daee6fa75da93144e30e3d1647cb724a2df37c9a27'
REPEATS = 8
BLOCK = 713892
NATIVE = prior.parent.images.work.work.SHAPE
MODES = ('reference','current','both')


def plan():
    p = HOME/prior.ID
    r = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==prior.plan()
          and read(p/'lock.json')['start']==sha(p/'start.json')
          and r==dict(prior.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and all(not x['pairs'] for x in r['factors'].values()),'changed matched-pose exclusions')
    files = [Path(__file__),Path(packet.__file__),ROOT/'scripts/task/phase4_work_pipeline.py',
             ROOT/'scripts/task/run_phase4_first_bite.py',ROOT/'scripts/task/phase4_relax_session.py',
             ROOT/'scripts/analysis/phase4_preload_noise.py']
    return dict(id=ID,parent=PIN,repeats=REPEATS,block=BLOCK,sigma=packet.SIGMA,
        modes=list(MODES),keys=KEYS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Fixed exposure sensitivity for every V9 to V11 support frame. Reconstruct the actual '
               'WORK draw using seed and serial on the original retained grid. Require exact noisy '
               'pixel round trip and median adjacent depth change below a quarter of the original. '
               'Keep original RGB, missing rays, shutter, tool and material state. Recheck the range. '
               'For each slot and serial share eight new depth fields across versions. Change only the '
               'reference, only the current, or both. Replay every native HD measure exactly, freeze, '
               'then compare the same physical rows and score original vetoes separately. Noise draws '
               'are dependent sensitivity controls, not trajectories. No clean-depth decision, '
               'threshold adjustment, operating permission or qualification.')


def noise(rng,shape):
    return rng.standard_normal(shape,dtype=np.float32)*packet.SIGMA


def restore(depth,field):
    keep = depth>0.
    check(depth.dtype==field.dtype==np.float32 and depth.shape==field.shape and np.isfinite(depth).all()
          and depth.min()>=0. and depth.max()<packet.FAR and keep.any(),'invalid depth')
    clean = np.where(keep,depth-field,np.float32(0.))
    check(np.isfinite(clean).all() and (clean[keep]>0.).all() and clean.max()<packet.FAR
          and np.array_equal((clean+field)[keep],depth[keep]),'failed noise round trip')
    valid = keep[:,1:]&keep[:,:-1]
    check(valid.any(),'no neighboring support')
    rough = [float(np.median(np.abs(np.diff(z,axis=1)[valid]))*1000.) for z in (depth,clean)]
    check(rough[1]<.25*rough[0],'depth draw out of phase')
    return clean,rough


def redraw(clean,field):
    check(clean.shape==field.shape and clean.dtype==field.dtype==np.float32
          and np.isfinite(field).all(),'wrong replay noise')
    new = clean+field
    new[(clean<=0.)|(new<=0.)|(new>=packet.FAR)] = 0.
    return new


def fresh(slot,serial,i):
    check(slot in SLOTS and (serial==3 or 21<=serial<=28) and 0<=i<REPEATS,'invalid block')
    return noise(np.random.default_rng([BLOCK,list(SLOTS).index(slot),serial,i]),NATIVE)


def pictures(row):
    p,files,d,tags = row
    rng = np.random.default_rng(d['seed'])
    axis = source.axes(CHOICE)
    records = {}
    for serial in range(1,21+len(tags)):
        field = noise(rng,NATIVE)
        if serial!=3 and serial<=20:
            continue
        tag = 'arrival' if serial==3 else tags[serial-21]
        event = d['observations'][tag] if tag=='arrival' else d[tag]
        check(event['shutter']['serial']==serial and event['stamp']==event['shutter']['stamp'],
              'wrong WORK exposure')
        rgb,z,_ = prior.parent.photo(p,files,tag,event['digest'])
        clean,rough = restore(z,field)
        records[tag] = (source.select((rgb,z),axis),clean[axis],serial,rough)
    return records


def block(picture,slot):
    (rgb,z),clean,serial,rough = picture
    axis = source.axes(CHOICE)
    return [(rgb,redraw(clean,fresh(slot,serial,i)[axis])) for i in range(REPEATS)]


def evaluate(ask,row):
    p,files,d,tags = row
    if not tags:
        return {}
    photos = pictures(row)
    ref = photos['arrival']
    refs = block(ref,p.name)
    samples = {}
    for tag in tags:
        now = photos[tag]
        shots = block(now,p.name)
        event = d[tag]['event']
        original = ref[0],now[0]
        check([source.sensor.optics.fingerprint(x) for x in original]==event['ids'],'bad source')
        native = ask(CHOICE,original)
        check(native['alignment']==CHOICE and native['current']==event['reply']['current']['baseline'],
              'different HD response')
        item = samples[tag] = dict(ids=event['ids'],rough_mm=[ref[3],now[3]],
            original=native['current']['measurement'],draws=[])
        for a,b in zip(refs,shots,strict=True):
            sample = {}
            for label,pair in zip(MODES,((a,now[0]),(ref[0],b),(a,b)),strict=True):
                answer = ask(CHOICE,pair)
                check(answer['alignment']==CHOICE,'bad camera field')
                sample[label] = answer['current']['measurement']
            item['draws'].append(sample)
    return samples


def predict():
    spec = plan()
    check(not OUT.exists(),'already recorded')
    raw = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),io.channel(
            source.sensor.ADAPTER.v.optical.PY,trial.WORKER) as ask:
        for key,row in prior.inventory().items():
            raw[key] = evaluate(ask,row)
            print(key,len(raw[key]),flush=True)
    check(spec==plan(),'changed sources')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    check(list(raw)==KEYS,'incomplete population')
    inputs = prior.inventory()
    states = prior.states(inputs)
    rows = {}
    for k,items in raw.items():
        p,_,d,tags = inputs[k]
        check(list(items)==tags,'lost exposure')
        native = read(HOME/p.parent.name/'recovery/scores.json')[p.name]['recovery']['shots']
        results = rows[k] = {}
        for (tag,item),shot in zip(items.items(),native,strict=True):
            def score_one(m):
                label = physical.grade(m,states[k,'arrival'][1],states[k,tag][1])
                return dict(action=m['action'],rows=m['rows'],mm=m['e_out_mm'],physical=label)
            value = score_one(item['original'])
            check(len(item['draws'])==REPEATS and all(list(x)==list(MODES) for x in item['draws'])
                  and item['ids']==d[tag]['event']['ids'] and item['original']==shot['hd']
                  and value['physical']==shot['hd_physical'],'wrong native HD label')
            results[tag] = dict(native=value,rough_mm=item['rough_mm'],
                draws={mode:[score_one(x[mode]) for x in item['draws']] for mode in MODES})
    return rows


def statistics(pairs):
    values = [x for _,x in pairs]
    read = [x for x in values if x['physical']]
    both = [(a,x) for a,x in pairs if a['physical'] and x['physical']]
    delta = [abs(x['mm']-a['mm']) for a,x in both]
    return dict(total=len(values),actions=dict(Counter(v['action'] for v in values)),
        wrong=sum(not v['physical']['agrees'] for v in read),
        false_pull=sum(not v['physical']['agrees'] and v['action']=='would_pull' for v in read),
        false_normal=sum(not v['physical']['agrees'] and v['action']=='in_band' for v in read),
        changed=sum(a['action']!=x['action'] for a,x in pairs),
        changed_rows=sum(a['rows']!=x['rows'] for a,x in pairs),
        mean_delta_mm=float(np.mean(delta)) if delta else None,max_delta_mm=max(delta,default=None))


def summarize(rows):
    check(list(rows)==KEYS,'wrong cohort')
    items = [x for group in rows.values() for x in group.values()]
    check(len(items)==37 and all(list(x['draws'])==list(MODES) and
          all(len(v)==REPEATS for v in x['draws'].values()) and len(x['rough_mm'])==2 and
          all(0.<=b<.25*a for a,b in x['rough_mm']) for x in items),'invalid block')
    def report(batch):
        return {mode:statistics([(x['native'],v) for x in batch for v in x['draws'][mode]]) for mode in MODES}
    return dict(slots=len(rows),photos=len(items)+sum(bool(g) for g in rows.values()),
        original=statistics([(x['native'],x['native']) for x in items]),all=report(items),
        vetoes=report([x for x in items if x['native']['action']=='overstretch_veto']),
        by_veto={k+'/'+t:report([x]) for k,group in rows.items() for t,x in group.items()
                 if x['native']['action']=='overstretch_veto'},
        authority=False,qualification=False,synthetic=True)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
