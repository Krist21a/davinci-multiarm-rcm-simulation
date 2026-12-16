"""Check an independent native-wide gap witness on archived, simultaneous P1 triplets."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_triplet_read as trial
from phase4_triplet_read import ROOT,rig,RAW,optics,sha,read,emit,require,paired
import phase4_entry_banks_audit as entry
import phase4_native_gap as sensor

ID = 'phase4_native_gap_v2'
BROKEN = rig.DATA/'phase4_native_gap_v1'
ABORTED = 'a03960bf7e0a237b8f11d5cf2086280dc222948050550d992e32b0913371bb41'
OUT = rig.DATA/ID
DESIGN = rig.DATA/'phase4_wide_stock_v1'
KEYS = [f'wide/{i:03d}_review' for i in range(5)]
RECORD = ROOT/'validation/task'/rig.ID


def registration():
    trial.verify(entry.TRIPLET)
    require(sha(BROKEN/'interruption.json')==ABORTED and not (BROKEN/'lock.json').exists()
            and all(sha(BROKEN/k)==v for k,v in read(BROKEN/'interruption.json')['files'].items()),
            'changed unscored interruption')
    prior = read(RECORD/'summary.json')
    require(sha(RECORD/'summary.json')==entry.PROOF and prior['scores']==sha(RECORD/'scores.json')
            and prior['lock']==entry.TRIPLET and prior['wide_reasons']=={'no_aperture':8}
            and prior['matched']==40 and prior['work_and_narrow'] and not prior['passed']
            and sha(RECORD/'start.json')==sha(trial.OUT/'start.json')
            and sha(DESIGN/'chords.json')=='441f54e038a11295b229558b3a6946f7b32a6a4fa94daab1abf929adc9106f87'
            and sha(DESIGN/'profiles.json')=='cc5bd0e75bbb91e1a6c97010a6398c7d291d92c20d091db1babaee23a4cf7244',
            'changed design or acquired sequence')
    files = [Path(__file__),Path(sensor.__file__),Path(sensor.bridge.__file__),Path(optics.__file__),
             Path(sensor.bridge.bridge.__file__),ROOT/'scripts/vision/phase4_plain_read.py',
             Path(trial.__file__),Path(entry.__file__),Path(paired.__file__),RECORD/'start.json',
             RECORD/'summary.json',RECORD/'scores.json',RECORD/'lock.json']
    plan = dict(id=ID,prior=entry.PROOF,slots=rig.NAMES,keys=KEYS,
                interruption=ABORTED,repair='Broadcast constant third coordinate over the edge rays. '
                'Same inputs and gates. No scoring of the unbound first implementation.',
                sources={k.relative_to(ROOT).as_posix():sha(k) for k in files},
                exploratory={k:sha(DESIGN/k) for k in ('start.json','footprint.json','profiles.json',
                                                        'chords-start.json','chords.json')},
                scope='Eight known P1 histories. Four earlier station-zero profiles used to design the '
                      'fixed-edge and sidewall reader. Related histories, no new families or qualification. '
                      'Never issue or replace any READ decision. No movement or reference commitment.',
                design='One independent full native wide first exposure at each stop. No resizing, depth '
                       'substitution, trajectory identifier, pose input, narrow view or gate result in the '
                       'optical worker. All 40 images classified separately even after unknowns. Count only '
                       'CONTINUOUS for intact, GAP for any cut. Require a real 2 mm depth clearance on each '
                       'side and visible surface and rim. Separately suppress all returns beyond 170 mm on '
                       'a copy of every image as an adverse control. Require UNKNOWN on every suppressed '
                       'image. Reuse of a packet must invalidate the next distinct read until reset.',
                criteria='All 8 intact and 32 cut, no misclassification or unknowns on genuine images, '
                         '40/40 adverse controls unknown. Each real and adverse observation within 200 ms '
                         'including host hash and worker. Separately test raw bilateral chord estimates '
                         'using a CONTINUOUS first observation only. Both chord lengths and derived '
                         'progress must agree within 0.45 mm. On all 28 fully completed prefixes require '
                         'increasing mean distance within 0.80 mm of the true prefix, both WORK readings '
                         'and narrow midpoint. Never call a distance an endpoint. Four partial endpoints '
                         'have no scalar truth, report separately. No new motion, retries or override.')
    require(all(plan[k]==v for k,v in read(BROKEN/'start.json').items() if k not in ('sources','id')),
            'changed criteria after interruption')
    return plan


def load(name,key,meta):
    rgb,z = paired.load(RAW/name,key,meta)
    require(meta['role']=='review' and abs(meta['focal']-sensor.F)<1.e-8,'wrong wide intrinsics')
    return rgb,z,z>0.


def observation(cam,arrays):
    start = perf_counter_ns()
    packet = cam.read(arrays)
    digest = optics.fingerprint(arrays)
    end = perf_counter_ns()
    require(packet['result']['digest']==digest,'mismatched shutter')
    return dict(packet,elapsed_ms=(end-start)*1.e-6)


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    records = read(RECORD/'start.json')['frames']
    files = {}
    with sensor.channel() as cam:
        for name in rig.NAMES:
            rows = {}
            for key in KEYS:
                meta = records[name][key]
                arrays = load(name,key,meta)
                cam.reset()
                call = observation(cam,arrays)
                rgb,z,valid = arrays
                keep = valid&(z<=.17)
                cam.reset()
                adverse = observation(cam,(rgb,np.where(keep,z,np.float32(0)),keep))
                rows[key] = dict(stamp=meta['stamp'],wide=optics.fingerprint(arrays[:2]),call=call,adverse=adverse)
            path = OUT/(name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
        first,second = [load(name,k,records[name][k]) for k in KEYS[:2]]
        cam.reset()
        require(cam.read(first)['result']['bound'] and not cam.read(first)['result']['bound']
                and not cam.read(second)['result']['bound'],'stale shutter accepted')
        cam.reset()
        require(cam.read(second)['result']['bound'],'reset failure')
    require(start==registration(),'changed source or design')
    emit(OUT/'lock.json',dict(files=files,start=sha(OUT/'start.json'),repeat_refused=True,reset=True))
    print('seal',sha(OUT/'lock.json'),flush=True)


def verified(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start'] and lock['reset']
            and lock['repeat_refused'] and read(OUT/'start.json')==registration()
            and list(lock['files'])==[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed evidence')


def valid(item):
    return (item['result']['bound'] is True and not item['late']
            and 0.<=item['ms']<=item['elapsed_ms']<=200.)


def evaluate(rows,truth):
    require(list(rows)==KEYS and len(truth)==5,'incomplete optical sequence')
    first = rows[KEYS[0]]['call']
    last = 0.
    scores = []
    for i,(key,ref) in enumerate(zip(KEYS,truth,strict=True)):
        item = rows[key]
        call,bad = item['call'],item['adverse']
        obs = call['result']
        state = ref['state']
        require(ref['same'] and ref['paired'] and ref['narrow_ok'] and ref['key']==f'{2*i+1:03d}_review'
                and (state==[[0,3,5,7,9][i]]*3 or i==4 and state==[8,8,9]),'wrong structural history')
        surface = obs.get('surface','UNKNOWN')
        expected = 'CONTINUOUS' if state==[0,0,0] else 'GAP'
        hit = valid(call) and surface==expected
        control = valid(bad) and bad['result'].get('surface')=='UNKNOWN'
        banks = distance = error = gap = None
        if i and valid(first) and valid(call):
            try:
                banks = sensor.progress(first['result'],obs)
                distance = sum(banks)/2.
            except sensor.Unreadable:
                pass
        partial = state==[8,8,9]
        if distance is not None and not partial:
            error = abs(distance-state[0])
            gap = max(abs(distance-ref[k]) for k in ('center','post','parked'))
        accurate = bool(hit and error is not None and error<=.80 and gap<=.80 and last<distance)
        if distance is not None:
            last = distance
        scores.append(dict(stamp=item['stamp'],digest=obs['digest'],state=state,expected=expected,
                           surface=surface,hit=hit,control=control,ms=call['elapsed_ms'],
                           control_ms=bad['elapsed_ms'],measurement=obs.get('measurement'),
                           banks_mm=banks,distance_mm=distance,error_mm=error,disagreement_mm=gap,
                           accurate=accurate,partial=partial))
    return scores


def summarize(report):
    require(list(report)==rig.NAMES and all(len(r)==5 and all(b['stamp']>a['stamp']
            for a,b in zip(r,r[1:])) for r in report.values()),'missing image or changed time')
    rows = [r for seq in report.values() for r in seq]
    require(len({r['digest'] for r in rows})==40,'duplicate image')
    intact = [r for r in rows if r['state']==[0,0,0]]
    partial = [r for r in rows if r['partial']]
    full = [r for r in rows if r not in partial and r not in intact]
    require((len(intact),len(full),len(partial))==(8,28,4),'wrong denominators')
    times = [r[k] for r in rows for k in ('ms','control_ms')]
    stats = dict(intact=sum(r['hit'] for r in intact),gap=sum(r['hit'] for r in full+partial),
                 cut_called_continuous=sum(r['surface']=='CONTINUOUS' for r in full+partial),
                 unknown=sum(r['surface']=='UNKNOWN' for r in rows),adverse=sum(r['control'] for r in rows),
                 measured=sum(r['distance_mm'] is not None for r in full),
                 accurate=sum(r['accurate'] for r in full),worst_ms=max(times),
                 max_error_mm=max((r['error_mm'] for r in full if r['error_mm'] is not None),default=None),
                 partial_mm=[r['distance_mm'] for r in partial],new_families=0,online=False,
                 original_read_accepted=0,authority=False,qualification=False)
    optical = (stats['intact']==8 and stats['gap']==32 and stats['adverse']==40 and max(times)<=200.)
    return dict(stats,surface_passed=optical,metric_passed=stats['accurate']==28,
                passed=optical and stats['accurate']==28)


def score(pin):
    verified(pin)
    records = read(RECORD/'scores.json')
    report = {}
    for name in rig.NAMES:
        rows = read(OUT/(name+'.json'))
        before = read(trial.OUT/(name+'.json'))
        for i,key in enumerate(KEYS):
            orig = before[f'{2*i+1:03d}_review']
            require(orig['wide_digest']==rows[key]['wide'] and orig['stamp']==rows[key]['stamp']
                    and orig['wide_key']==key and not orig['wide']['accepted'],'different wide shutter')
        report[name] = evaluate(rows,records[name]['reviews'])
    stats = summarize(report)
    verified(pin)
    emit(OUT/'scores.json',report)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
