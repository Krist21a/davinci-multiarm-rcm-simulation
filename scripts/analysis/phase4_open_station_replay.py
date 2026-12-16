"""Known-image transfer of the fixed second tool contour. Never include its training shutter."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_open_station_fit as calibration
from phase4_open_station_fit import ID,HOME,DATA,ROOT,previous,read,sha,emit,check,TRAIN,window
from phase4_open_rotation_replay import live,old,archive,host,grade,SLOTS
import phase4_open_station as eye

OUT = DATA/ID/'transfer'
CAL = HOME/ID/'calibration'
PIN = 'b6d9b21424160c1ab33e8eff37af73c2244bbae4aaa5b3ff67fb99aeda0bc4bf'
TEST = [n for n in SLOTS if 'held_'+n!=TRAIN]


def plan():
    training = read(CAL/'summary.json')
    check(sha(CAL/'summary.json')==PIN and read(CAL/'start.json')==calibration.plan()
          and training['start']==sha(CAL/'start.json') and training['training']==TRAIN
          and training['profile']==sha(eye.PROFILE)==eye.PIN and eye.calibration().shape==(23,4),
          'unverified instrument calibration')
    files = [CAL/(k+'.json') for k in ('summary','start','profile')]
    check(all(sha(f)==sha(calibration.OUT/f.name) for f in files),'different calibration')
    files += [Path(__file__),Path(eye.__file__)]
    sources = read(CAL/'start.json')['sources']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed optical sources')
    slots = previous.plan()['slots']
    del slots[TRAIN]
    slots.update({'closed_'+n:list(live.gate.PREFIX) for n in SLOTS})
    lock = read(previous.PRIOR/'lock.json')
    check(training['stamp_sha256']==lock[TRAIN[5:]+'/open.npz'] and
          sum(v==training['stamp_sha256'] for v in lock.values())==1,'reused training frame')
    return dict(id=ID,slots=slots,excluded=training['stamp_sha256'],sources=sources,
                protocol='Use the locked original and stationary tool contours as two separate '
                'hypotheses on each current image. Calibrated on one known 0.1 mm opening, completely '
                'excluded from this replay. Remaining images already inspected. No slot, pose, '
                'mechanical truth, label or history supplied to the reader. Retain all original '
                'numeric limits. Refuse ambiguity. Require all three known non-training stationary '
                'openings to be unique, with coarse <=0.40 mm and refined <0.05 mm TCP error. '
                'Require identical outputs and original calibration on the 32 earlier advanced '
                'openings, no tip on 158 closed images, 193 correct jaw classifications, all '
                'measurements within 200 ms, 579 negative controls. Lock before scoring. '
                'No new physical data, no mechanical independence, no motion or qualification.')


def load(n,key):
    if not n.startswith('closed_'):
        arrays,pin = previous.load(n,key)
    else:
        pin = read(previous.PRIOR/'lock.json')[n[7:]+'/'+key+'.npz']
        with patch.dict(grade.host.packet.VIEWS,work=window.VIEW):
            arrays = grade.frame(live.OUT/n[7:],key,pin)
    check(pin!=read(CAL/'summary.json')['stamp_sha256'],'training frame entered transfer')
    return arrays,pin


def truth(n,key,pin):
    if not n.startswith('closed_'):
        return previous.truth(n,key,pin)
    path = live.OUT/n[7:]/'run.json'
    check(sha(path)==read(previous.PRIOR/'lock.json')[n[7:]+'/run.json'],'unverified score')
    record = read(path)
    check(record['captures'][key]['sha256']==pin and key in live.gate.PREFIX and
          np.allclose(record['observations'][key]['jaws'],0.,atol=1.e-6,rtol=0.),'non-closed image')
    return 'closed',None


def predict(protocol):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    rows = {}
    with eye.channel(archive.constants()) as reader:
        for n,keys in protocol['slots'].items():
            records = rows[n] = {}
            for key in keys:
                reader.reset()
                arrays,pin = load(n,key)
                call = reader.read(arrays)
                records[key] = dict(sha256=pin,call=call)
                records[key]['negatives'] = old.negatives(reader,arrays) if call['result']['bound'] else 0
    emit(OUT/'predictions.json',rows)
    check(plan()==protocol,'changed while reading')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summary(rows):
    held = [r for r in rows if r['held']]
    earlier = [r for r in rows if not r['held'] and r['jaw']=='open']
    closed = [r for r in rows if r['jaw']=='closed']
    check(all(r['slot']!=TRAIN for r in rows) and (len(rows),len(held),len(earlier),len(closed))==(193,3,32,158)
          and [r['slot'][5:] for r in held]==TEST,'missing exposure')
    n = sum(r['correct'] for r in rows)
    leaks = sum(not r['withheld'] for r in closed)
    matches = sum(r['identical'] and r['accurate'] and r['mode']=='original' for r in earlier)
    measured = [r for r in held if r['mode']=='station' and r['observed']]
    within = sum(r['accurate'] for r in measured)
    controls = sum(r['negatives'] for r in rows)
    ms = max(r['ms'] for r in rows)
    return dict(calls=len(rows),jaw_matches=n,closed_leaks=leaks,unchanged=matches,held=len(measured),
                within=within,controls=controls,max_ms=ms,
                max_held_mm=max((r['tip_mm'] for r in measured),default=None),
                passed=n==193 and not leaks and matches==32 and within==3 and controls==579 and ms<=200.,
                offline=True,qualification=False,authority=False,new_families=0)


def score(protocol,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==protocol and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')),'changed predictions')
    rows = read(OUT/'predictions.json')
    check(list(rows)==list(protocol['slots']),'wrong slots')
    previous = read(old.OUT/'predictions.json')
    grades = []
    for n,records in rows.items():
        check(list(records)==protocol['slots'][n],'wrong sequence')
        for key,item in records.items():
            arrays,digest = load(n,key)
            jaw,tcp = truth(n,key,digest)
            call = item['call']
            obs = call['result']
            check(item['sha256']==digest and obs['digest']==host.optics.fingerprint(arrays)
                  and 0.<call['ms'] and call['late']==(call['ms']>200.)
                  and item['negatives']==(3 if obs['bound'] else 0),'unverified opening')
            held = n.startswith('held_')
            record = dict(slot=n,key=key,held=held,jaw=jaw,correct=obs['bound'] and obs['jaw']==jaw,
                          negatives=item['negatives'],ms=call['ms'],observed=bool(obs.get('observed')),
                          withheld=not obs.get('observed') and all(obs.get(k) is None for k in
                                                               ('tip_m','rough_m','edge_m')))
            if jaw=='open':
                reports = obs.get('profiles',{})
                valid = [k for k,v in reports.items() if v['valid']]
                mode = valid[0] if len(valid)==1 else None
                check(not record['observed'] or mode is not None,'ambiguous estimate')
                coarse = archive.distance(obs['rough_m'],tcp) if obs.get('rough_m') is not None else None
                tip = archive.distance(obs['tip_m'],tcp) if record['observed'] else None
                same = not held and {k:v for k,v in obs.items() if k!='profiles'}==previous[n][key]['call']['result']
                record.update(identical=same,mode=mode,profiles=reports,coarse_mm=coarse,tip_mm=tip,
                              accurate=tip is not None and coarse is not None and tip<.05 and coarse<=.40)
                if held:
                    print(n,mode,coarse,tip,reports,flush=True)
            grades.append(record)
    report = summary(grades)
    check(sha(OUT/'lock.json')==pin and plan()==protocol,'changed during grading')
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--score')
    mode.add_argument('--check',action='store_true')
    args = parser.parse_args()
    protocol = plan()
    if args.check:
        print('verified',ID,len(protocol['sources']))
    elif args.score:
        score(protocol,args.score)
    else:
        predict(protocol)
