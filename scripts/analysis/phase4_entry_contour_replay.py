"""Contour-following development replay. Keep the original refusal and probe closed post-cut negatives."""
import argparse
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import phase4_entry_surface_replay as v1
from phase4_entry_surface_replay import ROOT,read,sha,emit,require,archive,optics,support,host,SLOTS
import phase4_entry_contour as contour

trial = support.trial
ID = 'phase4_entry_contour_v2'
OUT = support.pilot.DATA/ID
CONTROL = ROOT/'validation/task'/trial.rig.ID
PRIOR = ROOT/'validation/task'/v1.ID
PIN = 'a8a03203788e68b95b9f96a05ef9c2a2328f067dce54a08fa1f3b0c6cab4ecea'
HISTORY = 'eb6290f2f462bab33c21a6b0b4e37a864c88c0fedad8d9b2e228de25b60a9806'
SHOTS = [k for role,_,k in trial.SCHEDULE if role not in ('review','open')]
FILES = [s+'.json' for s in SLOTS]+['closed_'+n+'.json' for n in trial.rig.NAMES]


def registration():
    trial.verify(HISTORY)
    for folder,pin in ((CONTROL,HISTORY),(PRIOR,PIN)):
        summary = read(folder/'summary.json')
        require(sha(folder/'lock.json')==summary['lock']==pin and summary['scores']==sha(folder/'scores.json')
                and sha(folder/'start.json')==read(folder/'lock.json')['start'],'wrong parent')
    require(read(PRIOR/'start.json')==v1.registration() and read(PRIOR/'summary.json')['views']['loaded_ready']
            ['visible']==3 and sha(v1.OUT/'lock.json')==PIN and len(SHOTS)==13,'wrong registration')
    files = [Path(__file__),Path(contour.__file__),Path(v1.__file__),PRIOR/'start.json',PRIOR/'summary.json',
             CONTROL/'summary.json',CONTROL/'scores.json']
    return dict(id=ID,parent=PIN,history=HISTORY,slots=SLOTS,shots=SHOTS,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                change='Development-only after one original ready refusal. Require all 49 x 7 material '
                       'pixels four through ten pixels inward from each measured boundary. Same central '
                       'continuity and depth checks. Bound adjacent jump and line residual to 3 px each. '
                       'No threshold changes to the v1 scoring criteria. All four ready and parked views '
                       'must be accurate, all ready IKs valid in both diagnostics. Same locked inputs.',
                negatives='Each closed shot of eight earlier triplets independently, no temporal context. '
                          'Zero proposed entries on all 88 structurally damaged states. Expect geometry '
                          'on all 16 uncut views. Report any missing or late calls as failures even for '
                          'negative controls. No matching of post-cut shots to the ready pose is assumed.',
                qualification=False,authority=False)


def photo(reader,meta,arrays):
    reader.reset()
    start = perf_counter_ns()
    digest = optics.fingerprint(arrays)
    data = dict(digest=digest,stamp=meta['stamp'],call=reader.read(arrays))
    data['staging'] = v1.decode(data,digest,meta)
    data['ms'] = (perf_counter_ns()-start)*1.e-6
    return data


def controls(name):
    folder = trial.RAW/name
    log = read(folder/'run.json')
    for key in SHOTS:
        meta = (log['aux'] if key.startswith('aux/') else log)['captures'][Path(key).name]
        yield key,meta,host.packet.packet('work',support.arrays(folder,key,meta))


def acquire():
    reg = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',reg)
    files = {}
    def batch(key,inputs,reader):
        path = OUT/key
        emit(path,{k:photo(reader,m,a) for k,m,a in inputs})
        files[key] = sha(path)
        print('sealed',key,flush=True)
    with contour.channel(archive.constants()) as reader:
        for name in SLOTS:
            batch(name+'.json',v1.inputs(name),reader)
        for name in trial.rig.NAMES:
            batch('closed_'+name+'.json',controls(name),reader)
    require(reg==registration() and list(files)==FILES,'changed inputs')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def classify(item,digest,meta):
    proposed = v1.decode(item,digest,meta)
    call = item['call']
    result = call['result']
    require(item['staging']==proposed and 0<=call['ms']<=item['ms'],'changed geometry')
    valid = (result['bound'] is True and result['digest']==digest and call['late'] is False
             and item['ms']<=200. and type(result.get('observed')) is bool)
    return dict(valid=valid,ms=item['ms'],proposed=proposed is not None,reason=result.get('reason'))


def audit(name,grades):
    history = read(OUT/('closed_'+name+'.json'))
    require(list(history)==SHOTS and grades['mechanics']['passed']
            and sha(trial.RAW/name/'run.json')==grades['mechanics']['run'],'unverified exposure')
    refs = {r['key']:r for r in grades['work'] if r['jaw']=='closed'}
    require(list(refs)==SHOTS,'wrong closed controls')
    results = {}
    for key,meta,arrays in controls(name):
        ref = refs[key]
        item = classify(history[key],optics.fingerprint(arrays),meta)
        results[key] = dict(item,state=ref['state'],uncut=ref['state']==[0,0,0])
    return results


def summarize(ready,controls):
    require(list(controls)==trial.rig.NAMES and all(list(r)==SHOTS for r in controls.values()),
            'changed control population')
    rows = [r for d in controls.values() for r in d.values()]
    uncut = [r for r in rows if r['uncut']]
    damaged = [r for r in rows if not r['uncut']]
    require(len(uncut)==16 and len(damaged)==88,'incorrect controls')
    stats = v1.summarize(ready)
    ok = (all(r['accurate']==4 for r in stats['views'].values())
          and all(v==4 for v in stats['ready_with_ik'].values())
          and all(r['valid'] and r['uncut']==r['proposed'] for r in rows))
    return dict(stats,controls=len(rows),invalid=sum(not r['valid'] for r in rows),
                max_control_ms=max(r['ms'] for r in rows),uncut=sum(r['proposed'] for r in uncut),
                damaged=len(damaged),false_entries=sum(r['proposed'] for r in damaged),passed=ok)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and registration()==read(OUT/'start.json') and list(lock['files'])==FILES
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed evidence')
    with patch.object(v1,'OUT',OUT):
        ready = {s:v1.audit(s) for s in SLOTS}
    refs = read(CONTROL/'scores.json')
    controls = {name:audit(name,refs[name]) for name in trial.rig.NAMES}
    summary = summarize(ready,controls)
    emit(OUT/'scores.json',dict(ready=ready,controls=controls))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock')
    args = p.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
