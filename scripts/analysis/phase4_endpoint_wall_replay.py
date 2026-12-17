"""Compare one preselected wall measurement with known partial and completed terminal images."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','learn','vision')]
import run_phase4_visual_chain_v7 as exp
import phase4_chain_receipt_audit as audit
import phase4_endpoint_wall_worker as worker
import phase4_wide_interval_replay as old
import phase4_bank_frontier_replay as prior
from run_phase4_visual_chain_v7 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS
from phase4_chain_replay import lock,paired

ID = 'phase4_endpoint_wall_v2'
OUT = DATA/ID
BASE = HOME/exp.ID/'chain'
PIN = 'd1891d6525343185571a29b827208e19c65825b1fc56643bedb7345e86fa87b9'
GAP = old.gap
TRIPLET = HOME/old.ID/'scores.json'
CHOICE = 'mouth_middle'
BANK = worker.study.bank
WINDOW = prior.base.window


def registration():
    status = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'lock.json')==status['lock']
          and sha(BASE/'scores.json')==status['scores'] and sha(BASE.parent/'lock.json')==status['physical'],
          'different live input')
    check(sha(TRIPLET)=='da568771e7f18a210eb13e8884c9aec46f67b7fab6cd1c9cf9e3d56748802983'
          and sha(GAP.RECORD/'start.json')=='98aad88a24f827fc453eb880fbff7fdd6249f31548b2271f4f70f1718f8604e4'
          and sha(GAP.RECORD/'scores.json')=='21416c43ef337880bc48fbc1466b14b69e4bd5a3f3640d3ecfd9d456ef386f81',
          'different pilot input')
    modules = (worker,worker.study,worker.study.grid,worker.study.track,worker.study.track.optics,
               prior,prior.base,old,GAP,exp,audit,BANK,BANK.mouth,BANK.curve,WINDOW)
    files = [Path(__file__),ROOT/'scripts/learn/phase4_vertical_tie_worker.py',*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,aborted='7b4150cc12ed447e1ce42cc668c0fb0e940c5ec150be208ecdf96140fd6a72e5',
                repair='Load the optical transform before filesystem restrictions. No V1 predictions.',
                pilot=GAP.rig.NAMES,slots=SLOTS,choice=CHOICE,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='All existing P1 triplets and every recorded fifth pair in V7. Report single-image '
                       'localization even for a refused initial exposure, never simulate a commitment. Use '
                       'the same mouth midpoint as at seven, not the best offset per image. Retain the '
                       'original aperture and supported row checks. Require the unmodified geometry reader '
                       'to give a target interval containing nine within 0.8 mm of both WORK and narrow '
                       'on complete images. Reject partials in combination with the independent narrow '
                       'candidate. Report standalone false positives. Refuse shifted intact, absent depth '
                       'and absent far returns. Diagnostic only. Never change an issued decision.')


def sources():
    frames = read(GAP.RECORD/'start.json')['frames']
    names = GAP.rig.NAMES
    for i,name in enumerate(names):
        def take(n,key):
            return WINDOW.crop(*GAP.load(n,key,frames[n][key])[:2])
        yield 'pilot/'+name,(take(name,GAP.KEYS[0]),take(name,GAP.KEYS[-1]),
                             take(names[(i+1)%len(names)],GAP.KEYS[0]))
    files = read(exp.OUT/'lock.json')
    check(sha(exp.OUT/'lock.json')==read(BASE/'summary.json')['physical'],'unbound runs')
    with patch.object(exp.sensor,'OUT',exp.OUT),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        def grab(n,key,role,i):
            folder = exp.OUT/n
            check(sha(folder/'run.json')==files[n+'/run.json'],'changed capture')
            frames = read(folder/'run.json')[key]['frames']
            return exp.sensor.load(folder,role,i,'wide',frames,files)[:2]
        for j,name in enumerate(SLOTS):
            if 'fifth' in read(exp.OUT/name/'run.json'):
                yield 'live/'+name,(grab(name,'pair','arrival',1),grab(name,'fifth','park',4),
                                    grab(SLOTS[(j+1)%len(SLOTS)],'pair','arrival',1))


def rejects(rgb,z):
    try:
        BANK.locate(rgb,z)
    except (BANK.Unreadable,np.linalg.LinAlgError):
        return True
    return False


def predict():
    plan = registration()
    samples = list(sources())
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    sensor = prior.base.trial.sensor
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for name,(ref,post,intact) in samples:
            pins = list(map(paired.host.optics.fingerprint,(ref,post,intact)))
            rgb,z = post
            control = [rejects(*intact),rejects(rgb,np.zeros_like(z)),
                       rejects(rgb,np.where(z<.17,z,np.float32(0.)))]
            rows[name] = dict(pins=pins,controls=control,measurement=ask(WINDOW.FOCAL,[ref,post]))
            check(len(set(pins))==3 and pins==list(map(paired.host.optics.fingerprint,(ref,post,intact))),
                  'changed or duplicate image')
            print('read',name,flush=True)
    check(plan==registration(),'changed design')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def truth(tag):
    source,name = tag.split('/')
    if source=='pilot':
        row = read(GAP.RECORD/'scores.json')[name]['reviews'][-1]
        other = read(TRIPLET)['triplet'][name][-1]
        check(row['state']==other['state'] and row['candidate']==other['candidate']
              and row['paired'] and row['same'],'inconsistent pilot')
        return row['state'],row['candidate'],[row[k] for k in ('post','parked','center')]
    check(source=='live','unknown source')
    trial = read(BASE/'scores.json')[name]
    visit = trial['visits']['fifth']
    event = trial['damage']['events'][-1]
    check(event['exact'] and event['passed'] and event['target']==9,'incomplete cut')
    v = visit['measurements']
    return [9]*3,visit['narrow']=='TARGET_CANDIDATE',[v[0],v[1],v[3]]


def summarize(rows):
    expected = ['pilot/'+n for n in GAP.rig.NAMES]+['live/'+n for n,t in read(BASE/'scores.json').items()
                                                 if 'fifth' in t['visits']]
    check(list(rows)==expected,'lost image')
    rejected,partial,full,standalone,unsafe,correct = 0,0,0,0,0,0
    for key,item in rows.items():
        state,candidate,compared = truth(key)
        check(state in ([8,8,9],[9]*3) and item['state']==state and item['candidate']==candidate
              and len(item['controls'])==3 and item['comparison']==compared,'changed comparison')
        rejected += sum(item['controls'])
        result = item['modes'].get(CHOICE)
        target = result is not None and result['status']=='TARGET_CERT'
        if target:
            lo,hi = result['interval']
            check(8.5<lo<=result['mm']<=hi<10.5 and hi-lo<=.5,'invalid target interval')
        if state==[8,8,9]:
            partial += 1
            standalone += int(target)
            unsafe += int(target and candidate)
        else:
            full += 1
            correct += int(target and candidate and lo<=9.<=hi and max(abs(result['mm']-x) for x in compared)<=.8)
    return dict(cases=len(rows),rejected=rejected,partial=partial,standalone_false=standalone,
                joint_false=unsafe,complete=full,correct=correct,authority=False,qualification=False,
                passed=partial==4 and full==correct and not unsafe and rejected==3*len(rows),new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'invalid predictions')
    records = read(OUT/'predictions.json')
    rows = {}
    for name,images in sources():
        raw = records[name]
        check(raw['pins']==list(map(paired.host.optics.fingerprint,images)),'wrong source pixels')
        pair = raw['measurement']
        obs = pair['after']
        event = obs['event']
        check(event['digest']==paired.host.optics.fingerprint(worker.study.grid.response(
              *images[1],worker.study.SETTING)),'different setting')
        check(obs['front']==BANK.locate(*images[1]),'unverified location')
        state,candidate,compared = truth(name)
        rows[name] = dict(state=state,candidate=candidate,comparison=compared,controls=raw['controls'],
                          before=pair['before']['event']['status'],raw=event,lips=obs['lips'],
                          front=obs['front'],modes=obs['results'])
    check(list(records)==list(rows),'changed coverage')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
