"""Seal an optical-only passive comparison before reading material points. No release permission."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_return_wall_replay as prior
from phase4_return_wall_replay import (ROOT,HOME,DATA,read,sha,check,emit,first,SLOTS,load_slot,replay,
                                       old,source,io,SHAPE,CHOICE,optical,TAGS,resumed,sensor,live)
import phase4_paired_wall as pair

ID = 'phase4_paired_wall_v2'
OUT = DATA/ID
TRIALS = ['phase4_visual_resume_v'+str(i) for i in range(6,10)]
PINS = ["b475b758515ce45376f1d3273ff8466355a3c54bceaf91aa8bdd940382d73afc","40b6e39404213ccec3f6b1b954a9bf6c60aebcb988006355eb7e55e96b61943e","432c9cbcbda934f9968cc9483663a77a30f5a1e53ce2278051f39b7691dc145d","099f4c4d83de26f9faba978d0725c269a8ab9d8444336a5d2d72dac746faea99"]
NEG = ('repeated','missing_first','missing_last','on_face','jump','wrong_ray','duplicate_row',
       'active','reverse','stale','disperse','short','long','blank')


def registration():
    paths = [Path(__file__),optical.WORKER,*[Path(m.__file__) for m in
             (prior,pair,optical,source,optical.terminal,prior.hold,sensor,resumed)]]
    for study,pin in zip(TRIALS,PINS,strict=True):
        root = HOME/study
        info = read(root/'resume/summary.json')
        check(sha(root/'resume/summary.json')==pin and info['physical']==sha(root/'lock.json')
              and info['scores']==sha(root/'resume/scores.json'),'different study')
        paths.extend([root/'resume/summary.json',root/'resume/scores.json',root/'lock.json'])
    return dict(id=ID,trials=TRIALS,slots=SLOTS,negative=list(NEG),pins=PINS,
        interrupted='68909558d7d48f7c4111d0018fcc11bd62d3c1aa71081d6a383812c79d6d85fc',
        correction='V1 stopped on the first timestamp before prediction lock. Account for the '
                   'six registered pause steps in the resume timeline. Same images and decisions.',
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Development after inspection of the V9 no-guide stop. Reproduce all available '
               'V6-V9 stationary pairs. No substitution for measured alarms. Compare only after '
               'an accepted first frame and a missing second direct reading when both original '
               'direct tracks lack one left ray on the same three rows. Independently project each '
               'side wall, confirm forward and reverse motion, and reapply the original anchored '
               'range check. Keep previous acceptances. Require no false passive agreement, no '
               'accepted negatives and a confirmed closed blade. Score contact and exact local '
               'action agreement separately. No traction, changed active decision or Q credit.')


def negative(args,ask,anchor,current):
    missing = ask.call(CHOICE,(anchor,(current[0],np.zeros_like(current[1]))))
    results = {}
    for case in NEG:
        a,b,f,r,x,y,ids = deepcopy(args)
        if case=='repeated':
            ids[-1] = ids[1]
        elif case=='missing_first':
            x.clear()
        elif case=='missing_last':
            y.clear()
        elif case=='on_face':
            for sample in y:
                sample['on_wall'] = False
        elif case=='jump':
            for sample in y:
                sample['pixel'][1] += 3.
        elif case=='wrong_ray':
            for sample in x:
                sample['centre_m'] = 0.
        elif case=='duplicate_row':
            loc = b['current']['facts']['xyz']
            loc[2][0] = loc[3][0]
        elif case=='active':
            b['current']['measurement'].update(action='would_pull',usable=True)
        elif case=='reverse':
            r['current']['measurement'].update(action='would_pull',usable=True)
        elif case=='stale':
            f['current']['points'] = []
        elif case in ('disperse','short','long'):
            points = np.array(b['current']['facts']['xyz'])
            left = next(s['xyz'] for s in y if s['row']==5)
            for i in range(1,4):
                axis = points[i,2]-(left if i==1 else points[i,0])
                scale = {'disperse':i-2,'short':-1.,'long':1.}[case]
                points[i,2] += .0007*scale*axis/np.linalg.norm(axis)
            b['current']['facts']['xyz'] = points.tolist()
        elif case=='blank':
            check(missing['current']['measurement']['action']=='missing' and
                  not any(s['xyz'] for s in missing.get('wall_samples',[])),'blank wall observed')
            y = missing.get('wall_samples',[])
        try:
            pair.compare(a,b,f,r,x,y,ids)
        except ValueError:
            results[case] = True
        else:
            results[case] = False
    return results


def predict_slot(study,slot,ask,eye,model):
    folder,files,d,station = load_slot(study,slot)
    cycle = d['cycles'].get('3',{})
    if TAGS[0] not in cycle.get('hold',{}):
        return {}
    optical.terminal.stationary(d)
    check(d['closures']==4 and d[TAGS[0]]['q']==d[TAGS[1]]['q'],'changed stationary support')
    def frame(k):
        raw = old.frame(folder,k,files[slot+'/'+k+'.npz'])
        row = d['observations'].get(k) or d[k]
        check(old.optics.fingerprint(raw)==row['digest'] and np.array_equal(raw[1]>0,raw[2]),'changed frame')
        for x in raw:
            x.flags.writeable = False
        return raw
    def crop(k):
        return source.select(frame(k)[:2],source.axes(CHOICE))
    anchor,prev = crop('arrival'),crop(prior.chain.adjacent(3,6))
    result = {}
    for i,tag in enumerate(TAGS):
        raw = frame(tag)
        original = cycle['hold'][tag]
        _,current,event = optical.observe(35+i)(ask,anchor,prev,raw,True)
        check(event['ids']==original['ids'] and event['reply']==original['reply'] and
              event['passive']==original['passive'] and d[tag]['steps']==resumed.base_step(3)+resumed.STEPS[i+6]
              and d[tag]['jaws']==[0.,0.] and event['passive']['requested_m']==0.,'different original')
        prior_ok = event['passive']['accepted']
        reading = event['reply']
        tests,proof = {},None
        if not prior_ok and i==1 and result[TAGS[0]]['prior'] and reading['current']['measurement']['action']=='missing':
            a,b,f,r = [ask.call(CHOICE,views) for views in
                       ((anchor,prev),(anchor,current),(prev,current),(current,prev))]
            ids = [source.sensor.optics.fingerprint(x) for x in (anchor,prev,current)]
            check(ids[:2]==result[TAGS[0]]['ids'] and ids[2]==event['ids'][1],'unmatched passive shots')
            args = (a,b,f,r,a.pop('wall_samples',[]),b.pop('wall_samples',[]),ids)
            try:
                reading = pair.compare(*args)
            except ValueError as exc:
                tests = dict(refusal=str(exc))
            else:
                proof = reading['wall']
                tests = negative(args,ask,anchor,current)
        vote = optical.terminal.permission(dict(event,reply=reading,timing=event['active_test']),35+i,False)
        eye.reset()
        chart = live.eyes.capture(eye,raw)
        try:
            blade = resumed.inspect(d[tag],chart,cycle['proof'],3,i+6,station,model)
        except ValueError:
            blade = None
        if prior_ok:
            check(blade==d[tag]['decision'] and vote==original['passive'],'different original reading')
        result[tag] = dict(current=reading['current'],old=original['reply']['current']['measurement'],
             ids=event['ids'],accepted=vote['accepted'],prior=prior_ok,timing=event['timing'],
             changed=proof is not None,blade=blade is not None,tick=d[tag]['steps'],proof=proof,negative=tests)
        prev = current
    return result


def grade(key,record):
    scored = prior.grade(key,record) if record else {}
    if scored:
        support = prior.history.evaluate(key,prior.history.observations(*key.split('/')))
        for tag,item in scored.items():
            item['arms'] = support[tag]['arms']
            item['physical_passive'] = bool(item['physical'] and optical.terminal.no_pull(
                item['physical']['action'],item['physical']['width_deficit_mm'],item['physical']['mad_mm'])
                and abs(item['outer_mm'])<=.12 and item['outer_mad_mm']<=.15)
    return scored


def summarize(rows):
    check(list(rows)==[t+'/'+k for t in TRIALS for k in SLOTS],'unreported trial')
    seen = []
    for pair_rows in rows.values():
        if not pair_rows:
            continue
        check(list(pair_rows)==TAGS and pair_rows[TAGS[0]]['ids'][0]==pair_rows[TAGS[1]]['ids'][0]
              and len({i for item in pair_rows.values() for i in item['ids']})==3,'unpaired images')
        for tag,m in pair_rows.items():
            physical = m['physical']
            check(m['physical_passive']==bool(physical and optical.terminal.no_pull(physical['action'],
                  physical['width_deficit_mm'],physical['mad_mm']) and abs(m['outer_mm'])<=.12
                  and m['outer_mad_mm']<=.15),'bad passive label')
            check(m['action']==prior.hold.action(m['estimate_mm'],m['mad_mm'])
                  and (not m['accepted'] or optical.terminal.no_pull(m['action'],m['estimate_mm'],m['mad_mm'])),
                  'invalid passive vote')
            if m['changed']:
                check(tag==TAGS[1] and pair_rows[TAGS[0]]['prior'] and not m['prior']
                      and list(m['negative'])==list(NEG) and m['sample']['row'] in m['rows']
                      and m['sample']['on_wall'] and m['sample']['xyz'] is not None,'unverified new reading')
            else:
                check(m['accepted']==m['prior'],'changed baseline')
            seen.append(m)
    changed = [s for s in seen if s['changed']]
    unsafe = sum(s['accepted'] and not s['physical_passive'] for s in seen)
    good = sum(s['accepted'] and s['blade'] and all(s['negative'].values()) for s in changed)
    return dict(slots=len(rows),views=len(seen),prior=sum(s['prior'] for s in seen),
            accepted=sum(s['accepted'] for s in seen),modified=len(changed),unsafe=unsafe,
            exact_actions=sum(bool(s['physical'] and s['physical']['agrees']) for s in seen),
            negatives=sum(sum(s['negative'].values()) for s in changed),
            passed=len(seen)==20 and len(changed)==good==1 and not unsafe,
            authority=False,qualification=False,new_cuts=0)


if __name__=='__main__':
    with patch.multiple(prior,OUT=OUT,STUDIES=TRIALS,predict_slot=predict_slot,registration=registration):
        if sys.argv[1:]==['--predict']:
            prior.predict()
        else:
            check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction lock')
            pin = sys.argv[2]
            check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
                  and read(OUT/'start.json')==registration(),'unsealed estimates')
            cases = {k:grade(k,v) for k,v in read(OUT/'predictions.json').items()}
            stats = summarize(cases)
            emit(OUT/'scores.json',cases)
            emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
            print(stats,sha(OUT/'summary.json'),flush=True)
