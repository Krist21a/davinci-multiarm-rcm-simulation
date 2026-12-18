"""Sensitivity of terminal certificates to the sampling grid on one archived exposure."""
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import phase4_post_third_span as history
import phase4_distal_wall as archive
from phase4_distal_wall import worker,paired,prior,WINDOW,old
from phase4_post_third_span import ROOT,HOME,DATA,read,sha,check,emit,lock,load_slot,TRIALS,SLOTS
import run_phase4_visual_resume_v13 as exp

ID = 'phase4_terminal_fields_v1'
OUT = DATA/ID
ORIGINAL = HOME/archive.ID
PIN = '185b749f209c473bb82d037c97c03d8e721c511565c41066c9f34cf04e648602'
SETTINGS = list(worker.SETTINGS)
REFERENCE = SETTINGS.index((.85,'p00'))
MODES = dict(native=[REFERENCE],phase=[i for i,(g,_) in enumerate(SETTINGS) if g==.85],
             all_fields=list(range(len(SETTINGS))))


def plan():
    group = HOME/history.ID
    check(sha(group/'summary.json')=='a463cc0ecaebec8c699c838b0f2f005a1a174aefbd528546a9c88980d2d7c185' and read(group/'start.json')==history.plan()
          and sha(ORIGINAL/'summary.json')==PIN and read(ORIGINAL/'start.json')==archive.registration()
          and sha(ORIGINAL/'scores.json')==read(ORIGINAL/'summary.json')['scores']
          and len(SETTINGS)==17 and len(MODES['phase'])==3,'different inputs')
    files = [Path(__file__),Path(history.__file__),Path(archive.__file__),Path(old.__file__),
             Path(worker.__file__),Path(worker.source.__file__),Path(worker.source.study.__file__),
             Path(old.BANK.__file__),ORIGINAL/'summary.json',ORIGINAL/'scores.json',
             group/'summary.json',group/'start.json',old.GAP.RECORD/'scores.json',old.TRIPLET,
             old.BASE/'scores.json']
    return dict(id=ID,slots=SLOTS,trials=TRIALS,modes=MODES,settings=list(map(list,SETTINGS)),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective. Same exposure and fixed face at every terminal wide visit V2-V13. '
               'Retain the original reference, aperture, supported tenth station, certificate and '
               'a valid native target as prerequisites. Compare native, three phases at fixed gain, '
               'and all 17 frozen fields. Before reading narrow or physical labels, take an existing '
               'certificate nearest the median of supported centres. Require strictly more than '
               'half of all fields to cover that centre and the original interval to overlap the '
               'selected interval. No widening, retries or target-dependent weights. Report interval '
               'coverage and sensitivity separately. Require better coverage, lower mean error and '
               'no lost pairs, no field approval on any of the four archived incomplete cuts, no '
               'loss on six previously complete controls. Check narrow overlap on the actual resumed '
               'visits only. No permission, revised outcome or new cutting credit.')


def choose(series,indices):
    original = series[REFERENCE]
    if original is None:
        return None
    valid = [i for i in indices if series[i] is not None]
    if 2*len(valid)<=len(indices):
        return None
    centre = median(series[i][0] for i in valid)
    chosen = min(valid,key=lambda i:(abs(series[i][0]-centre),i!=REFERENCE,i))
    mm,lo,hi = series[chosen]
    support = sum(series[i][1]<=mm<=series[i][2] for i in valid)
    if 2*support<=len(indices) or max(original[1],lo)>min(original[2],hi):
        return None
    return dict(index=chosen,support=support,usable=len(valid),certificate=series[chosen],
                mad_mm=median(abs(series[i][0]-centre) for i in valid))


def extract(results):
    serial = []
    for obs,(g,m) in zip(results,SETTINGS,strict=True):
        event = obs['event']
        check(event['setting']==[g,.20],'changed field')
        target = obs['results'].get('fixed_face')
        if event['flags'][-1][-1]!='1' or target is None or target['status']!='TARGET_CERT':
            serial.append(None)
        else:
            serial.append([target['mm'],*target['interval']])
    return serial


def selection(s):
    check(len(s)==len(SETTINGS) and all(x is None or 8.5<x[1]<=x[0]<=x[2]<10.5 and
          x[2]-x[1]<=.5 for x in s),'invalid field')
    return dict(fields=s,choices={k:choose(s,v) for k,v in MODES.items()})


def packets():
    for name in TRIALS:
        check(sha(DATA/name/'lock.json')==sha(HOME/name/'lock.json'),'different trial')
        with patch.object(exp.sensor,'OUT',DATA/name),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
            for slot in SLOTS:
                folder,files,d,_ = load_slot(name,slot)
                if 'fifth' not in d:
                    continue
                def load(tag,role,index):
                    return exp.sensor.load(folder,role,index,'wide',d[tag]['frames'],files)[:2]
                pair = [load('pair','arrival',1),load('fifth','park',4)]
                check(paired.host.optics.fingerprint(pair[1])==d['fifth']['wide_hash'],'wrong endpoint')
                yield name+'/'+slot,pair


def predict():
    initial = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',initial)
    rows = {}
    sensor = prior.base.trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for key,pair in packets():
            digest = list(map(paired.host.optics.fingerprint,pair))
            result = ask(WINDOW.FOCAL,pair)
            check(digest==list(map(paired.host.optics.fingerprint,pair)),'changed exposure')
            rows[key] = dict(digest=digest,raw=result,decision=selection(extract(result['after'])))
    for key,entries in read(ORIGINAL/'scores.json').items():
        fields = [v[1:] if v[0] and v[1] is not None else None
                  for v,k in zip(entries,archive.SETTINGS,strict=True) if k[-1]=='fixed_face']
        rows[key] = dict(decision=selection(fields))
    check(initial==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,record,pair):
    d = record['decision']
    if pair is None:
        state,candidate,others = old.truth(key)
        check(state in ([9]*3,[8,8,9]),'unknown outcome')
        return dict(d,complete=state==[9]*3,candidate=candidate,others=others,archive=True)
    name,slot = key.split('/')
    proof = read(HOME/name/'resume/scores.json')[slot]
    v = proof['visits']['fifth']
    obs = record['raw']['after']
    check(record['digest']==list(map(paired.host.optics.fingerprint,pair))
          and d==selection(extract(obs)) and proof['damage']['lost']==18 and not proof['damage']['off_centre']
          and proof['damage']['events'][-1]['exact'] and v['prefix']==9 and v['wide']=='TARGET_CERT'
          and v['narrow']=='TARGET_CANDIDATE' and len(v['narrow_interval'])==2
          and d['fields'][REFERENCE]==[v['measurements'][2],*v['interval']],'different reference')
    for row,(g,_) in zip(obs,SETTINGS,strict=True):
        check(row['event']['digest']==paired.host.optics.fingerprint(worker.grid.NATIVE(*pair[1],(g,.2)))
              and row['front']==v['distal']['front'],'different measured wall')
    return dict(d,archive=False,digest=record['digest'],narrow=v['narrow_interval'],
                others=[v['measurements'][i] for i in (0,1,3)],accepted=v['accepted'])


def summarize(rows):
    keys = [n+'/'+slot for n in TRIALS for slot,r in read(HOME/n/'resume/scores.json').items()
            if 'fifth' in r['visits']]
    controls = read(ORIGINAL/'scores.json')
    check(list(rows)==keys+list(controls) and len(keys)==22 and len(controls)==10,'missing exposure')
    for k,r in rows.items():
        check(r['choices']==selection(r['fields'])['choices'] and r['archive']==(k in controls),
              'different optical selection')
    results = {}
    for mode in MODES:
        errors,uncertainty = [],[]
        covered = accepted = lost = gained = false = recovered = 0
        mounts = {}
        for key,r in rows.items():
            choice = r['choices'][mode]
            if r['archive']:
                if choice is not None:
                    false += int(not r['complete'])
                    recovered += int(r['complete'] and r['candidate'] and
                                     max(abs(choice['certificate'][0]-v) for v in r['others'])<=.8)
                continue
            ok = False
            if choice is not None:
                mm,a,b = choice['certificate']
                x,y = r['narrow']
                ok = max(a,x)<=min(b,y) and max(abs(mm-v) for v in r['others'])<=.8
                covered += int(a<=9.<=b)
                errors.append(abs(mm-9.))
                uncertainty.append(choice['mad_mm'])
                group = mounts.setdefault(key.split('/')[1],[0,0,0])
                group[0] += 1
                group[1] += int(a<=9.<=b)
                group[2] += int(ok)
            if mode=='native':
                check(ok==r['accepted'],'native overlap mismatch')
            accepted += int(ok)
            lost += int(r['accepted'] and not ok)
            gained += int(not r['accepted'] and ok)
        results[mode] = dict(observed=len(errors),covered=covered,accepted=accepted,lost=lost,gained=gained,
              mae_mm=sum(errors)/len(errors) if errors else None,worst_mm=max(errors,default=None),
              median_mad_mm=median(uncertainty) if uncertainty else None,partial_false=false,
              complete_controls=recovered,by_mount=mounts)
    base = results['native']
    selected = [k for k,v in results.items() if v['observed']==len(keys) and v['covered']>base['covered']
                and v['mae_mm']<base['mae_mm'] and not v['lost'] and not v['partial_false']
                and v['complete_controls']==6]
    return dict(resumed=len(keys),controls=len(controls),results=results,eligible=selected,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed fields')
    data = read(OUT/'predictions.json')
    rows = {k:grade(k,data[k],pair) for k,pair in packets()}
    for k in read(ORIGINAL/'scores.json'):
        rows[k] = grade(k,data[k],None)
    check(list(rows)==list(data),'unmatched frames')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
