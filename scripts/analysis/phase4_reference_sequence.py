"""Re-read the actual V12 and V13 histories through the final optical process. No new actions."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_reference_segments as evidence
import phase4_distal_series as series
from phase4_reference_route import ROOT,HOME,DATA,read,sha,emit,check,lock,exp,paused,route,channel
from phase4_reference_adapter import load_slot,SLOTS

ID = 'phase4_reference_sequence_v1'
OUT = DATA/ID
TRIALS = (exp.previous,exp)
PINS = ('5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7','ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d')
SOURCE = '984e9f0675345cc9f0eec3bd62dffba974bd214cf372cf27fc812a58e8f49c17'


def plan():
    group = HOME/evidence.ID
    files = [Path(__file__),Path(series.__file__),Path(series.original.__file__),
             Path(evidence.__file__),group/'scores.json',group/'summary.json',route.WORKER,
             Path(paused.__file__),Path(route.__file__)]
    check(sha(group/'summary.json')==SOURCE and read(group/'start.json')==evidence.plan()
          and sha(group/'scores.json')==read(group/'summary.json')['scores']
          and evidence.summarize(read(group/'scores.json'))['verified'],'unverified reader')
    for e,pin in zip(TRIALS,PINS,strict=True):
        root = HOME/e.ID
        r = read(root/'resume/summary.json')
        check(sha(root/'resume/summary.json')==pin and sha(root/'lock.json')==r['physical']
              and sha(root/'resume/scores.json')==r['scores'],'different optical history')
        files.extend([root/'resume/summary.json',root/'resume/scores.json',root/'lock.json'])
    return dict(id=ID,parents=list(PINS),slots=SLOTS,history=[e.ID for e in TRIALS],
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Replay every recorded V12 and V13 wide/narrow visit through the inner channel. '
               'Reset per trajectory and preserve the real initial commit, even on a new acceptance. '
               'Check both digests, every narrow verdict and every non-timing post-cut wide field. '
               'Require active ray changes at entry without losses, no sampling certificates on '
               'post-cut reads. No motion beyond a refusal or new physical credit.')


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {}
    with (route.development(),paused.development(),paused.distal.optical(),
          channel()[0]() as pipe,series.narrow.channel(*series.paired.host.parameters()) as observer):
        for e in TRIALS:
            check(sha(e.OUT/'lock.json')==sha(HOME/e.ID/'lock.json'),'different physical lock')
            files = read(e.OUT/'lock.json')
            with patch.object(e.sensor,'OUT',e.OUT),patch.dict(e.sensor.packet.VIEWS,e.camera.VIEWS):
                for slot in SLOTS:
                    check(sha(e.OUT/slot/'run.json')==files[slot+'/run.json'],'changed camera sequence')
                    visits = rows[e.ID+'/'+slot] = series.pixels(e,e.OUT/slot,files,pipe,observer)
                    for r in visits.values():
                        route.verify(r['wide'])
    check(plan()==info,'changed replay')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def core(row):
    return {k:v for k,v in row.items() if not k.endswith('_ms') and k not in ('post_bite_mm','sampling')}


def grade(key,visits):
    name,slot = key.split('/')
    _,_,d,_ = load_slot(name,slot)
    result = {}
    for t,row in visits.items():
        actual = d[t]
        check(all(actual[k]==row[k] for k in ('wide_hash','narrow_hash')),'unmatched exposure')
        w = row['wide']
        route.verify(w)
        check(w['reference']==(t=='pair') and w['action']==w['raw_action']==w['certificate']
              and w['attempt_at_pause']==1,'invalid initial result')
        result[t] = dict(wide=row['wide_hash'],narrow=row['narrow_hash'],old=actual['wide']['raw_action'],
            new=w['raw_action'],committed=actual.get('committed'),sampling=w.get('sampling'),
            same_narrow=actual['narrow']['result']==row['narrow']['result'],
            same_wide=core(w)==core(actual['wide']),ms=w['ready_to_reply_ms']+row['narrow']['ready_ms'])
    return result


def summarize(rows):
    check(list(rows)==[e.ID+'/'+n for e in TRIALS for n in SLOTS],'incomplete histories')
    counts = {}
    for e in TRIALS:
        prior = read(HOME/e.ID/'resume/scores.json')
        counts[e.ID] = dict(initial=0,old=0,gained=0,lost=0,posts=0,paired_200_ms=0)
        c = counts[e.ID]
        for n in SLOTS:
            visits = rows[e.ID+'/'+n]
            baseline = prior[n]['visits']
            check(list(visits)==list(baseline) and 'pair' in visits,'incomplete visits')
            for t,d in visits.items():
                check(d['same_narrow'] and len(d['wide'])==len(d['narrow'])==64 and d['ms']>0.
                      and d['old']==baseline[t]['wide'],'unmatched optics')
                c['paired_200_ms'] += int(d['ms']<=200.)
                if t!='pair':
                    check(d['sampling'] is None and d['same_wide'] and d['old']==d['new'],
                          'changed post-cut reading')
                    c['posts'] += 1
                    continue
                route.verify(dict(reference=True,raw_action=d['new'],sampling=d['sampling']))
                check(d['sampling']['changed']>0 and (d['committed'] or len(visits)==1)
                      and d['committed']==baseline[t]['accepted'],'invalid history')
                old,new = d['old']=='UNCUT',d['new']=='UNCUT'
                c['initial'] += int(new)
                c['old'] += int(old)
                c['gained'] += int(new and not old)
                c['lost'] += int(old and not new)
    return dict(counts=counts,passed=all(r['initial']==4 and not r['lost'] for r in counts.values()),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed observations')
    rows = {k:grade(k,v) for k,v in read(OUT/'predictions.json').items()}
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
