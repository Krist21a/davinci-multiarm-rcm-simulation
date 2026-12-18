"""Verify the effective integrated wide reader and per-exposure sampling certificates."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_reference_adapter as control
import phase4_reference_route_live as route
import phase4_chain_distal_replay as replay
import run_phase4_visual_resume_v13 as exp
from phase4_reference_adapter import (ROOT,HOME,DATA,read,sha,check,emit,lock,host,trial,
                                      NEW,KEYS,observations)
from phase4_reference_route_live import WORKER,paused

ID = 'phase4_reference_route_v1'
OUT = DATA/ID
BASE = HOME/control.ID
PIN = 'd6ff43c85142d8d4187236ff012c19b5630a9fe0e80a96536ee094ef53afae43'


def channel():
    optical = exp.parent.channel()
    return optical,optical.__wrapped__.__globals__['W']


def paths():
    # Exercise the inner selection made when each optical pipe actually opens.
    choices = {}
    for label,worker in [('v13',paused.WORKER),('combined',WORKER)]:
        calls = []
        with patch.object(exp.parent.candidate,'WORKER',control.WORKER),patch.object(paused,'WORKER',worker):
            with paused.development(),paused.distal.optical():
                calls.append(channel()[1])
            def at_open(*args):
                calls.append(channel()[1])
            with paused.development(),patch.object(replay.prior,'predict',at_open):
                replay.predict(exp,'dry')
        check(calls==[worker,worker],'live/replay reader mismatch')
        choices[label] = [p.name for p in calls]
    return choices


def plan():
    files = [Path(__file__),WORKER,Path(route.__file__),Path(paused.__file__),paused.WORKER,
             Path(control.__file__),Path(replay.__file__),exp.SPEC,Path(exp.__file__),
             BASE/'summary.json',BASE/'scores.json']
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==control.plan()
          and read(BASE/'summary.json')['scores']==sha(BASE/'scores.json'),'different benchmark')
    return dict(id=ID,parent=PIN,paths=paths(),keys=KEYS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Reproduce the V13 outer worker substitution and inspect final process selection '
               'inside both the live and independent distal review path. Bind sampling at the '
               'innermost paused wide channel. Re-read all 259 archived challenges from the isolated '
               'reader study on that full route. Require identical raw outcomes, 92 intact, no false '
               'intact on 167 known cuts, no missing or duplicate reference evaluations on intact '
               'calls and a directly observed nonzero sampling count. Verify altered sample counts '
               'against the independent interpolation trace on recent frames. No motion or Q credit.')


def predict():
    initial = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',initial)
    rows = {}
    with route.development(),paused.development(),paused.distal.optical(),channel()[0]() as pipe:
        for key in KEYS:
            item = rows[key] = {}
            for tag,frame,pixels in observations(key):
                check(pipe.request(dict(reset=True))==dict(reset=True),'stale session')
                R,t = trial.sensor.validate_camera(frame)
                h = host.optics.fingerprint(pixels)
                start = perf_counter_ns()
                out = host.wide_read(pipe,pixels,(0,4),True,dict(R=R,t=t))
                route.verify(out)
                check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),
                      'token not discarded')
                item[tag] = dict(report=out,ms=(perf_counter_ns()-start)*1.e-6,digest=h)
    check(initial==plan(),'source changes')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,items,history):
    data = control.grade(key,items,history)
    for k,d in data.items():
        r = items[k]['report']
        route.verify(r)
        d['sampling'] = r['sampling']
    return data


def summarize(rows):
    stats = control.summarize(rows)
    previous = read(BASE/'scores.json')
    recent = read(NEW/'scores.json')
    changed = 0
    for key,items in rows.items():
        check(list(items)==list(previous[key]),'incomplete series')
        for tag,d in items.items():
            check(all(d[k]==previous[key][tag][k] for k in ('raw','digest','reason')),'different response')
            evidence = d['sampling']
            route.verify(dict(reference=True,raw_action=d['raw'],sampling=evidence))
            if key in recent:
                check(evidence['changed']==recent[key][tag]['tests']['axis']['changed'],
                      'different measured sample count')
            if tag=='pair':
                changed += int(evidence['changed']>0)
    return dict(stats,changed=changed,verified=stats['passed'] and changed==92,paths=paths())


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed reads')
    history = read(NEW/'scores.json')
    rows = {k:grade(k,v,history) for k,v in read(OUT/'predictions.json').items()}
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
