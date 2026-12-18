"""Verify actual worker selection and compare its exact calibrated replies on every sealed pair."""
from pathlib import Path
from unittest.mock import patch

import phase4_flow_depth_score as previous
from phase4_flow_depth import ROOT,HOME,DATA,SLOTS,KEYS,sha,check,read,emit,lock,base,source,frame,io,CHOICE,SHAPE
import phase4_calibrated_wall as optical
import run_phase4_support_resume_v2 as second

ID = 'phase4_combined_reader_v1'
OUT = DATA/ID
PIN = 'e3d82d83edeb851dd667cfa050743f7666028b499c600aa3eede233c51d5c8cd'
study = previous.study


def plan():
    p = HOME/study.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and sha(p/'scores.json')==s['scores']
          and sha(p/'lock.json')==s['lock']==previous.VISION and sha(p/'start.json')==read(p/'lock.json')['start']
          and read(p/'start.json')==study.plan() and s==dict(previous.summarize(read(p/'scores.json')),
              scores=s['scores'],lock=s['lock']) and not s['eligible'],'changed flow diagnosis')
    files = [Path(__file__),Path(study.__file__),Path(previous.__file__),Path(optical.__file__),
             Path(optical.wall.__file__),optical.WORKER,optical.wall.WORKER,optical.CALIBRATED,
             Path(second.__file__),Path(second.route.__file__),Path(second.bridge.__file__)]
    return dict(id=ID,study=PIN,worker=optical.PIN,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use the actual patched instrument entry point and camera alignment. Every one of the '
               '343 measurements must exactly equal the sealed zero-motion corrected result, including '
               'all missing and vetoed pairs. Verify the worker digest, both source-field corrections '
               'and the wall sample path. No depth filter, altered gate, synthetic rescue or motion.')


def summarize(rows):
    check(list(rows)==KEYS,'incomplete integration')
    observed = [x for d in rows.values() for x in d.values()]
    pairs = sum(x['corrected_pairs'] for x in observed)
    check(len(observed)==343 and pairs==323 and all(x['equal'] and x['program']==optical.PIN
          and x['corrected_pairs']==int(tag!='arrival') for d in rows.values() for tag,x in d.items()),
          'different calibrated reads')
    return dict(episodes=len(rows),total=len(observed),corrected_pairs=pairs,
                wall_candidates=sum(x['wall_candidates'] for x in observed),exact=True,
                authority=False,qualification=False)


def compare():
    spec = plan()
    check(not OUT.exists() and read(HOME/study.ID/'lock.json')==lock(study.OUT),'changed source packets')
    expected = read(study.OUT/'predictions.json')
    rows = {}
    with (second.bridge.optics(),second.route.development(),optical.development(),
          patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),
          optical.hold.warm(source.sensor.ADAPTER.v.optical.PY,optical.hold.WORKER) as ask):
        check(isinstance(ask,optical.wall.Optical),'missing terminal path')
        for key in KEYS:
            p,files,d = base.history(key)
            series = previous.timed(d)
            target = expected[key]['records']
            check(list(series)==list(target),'different history')
            samples = rows[key] = {}
            for tag,(_,event,f) in series.items():
                now = frame(p,files,tag,f)
                if tag=='arrival':
                    ref = now
                ids = [source.sensor.optics.fingerprint(x) for x in (ref,now)]
                check(ids==event['ids']==target[tag]['ids'],'wrong optical input')
                result = ask(CHOICE,(ref,now))
                receipt = result.pop('flow_receipt')
                check(result==target[tag]['calibrated'],'different calibrated result '+key+'/'+tag)
                samples[tag] = dict(receipt,equal=True,ids=ids)
            print(key,len(samples),flush=True)
    result = summarize(rows)
    check(spec==plan() and read(HOME/study.ID/'lock.json')==lock(study.OUT),'changed sources')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    compare()
