"""Serialize a complete B replication and two independent replays, preserving all first attempts."""
import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import phase4_return_memory_audit as study
from phase4_return_memory_audit import DATA,OUT,PAIRED,SLOTS,run,review,sha,check,read,emit,lock

ID = 'phase4_return_isolated_v1'
ROOT = DATA/ID
A,B = PAIRED
ACQUIRE = run.worker


class Folders:
    """Route only these two series. Leave every pre-existing input and protocol in place."""
    def __truediv__(self,key):
        routed = key in (A,B,A+'_stage',B+'_stage',B+'_install')
        return (ROOT if routed else DATA)/key

    def __fspath__(self):
        return str(ROOT)


def first_attempt(name):
    run.select(name)
    p = DATA/name
    files = read(p/'lock.json')
    check(read(p/'registration.json')==run.registration() and files==run.seal(),'changed initial run')
    cases = {}
    for n,state in read(p/'outcomes.json').items():
        d = read(p/n/'run.json')
        times = {}
        for k in ('pair','second','third'):
            if k in d:
                v = d[k]
                wide = v['wide']
                times[k] = {a:wide[a] for a in ('action','raw_action','certificate','observer_wall_ms')}
                times[k].update(accepted=v['accepted'],wide=v['wide_hash'],narrow=v['narrow_hash'])
        cases[n] = dict(outcome=state,closures=d['closures'],readings=times,
                        error=read(p/n/'result.json').get('error'))
    check(list(cases)==list(SLOTS),'missing original attempt')
    return dict(cases=cases,physical=sha(p/'lock.json'),registration=sha(p/'registration.json'),
                outcomes=sha(p/'outcomes.json'))


def plan():
    check(sha(OUT/'lock.json')=='38a7942fc30c2c2d509af87be3f6cde40d5881ce83e6148398e3b4cc1dcd41c7'
          and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==study.plan(),
          'changed historical comparison')
    p = DATA/A
    early = {k:sha(p/k) for k in ('audit/lock.json','continuation/lock.json','chain/start.json')}
    check(all(read(p/k/'lock.json')==lock(p/k) for k in ('audit','continuation'))
          and not (p/'chain/lock.json').exists(),'changed interrupted review')
    first = {k:first_attempt(k) for k in PAIRED}
    v = first[B]['cases'][SLOTS[0]]['readings']['second']
    check(v['action']=='timeout' and v['raw_action']==v['certificate']=='BELOW_CERT'
          and v['observer_wall_ms']>200. and not v['accepted'],'missing timed refusal')
    return dict(id=ID,script=sha(Path(__file__)),protocol=run.PIN,original=first,partial_replay=early,
        history=sha(OUT/'lock.json'),authority=False,qualification=False,
        reason='First B stopped at a timed READ during A replay. A replay stopped at initial '
               'commit verification. Cause of that replay failure is unknown. Keep both attempts.',
        plan='Verify a byte-identical copy of all sealed A inputs. Repeat all four B slots exactly '
             'once in order in isolation, including those that already finished. No replacement '
             'of individual slots. No optical inference job concurrent with simulator. Replay A '
             'and repeated B separately in new folders. Use the frozen historical comparison, '
             'same calibration exclusions, matched clocks and acceptance criteria. Report both '
             'attempts and any repeated observations. Never count retries as independent trials.')


def prepare():
    cfg = plan()
    ROOT.mkdir(exist_ok=False)
    emit(ROOT/'start.json',cfg)
    src,dest = DATA/A,ROOT/A
    files = read(src/'lock.json')
    for key in [*files,'lock.json']:
        path = (src/key).resolve()
        check(path.is_relative_to(src) and key==path.relative_to(src).as_posix(),'invalid archive member')
        target = dest/key
        target.parent.mkdir(exist_ok=True,parents=True)
        with path.open('rb') as f,target.open('xb') as g:
            shutil.copyfileobj(f,g)
        check(sha(target)==(files[key] if key in files else cfg['original'][A]['physical']),'copy failed')
    with patch.object(run,'DATA',Folders()):
        run.select(A)
        check(run.seal()==files and read(run.OUT/'registration.json')==run.registration(),'copy mismatch')
    print('seal',sha(ROOT/'start.json'),flush=True)


def worker(name,port,jobs):
    check(name==B,'A is replay only')
    with patch.object(run,'DATA',Folders()):
        return ACQUIRE(name,port,jobs)


def collect(pin,proof):
    stage = ROOT/(B+'_stage')
    args = run.pilot.parser().parse_args(['--out',str(ROOT/B),'--stage-dir',str(stage),'--workers','1'])
    args.collect,args.check,args.score,args.predict = proof,not proof,None,None
    with (patch.object(run,'DATA',Folders()),patch.object(run.RESIDENT,'DATA',ROOT),
          patch.object(run,'worker',worker)):
        run.run(args)
    check(sha(ROOT/'start.json')==pin,'changed replication plan')


def verify(pin):
    cfg = read(ROOT/'start.json')
    check(sha(ROOT/'start.json')==pin and cfg['script']==sha(Path(__file__))
          and cfg['protocol']==sha(run.SPEC)==run.PIN and sha(OUT/'lock.json')==cfg['history']
          and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==study.plan()
          and all(sha(DATA/A/k)==v for k,v in cfg['partial_replay'].items()),'invalid replication')
    for name in PAIRED:
        original = cfg['original'][name]
        check(all(sha(DATA/name/(k+'.json'))==original[label] for k,label in
                  (('lock','physical'),('registration','registration'),('outcomes','outcomes'))),
              'different initial attempt')
        if (ROOT/name/'lock.json').exists():
            check(sha(ROOT/name/'registration.json')==sha(DATA/name/'registration.json'),
                  'different acquisition settings')
    check(sha(ROOT/A/'lock.json')==sha(DATA/A/'lock.json'),'different A source')


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--check',metavar='PLAN')
    g.add_argument('--collect',nargs=2,metavar=('PLAN','INSTALL'))
    g.add_argument('--predict',nargs=3,metavar=('PLAN','GROUP','RAW'))
    g.add_argument('--paired',nargs=3,metavar=('PLAN','A','B'))
    g.add_argument('--score',nargs=3,metavar=('PLAN','GROUP','VISUAL'))
    args = p.parse_args()
    if args.prepare:
        return prepare()
    pin = args.check or (args.collect or args.predict or args.paired or args.score)[0]
    verify(pin)
    if args.check or args.collect:
        return collect(pin,args.collect[1] if args.collect else None)
    with patch.object(run,'DATA',Folders()),patch.object(study,'DATA',Folders()):
        check(all(not (DATA/k/'field/scores.json').exists() for k in PAIRED),'existing original grade')
        if args.paired:
            study.predict([sha(OUT/'lock.json'),*args.paired[1:]])
            return
        _,name,source = args.predict or args.score
        check(name in PAIRED and (ROOT/B/'lock.json').exists(),'not ready for replay')
        if args.score:
            f = OUT/'paired'
            check(read(f/'lock.json')==lock(f) and read(f/'start.json')==study.fresh(
                  [sha(OUT/'lock.json'),*[sha(ROOT/k/'field/lock.json') for k in PAIRED]]),
                  'unsealed paired estimates')
        review.review(name,source if args.predict else None,source if args.score else None)


if __name__=='__main__':
    main()
