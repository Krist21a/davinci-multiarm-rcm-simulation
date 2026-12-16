"""Retrospective comparison on the exact new first-shot packets. No simulator or motion."""
from pathlib import Path

import phase4_resident_reference as diagnostic
import phase4_reference_rounding as original
import run_phase4_canonical_review as fresh
from phase4_resident_reference import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,sensor,WINDOW

ID = 'phase4_canonical_transfer_v1'
OUT = DATA/ID
BASE = HOME/fresh.ID
PIN = '85d65c75a57166b21620b45a4582c62cbdb16fac32a6360400e03c5856677d99'


def registration():
    files = [Path(__file__),Path(fresh.__file__),Path(diagnostic.__file__),Path(original.__file__),
             original.WORKER,fresh.candidate.WORKER,fresh.SPEC,fresh.REPLAY/'start.json']
    paper = read(BASE/'audit/summary.json')
    check(sha(BASE/'audit/summary.json')==PIN and sha(BASE/'lock.json')==paper['physical']
          and sha(BASE/'audit/scores.json')==paper['scores'] and sha(BASE/'audit/lock.json')==paper['lock']
          and sha(BASE/'registration.json')==read(BASE/'lock.json')['registration.json']
          and read(BASE/'registration.json')['binding']==read(fresh.SPEC)
          and sha(fresh.REPLAY/'summary.json')==read(fresh.SPEC)['calibration_report']
          and sha(fresh.REPLAY/'start.json')==read(fresh.REPLAY/'lock.json')['start'],'unbound study')
    sources = read(fresh.REPLAY/'start.json')['sources']
    for key in ('lock','registration','audit/summary','audit/scores','audit/lock'):
        f = BASE/(key+'.json')
        check(sha(f)==sha(fresh.OUT/(key+'.json')),
              'different source')
        files.append(f)
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed archive')
    return dict(id=ID,sources=sources,simulation=PIN,slots=SLOTS,anchors=read(fresh.REPLAY/'start.json')['anchors'],
                design='On the four independently scored native reference packets run the unmodified wide '
                       'geometry exactly once each. Measure native acceptance, nominal anchor shifts and '
                       'observed live wide responses on identical inputs. Report the result regardless of '
                       'outcome. Never infer a fix if the unmodified wide reader already accepts. No '
                       'alternative output to the controller, qualification or new motion.')


def measure():
    spec = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    native = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,original.WORKER) as ask:
        for i in (0,2):
            pair = SLOTS[i:i+2]
            frames = [original.pixels(fresh,name)[0] for name in pair]
            native.update(zip(pair,ask(WINDOW.FOCAL,frames),strict=True))
    check(spec==registration(),'changed protocol')
    emit(OUT/'observations.json',native)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),observations=sha(OUT/'observations.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(spec,rows,live):
    check(list(rows)==list(live)==SLOTS and spec['slots']==SLOTS,'missing or reordered observation')
    table = {}
    for name,row in rows.items():
        x,y = row['offset']
        shift = [x-1,y] in spec['anchors']
        result = original.describe(row)
        measured = live[name]
        check(measured['action'] in ('UNCUT','UNKNOWN') and measured['matched'],'invalid native replay')
        now = measured['action']=='UNCUT'
        if not shift:
            check(now==row['accepted'] and row['reason']==measured['reason'],'unexplained difference')
        table[name] = dict(native=row['offset'],adjusted=[x-int(shift),y],shift=shift,
                           uncorrected=row['accepted'],corrected=now,failed=result['failed'],
                           reason=row['reason'],actual=measured)
    return table


def summary(table):
    rows = list(table.values())
    return dict(count=len(rows),changed=sum(r['shift'] for r in rows),
                uncorrected=sum(r['uncorrected'] for r in rows),corrected=sum(r['corrected'] for r in rows),
                recovered=sum(not r['uncorrected'] and r['corrected'] for r in rows),
                lost=sum(r['uncorrected'] and not r['corrected'] for r in rows),
                authority=False,qualification=False,new_families=0)


def score(pin):
    spec = registration()
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==spec and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),observations=sha(OUT/'observations.json')),'unsealed observations')
    live = {}
    audit = read(BASE/'audit/scores.json')
    for name in SLOTS:
        seed,pair,_ = diagnostic.load(fresh,name)
        live[name] = dict(seed=seed,digest=pair['wide_hash'],action=pair['wide']['action'],
                          reason=pair['wide']['reason'],matched=audit[name]['binding']['matched'])
    table = compare(spec,read(OUT/'observations.json'),live)
    emit(OUT/'scores.json',table)
    report = dict(summary(table),scores=sha(OUT/'scores.json'),lock=pin)
    emit(OUT/'summary.json',report)
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        score(args.score)
    else:
        measure()
