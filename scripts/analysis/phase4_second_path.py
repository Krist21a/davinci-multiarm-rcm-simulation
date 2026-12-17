"""Preflight closed travel on all old post-bite pairs. No motion or timing credit."""
from collections import Counter
from pathlib import Path
import sys

import phase4_second_edge as prior
from phase4_second_edge import previous as images
from phase4_second_edge import HOME,ROOT,DATA,read,sha,check,emit,NAMES,MISSING,TAGS
import phase4_second_approach as control
import phase4_optical_reach_replay as reach

ID = 'phase4_second_path_v1'
OUT = DATA/ID
BASE = HOME/prior.ID
PIN = '52739df74730ba025441c9a38a667b24f5b8a2c22ca8fe0770a2c41f7ac230c7'


def registration():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==prior.registration()
          and read(BASE/'summary.json')==dict(prior.summarize(read(BASE/'scores.json')),
              scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json'))
          and sha(images.OUT/'predictions.json')==read(HOME/images.ID/'lock.json')['predictions'],
          'changed visual evidence')
    files = [BASE/'summary.json',HOME/images.ID/'scores.json',HOME/images.ID/'lock.json',
             Path(__file__),Path(control.__file__),Path(reach.__file__),Path(prior.__file__),
             Path(control.stage.__file__),Path(control.stage.previous.__file__),reach.CAL,reach.DESIGN]
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Closed approach preflight on all 52 known histories including 6 interruptions. '
                       'Reproduce both original optical calls. Require matching identities, unchanged '
                       'joints, a measured three-row prefix, agreement at 0.05 mm, encoder discrepancy '
                       'at most 0.40 mm and axes within two degrees. Use bisector IK at one millimetre '
                       'before the measured lip. Keep original shaft limits, at least 0.40 mm clearance '
                       'for the whole interpolation, no opening or advance. Count prior paired review, '
                       'support and first-stroke gates separately. No authority, action or performance claim.')


def one(name,events,baseline,model,limits):
    check(list(events)==([] if name in MISSING else list(TAGS)),'missing or added image')
    if not events:
        return None
    group,slot = name.split('/')
    folder = HOME/group
    path = DATA/name/'run.json'
    check(sha(path)==read(folder/'lock.json')[slot+'/run.json'],'unbound event')
    log = read(path)
    station = read(folder/'registration.json')['station']
    views = [events[k] for k in TAGS]
    rows = [log[k] for k in TAGS]
    before = all(baseline[k] for k in ('support','reviewed','first'))
    try:
        result = control.plan(views,rows,station,model,limits)
        return dict(before=before,plan=result,reason=None)
    except ValueError as exc:
        return dict(before=before,plan=None,reason=str(exc))


def summarize(records):
    check(list(records)==NAMES and [k for k,v in records.items() if not v]==list(MISSING),'wrong roster')
    items = [v for v in records.values() if v]
    plans = [v['plan'] for v in items if v['plan']]
    check(all(p['min_clearance_mm']>=.40 and p['repeat_mm']<=.05 and p['encoder_mm']<=.40
              and p['geometry']['ok'] and p['geometry']['alignment']['admissible']
              and len(set(p['digests']))==2 for p in plans),'invalid closed pose')
    return dict(histories=len(records),interrupted=len(MISSING),pairs=len(items),paths=len(plans),
                corroborated=sum(bool(v['before'] and v['plan']) for v in items),
                stops=dict(Counter(v['reason'] for v in items if not v['plan'])),
                minimum_mm=min((p['min_clearance_mm'] for p in plans),default=None),
                authority=False,qualification=False,new_families=0)


def run():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = reach.constants()
    records = read(images.OUT/'predictions.json')
    old = read(HOME/images.ID/'scores.json')
    rows = {n:one(n,records[n],old[n],model,limits) for n in NAMES}
    result = summarize(rows)
    check(plan==registration(),'changed method')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:]==['--audit'],'expected --audit')
    run()
