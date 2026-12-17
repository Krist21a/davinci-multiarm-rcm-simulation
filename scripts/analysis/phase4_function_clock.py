"""Two independent counters for the original first stroke. Never continue a sealed interruption."""
from pathlib import Path
import sys

import phase4_hold_recent as recent
from phase4_hold_recent import ROOT,HOME,DATA,sha,read,check,emit,source,review
import phase4_stationary_clock as clock
from phase4_first_open import stationary

ID = 'phase4_function_clock_v1'
OUT = DATA/ID
NAMES = source.NAMES+recent.NAMES
GROUPS = dict(source.COHORTS,**recent.COHORTS)
REF = 'eb8c1ee13a6096d33ae8e4795b52c9312ba50736754506249c29517e1d005628'
ROLES = ('binding','opening','arrival','second')


def registration():
    base = HOME/recent.ID
    check(sha(base/'summary.json')==REF and read(base/'start.json')==recent.registration()
          and read(base/'summary.json')==dict(recent.summarize(read(base/'scores.json')),
              scores=sha(base/'scores.json'),lock=sha(base/'lock.json')),'changed HOLD evidence')
    files = [Path(__file__),Path(clock.__file__),Path(clock.original.__file__),Path(recent.__file__),
             base/'summary.json',ROOT/'scripts/analysis/phase4_first_advance_audit.py']
    for group,pin in GROUPS.items():
        folder = HOME/group
        check(sha(folder/'audit/summary.json')==pin
              and read(folder/'audit/summary.json')['scores']==sha(folder/'audit/scores.json')
              and read(folder/'audit/summary.json')['physical']==sha(folder/'lock.json'),'unbound history')
        files.extend(folder/k for k in ('lock.json','audit/summary.json','audit/scores.json'))
    return dict(id=ID,parent=REF,names=NAMES,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Development only. All 52 previous histories, including interrupted sessions. '
                       'Reproduce the original open and advanced image decisions and precise-tip grades. '
                       'For the stationary functional observation require the same authenticated image, '
                       'support, sensor, shutter, time, jaw, joints, already computed geometric proposal '
                       'and independent optical and mechanical verification. Separately apply the original '
                       '200 ms clock. Compare both REVIEW excursions using the recorded paired verdict '
                       'and full wall time. No replacement, invented decisions, resumed movement, new '
                       'qualification or revised historical score. Count a closure only when it occurred.')


def work(log,key,score):
    tag,stage,field = ('open','opening','stamp') if key=='opening' else ('advanced','stroke','end')
    row,move = log[tag],log[stage]
    pose = move['after']['psm2']
    check(move['issued'] and log['pair']['committed'] and log['pair']['accepted']
          and score['stamp']==row['stamp'] and score['decision']==row['decision']
          and score['ms']==row['ms'] and score['parts_ns']==row['parts_ns']
          and score['reader_ms']==row['call']['ms'] and score['accepted'] is row['consumed']
          and (tag=='open' or (log['open']['consumed'] and log['open']['digest']!=row['digest'])),
          'changed open transaction')
    stationary(log['opening']['before'],log['opening']['after'])
    timing = clock.observation(row,tag,log['opening']['ticket'],log['pair']['sensor'],
                               pose['q'],pose['joints'],move[field],move['steps'],log[tag+'_guard'])
    check(score['accepted'] is timing['strict'] and timing['strict'] is
          clock.original.valid(score['decision'],score['ms']),'changed original interlock')
    accurate = bool(score['matched'] and score['coarse_mm'] is not None and 0.<=score['coarse_mm']<=.4
                    and score['tip_mm'] is not None and 0.<=score['tip_mm']<.05)
    checked = clock.assess(accurate and timing['functional'],score['ms'])
    check(checked['strict'] is score['passed'],'changed historical grade')
    return dict(checked,geometry=timing['functional'],precise=accurate,reader_ms=score['reader_ms'])


def one(name):
    group,slot = name.split('/')
    root = HOME/group
    path = DATA/name/'run.json'
    check(sha(path)==read(root/'lock.json')[slot+'/run.json'],'changed history')
    log = read(path)
    score = read(root/'audit/scores.json')[slot]
    check(log['slot']==slot and log['closures']==score['closures'] in (0,1),'wrong session')
    out = {}
    for key,tag in zip(ROLES,('pair','open','advanced','second'),strict=True):
        observed = score[key]
        check(bool(observed)==bool(log.get(tag)),'missing record')
        if not observed:
            out[key] = None
        elif tag in ('open','advanced'):
            out[key] = work(log,key,observed)
        else:
            check(observed['elapsed_ms']==log[tag]['elapsed_ms'] and observed['accepted']==log[tag]['accepted'],
                  'changed trip or verdict')
            good = observed['accepted'] and observed['matched'] and (key=='binding' or observed['passed'])
            out[key] = clock.assess(good,observed['elapsed_ms'])
    bite = score['bite']
    return dict(out,closures=score['closures'],verified_bite=bool(bite and bite['passed']))


def summarize(rows):
    check(list(rows)==NAMES and len(rows)==52,'changed roster')
    result = {}
    for name,row in rows.items():
        flags = [bool(row[k]) for k in ROLES]
        check(flags==sorted(flags,reverse=True) and flags[0] and row['closures']==int(flags[-1])
              and (not row['verified_bite'] or row['closures']==1),'changed sequence')
        for k in ROLES:
            a = row[k]
            if a is None:
                continue
            check(all(a[j]==v for j,v in clock.assess(a['functional'],a['ms']).items()),'bad paired clocks')
            if k in ('opening','arrival'):
                check(a['functional']==(a['precise'] and a['geometry'])
                      and 0.<a['reader_ms']<=a['ms'],'changed optical evidence')
    for k in ROLES:
        items = [r[k] for r in rows.values() if r[k]]
        result[k] = dict(n=len(items),missing=len(rows)-len(items),
                         functional=sum(a['functional'] for a in items),
                         timely=sum(a['timely_200_ms'] for a in items),strict=sum(a['strict'] for a in items),
                         only_late=[n for n,r in rows.items() if r[k] and r[k]['functional'] and not r[k]['strict']],
                         maximum_ms=max(a['ms'] for a in items))
    visits = [r[k] for r in rows.values() for k in ('binding','second') if r[k]]
    return dict(histories=len(rows),stages=result,excursions=len(visits),
                excursions_timely=sum(v['timely_200_ms'] for v in visits),
                verified_bites=sum(r['verified_bite'] for r in rows.values()),
                scope='first_bite_only',authority=False,qualification=False,new_families=0)


def run(write):
    plan = registration()
    if not write:
        print("validated",len(plan["names"]),flush=True)
        return
    if write:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',plan)
    rows = {name:one(name) for name in NAMES}
    result = summarize(rows)
    print(result['stages']['opening'],result['excursions'],result['excursions_timely'],flush=True)
    if write:
        check(plan==registration(),'changed inputs')
        emit(OUT/'scores.json',rows)
        emit(OUT/'summary.json',dict(result,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
        print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:] in (['--check'],['--audit']),'expected --check or --audit')
    run(sys.argv[1:]==['--audit'])
