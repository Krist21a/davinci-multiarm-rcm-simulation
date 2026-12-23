"""Pre-registered transfer of the late paired entrance estimator after changed left retraction."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_tooth_views_audit as capture
from phase4_tooth_views_audit import HOME,DATA,ROOT,SLOTS,trial,study,read,sha,check,emit
import phase4_entrance_delay as prior
from phase4_entrance_delay import cut,entrance,source,METHODS,SAMPLES,EXPECTED,lock
from phase4_entrance_balance_audit import planner

ID = 'phase4_tooth_entrance_v1'
OUT = DATA/ID
PIN = 'c3660781df67096d52b55fe88c5fc0be132832297ea742461eabc3100a27c22d'


def plan():
    p = HOME/prior.ID
    ctrl = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(prior.OUT/'summary.json')
          and ctrl['scores']==sha(p/'scores.json')==sha(prior.OUT/'scores.json')
          and read(p/'start.json')==prior.plan(prior.PIN) and
          sha(trial.SPEC)==trial.PIN and sha(HOME/study.ID/'summary.json')==read(trial.SPEC)['response'],
          'unverified parent protocols')
    paths = [Path(__file__),trial.SPEC,*(Path(m.__file__) for m in (trial,capture,prior,entrance,planner,
             entrance.eye,cut,source,capture.physics,capture.optics,planner.path,planner.adjustment))]
    return dict(id=ID,baseline=PIN,acquisition=trial.PIN,source=trial.ID,methods=list(METHODS),pair=[515,516],
                cases=read(HOME/study.ID/'start.json')['cases'],ticks=list(SAMPLES),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Transfer the unchanged final parked pair observer to all four new P1 acquisitions. '
                'Prior to inspecting outcomes fix observations 515 and 516, original absolute and one '
                'pixel minimum displacement plans. No substitution of earlier images. Preserve any '
                'geometry or visibility refusal and count missing trials. Freeze the plans before '
                'reading new physical scores. Separately require the existing two observations at '
                'each of the three support checks. Reproduce each available 516-step history before '
                'extending a stationary support and evaluating only the closure at step 566 through '
                '619. Compare exact edge sets, old and new joint outcomes, and outcomes with all '
                'support observations. No simulated approach motion, no new safety clearance or cut.')


def register():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    print('seal',sha(OUT/'start.json'),flush=True)


def optical():
    p = trial.REPORT
    cfg = read(p/'start.json')
    check(read(p/'lock.json')==lock(p) and cfg==capture.plan(cfg['physical']),'unverified new images')
    return sha(p/'lock.json')


def propose(n,record,station,model,limits):
    views = record['observed']
    if not views:
        return dict(visible=None,proposal=None,normal=[])
    check(len(views)==3,'partial support checks')
    pair = views[-1]
    ids = pair['geometry']['images']
    proof = dict(digests=ids,authority=False,poses={})
    with (patch.object(entrance,'trial',trial),
          patch.dict(entrance.replay.old.host.packet.VIEWS,work=entrance.replay.old.window.VIEW)):
        view = entrance.measure(n,None,'late',record,proof,station,model)
    placement = planner.propose(pair,view['images'],station,model,limits)
    return dict(visible=view,proposal=placement,normal=[p['normal'] for p in views])


def predict(pin):
    cfg = plan()
    p = trial.REPORT
    check(pin==sha(OUT/'start.json') and read(OUT/'start.json')==cfg and
          not (OUT/'predictions.json').exists() and not (p/'scores.json').exists(),'invalid order')
    current = optical()
    raw = read(p/'predictions.json')
    station = read(trial.OUT/'registration.json')['station']
    model,limits = source.run.first.reach.constants()[:2]
    rows = {n:propose(n,raw[n],station,model,limits) for n in SLOTS}
    check(cfg==plan() and current==optical() and not (p/'scores.json').exists(),'changed paired inputs')
    emit(OUT/'predictions.json',dict(optical=current,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def poses(pred,images):
    result = {}
    for n,r in pred.items():
        p = r['proposal']
        check(images[n]['verified'],'unverified trajectory')
        v = images[n]['observation']['observed']
        check(p is not None and r['normal']==[x['normal'] for x in v] and p['normal']==v[-1]['normal']
              and p['ids']==v[-1]['geometry']['images']==[x['digest'] for x in r['visible']['images']]
              and not p['authority'] and r['visible']['ticks']==[515,516],'stale observations')
        result[n] = dict(late=dict(ids=p['ids'],normal=p['normal'],
                         poses={m:p['plans'].get(m,{}).get('end_q') for m in METHODS}))
    return result


def summarize(rows,pred,images,base):
    check(list(rows)==list(pred)==list(images)==list(base)==list(SLOTS),'incomplete transfer')
    frozen = poses(pred,images)
    stats = {}
    with patch.dict(cut.WINDOWS,recovered=SAMPLES):
        for m in METHODS:
            a = stats[m] = dict(tested=0,refused=0,exact=0,extra=0,missing=0,before=0,after=0,
                                alarms=0,joint=0,won=0,lost=0,with_late=0,with_all=0)
            for n,r in rows.items():
                profile = r['profiles']['late'][m]
                control = base[n]['profiles']['late'][m]
                prev = control is not None and control['grade']['joint']
                check(r['input']==frozen[n] and r['origin']==base[n]['origin']
                      and (profile is None)==(frozen[n]['late']['poses'][m] is None),'substituted motion')
                if profile is None:
                    a['refused'] += 1
                    a['lost'] += int(prev)
                    continue
                raw,status = profile['raw'],profile['grade']
                check(cut.criterion('recovered',m,raw)==status and all(
                    all(abs(raw['frames'][t][side]['mm']-span['mm'])<1.e-6 and
                        raw['frames'][t][side]['action']==span['action'] for side,span in v.items())
                    for t,v in images[n]['spans'].items()),'unmatched replay')
                a['tested'] += 1
                for k,yes in status.items():
                    a[k] += int(yes)
                a['extra'] += int(any(edge not in EXPECTED for edge in raw['dead']))
                a['missing'] += int(any(edge not in raw['dead'] for edge in EXPECTED))
                a['alarms'] += int(bool(raw['alarms']))
                a['won'] += int(status['joint'] and not prev)
                a['lost'] += int(prev and not status['joint'])
                a['with_late'] += int(status['joint'] and pred[n]['normal'][-1])
                a['with_all'] += int(status['joint'] and all(pred[n]['normal']))
    return dict(results=stats,cases=len(rows),origins=len({r['origin'] for r in rows.values()}),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    pred = read(OUT/'predictions.json')
    def verify():
        p = HOME/trial.ID/'audit'
        s = read(p/'summary.json')
        check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
              and pred['optical']==optical()==s['lock'] and sha(p/'summary.json')==sha(trial.REPORT/'summary.json')
              and sha(p/'scores.json')==s['scores']==sha(trial.REPORT/'scores.json') and s['verified']==4
              and not (OUT/'scores.json').exists(),'unverified or repeated transfer')
        return sha(p/'summary.json')
    witness = verify()
    base = read(HOME/prior.ID/'scores.json')
    images = read(HOME/trial.ID/'audit/scores.json')
    blades = poses(pred['rows'],images)
    with patch.multiple(prior,trial=trial,PAIRS=('late',)):
        rows = prior.simulate(cfg,blades,base)
    result = summarize(rows,pred['rows'],images,base)
    check(witness==verify() and cfg==plan(),'changed witnesses')
    emit(OUT/'scores.json',dict(forecast=pred,rows=rows))
    emit(OUT/'summary.json',dict(result,witness=witness,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        register()
    else:
        check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply registration or forecast seal')
        (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
