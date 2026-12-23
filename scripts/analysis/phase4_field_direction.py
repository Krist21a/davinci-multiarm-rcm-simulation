"""Post-hoc orientation ablation. Freeze optical outputs before comparing material endpoints."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_temporal as parent
from phase4_field_temporal import trial,ROOT,HOME,DATA,SLOTS,read,sha,check,emit,lock,verified_file
import phase4_park_direction as axis
from phase4_park_direction import direction,path,control,MODES

ID = 'phase4_field_direction_v1'
OUT = DATA/ID
BASE = parent.OUT
GROUPS = ('before','native','window')
ORIGINAL = 'd5a99799ab30679058741633c9e79961101101e4ffc522acedf60806fa216455'


def plan(pin):
    source = read(BASE/'start.json')
    check(sha(BASE/'lock.json')==pin and lock(BASE)==read(BASE/'lock.json')
          and source==parent.plan(source['source']) and sha(BASE/'summary.json')==ORIGINAL,
          'unbound temporal study')
    scripts = (axis,direction,path,control,direction.adjustment.reference,path.stage.previous,parent)
    return dict(id=ID,source=pin,physical=source['physical'],baseline=ORIGINAL,
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in [Path(__file__),*(Path(m.__file__) for m in scripts)]},
        independent_trials=0,authority=False,qualification=False,
        design='Exploratory replay after the temporal study. No fitting, frame selection or extra '
        'proposal on refusals. Compare latest, two-frame consensus, and that pair plus the '
        'measured uncut orientation. Preserve the requested latest position, all original '
        'two-view gates and kinematic bounds. Require both optical views to accept the approach, '
        'then compare against both physical states. Use the same four unshifted pairs for '
        'regression. Keep window controls separate. No new trials or authorization.')


def observation(d,station,group,source,model,limits):
    if group=='before':
        keys = direction.chain.previous(2)[2:]
        rows = [d[k] for k in keys]
        frames = [d['landmarks'][k] for k in keys]
        base = path.approach(frames,rows,station,model,limits)
        v = d['third']
        check(v['accepted'] and v['verdict']['prefix']==5 and v['verdict']['status']=='BELOW_CERT'
              and v['verdict']['closures']==2 and base['steps']==353 and base['stamp']==v['stamp']
              and base['digests']==[v['work']['post_digest'],v['work']['digest']],
              'missing pre-maneuver evidence')
    else:
        view = source['views'][group]
        base = view['decision']['plan']
        rows = [x['row'] for x in view['items'].values()]
        frames = [x['capture'] for x in view['items'].values()]
        station = rows[-1] if rows else None
        if base:
            check(len(rows)==2 and all(parent.task.refusal(x) is None for x in view['items'].values())
                  and base==parent.task.propose(view['items'],dict(zip(parent.KEYS,rows,strict=True)),
                  d['third'],model,limits)['plan'],'different initial decision')
    return frames,rows,station,base


def proposals():
    files = read(trial.OUT/'lock.json')
    station = read(trial.OUT/'registration.json')['station']
    source = read(BASE/'predictions.json')['rows']
    model,limits = trial.first.reach.constants()[:2]
    rows = {}
    for n in SLOTS:
        d = read(verified_file(trial.OUT,n,files,'run.json'))
        ref = direction.adjustment.reference.reference(d['observations']['settled'],station)
        group = rows[n] = {}
        for key in GROUPS:
            frames,receipts,pose,base = observation(d,station,key,source[n],model,limits)
            results = {mode:axis.candidate(frames,receipts,pose,ref,model,limits,base,mode) for mode in MODES}
            group[key] = dict(digests=[r['digest'] for r in receipts],reference=ref['digest'],
                steps=[r['steps'] for r in receipts],start=None if base is None else base['start_q'],
                candidates=results)
    return rows


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'existing experiment')
    rows = proposals()
    check(cfg==plan(pin),'changed cohort')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def audit(rows):
    files = read(trial.OUT/'lock.json')
    model = trial.first.reach.constants()[0]
    previous = read(BASE/'scores.json')['reviews']
    reviews = {}
    for n,group in rows.items():
        review = reviews[n] = {}
        with np.load(verified_file(trial.OUT,n,files,'support.npz'),allow_pickle=False) as z:
            x,u,v = z['nodes'],z['u'],z['v']
        for key,seq in group.items():
            outcomes = review[key] = {}
            for mode,c in seq['candidates'].items():
                snapshots = outcomes[mode] = []
                if not c['eligible']:
                    continue
                q = np.asarray(seq['start'])
                for i,t in enumerate(seq['steps']):
                    test = parent.certify(c,q,model,x[t-1,5,11:13].mean(0),u,v)
                    if key!='before':
                        old = previous[n]['shots'][parent.KEYS[i]][key]
                        check(previous[n]['verified'] and old['framing']['confirmed']
                              and (mode!='latest' or test==old['common']),'changed original evaluation')
                    snapshots.append(test)
    return reviews


def summarize(rows,reviews):
    check(list(rows)==list(reviews)==list(SLOTS),'missing trial')
    results = {}
    for group in GROUPS:
        stats = results[group] = {}
        for mode in MODES:
            verified,proposed,rejected = [],[],{}
            for n,seq in rows.items():
                check(list(seq)==list(reviews[n])==list(GROUPS),'missing group')
                item = seq[group]
                c = item['candidates'][mode]
                tests = reviews[n][group][mode]
                check(list(item['candidates'])==list(reviews[n][group])==list(MODES),'lost comparator')
                if not c['eligible']:
                    check(not tests and 'goal' not in c and 'reason' in c,'invalid rejection')
                    rejected[n] = c['reason']
                    continue
                base = item['candidates']['latest']
                check(base['eligible'] and c['target']==base['target'] and len(tests)==len(item['steps'])==2
                      and item['steps'][0]+1==item['steps'][1] and len(item['digests'])==2
                      and len(set(item['digests']+[item['reference']]))==3 and len(item['start'])==len(c['goal'])==6
                      and 0.<c['travel_mm']<13. and c['min_clearance_mm']>=.40
                      and 0.<=c['angles']['spread_deg']<=2.,'unbound or changed target')
                if mode=='anchored':
                    check(max(c['angles']['raw_deg'])<=2. and c['angles']['drift_deg']<=2.,'stale axes')
                proposed.append(n)
                if all([parent.check_path(s,True) for s in tests]):
                    verified.append(n)
            original = stats.get('latest',{}).get('verified',verified)
            stats[mode] = dict(proposed=proposed,verified=verified,rejected=rejected,
                gained=[n for n in verified if n not in original],lost=[n for n in original if n not in verified],
                false_plan=[n for n in proposed if n not in verified])
    return dict(results=results,slots=len(SLOTS),authority=False,qualification=False,active_recovery=0,
                independent_trials=0,complete_cuts=0)


def score(pin):
    def verify():
        s = read(OUT/'start.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
              and s==plan(s['source']) and not (OUT/'scores.json').exists()
              and sha(BASE/'scores.json')==read(BASE/'summary.json')['scores']
              and read(BASE/'summary.json')['lock']==s['source'],'changed predictions')
    verify()
    rows = read(OUT/'predictions.json')['rows']
    check(rows==proposals(),'unreproducible proposals')
    reviews = audit(rows)
    report = summarize(rows,reviews)
    verify()
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),parent=ORIGINAL))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
