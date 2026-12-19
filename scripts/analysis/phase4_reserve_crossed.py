"""Cross native perturbations with independently recorded nominal cuts on matched deeper grasps."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_reserve_transfer as transfer
from phase4_reserve_transfer import (HOME,ROOT,DATA,sha,read,emit,check,lock,lab,material,run,source,
    MODES,EXPECTED,ORIGIN,earlier)

ID = 'phase4_reserve_crossed_v1'
OUT = DATA/ID
PIN = '4dbfc828452522cefe064f359e59adebd7f00fa25fc105568b55603827ae4f3b'
GROUPS = {'phase4_split_recovery_v1':'68c0a8acfdf1b66763aacb0cc12046125705d93bbe7d6b8d58367b6daa4912d8',
          'phase4_relax_exchange_v1':'9739d67e4c428486544e7a755965760a065cba7f706bf6364532c0476f3c23ea'}
TIMES = (370,371,386,387,390,405,457,458)
DELAY = 129
GATES = (483,484,499,500,515,516,519,534,586,587)


def evidence(g,n,k):
    return source.dual.evidence(DATA/g/n,read(HOME/g/'lock.json'),k)


def plan():
    p = transfer.OUT
    report = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/transfer.ID/'summary.json')
          and report['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and report['scores']==sha(p/'scores.json') and read(p/'start.json')==transfer.plan()
          and report['modes']['reference']['joint']==4 and not report['modes']['full']['contacts'],
          'changed shallower controls')
    cases = {}
    for g,pin in GROUPS.items():
        q = HOME/g
        s = read(q/'recovery/summary.json')
        check(sha(q/'recovery/summary.json')==pin==sha(DATA/g/'recovery/summary.json')
              and sha(q/'recovery/scores.json')==s['scores']==sha(DATA/g/'recovery/scores.json')
              and sha(q/'lock.json')==s['physical']==sha(DATA/g/'lock.json'),'unverified nominal cuts')
        for n in run.SLOTS:
            d = read(evidence(g,n,'run.json'))
            if d['recovery']['increments'] or 'third_post' not in d:
                continue
            check(d['recovery']['steps']==355 and not d['recovery']['events'] and
                  [d[k]['steps'] for k in run.bridge.chain.tags(2)[:7]]==[*TIMES[:6],458] and
                  d['third_arrival']['consumed'] and d['closures']>=3,'incomplete recorded stroke')
            cases[n] = g
    check(set(cases)==set(run.SLOTS) and len(GROUPS)==2,'missing crossover')
    return dict(id=ID,parent=PIN,groups=GROUPS,cases={n:cases[n] for n in run.SLOTS},
        inputs={**transfer.plan()['inputs'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
        schedule=transfer.commands(),modes=MODES,solver=lab.PHYSICS,gates=list(GATES),
        authority=False,qualification=False,independent_trials=0,
        design='Independent mechanics only. Cross the two existing nominal series with the full '
        'scheduled disturbance used in the V16 transfer, including the same four +/-10 micron '
        'endpoint deviations. Include all nominal trajectories with a recorded third closure. '
        'Require identity of the two frames and both tool poses at the second park with the '
        'corresponding large-release history. Reproduce the complete nominal physical path through '
        'third post before inserting any motion. Use each nominally executed blade pose on its own '
        'evolved sheet, never a predicted closure on an early refusal. Check all original support '
        'and width gates and exact edge identities. Require joint success on both nominal and '
        'perturbed returns before a general claim. Report all failures and repeated origins. '
        'No threshold changes, controller access, physical trial or cutter authorization.')


def initial(w,n):
    with np.load(evidence(run.ID,n,'support.npz'),allow_pickle=False) as z:
        check(np.array_equal(w.x[:353],z['nodes'][:353]) and np.array_equal(w.tcp[:353],z['tcp'][:353])
              and np.array_equal(w.u,z['u']) and np.array_equal(w.v,z['v']),'different initial material')
    q = read(evidence(run.ID,n,'result.json'))
    check(q['monitor'][:353]==w.record['monitor'][:353] and
          (w.tcp[353:458]==w.start).all(),'different contact history or moving grasp')
    return sha256(w.x[351:353].tobytes()+w.start.tobytes()).hexdigest()


def blade(w,g,n,model,delay):
    d = read(evidence(g,n,'run.json'))
    shot = d['third_arrival']
    event = w.record['tissue']['cut_events'][2]
    check(event['t']==shot['stamp'] and event['constraints']==4 and
          shot['q']==d['cycles']['2']['actions'][4]['before']['psm2']['q']
          and w.record['monitor'][404]['closures']==2 and w.record['monitor'][405]['closures']==3,
          'wrong recorded third closure')
    pose = model.pose(np.asarray(shot['q']))
    tip = pose[:,3]
    joints = [(pose[:,:3]@p+tip,pose[:,:3]@a) for p,a in model.blade_local()]
    return 'local cutter='+lab.simtools.lua(dict(step=405-lab.INDEX+delay,
        positions=[tip.tolist(),*[p.tolist() for p,a in joints]],axes=[a.tolist() for p,a in joints]))+'\n'


def simulate(w,g,n,model,schedule,mode):
    # The two nominal confirmation ticks are part of the crossed schedule.
    # Keep the existing grading, including both post ticks, and change only its time origin.
    ref = mode=='reference'
    path = w.tcp[353:458] if ref else transfer.trajectory(w.start,w.u,schedule,mode)[:587-353]
    code = blade(w,g,n,model,0 if ref else DELAY)
    check(len(path)==(105 if ref else 234),'incorrect horizon')
    raw = lab.execute
    damage,trace = [],[]
    def capture(runtime,script):
        header,*lines = raw(runtime,script)
        damage.extend(map(int,header.split()))
        return lines
    err = 0.
    adapter = earlier.adapter()
    with (patch.object(lab,'execute',capture),patch.object(lab,'LUA') as loader,
          patch.object(w,'code',w.code+code)):
        loader.read_text.return_value = adapter
        for item,x in w.simulate(path):
            t = ORIGIN+item['step']
            if ref:
                expected = w.record['monitor'][t-1]
                err = max(err,float(1000.*np.linalg.norm(x-w.x[t-1],axis=2).max()))
                check(err<1.e-6 and not item['alarms'] and all(
                    sorted(item[a]['active'])==sorted(c['node'] for c in expected['contacts'][a])
                    and item[a]['retained']==sorted(expected['health'][a]['retained'])
                    and abs(item[a]['drift_mm']-expected['health'][a]['drift_mm'])<1.e-6
                    for a in lab.ARMS),'unmatched nominal closure')
            trace.append(dict(tick=t,alarms=item['alarms'],slip=[item[a]['drift_mm'] for a in lab.ARMS],
                deep=[item[a]['deep'] for a in lab.ARMS],kept=[len(item[a]['retained']) for a in lab.ARMS],
                spans=material.spans(w.x[143],x) if t in (TIMES if ref else GATES) else None))
    fired = trace[-1]['tick']>(405 if ref else 534)
    dead = sorted([damage[i:i+2] for i in range(1,len(damage),2)]) if fired else []
    check(not ref or dead==EXPECTED and damage[0]==4 and len(trace)==105,'unmatched baseline')
    return dict(error_mm=err if ref else None,trace=trace,dead=dead,direct=damage[0] if fired else None)


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    runtime = lab.LuaRuntime()
    model = run.first.reach.constants()[0]
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(g+'/'+n,runtime)
        origin = initial(w,n)
        profiles = {}
        for mode in ('reference',*MODES):
            profiles[mode] = simulate(w,g,n,model,cfg['schedule'],mode)
            print(n,mode,profiles[mode]['trace'][-1]['tick'],flush=True)
        rows[n] = dict(origin=origin,profiles=profiles)
    check(cfg==plan(),'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']) and cfg['gates']==list(GATES),'wrong paired series')
    with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
        result = transfer.summarize(rows,dict(cfg,slots=list(cfg['cases'])))
    stable = {x['origin'] for x in rows.values() if all(v['exact'] and v['before'] and v['after']
              and not v['alarms'] for k,v in x['profiles'].items() if k!='full')}
    return dict(result,robust_starts=len(stable))


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
        rows = {n:dict(origin=q['origin'],profiles={m:transfer.grade(m,x) for m,x in q['profiles'].items()})
                for n,q in read(OUT/'predictions.json').items()}
    summary = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(cfg,sys.argv[2])
