"""Check observed closed approaches on their own networks, never advance a simulation."""
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain_v2 as exp
import phase4_chain_consensus_audit as parent
import phase4_chain_direction as local
from phase4_chain_replay import chain,live,old,lock
from run_phase4_visual_chain_v2 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_local_direction_v1'
PIN = '2d9b7b6171083990130ace1031c80e17c2950ec2bdf8f3375d4bfb84542b6014'
SOURCE,OUT = HOME/exp.ID/'chain',DATA/ID
native = parent.previous.native


def registration():
    summary = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and sha(SOURCE/'scores.json')==summary['scores']
          and sha(SOURCE/'lock.json')==summary['lock'] and sha(SOURCE.parent/'lock.json')==summary['physical']
          and summary['scorer']==sha(Path(parent.__file__)),'wrong input chain')
    files = [Path(__file__),*(Path(m.__file__) for m in (local,parent,parent.replay,native,local.current,
             chain,chain.control,chain.path,chain.progress))]
    return dict(id=ID,parent=PIN,slots=SLOTS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Check available near pairs for closed proposals. Only use complete staged pairs for the sweep. '
                 'Keep the original proposed motion and clearance. For the four measured material bases '
                 'require pairwise agreement within two degrees and the common basis within two degrees '
                 'of the intact reference. Enforce all individual tip, endpoint, jaw, support, direction '
                 'and swept-blade checks. Lock before simulating the native sweep on frozen networks. '
                 'Require an unchanged network at the start and exactly two more central rows at the end, '
                 'positive clearance, and no extra or off-axis damage. No real movement or qualification.')


def predict():
    plan = registration()
    batch,_,_,frames = parent.replay.verify(exp,read(SOURCE/'summary.json')['lock'])
    model,limits,protocol = exp.first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    proposals = {}
    for name in SLOTS:
        d = read(exp.OUT/name/'run.json')
        cases = proposals[name] = {}
        for key,record in d['cycles'].items():
            n = int(key)
            tags = chain.tags(n)[:4]
            if len(record['actions']) not in (1,2) or not all(d.get(k,{}).get('consumed') for k in tags[:2]):
                continue
            try:
                near = local.near(d,n,batch['station'],model,limits,protocol,batch['binding']['settings'])
            except ValueError as exc:
                cases[key] = dict(error=str(exc))
                continue
            if len(record['actions'])==1:
                cases[key] = dict(closed_only=True,proposal=near,step=d[tags[1]]['steps'])
                continue
            check(dict(record['near'],direction=near['direction'])==near,'different closed plan')
            if not all(d.get(k,{}).get('consumed') for k in tags):
                continue
            check(all(record['hold'][k]['timing']['functional'] and frames[name]['cycles'][key]['images'][k][
                'result']==record['images'][k]['result'] for k in tags),'missing optical support')
            pair = d[chain.VISITS[n]]
            check(pair['accepted'] and pair['verdict']['status']=='BELOW_CERT' and
                  pair['verdict']['prefix']==1+2*n,'unconfirmed previous state')
            try:
                proof = local.prepare(d,n,batch['station'],model,limits)
                # Reproduce a conservative geometric limit only. Never grant motion from this snapshot.
                veto = chain.paired.host.Veto(None,None)
                veto.phase = 'advance'
                veto.last = SimpleNamespace(**pair['verdict'])
                cap = chain.progress.reserve(veto,proof,[record['images'][k] for k in tags[2:]],
                                             [d[k] for k in tags[2:]],batch['station'],model)
            except (ValueError,chain.paired.fsm.Stop) as exc:
                cases[key] = dict(error=str(exc))
            else:
                cases[key] = dict(proof=proof,cap=cap,step=d[tags[-1]]['steps'])
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',proposals)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(folder,n,proposal,runtime,model):
    if 'error' in proposal:
        return dict(proposal,passed=False)
    if proposal.get('closed_only'):
        item = proposal['proposal']
        return dict(closed_only=True,direction=item['direction'],clearance_mm=item['min_clearance_mm'],
                    travel_mm=item['travel_mm'],passed=False)
    proof = proposal['proof']
    prefix = 1+2*n
    target = prefix+2
    edges = read(folder/'final.json')
    baseline = native.base.DamageBaseline(read(folder/'uncut.json'))
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz = z['nodes'][-1]
        check(len(z['nodes'])==proposal['step'] and native.exact(edges,prefix),'different pre-stroke network')
        u,v = z['u'],z['v']
    start,end = [model.pose(np.asarray(proof[k])) for k in ('q','end_q')]
    with chdir(OUT):
        parked = native.sweep(runtime,model,start,xyz,edges)
        cut = native.sweep(runtime,model,end,xyz,edges)
    actual = native.describe(cut,baseline)
    intact = np.array_equal(parked,np.asarray(edges).ravel())
    front = xyz[prefix,11:13].mean(0)
    aligned = all(chain.control.stage.alignment(model,p,front,u,v)['admissible'] and
                  old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
    room = min(chain.clearance(model,end,x,v) for x in xyz[target,11:13])-.30
    travel = chain.distance(start[:,3],end[:,3])
    check(travel==proof['travel_mm'] and .2<=travel<=2. and (end[:,3]-start[:,3])@v>0.
          and proposal['cap']['prefix']==prefix,'changed stroke')
    exact = native.exact(cut,target)
    good = bool(intact and exact and aligned and not actual['off_centre'] and room>0.)
    return dict(actual,passed=good,intact=bool(intact),target=target,exact=bool(exact),aligned=bool(aligned),
                room_mm=room,travel_mm=travel,direction=proof['direction'])


def summarize(rows):
    check(list(rows)==SLOTS,'missing attempt')
    cases = [c for series in rows.values() for c in series.values()]
    for c in cases:
        if 'error' in c:
            check(c['passed'] is False,'credited refusal')
            continue
        axis = c['direction']
        if c.get('closed_only'):
            check(not c['passed'] and 0.<=c['travel_mm']<=.40 and c['clearance_mm']>=.40 and
                  len(axis['raw_deg'])==2 and axis['drift_deg']<=2. and axis['spread_deg']<=2.,
                  'unverified closed proposal')
            continue
        check(len(axis['raw_deg'])==len(axis['residual_deg'])==4 and
              max(*axis['residual_deg'],axis['drift_deg'],axis['spread_deg'])<=2.
              and .2<=c['travel_mm']<=2. and c['target'] in (7,9)
              and c['exact']==(c['prefix']==c['partial']==c['farthest']==c['target']
                  and c['lost']==2*c['target'] and not c['off_centre'])
              and c['passed']==(c['intact'] and c['exact'] and c['aligned'] and c['room_mm']>0.),
              'unsupported frozen sweep')
    closed = sum(bool(c.get('closed_only')) for c in cases)
    verified = sum(c['passed'] for c in cases)
    return dict(slots=len(rows),applicable=len(cases),closed_only=closed,verified=verified,
                passed=0<verified==len(cases)-closed,
                new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'unverified inputs')
    parent.replay.verify(exp,read(SOURCE/'summary.json')['lock'])
    runtime = old.stage.native.LuaRuntime()
    model = exp.first.reach.constants()[0]
    data = read(OUT/'predictions.json')
    rows = {name:{k:assess(exp.OUT/name,int(k),item,runtime,model) for k,item in group.items()}
            for name,group in data.items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(rows,report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
