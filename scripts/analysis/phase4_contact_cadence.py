"""Second-park diagnostic with the real two-tick cadence and a matched return."""
from pathlib import Path
import sys

import numpy as np

import phase4_outward_contact as prior
from phase4_outward_contact import lab,HOME,ROOT,DATA,ARMS,SLOTS,read,sha,emit,check,lock

ID = 'phase4_contact_cadence_v1'
OUT = DATA/ID
PIN = 'f7a96b76c8304f44e1b880925abee87056ef3481a0b4213cc531c603621636e3'
STEP = ROOT/'scripts/task/phase4_side_crossover.py'
MODES = ('early','late','half','quarter','right_half')
# Units of 0.0125 mm. Positive extends a single arm, negative returns to its initial pose.
ORDER = {'early':[4,0]*3+[0,0]+[-4,0]*3,
         'late':[0,4]*3+[0,0]+[0,-4]*3,
         'half':[2]*6+[0,0]+[-2]*6,
         'quarter':[1]*12+[0,0],
         'right_half':[2]*6+[0,0]+[-2]*6}


def travel(mode):
    check(mode in MODES,'unknown cadence')
    count = np.cumsum(ORDER[mode])
    check(len(count)==14 and min(count)>=0 and max(count)==12 and max(map(abs,ORDER[mode]))<=4
          and sum(map(abs,ORDER[mode]))==(12 if mode=='quarter' else 24),'wrong distance')
    values = np.zeros((30,2))
    values[1:29,int(mode=='right_half')] = np.repeat(count,2)/80.
    values[-1] = values[-2]
    return values


def parent():
    p = HOME/prior.ID
    summary = read(p/'summary.json')
    rows = read(p/'scores.json')
    check(sha(p/'summary.json')==PIN and sha(p/'scores.json')==summary['scores']
          and sha(p/'lock.json')==summary['lock'] and read(p/'start.json')==prior.plan()
          and sha(p/'start.json')==read(p/'lock.json')['start']
          and summary==dict(prior.summarize(rows),scores=summary['scores'],lock=summary['lock']),
          'unbound native comparison')
    return rows


def plan():
    source = parent()
    return dict(id=ID,code=sha(Path(__file__)),parent=PIN,actuator=sha(STEP),modes=list(MODES),
        slots=list(source),orders=ORDER,design='Retrospective on the four retired contacts. '
        'Use actual paired-actuator timing: 1 initial hold, 14 commands held for 2 physics steps '
        'each, 1 final hold. Read only the same native contact and sheet model. Independently '
        'reproduce original step 354 onward and original first failure. Compare 0.05 mm early '
        'or late versus 0.025 mm left outward, two held commands, then return. Identical peaks '
        'of 0.15 mm at steps 366 and 370, identical total path 0.30 mm, zero net at 382. '
        'Right 0.025 mm is a side control. Left 0.0125 mm to peak only is a separate sensitivity '
        'diagnostic without return. Censor at first alarm including an incomplete command. '
        'A half-step fixture can enter a live comparison only if all four origins reach peak, '
        'all return without contact alarms, all right controls pass and both original-size controls '
        'perform worse. No feedback, IK, visual authorisation, qualification or new trials.')


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    runtime = lab.LuaRuntime()
    old = read(HOME/prior.PARENT/'field/scores.json')
    records = {}
    for name,expected in parent().items():
        world = lab.Replay(prior.PARENT+'/'+name,runtime)
        actual = prior.evaluate(world,world.tcp[lab.INDEX+1:],old[name]['field']['deep_trace'])
        check(prior.measure(actual['trace'])==expected['proof'],'changed native stop')
        data = records[name] = dict(proof=expected['proof'],profiles={})
        for mode in MODES:
            grid = travel(mode)
            poses = np.repeat(world.start[None],len(grid),axis=0)
            poses[:,:,:,3] += grid[:,:,None]*.001*np.array([-1.,1.])[None,:,None]*world.u
            rows = []
            for item,_ in world.simulate(poses):
                step = item['step']
                item['mm'] = grid[step-1].tolist()
                rows.append(item)
            data['profiles'][mode] = rows
        print(name,flush=True)
    check(spec==plan(),'changed replay')
    emit(OUT/'traces.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def measure(rows,mode):
    grid = travel(mode)
    n = len(rows)
    check(1<=n<=len(grid) and (n==len(grid) or rows[-1]['alarms']),'incomplete trace')
    check(all(v['step']==i+1 and v['mm']==grid[i].tolist() and (not v['alarms'] or i==n-1)
              for i,v in enumerate(rows)),'wrong step or delayed stop')
    for v in rows:
        for arm in ARMS:
            h = v[arm]
            if 'invalid_support' not in v['alarms']:
                check((arm+':slip' in v['alarms'])==(h['drift_mm']>=.15)
                      and (arm+':weak' in v['alarms'])==(h['deep']<2 or len(h['retained'])<3),
                      'unconfirmed stop')
    return dict(steps=n,alarms=rows[-1]['alarms'],last_mm=rows[-1]['mm'],
        minimum=[min(x[arm]['deep'] for x in rows) for arm in ARMS],
        maximum=[max(x[arm]['drift_mm'] for x in rows) for arm in ARMS],
        lost=[sorted(set(rows[0][arm]['active'])-set.intersection(*(set(x[arm]['active']) for x in rows)))
              for arm in ARMS])


def summarize(rows):
    source = parent()
    check(list(rows)==list(source) and all(v['proof']==source[k]['proof'] and list(v['profiles'])==list(MODES)
          for k,v in rows.items()),'changed controls')
    profiles = {}
    for mode in MODES:
        cases = [v['profiles'][mode] for v in rows.values()]
        grid = travel(mode)
        for c in cases:
            n = c['steps']
            check(1<=n<=30 and (n==30 or c['alarms']) and c['last_mm']==grid[n-1].tolist()
                  and (c['alarms'] or (min(c['minimum'])>=2 and max(c['maximum'])<.15)),
                  'incomplete profile')
        complete = sum(not x['alarms'] for x in cases)
        profiles[mode] = dict(complete=complete,returned=None if mode=='quarter' else complete,
            peak=sum(c['steps']-bool(c['alarms'])>=(25 if mode=='quarter' else 13) for c in cases),
            first_alarm=[x['steps']+353 if x['alarms'] else None for x in cases],
            min_deep=[min(c['minimum'][i] for c in cases) for i in range(2)],
            max_drift_mm=[max(c['maximum'][i] for c in cases) for i in range(2)])
    consider = all(profiles[m]['returned']==4 for m in ('half','right_half')) and all(
        profiles[m]['returned']<4 for m in ('early','late'))
    return dict(profiles=profiles,consider_fixture=consider,distinct=len({x['history'] for x in source.values()}),
                authority=False,qualification=False,new_trajectories=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'changed replay or design')
    data = read(OUT/'traces.json')
    scores = {k:dict(proof=v['proof'],profiles={m:measure(z,m) for m,z in v['profiles'].items()})
              for k,v in data.items()}
    summary = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected recorded run')
        score(sys.argv[2])
