"""Counterfactual independent timing of five equal bilateral waypoints. Offline mechanics only."""
from pathlib import Path
import sys

import numpy as np

import phase4_contact_checkpoint as lab
from phase4_contact_checkpoint import ROOT,HOME,DATA,ARMS,INDEX,read,sha,emit,check

ID = 'phase4_arm_lead_v1'
OUT = DATA/ID
SOURCE = DATA/'phase4_diagnostic_isolated_v1'/'motion.json'
PIN = 'b5f9e3fe97684730a75a78e8ca3638056cf87c660a9b6ba3e0df4b77b2d9c1a3'
TRIAL = 'phase4_relax_probe_v4/probe_1_0'
KEYS = [TRIAL]+['phase4_visual_chain_v9/probe_'+str(i)+'_0' for i in range(4)]
MODES = ['pulse','even','left_half','right_half','left','right','alternate_left','alternate_right']


def travel(mode):
    check(mode in MODES,'unknown schedule')
    if mode=='pulse':
        x = np.repeat(np.arange(1,31)/20.,2)
        grid = np.column_stack((x,x))
    else:
        x = np.linspace(0.,1.5,61)[1:]
        ticks = np.arange(60)
        phase = ticks%12+1
        # Equal total inward motion each tick, every waypoint and final position unchanged.
        offset = .025*np.minimum(phase,12-phase)
        if mode=='even':
            offset *= 0.
        if mode.endswith('half'):
            offset *= .5
        if mode.startswith('alternate'):
            offset *= (-1.)**(ticks//12)
        if 'right' in mode:
            offset = -offset
        grid = np.column_stack((x+offset,x-offset))
    commands = np.diff(grid,axis=0,prepend=np.zeros((1,2)))
    check(np.min(commands)>=-1.e-12 and np.max(commands)<=.05+1.e-12 and
          np.allclose(grid[11::12],np.arange(1,6)[:,None]*.3,rtol=0.,atol=1.e-12),'changed travel')
    return np.concatenate([grid,np.full((6,2),1.5)])


def plan():
    paths = [Path(__file__),Path(lab.__file__),lab.LUA,Path(lab.policy.__file__),
             Path(lab.policy.geometry.__file__),Path(lab.simtools.__file__),Path(lab.specimen.__file__),
             ROOT/'scripts/tests/test_lua_safety.py',lab.specimen.TISSUE/'tissue.lua',
             lab.specimen.TISSUE/'bilateral_contact_v1.lua']
    paths.extend(HOME/key.split('/')[0]/'lock.json' for key in KEYS)
    return dict(id=ID,motion=PIN,staged=lab.PHYSICS,cases=KEYS,modes=MODES,
            sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
            design='Use the five retired states of the isolated motion comparison. Recreate '
                   'the measured contact history at step 353. Require the 49 subsequent native '
                   'states on the actual instrument matrices within 1e-6 mm with identical '
                   'active and retained IDs. Reproduce all ten pulse/even controls to first '
                   'alarm, including both slips, deep counts and retained counts. Then compare '
                   'six predeclared side leads against equal speed. Exchange up to 0.025 mm '
                   'of motion between arms per physics step, reversing within each 12-step '
                   'waypoint, reaching 0.3 mm per side five times and holding six steps. '
                   'No pose rotation, extra travel, material, friction, solver or limit changes. '
                   'Censor diagnostics at the first tear, invalid support, fewer than two '
                   'compressed points 2.5 mm deep, fewer than three continuous original points '
                   'or 0.15 mm median slip across all initial points. Count the last fully '
                   'supported waypoint and require 66 supported steps in every case before '
                   'considering any alternative for wider study. Offline prescribed matrices '
                   'only. No IK, RCM, visual feedback, recovery, measured forces or Q claims.')


def source():
    check(sha(SOURCE)==PIN,'changed diagnostic')
    ref = read(SOURCE)
    check(ref['stamp']['staged_physics']==lab.PHYSICS and list(ref['cases'])==KEYS,'wrong studies')
    for key,case in ref['cases'].items():
        name,slot = key.split('/')
        pins = read(HOME/name/'lock.json')
        check(all(pins[slot+'/'+p]==v for p,v in case['hashes'].items()),'changed data binding')
    return ref['cases']


def reproduce(world):
    worst = 0.
    steps = 0
    for s,xyz in world.simulate(world.tcp[INDEX+1:]):
        steps += 1
        i = INDEX+steps
        actual = world.record['monitor'][i]
        worst = max(worst,float(1000.*np.linalg.norm(xyz-world.x[i],axis=2).max()))
        for arm in ARMS:
            check(sorted(s[arm]['active'])==sorted(c['node'] for c in actual['contacts'][arm])
                  and s[arm]['retained']==sorted(actual['health'][arm]['retained'])
                  and abs(s[arm]['drift_mm']-actual['health'][arm]['drift_mm'])<1.e-6,'contact mismatch')
    check(worst<1.e-6 and steps==49 and s['alarms']==['psm3:slip'],'failed replay')
    return dict(steps=steps,max_node_mm=worst,matched=2*steps)


def experiment(world,mode,reference=None):
    grid = travel(mode)
    poses = np.repeat(world.start[None],len(grid),axis=0)
    poses[:,:,:,3] += grid[:,:,None]*.001*np.array([1.,-1.])[None,:,None]*world.u
    rows = []
    for item,_ in world.simulate(poses):
        n = item['step']
        if reference:
            prior = reference['trace'][n-1]
            check(item['alarms']==prior['alarms'] and all(
                  abs(item[a]['drift_mm']-prior[a]['drift_mm'])<1.e-6
                  and item[a]['deep']==prior[a]['deep']
                  and len(item[a]['retained'])==prior[a]['retained']
                  and len(item[a]['active'])==prior[a]['active'] for a in ARMS),'control disagreement')
        rows.append(dict(item,mm=grid[n-1].tolist()))
    if reference:
        check(rows[-1]['alarms'] and len(rows)==reference['first']['t'],'missed control alarm')
    return rows


def predict():
    start = plan()
    cases = source()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    runtime = lab.LuaRuntime()
    worlds = {k:lab.Replay(k,runtime) for k in KEYS}
    match = reproduce(worlds[TRIAL])
    records = {k:{} for k in KEYS}
    for i,mode in enumerate(MODES):
        for k in KEYS:
            control = cases[k]['paths'][i] if i<2 else None
            records[k][mode] = experiment(worlds[k],mode,control)
        print(mode,[len(records[k][mode]) for k in KEYS],flush=True)
    check(start==plan() and cases==source(),'changed replay')
    emit(OUT/'traces.json',dict(reproduction=match,records=records))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def lock(root):
    return {n:sha(root/(n+'.json')) for n in ('start','traces')}


def metrics(rows,mode):
    grid = travel(mode)
    check(0<len(rows)<=66 and (len(rows)==66 or rows[-1]['alarms']),'incomplete motion')
    for i,item in enumerate(rows):
        check(item['step']==i+1 and item['mm']==grid[i].tolist()
              and (not item['alarms'] or i==len(rows)-1),'wrong or continued motion')
    end = rows[-1]
    good = len(rows)-int(bool(end['alarms']))
    return dict(steps=len(rows),complete=good==66,waypoints=min(5,good//12),alarms=end['alarms'],
                travel_mm=end['mm'],drift_mm=[end[a]['drift_mm'] for a in ARMS],
                deep=[end[a]['deep'] for a in ARMS],retained=[len(end[a]['retained']) for a in ARMS])


def summarize(scores):
    match = scores['reproduction']
    check(match['max_node_mm']<1.e-6 and match['steps']==49 and match['matched']==98,'unconfirmed model')
    rows = scores['records']
    check(list(rows)==KEYS and all(list(v)==MODES for v in rows.values()),'changed schedule')
    report = {}
    for mode in MODES:
        samples = [v[mode] for v in rows.values()]
        for r in samples:
            n = r['steps']
            check(0<n<=66 and (n==66 or r['alarms']) and r['travel_mm']==travel(mode)[n-1].tolist()
                  and r['complete']==(n==66 and not r['alarms'])
                  and r['waypoints']==min(5,(n-int(bool(r['alarms'])))//12),'invalid result')
            if 'invalid_support' not in r['alarms']:
                for j,a in enumerate(ARMS):
                    check((a+':slip' in r['alarms'])==(r['drift_mm'][j]>=.15)
                          and (a+':weak' in r['alarms'])==(r['retained'][j]<3 or r['deep'][j]<2),
                          'incorrect contact stop')
        report[mode] = dict(complete=sum(s['complete'] for s in samples),
             good_waypoints=sum(s['waypoints'] for s in samples),steps=[s['steps'] for s in samples])
    return dict(reproduction=match,cases=len(rows),comparisons=len(MODES)*len(rows),profiles=report,
                candidates=[m for m in MODES[2:] if report[m]['complete']==len(KEYS)],
                controls=2*len(rows),new_trajectories=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed study')
    logs = read(OUT/'traces.json')
    scored = dict(reproduction=logs['reproduction'],records={
             k:{m:metrics(s,m) for m,s in v.items()} for k,v in logs['records'].items()})
    report = summarize(scored)
    emit(OUT/'scores.json',scored)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected motion digest')
        score(sys.argv[2])
