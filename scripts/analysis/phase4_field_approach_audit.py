"""Check the entire physical episode, including any newly issued closed PSM2 approach."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_recheck_audit as parked
import phase4_field_approach as transfer
from phase4_field_recheck_audit import audit,base,check,sha,read,scene,camera,replay
from phase4_view_audit import SLOTS,ARMS,old,chain

CONTINUATION = chain.continuation


def trace(folder,d,r,batch):
    """Count every physics step. A monitor rejection may leave one last untracked sample."""
    n = len(r['tracking'])
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==d['registration_sha256']
          and d['slot']==folder.name and r['run_sha256']==sha(folder/'run.json')
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and d['restored'] is True
          and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and d['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and not d['released'] and not d['returned'] and not d['authorized'] and not d['cycles']
          and d['closures'] in range(3) and r['passed']==(r['outcome']=='completed')
          and (not r['passed'] or d['state']=='CLOSED_APPROACH_REVIEWED' and d['field']['complete']
               and d['closed'] and not d['ready'] and r['phase']=='complete'),'wrong episode identity')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<n<=len(nodes)==len(r['monitor'])==len(tcp)<=373 and len(nodes)-n<=int(not r['passed'])
          and old.pairs.joint.digest(nodes,tcp,*axes[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name],'unmatched sensor history')
    end = min(249,n)
    stats = old.support(dict(r,tracking=r['tracking'][:end],monitor=r['monitor'][:end]),nodes[:end],axes)
    policy = old.grip.fixture.parent.joint.pilot.parent.policy
    valid = (n==len(nodes) and not r['tissue']['torn'] and len(r['rcm'])==4 and
             all(not a['failures'] and not a['collision_blocks'] and a['max_drift_m']<=.0005 for a in r['rcm']))
    for i in range(249,n):
        row,sample = r['tracking'][i],r['monitor'][i]
        check(row['time_s']==sample['time_s']>r['tracking'][i-1]['time_s']
              and row['closures']==sample['closures']==sum(i>=t for t in chain.AT[:2]),
              'changed time or unplanned cut')
        found = policy.supports(nodes[i],sample['contacts'],*axes[:2],r['effective_grip']['layer_m'])
        for arm in ARMS:
            check(sorted(x['node'] for x in sample['contacts'][arm])==sorted(row[arm]['ids']),
                  'changed contact evidence')
            stats[arm]['min_deep_nodes'] = min(stats[arm]['min_deep_nodes'],len(found[arm]))
    for arm in ARMS:
        retained = set.intersection(*(set(x[arm]['ids']) for x in r['tracking']))
        depth = min(x[arm]['deepest_mm'] for x in r['tracking'])
        valid &= (len(retained)>=3 and depth>=2.5 and stats[arm]['min_deep_nodes']>=2
                  and all(m['health'][arm]['state']=='stable' for m in r['monitor']))
        stats[arm].update(retained=len(retained),deepest_mm=depth)
    stats.update(steps=len(nodes),tracked=n,safe=bool(valid),torn=r['tissue']['torn'],
                 max_drift_mm=1000.*max(a['max_drift_m'] for a in r['rcm']))
    if not valid:
        stats['last_health'] = r['monitor'][-1]['health']
        stats['last_step'] = r['monitor'][-1]['time_s']
    return stats,nodes,tcp,axes


def continuation(exp,batch,d,r,second,extended,nodes):
    # The original continuation validator owns moves 1..13. Check every later receipt below.
    check(len(r['moves'])<=14 and (len(r['moves'])<=13 or d.get('approach',{}).get('action')),
          'extra command outside approach')
    return CONTINUATION(exp,batch,d,dict(r,moves=r['moves'][:13]),second,extended,nodes)


def moves(rec,instants,decision,scenario,extra):
    a,b,c = instants
    check(a.ecm==b.ecm==transfer.HOME and extra.tick==356==rec['steps'] and c.tick==355
          and scenario!='view_bias' and c.ecm==extra.ecm and c.epoch==extra.epoch,
          'unobserved camera between shots')
    if decision['status']=='REQUEST':
        transfer.step.check_change('optical',b,c.ecm,False)
        check(c.ecm==tuple(decision['target']),'wrong camera receipt')
        expected = [base.movement('optical',b.tick,b.ecm,c.ecm)]
    else:
        check(decision==dict(status='STATIONARY') and c.ecm==b.ecm,'unrequested rotation')
        expected = []
    check(rec['moves']==expected,'camera moved before arrival')
    return expected


def measured(trace,log,start,finish,ecm,model,limits,nodes,u,v):
    check(len(trace)==len(log)-356==len(nodes)-356 and 16<=len(trace)<=17,'missing transfer state')
    gaps = []
    readback = []
    for t,witness in enumerate(trace,357):
        q = np.asarray(witness['q'])
        check(witness['step']==t and witness['stamp']==log[t-1]['time_s']
              and witness['ecm']==list(transfer.HOME if t==373 else ecm)
              and np.allclose(witness['jaws'],[0.,0.],atol=1.e-6,rtol=0.) and
              transfer.path.geo.in_limits(q,limits,3.) and
              (t<371 or np.allclose(q,finish,atol=1.e-6,rtol=0.)),'unexpected sampled command')
        front = nodes[t-1,5,11:13].mean(0)
        pose = model.pose(q)
        gaps.append(float(transfer.path.clearance(model,pose,front,v)))
        readback.append(float(transfer.path.distance(pose[:,3],model.pose(finish)[:,3])))
    initial = model.pose(start)
    terminal = model.pose(finish)
    length = float(transfer.path.distance(initial[:,3],terminal[:,3]))
    check(0.<length<13. and all(np.isfinite(gaps)),'unexpected closed travel')
    return dict(samples=len(trace),travel_mm=length,min_gap_mm=min(gaps),gap_mm=gaps,
                remaining_mm=readback,first_at_goal=next((i+357 for i,d in enumerate(readback) if d<.001),None))


def approach(d,r,files,folder,model,nodes,tcp):
    rec = d['approach']
    check(rec['complete'] and rec['steps']==len(nodes) and not rec['open_authority']
          and np.allclose(tcp[352:],tcp[352],rtol=0.,atol=1.e-7),'support motion or missing closure')
    plan = rec['choice']['selected']
    act = rec['action']
    check(len(r['moves'])==13+int(plan is not None) and (act is None)==(plan is None),
          'unaccounted native movement')
    if not plan:
        check(not rec['images'] and not rec['trace'] and not rec['hold'] and not rec['rows']
              and not rec['positions'] and 'restore' not in rec and len(nodes)==d['field']['steps']<=357
              and rec['choice']['reason'],'motion after optical refusal')
        return dict(issued=False,reason=rec['choice']['reason'])
    station = d['recheck']['rows']['field_3']
    at = parked.instant(d['field_3'])
    start = np.asarray(plan['start_q'])
    goal = np.asarray(plan['goal_q'])
    check(list(rec['images'])==list(rec['rows'])==list(rec['hold'])==list(transfer.TAGS)
          and len(nodes)==372+int(at.ecm!=transfer.HOME) and act['before']==d['third']['guards'][-1]['arms']
          and act['start']==at.stamp==station['stamp']==r['monitor'][355]['time_s']==plan['stamp']
          and act['end']==r['monitor'][370]['time_s'] and act['position']==15 and act['serial']==20
          and act['steps']==371 and act['issued'] and act['name']=='setToolPose'
          and act['digests']==plan['digests']==[d[k+'_native']['digest'] for k in transfer.KEYS]
          and act['before']['psm2']['q']==plan['start_q']==station['q']
          and r['moves'][13]==dict(q=plan['goal_q'],accepted=True,closed=True) and act['value']==plan['goal_q']
          and all(act['before'][a]==act['after'][a] for a in ARMS) and
          np.allclose(act['after']['psm2']['q'],goal,atol=1.e-6,rtol=0.) and
          act['before']['psm2']['joints']==act['after']['psm2']['joints']==[0.,0.],
          'unverified transfer')
    if at.ecm!=transfer.HOME:
        check(rec['restore']==dict(start=r['monitor'][371]['time_s'],end=r['monitor'][372]['time_s'],
                                   target=list(transfer.HOME),from_ecm=list(at.ecm)),'wrong final camera move')
    else:
        check('restore' not in rec,'unrequested return')
    pos = rec['positions']
    check(len(pos)==2*int('obstacle' in d['field']),'lost obstacle history')
    frames = []
    for j,k in enumerate(transfer.TAGS):
        row = rec['rows'][k]
        shot = d[k]
        stamp = r['monitor'][370+j]['time_s']
        check(shot['stamp']==stamp==row['stamp'] and shot['tick']==row['steps']==371+j
              and shot['serial']==4+j and np.allclose(row['q'],goal,rtol=0.,atol=1.e-6)
              and shot['proof']==d[k+'_native']['initial']==d[k+'_window']['initial']
              and shot['proof']['stamp']==stamp and shot['entropy']==[d['seed'],transfer.NOISE,4+j]
              and shot['sha256']==files[folder.name+'/'+k+'.npz'],'incorrect close exposure')
        transfer.pose_tag(d[k+'_native'],row,j+4,station)
        lens = shot['lens']
        check(lens['restored'] and lens['start']==stamp and parked.matches(lens['original'],parked.REVIEW)
              and parked.matches(lens['wide'],parked.FIELD) and parked.matches(lens['final'],parked.REVIEW),
              'unrestored close witness')
        raw = replay.load(folder,files,k)
        check(camera.optics.fingerprint(raw)==shot['digest'],'different wide depth')
        info = dict(step=shot['tick'],stamp=stamp,digest=shot['digest'])
        if pos:
            point = pos[j]
            serial = 4+j
            obstacle = d['field']['obstacle']
            check(point['serial']==serial and point['stamp']==stamp,'incorrect foreground time')
            # The parked audit has established the origin, axis and physical sphere.
            offset = .0004*(3-abs((serial+3)%12-6)) if obstacle['mode']=='moving' else 0.
            world = np.asarray(obstacle['origin'])+offset*np.asarray(obstacle['axis'])
            check(abs(point['offset_m']-offset)<1.e-10 and
                  np.allclose(point['position'],world,rtol=0.,atol=1.e-7),'wrong obstruction')
            pose = np.asarray(station['cam_R']),np.asarray(station['cam_t'])
            info.update(offset_m=offset,depth=scene.depth_evidence(world,pose,raw[1]))
            check(info['depth']['visible'] and info['depth']['contained'],'missing foreground')
        frames.append(info)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        u,v = z['u'],z['v']
    limits = transfer.s.first.reach.constants()[1]
    stats = measured(rec['trace'],r['monitor'],start,goal,at.ecm,model,limits,nodes,u,v)
    for key in ('visual_closed_arrival','visual_approach_a','visual_approach_b','visual_approach_end'):
        check(r['checkpoints'][key]['edges']==r['checkpoints']['visual_field']['edges'],'new cut damage')
    return dict(stats,issued=True,restore=rec.get('restore'),frames=frames,
                supported=rec['supported'],near=rec['near']['reason'])


def field(d,r,observed,files,folder,model,condition,nodes,tcp):
    rec = d.get('approach')
    if not rec or not rec['choice']['selected']:
        evidence = parked.field(d,r,observed,files,folder,model,condition,nodes,tcp)
    else:
        check(d['field']['steps']==356 and d['field']['complete'],'unverified camera checkpoint')
        with patch.object(parked,'moves',moves):
            evidence = parked.field(d,r,observed,files,folder,model,condition,nodes[:356],tcp[:356])
    if r['passed']:
        evidence['approach'] = approach(d,r,files,folder,model,nodes,tcp)
    return evidence


def summarize(rows,batch):
    summary = parked.summarize(rows,batch)
    moving = []
    for r in rows.values():
        x = r['field'].get('approach')
        if not x:
            check(not r['verified'],'missing physical record')
        elif x['issued']:
            check(x['samples']==len(x['gap_mm'])==len(x['remaining_mm'])==r['support']['steps']-356
                  and min(x['gap_mm'])==x['min_gap_mm'] and len(x['frames'])==2 and
                  [s['step'] for s in x['frames']]==[371,372],'missing actual motion')
            moving.append(x)
    return dict(summary,transfers=len(moving),transfer_audit=sha(Path(__file__)),
                with_clearance=sum(x['min_gap_mm']>=.4 for x in moving))


def predict(exp,pin):
    parked.predict(exp,pin)


def score(exp,pin):
    with (patch.object(base,'field',field),patch.object(base,'trace',trace),
          patch.object(chain,'continuation',continuation),patch.object(audit,'summarize',summarize)):
        audit.score(exp,pin)
