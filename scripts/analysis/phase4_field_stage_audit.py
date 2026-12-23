"""Check the entire physical episode, and every numbered WORK shutter through closed staging."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_recheck_audit as parked
import phase4_field_stage as transfer
from phase4_field_approach_audit import moves,measured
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
          and (not r['passed'] or d['state']=='CLOSED_PLACEMENT_REVIEWED' and d['field']['complete']
               and d['closed'] and not d['ready'] and r['phase']=='complete'),'wrong episode identity')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<n<=len(nodes)==len(r['monitor'])==len(tcp)<=389 and len(nodes)-n<=int(not r['passed'])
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
    check(len(r['moves'])<=15 and (len(r['moves'])<=13 or d.get('approach',{}).get('action'))
          and (len(r['moves'])<=14 or d.get('placement',{}).get('action')),
          'extra command outside approach')
    return CONTINUATION(exp,batch,d,dict(r,moves=r['moves'][:13]),second,extended,nodes)


def work(d,files,folder,k,j,stamp,row):
    tag = transfer.WITNESSES[j]
    item = d[tag]
    old.shutter.validate(item['shutter'],d['third']['sensor'],stamp,21+j,'work')
    transfer.s.session(item['lens'],21+j)
    check(item['steps']==row['steps'] and item['stamp']==stamp and item['q']==row['q']
          and item['jaws']==row['jaws']==[0.,0.] and item['paired']==d[k+'_window']['digest']
          and item['digest']!=item['paired'],'missing stationary WORK')
    digests,colors = [],[]
    for name in (tag,k+'_window'):
        f = folder/(name+'.npz')
        check(files[folder.name+'/'+f.name]==d[name]['sha256']==sha(f),'changed WORK')
        with np.load(f,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'non-optical data')
            rgb,depth,ok = [z[key] for key in z.files]
            check(rgb.shape==(1088,1152,3) and depth.shape==ok.shape==rgb.shape[:2]
                  and np.array_equal(ok,depth>0.),'wrong WORK shape')
            digests.append(camera.optics.fingerprint((rgb,depth,ok)))
            colors.append(rgb)
    check(digests==[item['digest'],item['paired']],'mismatched WORK and paired lens')
    return dict(serial=21+j,work=digests[0],window=digests[1],equal_rgb=bool(np.array_equal(*colors)))


def verify_adjustment(d,r,model,goal,at):
    stage,rec = d['placement'],d['approach']
    a = stage['action']
    dec = stage['decision']
    check(dec['issued']==(dec['reason'] is None)==bool(a) and stage['complete']
          and not stage['open_authority'] and stage['steps']==rec['steps'],'missing placement outcome')
    if not a:
        check(not stage['rows'] and not stage['hold'] and stage['staged'] is None,'motion after refusal')
        return None
    plan = dec['candidate']
    value = plan['goal_q']
    q = np.asarray(value)
    check(dec['supported'] and a['position']==16 and a['serial']==22 and a['steps']==387
          and a['issued'] and a['name']=='setToolPose' and a['value']==value
          and r['moves'][14]==dict(q=value,accepted=True,closed=True)
          and a['start']==r['monitor'][371]['time_s']==rec['rows'][transfer.TAGS[-1]]['stamp']
          and a['end']==r['monitor'][386]['time_s'] and a['before']==rec['action']['after']
          and a['digests']==plan['digests']==[d[k+'_native']['digest'] for k in transfer.TAGS]
          and plan['travel_mm']<=.40 and plan['min_clearance_mm']>=.40
          and a['before']['psm2']['joints']==a['after']['psm2']['joints']==[0.,0.]
          and all(a['before'][arm]==a['after'][arm] for arm in ARMS)
          and np.allclose(a['before']['psm2']['q'],goal,atol=1.e-6,rtol=0.)
          and np.allclose(a['after']['psm2']['q'],q,atol=1.e-6,rtol=0.)
          and list(stage['rows'])==list(stage['hold'])==list(transfer.STAGE),'unverified adjustment')
    distance = float(transfer.path.distance(model.pose(q)[:,3],model.pose(goal)[:,3]))
    check(0.<distance<=.40 and abs(distance-plan['travel_mm'])<.001,'unexpected closed correction')
    return dict(q=value,travel_mm=distance,reason=stage['staged']['reason'],
                supported=all(e['timing']['functional'] for e in stage['hold'].values()))


def approach(d,r,files,folder,model,nodes,tcp):
    rec = d['approach']
    check(rec['complete'] and rec['steps']==len(nodes) and not rec['open_authority']
          and np.allclose(tcp[352:],tcp[352],rtol=0.,atol=1.e-7),'support motion or missing closure')
    plan = rec['choice']['selected']
    act = rec['action']
    stage = d.get('placement')
    issued = bool(stage and stage['action'])
    check(len(r['moves'])==13+int(plan is not None)+int(issued) and (act is None)==(plan is None),
          'unaccounted native movement')
    if not plan:
        check(not stage and not rec['images'] and not rec['trace'] and not rec['hold'] and not rec['rows']
              and not rec['positions'] and 'restore' not in rec and len(nodes)==d['field']['steps']<=357
              and rec['choice']['reason'],'motion after optical refusal')
        return dict(issued=False,reason=rec['choice']['reason'])
    station = d['recheck']['rows']['field_3']
    at = parked.instant(d['field_3'])
    start = np.asarray(plan['start_q'])
    goal = np.asarray(plan['goal_q'])
    expected = 388 if issued else 372
    keys = transfer.SHOTS if issued else transfer.TAGS
    check(list(stage['images'])==list(keys) and stage['witnesses']==list(transfer.WITNESSES[:len(keys)]),
          'missing resident capture')
    check(list(rec['images'])==list(rec['rows'])==list(rec['hold'])==list(transfer.TAGS)
          and len(nodes)==expected+int(at.ecm!=transfer.HOME) and act['before']==d['third']['guards'][-1]['arms']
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
    correction = verify_adjustment(d,r,model,goal,at)
    if at.ecm!=transfer.HOME:
        check(rec['restore']==dict(start=r['monitor'][expected-1]['time_s'],
                                   end=r['monitor'][expected]['time_s'],
                                   target=list(transfer.HOME),from_ecm=list(at.ecm)),'wrong final camera move')
    else:
        check('restore' not in rec,'unrequested return')
    pos = rec['positions']+stage['positions']
    check(len(pos)==len(keys)*int('obstacle' in d['field']),'lost obstacle history')
    frames = []
    for j,k in enumerate(keys):
        row = (rec if j<2 else stage)['rows'][k]
        at_goal = goal if j<2 else np.asarray(correction['q'])
        tick = transfer.TIMES[j]
        shot = d[k]
        stamp = r['monitor'][tick-1]['time_s']
        check(shot['stamp']==stamp==row['stamp'] and shot['tick']==row['steps']==tick
              and shot['serial']==4+j and np.allclose(row['q'],at_goal,rtol=0.,atol=1.e-6)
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
        info = dict(step=shot['tick'],stamp=stamp,digest=shot['digest'],witness=work(d,files,folder,k,j,stamp,row))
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
    trace = rec['trace']
    check(len(trace)==len(nodes)-356,'missing physical sample')
    stats = measured(trace[:16],r['monitor'][:372],start,goal,at.ecm,model,limits,nodes[:372],u,v)
    gaps,remaining = [],[]
    for t,e in enumerate(trace,357):
        serial = 20+sum(s<t for s in transfer.TIMES[:len(keys)])
        check(e['serial']==serial,'incorrect shutter ordering')
        if t<=372:
            continue
        target = np.asarray(correction['q']) if issued else goal
        q = np.asarray(e['q'])
        check(e['step']==t and e['stamp']==r['monitor'][t-1]['time_s']
              and e['ecm']==list(at.ecm if t<=expected else transfer.HOME) and
              np.allclose(e['jaws'],0.,rtol=0.,atol=1.e-6) and transfer.path.geo.in_limits(q,limits,3.)
              and (t<expected-1 or np.allclose(q,target,atol=1.e-6,rtol=0.)),'unknown staged command')
        pose = model.pose(q)
        front = nodes[t-1,5,11:13].mean(0)
        gaps.append(float(transfer.path.clearance(model,pose,front,v)))
        remaining.append(float(transfer.path.distance(pose[:,3],model.pose(target)[:,3])))
    if issued:
        correction.update(gap_mm=gaps,min_gap_mm=min(gaps),remaining_mm=remaining)
    checkpoints = ['visual_closed_arrival','visual_approach_end',*('visual_'+k for k in keys)]
    if issued:
        checkpoints.append('visual_closed_placement')
    for key in checkpoints:
        check(r['checkpoints'][key]['edges']==r['checkpoints']['visual_field']['edges'],'new damage')
    return dict(stats,issued=True,restore=rec.get('restore'),frames=frames,correction=correction,
                reason=stage['decision']['reason'],after=gaps,overall_mm=min(stats['gap_mm']+gaps),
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
    moved,placed,work_count = [],[],0
    for r in rows.values():
        x = r['field'].get('approach')
        if not x:
            check(not r['verified'],'missing motion')
            continue
        if not x['issued']:
            check(r['support']['steps']<=357,'unexpected late arrival')
            continue
        moved.append(x)
        correction = x['correction']
        frames = x['frames']
        if correction:
            check(correction['gap_mm']==x['after'] and correction['min_gap_mm']==min(x['after'])
                  and .0<correction['travel_mm']<=.40 and len(correction['remaining_mm'])==len(x['after'])
                  and max(correction['remaining_mm'][14:])<.001,'missing settled state')
            placed.append(correction)
        check((x['reason'] is None)==bool(correction) and x['samples']==len(x['gap_mm'])==16
              and len(x['remaining_mm'])==16 and len(x['after'])==r['support']['steps']-372
              and x['overall_mm']==min(x['gap_mm']+x['after']) and x['min_gap_mm']==min(x['gap_mm'])
              and [f['step'] for f in frames]==list(transfer.TIMES[:4 if correction else 2])
              and [f['witness']['serial'] for f in frames]==list(range(21,21+len(frames)))
              and len({f['witness']['work'] for f in frames})==len(frames),'missing exposure or trace')
        work_count += len(frames)
    return dict(summary,transfers=len(moved),adjustments=len(placed),work_count=work_count,
                with_clearance=sum(x['overall_mm']>=.40 for x in moved),stage_audit=sha(Path(__file__)))


def predict(exp,pin):
    parked.predict(exp,pin)


def score(exp,pin):
    with (patch.object(base,'field',field),patch.object(base,'trace',trace),
          patch.object(chain,'continuation',continuation),patch.object(audit,'summarize',summarize)):
        audit.score(exp,pin)
