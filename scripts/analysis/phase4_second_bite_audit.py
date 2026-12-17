"""Independent score of every attempt through two real markerless closures and closed return."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_second_bite_replay as replay
import phase4_second_bite_session as session
from phase4_second_bite_replay import predict
from phase4_second_bite_session import live,control
from phase4_second_adjustment_audit import base,old,read,sha,emit,check,SLOTS,clocks,previous

PHASES = ((265,'closed_second_approach'),(281,'second_closed_start'),(284,'second_open'),
          (299,'second_advance'),(307,'second_cut'),(322,'second_back'),(337,'second_return'),
          (353,'second_park'))


def mechanics(exp,folder,log,r,batch):
    shots = log['closures']
    track,monitor = r['tracking'],r['monitor']
    actions = log['follow']['actions']
    completed = log['follow']['complete']
    check(log['slot']==folder.name and r['batch_sha256']==sha(folder.parent/'registration.json')
          and log['registration_sha256']==r['batch_sha256'] and sha(folder/'run.json')==r['run_sha256']
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and log['restored'] is True
          and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and r['outcome']==('completed' if completed else 'rejected') and r['passed'] is completed
          and log['mode']==(exp.MODE if completed else 'closed_first_review_only')
          and (not completed or (r['phase']=='complete' and log['state']=='SECOND_BITE_REVIEWED'))
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not (log['authorized'] or log['returned'] or log['confirmed']) and shots in (0,1,2) and (shots==2)==(len(actions)>=3)
          and log['spent'] is bool(log.get('opening',{}).get('issued'))
          and bool(shots) is bool(log.get('bite',{}).get('issued'))
          and log['closed'] is bool((shots or not log['spent']) and len(actions) not in (1,2))
          and r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and len(r['moves'])<=13 and not r['tissue']['torn'],'invalid session or marker state')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<len(track)==len(monitor)==len(nodes)==len(tcp)<=353
          and old.pairs.joint.digest(nodes,tcp,*axes[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name]
          and all(not a['failures'] and not a['collision_blocks'] and a['max_drift_m']<=.0005 for a in r['rcm'])
          and all(all(h['state']=='stable' for h in m['health'].values()) for m in monitor),
          'invalid support archive, RCM or contacts')
    if not shots:
        check(len(nodes)<=195 and not r['tissue']['cut'] and not r['tissue']['cut_events']
              and not r['tissue']['seam_releases'] and read(folder/'uncut.json')==read(folder/'final.json'),
              'uncommanded damage')
    # Keep the exact first-stroke mechanical audit and verify every additional step independently.
    prefix = min(249,len(nodes))
    stats = old.support(dict(r,tracking=track[:prefix],monitor=monitor[:prefix]),nodes[:prefix],axes)
    policy = old.grip.fixture.parent.joint.pilot.parent.policy
    for i in range(249,len(nodes)):
        sample,row = monitor[i],track[i]
        check(sample['time_s']==row['time_s']>track[i-1]['time_s'] and row['phase']==next(
              phase for end,phase in PHASES if i<end)
              and sample['closures']==row['closures']==1+int(i>=299),'wrong extended history')
        contacts = sample['contacts']
        deep = policy.supports(nodes[i],contacts,*axes[:2],r['effective_grip']['layer_m'])
        for arm in old.grip.ARMS:
            check(sorted(v['node'] for v in contacts[arm])==sorted(row[arm]['ids']) and len(deep[arm])>=2,
                  'support lost in motion')
            stats[arm]['min_deep_nodes'] = min(stats[arm]['min_deep_nodes'],len(deep[arm]))
    for arm in old.grip.ARMS:
        common = set.intersection(*(set(x[arm]['ids']) for x in track))
        depth = min(x[arm]['deepest_mm'] for x in track)
        check(len(common)>=3 and depth>=2.5,'lost grasp')
        stats[arm].update(retained=len(common),deepest_mm=depth)
    stats['steps'] = len(nodes)
    return stats,nodes,axes


def initial_bite(exp,folder,log,r,stroke):
    # First checkpoint precedes all further actions. The final edge list can now include a second cut.
    row,item = log['advanced'],log['bite']
    before,after = item['before'],item['after']
    stamp = item['stamp']
    token = live.Permit(row).spend(row,row['stamp'],195,10,log['pair']['sensor'],
                                   before['psm2']['q'],before['psm2']['joints'])
    check(item['issued'] and item['ticket']==token and item['value']==0. and
          before==log['stroke']['after'] and item['steps']==203 and stamp==r['monitor'][202]['time_s']
          and abs(stamp-row['stamp']-.4)<1.e-7 and before['psm2']['q']==after['psm2']['q']
          and all(before[k]==after[k] for k in ('psm1','psm3')) and after['psm2']['joints']==[0.,0.],
          'unbound initial closure')
    checkpoint = r['checkpoints']['visual_bite']
    stats,state = checkpoint['stats'],checkpoint['edges']
    events = stats['cut_events']
    exact = sorted([i,i+d] for i in (11,35,59) for d in (1,25))
    lost = old.damage(read(folder/'uncut.json'),read(folder/'final.json'))['lost']
    good = (state==dict(prefix_rows=3,farthest_row_end=3,farthest_partial_row_end=3,newly_dead_edges=6)
            and checkpoint['t']==stamp and checkpoint['closures']==1 and len(events)==1
            and events==r['tissue']['cut_events'][:1] and events[0]['t']==row['stamp']
            and not stats['torn'] and stats['cut']+stats['seam_releases']==6
            and stroke['actual']['lost']==exact and all(k in lost for k in exact))
    return dict(lost=exact,passed=good,edges=state,events=events,stamp=stamp,
                native_cut=stats['cut'],seam=stats['seam_releases'])


def first_history(exp,folder,batch,log,r,pred,models,selection,runtime,physical):
    original = old.stage.original
    audit = original.audit
    def scope(*args):
        prior = original.motions
        def motions(records,*params):
            check(records==r['moves'],'different motion history')
            return prior(records[:8],*params)
        with patch.object(original,'motions',motions):
            return audit(*args)
    with patch.object(original,'audit',scope),patch.object(old,'closure',initial_bite):
        return base.first_history(exp,folder,batch,log,r,pred,models,selection,runtime,physical)


def optical_motion(exp,folder,batch,log,r,pred,first_edges):
    model,limits,protocol = old.reach.constants()
    station,settings = batch['station'],batch['binding']['settings']
    moves = r['moves']
    def confirm(plan,views,rows,station,model):
        return control.policy.closed_start(log['observations']['settled'],plan,views,rows,station,
                                           model,limits,protocol,settings)
    sub = dict(r,moves=moves[:8],monitor=r['monitor'][:265])
    with patch.multiple(live.path,plan=session.approach,confirm=confirm):
        route = base.continuation(exp,batch,log,sub,pred,first_edges)
    adjusted = log['adjustment']
    follow = log['follow']
    actions = follow['actions']
    check(adjusted['issued']==(len(moves)>=9) and not (actions and not adjusted['confirmed'])
          and len(actions)<=len(session.COMMANDS),'unexpected command count')
    result = dict(approached=route['issued'],adjusted=adjusted['issued'],confirmed=adjusted['confirmed'],
                  actions=len(actions),opened=bool(actions),advanced=len(actions)>=2,images={},positions=[])
    if not adjusted['issued']:
        check(not route['confirmed'] and not any(k in log for k in session.prior.TAGS+control.EXTRA),
              'missing adjusted command')
        if all(k in pred['landmarks'] for k in control.NEAR):
            try:
                confirm(route['plan'],[pred['landmarks'][k] for k in control.NEAR],
                        [log[k] for k in control.NEAR],station,model)
            except ValueError as exc:
                check(str(exc)==r['error'],'different near refusal')
            else:
                raise ValueError('unexpected near stop')
        return result
    check(route['confirmed'] and adjusted['proposal']==route['evidence'] and moves[8]['accepted']
          and moves[8]['closed'] and moves[8]['q']==adjusted['proposal']['goal_q']
          and adjusted['before']==log['continuation']['after'] and adjusted['steps']==280
          and adjusted['start']==log['next_confirm']['stamp'] and adjusted['end']==r['monitor'][279]['time_s']
          and all(adjusted['before'][a]==adjusted['after'][a] for a in old.grip.ARMS)
          and np.allclose(adjusted['after']['psm2']['q'],moves[8]['q'],atol=1.e-6,rtol=0.),
          'changed closed start')
    for i,k in enumerate(session.prior.TAGS):
        if k not in log:
            check(not adjusted['confirmed'],'missing adjusted readings')
            return result
        row = log[k]
        old.shutter.validate(row['shutter'],log['pair']['sensor'],row['stamp'],15+i,'work')
        session.prior.session(row['lens'],15+i)
        check(row['q']==adjusted['after']['psm2']['q'] and row['jaws']==[0.,0.]
              and row['steps']==280+i and row['stamp']==r['monitor'][279+i]['time_s'],'changed adjusted view')
        if not row['consumed']:
            check(not adjusted['confirmed'] and len(r['monitor'])==280+i,'continued after missing support')
            return result
    try:
        proof = control.prepare(dict(log,landmarks=pred['landmarks']),station,model,limits,protocol,settings)
    except ValueError as exc:
        check(not adjusted['confirmed'] and str(exc)==r['error'] and not actions,'changed adjusted refusal')
        return result
    check(adjusted['confirmed'] and proof==follow['proof'],'changed second stroke')
    before = adjusted['after']
    values = (.5,proof['end_q'],0.,proof['q'],route['plan']['goal_q'],route['plan']['start_q'])
    index = 9
    for i,action in enumerate(actions):
        pos,serial,step,verb,jaw = session.COMMANDS[i]
        end = (284,299,307,322,337,352)[i]
        after = action['after']
        check(action['position']==pos and action['serial']==serial and action['before']==before
              and action['start']==r['monitor'][step-1]['time_s'] and action['end']==r['monitor'][end-1]['time_s']
              and action['name']==verb and action['steps']==end and action['value']==values[i]
              and all(before[a]==after[a] for a in old.grip.ARMS)
              and np.allclose(after['psm2']['joints'],.5 if i<2 else 0.,atol=1.e-6,rtol=0.),
              'changed action or support')
        if jaw is None:
            move = moves[index]
            index += 1
            check(move['q']==values[i] and move['accepted'] and move['closed']==(i!=1)
                  and np.allclose(after['psm2']['q'],move['q'],atol=1.e-6,rtol=0.),'unmatched tool readback')
        else:
            check(before['psm2']['q']==after['psm2']['q'],'jaw moved during actuation')
        cp = r['checkpoints']['visual_follow_'+str(i)]
        check(cp['t']==action['end'] and cp['closures']==1+int(i>=2)
              and cp['edges']==(first_edges if i<2 else r['checkpoints']['visual_follow_2']['edges']),
              'unexplained damage or missing timestamp')
        result['positions'].append(after['psm2']['q'])
        before = after
    check(index==len(moves),'missing action record')
    for i,k in enumerate(control.EXTRA):
        if k not in log:
            check(len(actions)<(1,2,6,6)[i],'missing WORK capture')
            continue
        row = log[k]
        old.shutter.validate(row['shutter'],log['pair']['sensor'],row['stamp'],17+i,'work')
        session.session(row['lens'],17+i)
        pose = actions[min(i,1) if i<2 else 5]['after']['psm2']
        check(row['q']==pose['q'] and row['jaws']==pose['joints'] and
              row['clock']==live.clock.assess(row['consumed'],row['elapsed_ms']),'changed optical evidence')
        result['images'][k] = row['clock']
        if k in pred['landmarks']:
            try:
                decision = control.inspect_image(row,pred['landmarks'][k],proof,i,station,model)
            except ValueError as exc:
                check(not row['consumed'] and r['error']==str(exc),'unmatched image refusal')
            else:
                check(row['consumed'] and decision==row['decision'],'different open or return reading')
        else:
            check(not row['consumed'] and not pred['hold'][k]['timing']['functional'],'missing optical call')
        if not row['consumed']:
            check(len(r['monitor'])==row['steps'] and not follow['complete'],'moved after image refusal')
            return result
    return result


def grade_slot(exp,name,batch,first,second,models,selection,runtime):
    folder = exp.OUT/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    physical = mechanics(exp,folder,log,r,batch)
    data = first_history(exp,folder,batch,log,r,first,models,selection,runtime,physical)
    steps = dict(zip(control.EXTRA,control.STEPS,strict=True),staged=280,staged_confirm=281)
    with patch.object(live,'ORDER',session.ORDER),patch.dict(live.source.STEPS,steps):
        data['hold'],data['targets'] = base.holds(exp,batch,log,r,second,physical[1])
    data['path'] = optical_motion(exp,folder,batch,log,r,second,data['bite'] and data['bite']['edges'])
    data['closures'] = log['closures']
    data['stationary'] = log['functional_clocks']
    data['second_cut'] = None
    if log['closures']==2:
        model = old.reach.constants()[0]
        u,v = physical[2][:2]
        nodes = physical[1][298]
        q0,q1 = [model.pose(np.array(q)) for q in data['path']['positions'][:2]]
        front = nodes[3,11:13].mean(0)
        travel = live.path.distance(q0[:,3],q1[:,3])
        aligned = all(live.path.stage.alignment(model,p,front,u,v)['admissible'] and
            old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (q0,q1))
        room = min(live.path.clearance(model,q1,n,v) for n in nodes[5,11:13])-.30
        events = r['tissue']['cut_events']
        original,final = read(folder/'uncut.json'),read(folder/'final.json')
        exact = previous.native.exact(final,5)
        observed = previous.native.describe(final,exp.first.cut.DamageBaseline(original))
        check(len(events)==2 and events[1]['t']==log['second_arrival']['stamp']
              and events[1]['arm']=='psm2' and events[1]['constraints']>0
              and r['checkpoints']['visual_follow_2']['stats']['cut_events']==events
              and observed['lost']==r['tissue']['cut']+r['tissue']['seam_releases'],'unbound second event')
        data['second_cut'] = dict(observed,exact=bool(exact),travel_mm=travel,aligned=bool(aligned),
            room_mm=room,passed=bool(exact and aligned and room>0. and .2<=travel<=2.
                                   and (q1[:,3]-q0[:,3])@v>0.))
    elif log['closures']:
        check(previous.native.exact(read(folder/'final.json'),3),'uncommanded damage after first bite')
    data['verified'] = verified(data)
    return data


def verified(row):
    path = row['path']
    return bool(row['outcome']=='completed' and row['closures']==2 and row['aligned']
        and row['support']['steps']==353 and len(row['observations'])==8
        and all(v['replay'] and v['accepted'] and v['accurate'] for v in row['observations'].values())
        and all(row['observations'][k]['prediction']['passed'] for k in old.stage.original.ADJUSTED)
        and all(row['observations'][k]['fixture']['tool'] and row['observations'][k]['angles']['admissible']
                for k in old.stage.original.CLOSE)
        and row['binding']['accepted'] and row['binding']['matched'] and row['binding']['negatives']==6
        and all(row[k]['passed'] for k in ('opening','arrival','stroke','bite','second','second_cut'))
        and row['retraced']==3 and len(row['parked'])==2 and all(v['passed'] for v in row['parked'].values())
        and path['actions']==6 and path['confirmed'] and list(path['images'])==list(control.EXTRA)
        and all(k['functional'] for k in path['images'].values())
        and list(row['hold'])==list(session.ORDER) and all(v['verified'] for v in row['hold'].values())
        and all(row['targets'][k]['prefix']==5 for k in control.POST))


def summarize(rows):
    check(list(rows)==SLOTS,'missing attempted trial')
    values = list(rows.values())
    for row in values:
        p = row['path']
        check(row['verified'] is verified(row) and row['closures'] in (0,1,2)
              and bool(row['bite'])==bool(row['closures']) and bool(row['second_cut'])==(row['closures']==2)
              and (p['actions']>=3)==(row['closures']==2) and p['opened']==(p['actions']>0)
              and p['advanced']==(p['actions']>1) and list(row['hold'])==list(session.ORDER[:len(row['hold'])])
              and all(row['support'][a]['retained']>=3 and row['support'][a]['min_deep_nodes']>=2
                      and row['support'][a]['deepest_mm']>=2.5 for a in old.grip.ARMS),'inconsistent motion')
        if row['second_cut']:
            b = row['second_cut']
            check(b['exact']==(b['prefix']==b['partial']==b['farthest']==5 and b['lost']==10
                  and not b['off_centre']) and (not b['passed'] or (b['exact'] and b['aligned']
                  and b['room_mm']>0. and .2<=b['travel_mm']<=2.)),'wrong two-stroke result')
        for event in (*row['stationary'].values(),*row['hold'].values(),*p['images'].values()):
            check(all(event[k]==v for k,v in live.clock.assess(event['functional'],event['ms']).items()),
                  'incorrect time comparison')
    holds = [v for r in values for v in r['hold'].values()]
    total = sum(r['verified'] for r in values)
    return dict(slots=len(rows),first_bites=sum(bool(r['bite'] and r['bite']['passed']) for r in values),
                reviews=sum(bool(r['second'] and r['second']['passed']) for r in values),
                steps=sum(r['support']['steps'] for r in values),
                minimum_deepest_mm=min(r['support'][a]['deepest_mm'] for r in values for a in old.grip.ARMS),
                path={k:sum(r['path'][k] for r in values) for k in
                      ('approached','adjusted','confirmed','opened','advanced')},
                second_bites=sum(r['closures']==2 for r in values),
                exact_second=sum(bool(r['second_cut'] and r['second_cut']['exact']) for r in values),
                verified_hold=sum(v['verified'] for v in holds),hold=clocks(v['ms'] for v in holds),
                visits=clocks(r[k]['elapsed_ms'] for r in values for k in ('binding','second') if r[k]),
                extra=clocks(v['ms'] for r in values for v in r['path']['images'].values()),
                verified=total,passed=total==4,authority=False,qualification=False,new_families=0,
                stops={k:r['error'] for k,r in rows.items() if r['outcome']!='completed'})


def score(exp,pin):
    batch,first,second = replay.verify(exp,pin)
    root = exp.OUT/'continuation'
    models,selection = old.bind.host.parameters()
    runtime = old.stage.native.LuaRuntime()
    with patch.dict(old.shutter.VIEWS,work=old.window.VIEW),patch.dict(old.host.packet.VIEWS,work=old.window.VIEW):
        rows = {n:grade_slot(exp,n,batch,first[n],second[n],models,selection,runtime) for n in SLOTS}
    report = summarize(rows)
    replay.verify(exp,pin)
    emit(root/'scores.json',rows)
    emit(root/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(root/'scores.json'),
                                  scorer=sha(Path(__file__))))
    print(report,flush=True)
    print('seal',sha(root/'summary.json'),flush=True)
