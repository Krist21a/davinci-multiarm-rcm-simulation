"""Score sealed optical decisions against independently recorded P1 simulator histories."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_chain_replay as replay
from phase4_chain_replay import (predict,prior,session,chain,live,paired,control,old,read,sha,check,emit,SLOTS)
import run_phase4_route_review as route

entry,progress = chain.entry,chain.progress
mechanical = prior.original
native = mechanical.previous.native
ARMS = old.grip.ARMS
PHYSICAL = ('visual_bite','visual_follow_2','visual_step_3_4','visual_step_4_4')
AT = (195,299,403,507)


def support(exp,folder,d,r,batch):
    track,monitor = r['tracking'],r['monitor']
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==d['registration_sha256']
          and d['slot']==folder.name and r['run_sha256']==sha(folder/'run.json')
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and d['restored'] is True
          and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and d['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and not d['authorized'] and d['closures'] in range(5)
          and r['passed']==(r['outcome']=='completed')==d['released'] and not r['tissue']['torn'],
          'unregistered session, display, outcome or damage')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<len(track)==len(monitor)==len(nodes)==len(tcp)<=576
          and old.pairs.joint.digest(nodes,tcp,*axes[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name]
          and all(not a['failures'] and not a['collision_blocks'] and a['max_drift_m']<=.0005 for a in r['rcm'])
          and all(all(h['state']=='stable' for h in m['health'].values()) for m in monitor),
          'invalid support archive, RCM or contacts')
    end = min(249,len(nodes))
    stats = old.support(dict(r,tracking=track[:end],monitor=monitor[:end]),nodes[:end],axes)
    policy = old.grip.fixture.parent.joint.pilot.parent.policy
    for i in range(249,len(nodes)):
        row,sample = track[i],monitor[i]
        check(row['time_s']==sample['time_s']>track[i-1]['time_s'] and
              row['closures']==sample['closures']==sum(i>=t for t in AT),'step or closure mismatch')
        found = policy.supports(nodes[i],sample['contacts'],*axes[:2],r['effective_grip']['layer_m'])
        for arm in ARMS:
            check(sorted(x['node'] for x in sample['contacts'][arm])==sorted(row[arm]['ids'])
                  and len(found[arm])>=2,'lost opposed contact')
            stats[arm]['min_deep_nodes'] = min(stats[arm]['min_deep_nodes'],len(found[arm]))
    for arm in ARMS:
        common = set.intersection(*(set(x[arm]['ids']) for x in track))
        minimum = min(x[arm]['deepest_mm'] for x in track)
        check(len(common)>=3 and minimum>=2.5,'lost grasp')
        stats[arm].update(retained=len(common),deepest_mm=minimum)
    stats.update(steps=len(nodes),max_drift_mm=1000.*max(a['max_drift_m'] for a in r['rcm']))
    return stats,nodes,axes


def damage(exp,folder,d,r,nodes,axes):
    original,final = read(folder/'uncut.json'),read(folder/'final.json')
    events = r['tissue']['cut_events']
    check(len(events)==d['closures']==r['tracking'][-1]['closures'],'unmatched closure')
    trace = []
    model = exp.first.reach.constants()[0]
    u,v = axes[:2]
    for i,event in enumerate(events):
        cp = r['checkpoints'][PHYSICAL[i]]
        opening,arrival = (('open','advanced'),control.OPEN,chain.tags(2)[4:6],chain.tags(3)[4:6])[i]
        step = AT[i]
        check(event['arm']=='psm2' and event['constraints']>0 and event['t']==d[arrival]['stamp']
              and d[arrival]['steps']==step and d[arrival]['consumed'] and d[opening]['consumed']
              and cp['closures']==i+1 and cp['stats']['cut_events']==events[:i+1]
              and cp['t']==r['monitor'][step+7]['time_s'] and not cp['stats']['torn'],
              'unbound scissor event')
        target = 3+2*i
        pose,end = [model.pose(np.asarray(d[k]['q'])) for k in (opening,arrival)]
        xyz = nodes[step-1]
        front = xyz[0 if i==0 else target-2,11:13].mean(0)
        travel = chain.distance(pose[:,3],end[:,3])
        room = min(chain.clearance(model,end,x,v) for x in xyz[target,11:13])-.30
        aligned = all(control.stage.alignment(model,p,front,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (pose,end))
        exact = cp['edges']==dict(prefix_rows=target,farthest_row_end=target,farthest_partial_row_end=target,
                                  newly_dead_edges=2*target)
        trace.append(dict(target=target,edges=cp['edges'],exact=exact,travel_mm=travel,room_mm=room,
                          aligned=bool(aligned),passed=bool(exact and room>0. and aligned and
                          .2<=travel<=(2. if i else 3.) and (end[:,3]-pose[:,3])@v>0.)))
    actual = native.describe(final,exp.first.cut.DamageBaseline(original))
    check(actual['lost']==r['tissue']['cut']+r['tissue']['seam_releases']
          and (trace or original==final),'unexplained damage')
    exact = native.exact(final,trace[-1]['target']) if trace else original==final
    return dict(actual,exact=bool(exact),events=trace)


def initial(exp,folder,batch,d,r,pred,runtime,nodes,axes):
    obs = d['observations']
    old.stage.receipts(d)
    model,limits,_ = old.reach.constants()
    seq = entry.Sequence(model,limits,batch['station'])
    check(list(d['guard_records'])==list(obs)==list(pred['work'])==list(entry.PREFIX[:len(obs)])
          and list(d['captures'])==list(obs),'changed initial observations')
    commands = []
    history = {}
    for i,(tag,row) in enumerate(obs.items()):
        shot = row['shutter']
        cp = r['checkpoints']['visual_'+tag]
        check(row['stamp']==d['captures'][tag]['stamp']==cp['t']==r['monitor'][entry.STEPS[i]-1]['time_s']
              and row['steps']==entry.STEPS[i] and not cp['closures'] and not cp['edges']['newly_dead_edges']
              and row['jaws']==[0.,0.] and shot['sensor']==obs['reference']['shutter']['sensor']
              and pred['work'][tag]['result']==row['call']['result'] and row['digest']==row['call']['result']['digest']
              and sha(folder/(tag+'.npz'))==d['captures'][tag]['sha256'],'wrong entry observation')
        old.shutter.validate(shot,shot['sensor'],row['stamp'],i+1,'work')
        if not row['consumed']:
            check(i+1==len(obs) and not r['passed'] and not d['spent'],'resumed after closed refusal')
            break
        old.guard(exp,d['guard_records'][tag],row)
        clock = entry.timing(row)
        decision = seq.observe(tag,row['stamp'],row['q'],row['digest'],row['call'])
        check(decision==row['decision'] and clock['functional'],'changed initial decision')
        q = seq.consume(row['stamp'],row['q'],True,row['ms'])
        if q is not None:
            commands.append(q)
        side = d['scoring_sidecars'][tag]['tcp'] if i>=2 else None
        point = nodes[entry.STEPS[i]-1,0,11:13].mean(0)
        kind = {'adjusted':'near','settled':'verify'}.get(tag,tag)
        report = old.stage.original.old.grade_point(kind,decision,point,axes,model,side)
        history[tag] = dict(clock,accurate=bool(report['accurate']))
    old.stage.original.motions(r['moves'][:3],commands,obs['reference']['q'],False)
    check(bool(pred['open'])==d['spent']==('open' in d) and bool(pred['advanced'])==('advanced' in d)
          and bool(d['closures'])==bool(d.get('bite',{}).get('issued')),'unmatched first opening')
    if d['spent']:
        last = obs['settled']
        ticket = entry.proposal(d['pair'],obs,last['stamp'],last['q'])
        check(d['opening']['ticket']==ticket and d['opening']['issued'] and d['opening']['value']==.5,
              'wrong first handoff')
        exp.gate.stationary(d['opening']['before'],d['opening']['after'])
    for i,tag in enumerate(('open','advanced')):
        if tag not in d:
            break
        row = d[tag]
        step = 180+15*i
        after = d['stroke' if i else 'opening']['after']['psm2']
        old.shutter.validate(row['shutter'],d['pair']['sensor'],row['stamp'],9+i,'work')
        old.guard(exp,d[tag+'_guard'],row)
        check(row['steps']==step and row['digest']==pred[tag]['result']['digest'] and
              pred[tag]['result']==row['call']['result'] and row['q']==after['q'] and row['jaws']==after['joints'],
              'wrong open pose')
        if row['consumed']:
            clock = live.clock.observation(row,tag,ticket,d['pair']['sensor'],after['q'],after['joints'],
                                           r['monitor'][step-1]['time_s'],step,d[tag+'_guard'])
            check(clock==d['functional_clocks'][tag] and clock['functional'],'changed stationary decision')
            if i:
                check(exp.arrival(row,d['open'],batch['station'],model,ticket['review']+ticket['exposures'])
                      ==row['decision'],'different first arrival')
    if d['closures']:
        stroke = old.stroke(folder,d,r,runtime)
        event = mechanical.initial_bite(exp,folder,d,r,stroke)
        check(stroke['passed'] and event['passed'] and
              old.reverse(d,dict(r,moves=r['moves'][:7]),event)==3,'wrong first stroke')
        for i,tag in enumerate(paired.review.EYES):
            if tag not in d:
                break
            row = d[tag]
            old.guard(exp,d[tag+'_guard'],row)
            old.shutter.validate(row['shutter'],d['pair']['sensor'],row['stamp'],11+i,'work')
            check(row['call']['result']==pred[tag]['result'] and row['ms']==sum(row['parts_ns'])*1.e-6
                  and row['stamp']==r['monitor'][247+i]['time_s'] and row['q']==d['reverse'][-1]['after']['psm2']['q']
                  and row['clock']==live.clock.assess(row['consumed'],row['ms']),'different parked WORK')
    return history


def continuation(exp,batch,d,r,second,extended,nodes):
    steps = dict(zip(control.EXTRA,control.STEPS,strict=True),staged=280,staged_confirm=281)
    with patch.object(live,'ORDER',session.tracked.ORDER),patch.dict(live.source.STEPS,steps):
        held,_ = mechanical.base.holds(exp,batch,d,r,second,nodes)
    prior.recoveries(d,second,held)
    event = r['checkpoints'].get('visual_bite')
    path = mechanical.optical_motion(exp,exp.OUT/d['slot'],batch,d,dict(r,moves=r['moves'][:13]),second,
                                     event and event['edges'])
    check(list(extended)==list(d['cycles']),'missing continuation')
    model,limits,protocol = exp.first.reach.constants()
    pose = batch['station']
    settings = batch['binding']['settings']
    cursor = min(13,len(r['moves']))
    for key,repeat in extended.items():
        n,cycle = int(key),d['cycles'][key]
        tags = chain.tags(n)
        check(cycle.get('approach')==chain.approach(d,n,pose,model,limits)
              and list(cycle['hold'])==list(repeat['hold'])==list(tags[:len(repeat['hold'])])
              and list(cycle['images'])==list(repeat['images']),'changed motion or observation schedule')
        for i,(tag,event) in enumerate(cycle['hold'].items()):
            fresh = repeat['hold'][tag]
            row = d[tag]
            step = 145+104*n+chain.STEPS[i]
            old.shutter.validate(row['shutter'],d['pair']['sensor'],row['stamp'],5+8*n+i,'work')
            session.session(row['lens'],5+8*n+i)
            observation = fresh['reply']['current']
            view = live.source.sensor.visibility.inspect(observation)
            ok = fresh['timing']['functional']
            check(all(event.get(k)==fresh.get(k) for k in ('reply','ids','adjacent','initial_reply'))
                  and event['timing']==live.clock.assess(ok,event['timing']['ms'])
                  and event['ids'][0]==held['arrival']['ids'][0] and step==row['steps']
                  and row['stamp']==r['monitor'][step-1]['time_s']
                  and (ok or not row['consumed'] and step==len(nodes) and not r['passed']),
                  'unreproduced support or continued after refusal')
            physical = live.source.review.grade(observation['measurement'],nodes[143],nodes[step-1])
            held[tag] = dict(event['timing'],ids=event['ids'],action=view['action'],rows=view['rows'],
                             physical=physical,verified=bool(ok and view['good'] and physical and physical['agrees']))
            if not ok:
                break
            frame = cycle['images'][tag]
            check(frame['result']==repeat['images'][tag]['result'] and frame['result']['digest']==row['digest']
                  and row['clock']==live.clock.assess(row['consumed'],row['clock']['ms']),'changed shot')
            if row['consumed']:
                if i<4:
                    chain.path.observe(frame,row,pose,model,'near')
                else:
                    check(row['decision']==chain.inspect(row,frame,cycle['proof'],n,i,pose,model),
                          'changed blade reading')
            else:
                check(not r['passed'] and len(nodes)==step,'continued without an image')
        if 'near' in cycle:
            check(cycle['near']==chain.near(d,n,pose,model,limits,protocol,settings),'changed near plan')
        if 'proof' in cycle:
            check(cycle['proof']==chain.prepare(d,n,pose,model,limits),'changed staged plan')
        before = d[chain.VISITS[n]]['guards'][-1]['arms']
        for i,action in enumerate(cycle['actions']):
            dt,j,duration,jaw = chain.ACTIONS[i]
            start = 145+104*n+dt
            end = start+duration
            after = action['after']
            check(j<=len(cycle['hold']) and all(d[k]['consumed'] for k in tags[:j])
                  and action['before']==before and action['position']==15+10*(n-2)+i
                  and action['serial']==4+8*n+j and action['start']==r['monitor'][start-1]['time_s']
                  and action['end']==r['monitor'][end-1]['time_s'] and action['steps']==end
                  and action['value']==chain.motion(cycle,i) and all(after[a]==before[a] for a in ARMS)
                  and np.allclose(after['psm2']['joints'],.5 if i in (2,3) else 0.,rtol=0.,atol=1.e-6),
                  'changed motion receipt')
            if jaw is None:
                rec = r['moves'][cursor]
                cursor += 1
                check(rec['q']==action['value'] and rec['accepted'] and rec['closed']==(i!=3)
                      and np.allclose(after['psm2']['q'],rec['q'],atol=1.e-6,rtol=0.),'different travel')
            else:
                check(before['psm2']['q']==after['psm2']['q'],'tool moved during jaw actuation')
            before = after
    check(cursor+int('withdrawal' in d)==len(r['moves']),'unexplained motion')
    return held,path


def routes(pair,n):
    skin = [i for i,e in enumerate(route.route.parent.catalog()[1],1) if 'Patient_Skin' in e]
    model = route.route.parent.topology()
    counts = []
    check(len(pair['route_audit'])==2,'incomplete camera route')
    for i,command in enumerate(pair['route_audit']):
        check(command['stamp']==pair['stamp'] and command['serial']==2*n+1+i and command['filtered'] is True
              and command['forward'] is (i==0) and command['accepted'] is True and 'fault' not in command
              and len(command['rows'])==9,'invalid camera motion')
        for item in command['rows']:
            expected = sorted(skin+route.route.parent.selection(item['matrices'],model))
            check(item['accepted'] is True and sorted(item['selection'])==expected,'missing collision check')
            counts.append(len(expected))
    return counts


def station(exp,log,batch,pair,n):
    item = log['follow'] if n==2 else log['cycles'][str(n-1)]
    work = log['measured_progress'] if n==2 else item['work']
    park = 'second_park' if n==2 else chain.tags(n-1)[-1]
    next_pose = log.get('before_'+chain.VISITS[n+1],log['station_audit']) if n<4 else log['station_audit']
    check(pair['returned']==next_pose and pair['pose']==batch['binding']['review']
          and pair['sensor']==log['pair']['sensor'] and pair['work']==work
          and pair['stamp']==log[park]['stamp'] and list(pair['frames'])==list(exp.KINDS),
          'unbound parked station')
    exp.at(exp.sensor.validate_camera(pair),batch['review'])
    guards = pair['guards']
    check(len(guards)==5+int(pair['accepted']) and guards[0]['actual']==log['before_'+chain.VISITS[n]]
          and guards[-1]['actual']==pair['returned'],'incomplete camera guards')
    for i,g in enumerate(guards):
        home = i in (0,len(guards)-1)
        exp.at(exp.sensor.validate_camera(g['actual']),batch['station'] if home else pair)
        exp.sync.review.validate(g['sample'],True,pair['stamp'])
        check(g['arms']==item['actions'][-1]['after']
              and g['pose']==(batch['binding']['camera'] if home else pair['pose'])
              and (home or g['sample']['digest']==guards[1]['sample']['digest']),'changed station')
    targets = pair['render_targets']
    proofs = pair['render_proofs']
    matrix = np.column_stack((pair['cam_R'],pair['cam_t'])).ravel()
    check(len(proofs)==2 and targets==log['second']['render_targets']==log['pair']['render_targets']
          and pair['elapsed_ms']>=sum(pair['acquisition_ms'])+sum(g['sample']['ns'] for g in guards)*1.e-6,
          'different surfaces or clock')
    for i,kind in enumerate(exp.KINDS):
        p = proofs[i]
        check(p['kind']==kind and p['serial']==2*n+1+i and p['stamp']==pair['stamp'],'changed surface order')
        session.resident.validate(p['proof'],pair['sensor'],targets[kind],matrix)
        with patch.object(session.core,'camera',exp.camera):
            verify = session.prior.receipt if n==2 else session.receipt
            verify(pair['frames'][kind]['shutter'],pair['sensor'],pair['stamp'],2*n+1+i)
    return routes(pair,n)


def paired_decisions(exp,batch,d,measured,pred):
    model,limits,_ = exp.first.reach.constants()
    veto = paired.host.Veto(*paired.host.parameters())
    visits = {}
    pairs = pred['pairs']
    calls = ([d['anchor']] if 'anchor' in d else [])+[d[k]['call'] for k in paired.review.EYES if k in d]
    calls += d.get('post_gauge',[])
    for c in d['cycles'].values():
        calls += c['gauge']
    check(list(pairs)==list(chain.VISITS[:len(pairs)])==[k for k in chain.VISITS if k in d]
          and len(calls)<=len(pred['gauge']) and all(x['result']==y['result'] for x,y in zip(calls,pred['gauge'])),
          'missing review or changed span')

    def core(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms') and k!='post_bite_mm'}

    for n,(key,fresh) in enumerate(pairs.items()):
        pair = d[key]
        wide,detail = pair['wide'],pair['narrow']['result']
        check(core(fresh['wide'])==core(wide) and fresh['narrow']['result']==detail
              and all(pair[z]==fresh[z] for z in ('wide_hash','narrow_hash')),'changed review pixels')
        if n==0:
            work = entry.credential({k:d['observations'][k] for k in entry.PREFIX[:3]})
        elif n==1:
            work = session.first_witness(d)
        elif n==2:
            work = progress.witness(d['anchor'],d['observations']['arrival'],d['second']['work'],
                d['second_arrival'],measured['landmarks']['second_arrival'],[d[k] for k in control.POST],
                d['post_gauge'],2)
        else:
            work = chain.work(d,n-1)
        if n>=2:
            station(exp,d,batch,pair,n)
        else:
            exp.RESIDENT.stations(pair,key)
        try:
            verdict = paired.reconcile(veto,pair,work,n)
        except paired.fsm.Stop as exc:
            check(not pair['accepted'] and str(exc)==pair['refusal'] and n+1==len(pairs)
                  and d['closures']==n and not d['released'],'unexplained refusal')
        else:
            check(pair['accepted'] and (pair['committed'] if not n else
                  pair['verdict']==dict(vars(verdict),token=list(verdict.token))),'different REVIEW verdict')
        mm = wide.get('s_hat_mm')
        interval = wide.get('interval_mm')
        target = 2*n+1 if n else 0
        values = [work['mm'],work['post_mm'],mm,detail.get('mm')] if n else []
        visits[key] = dict(accepted=pair['accepted'],prefix=detail['prefix'],measurements=values,
                           wide=wide['action'],narrow=detail['decision'],interval=interval,
                           covers=bool(interval and interval[0]<=target<=interval[1]),
                           clocks=paired.clocks(pair),elapsed_ms=pair['elapsed_ms'],
                           matched=bool(pair['accepted'] and detail['prefix']==target
                                        and all(abs(v-target)<=.80 for v in values)))
        if not pair['accepted']:
            break
        if not n and 'open' in d and d['open']['consumed']:
            with patch.object(exp.gate,'valid',live.functional):
                decision = exp.inspect(d['open'],d['observations']['settled'],d['opening']['ticket'],
                                       batch['station'],model,limits,veto)
            check(decision==d['open']['decision'] and veto.phase=='review','different first displacement')
        if n in (1,2,3):
            cycle = d['follow'] if n==1 else d['cycles'].get(str(n),{})
            cap = d.get('reserve') if n==1 else cycle.get('reserve')
            if cap:
                keys = control.STAGED if n==1 else chain.tags(n)[2:4]
                images = measured['landmarks'] if n==1 else cycle['images']
                check(cap==progress.reserve(veto,cycle['proof'],[images[k] for k in keys],[d[k] for k in keys],
                                            batch['station'],model),'unverified advance limit')
            else:
                check(len(cycle.get('actions',[]))<=(0 if n==1 else 2) and n==d['closures'],
                      'continued without clearance')
    if 'withdrawal' in d:
        item = d['withdrawal']
        # JSON represents token tuples as arrays. Verify both representations before use.
        check(d['fifth']['verdict']==dict(vars(veto.last),token=list(veto.last.token)),'wrong terminal verdict')
        proof = dict(d,fifth=dict(d['fifth'],verdict=vars(veto.last)))
        check(chain.withdrawal(veto,proof)==item['q'] and item['steps']==576,'unbound withdrawal')
    return visits


def terminal(d,r,steps):
    if not d['released']:
        return False
    checkpoints = r['checkpoints']
    item = d['withdrawal']
    move = r['moves'][-1]
    check(d['closed'] and d['ready'] and d['returned'] and d['mode']==session.MODE
          and d['state']=='WITHDRAWN_AND_RELEASED' and r['phase']=='complete' and steps==576
          and d['closures']==4 and move['accepted'] and move['closed'] and move['q']==item['q']
          and item['start']==d['fifth']['stamp'] and abs(item['end']-item['start']-.75)<1.e-7
          and item['before']==d['fifth']['guards'][-1]['arms'] and item['after']['psm2']['joints']==[0.,0.]
          and np.allclose(item['after']['psm2']['q'],move['q'],atol=1.e-6,rtol=0.)
          and all(item['after'][a]==item['before'][a] for a in ARMS),'unverified return')
    ready = checkpoints['visual_ready']
    for i in range(5):
        cp = checkpoints['release_'+str(i)]
        check(cp['closures']==4 and not any(cp['counts'].values()) and cp['edges']==ready['edges']
              and not cp['stats']['torn'] and cp['t']>ready['t'],'unverified release')
    return True


def verified(row):
    events = row['damage']['events']
    return bool(row['outcome']=='completed' and row['released'] and row['closures']==4
                and row['support']['steps']==576 and row['damage']['exact'] and len(events)==4
                and all(v['passed'] and v['exact'] for v in events)
                and list(row['visits'])==list(chain.VISITS) and all(v['matched'] for v in row['visits'].values())
                and len(row['hold'])==34 and all(v['verified'] for v in row['hold'].values())
                and len(row['entry'])==8 and all(v['functional'] and v['accurate'] for v in row['entry'].values()))


def summarize(rows):
    check(list(rows)==SLOTS,'missing attempts')
    for x in rows.values():
        events = x['damage']['events']
        check(x['verified']==verified(x) and len(events)==x['closures']
              and all(c['target']==3+2*i and (not c['passed'] or c['exact'] and c['aligned']
                      and c['room_mm']>0. and .2<=c['travel_mm']<=(2. if i else 3.)) for i,c in enumerate(events))
              and all(x['support'][a]['retained']>=3 and x['support'][a]['deepest_mm']>=2.5
                      and x['support'][a]['min_deep_nodes']>=2 for a in ARMS),'unsupported progress')
    values = list(rows.values())
    visits = [v for x in values for v in x['visits'].values()]
    controls = [v for x in values for v in x['clocks']]
    held = [v for x in values for v in x['hold'].values()]
    complete = sum(x['verified'] for x in values)
    return dict(slots=len(rows),steps=sum(x['support']['steps'] for x in values),
                minimum_deepest_mm=min(x['support'][a]['deepest_mm'] for x in values for a in ARMS),
                closures=[x['closures'] for x in values],
                exact=[sum(len(x['damage']['events'])>i and x['damage']['events'][i]['exact']
                           for x in values) for i in range(4)],
                verified_hold=sum(v['verified'] for v in held),hold=prior.clocks(v['ms'] for v in held),
                visits=len(visits),accepted=sum(v['accepted'] for v in visits),
                covered=sum(v['covers'] for v in visits),post_visits=sum(v['prefix']!=0 for v in visits),
                processing=prior.clocks(v['clocks']['processing']['ms'] for v in visits),
                roundtrip=prior.clocks(v['elapsed_ms'] for v in visits),work=prior.clocks(controls),
                withdrawals=sum(x['withdrawn'] for x in values),released=sum(x['released'] for x in values),
                verified=complete,passed=complete==len(SLOTS),authority=False,qualification=False,
                stops={k:r['error'] for k,r in rows.items() if r['outcome']!='completed'})


def score(exp,pin):
    batch,first,second,extra = replay.verify(exp,pin)
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (entry.development(),patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for name in SLOTS:
            folder = exp.OUT/name
            d,r = read(folder/'run.json'),read(folder/'result.json')
            stats,nodes,axes = support(exp,folder,d,r,batch)
            history = initial(exp,folder,batch,d,r,first[name],runtime,nodes,axes)
            held,path = continuation(exp,batch,d,r,second[name],extra[name].get('cycles',{}),nodes)
            visits = paired_decisions(exp,batch,d,second[name],extra[name])
            frames = list(d['observations'].values())+[d[k] for k in held if k not in d['observations']]
            clocks = [f.get('ms',f.get('elapsed_ms',f.get('clock',{}).get('ms'))) for f in frames]
            item = rows[name] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,closures=d['closures'],
                    damage=damage(exp,folder,d,r,nodes,axes),entry=history,hold=held,visits=visits,
                    withdrawn=bool('withdrawal' in d and d['ready']),released=terminal(d,r,len(nodes)),
                    clocks=[t for t in clocks if t is not None])
            item['verified'] = verified(item)
    report = summarize(rows)
    replay.verify(exp,pin)
    out = exp.OUT/'chain'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(mechanical.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
