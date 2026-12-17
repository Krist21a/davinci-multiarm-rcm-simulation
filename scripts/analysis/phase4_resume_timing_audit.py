"""Recheck physical V9 motion receipts at the actual simulation steps, including the pause."""
from unittest.mock import patch

import numpy as np

import phase4_chain_audit as previous
from phase4_chain_audit import (prior,session,chain,live,paired,control,old,sha,read,check,SLOTS,
                                progress,entry,ARMS,mechanical)
import phase4_resume_view as action
from phase4_resume_view import clock,camera,paused

AT = (195,299,clock.base_step(2)+50,clock.base_step(3)+50)
FINISH = clock.base_step(4)+15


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
    check(128<len(track)==len(monitor)==len(nodes)==len(tcp)<=FINISH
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
    return stats,nodes,tcp,axes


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
            step = clock.base_step(n)+chain.STEPS[i]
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
            start = clock.base_step(n)+dt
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


def station(exp,log,batch,pair,n):
    if n!=2 or 'field_reference' not in log:
        return previous.station(exp,log,batch,pair,n)
    # The old comparison uses the final pose because there was no intervening camera command.
    # Here the first wide exposure is recorded at the actual return, before any fixture change.
    ref = log['field_reference']
    at = camera.feedback.Exposure(**dict(ref['instant'],ecm=tuple(ref['instant']['ecm'])))
    check(at.tick==353 and at.epoch==0 and at.ecm==action.HOME and ref['serial']==0
          and at.stamp==pair['stamp'] and at.sensor==pair['sensor'] and ref['before']==ref['after']
          and log['field']['frames'][0]=='field_reference','wrong pre-fixture witness')
    pose = camera.check_proof(ref['before'],at,pair['render_targets']['wide'])
    measured = session.station(pose)
    check(measured==pair['returned'],'different second return')
    if log['field']['complete']:
        later = log.get('before_fourth',log['station_audit'])
        exp.at(exp.sensor.validate_camera(later),batch['station'])
        if not log['field']['moves']:
            check(later==measured,'uncommanded camera drift')
    # The very next exposure after this return precedes the disturbance.
    return previous.station(exp,dict(log,before_fourth=measured),batch,pair,n)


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
                           performance=paused.clocks(wide,pair['narrow']),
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
        check(chain.withdrawal(veto,proof)==item['q'] and item['steps']==FINISH,'unbound withdrawal')
    return visits


def terminal(d,r,steps):
    if not d['released']:
        return False
    checkpoints = r['checkpoints']
    item = d['withdrawal']
    move = r['moves'][-1]
    check(d['closed'] and d['ready'] and d['returned'] and d['mode']==session.MODE
          and d['state']=='WITHDRAWN_AND_RELEASED' and r['phase']=='complete' and steps==FINISH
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
    return bool(row['outcome']=='completed' and row['recovery']['confirmed'] and row['released'] and row['closures']==4
                and row['support']['steps']==FINISH and row['damage']['exact'] and len(events)==4
                and all(v['passed'] and v['exact'] for v in events)
                and list(row['visits'])==list(chain.VISITS) and all(v['matched'] for v in row['visits'].values())
                and len(row['hold'])==34 and all(v['verified'] for v in row['hold'].values())
                and len(row['entry'])==8 and all(v['functional'] and v['accurate'] for v in row['entry'].values()))


def entry_receipts(log):
    # The former standalone task ended on exposure nine at park. In the chain the lens
    # stays at WORK for all eight entry images. Open, advanced and park have their own
    # receipts, and "returned" belongs to the final withdrawal at the final monitored step.
    stage = previous.old.stage
    obs = log['observations']
    order = previous.entry.PREFIX
    check(log['restored'] is True and obs and list(obs)==list(order[:len(obs)])
          and (not log['returned'] or len(obs)==len(order) and log['ready'] and log['released']
               and log['withdrawal']['steps']==FINISH),'incomplete chained camera session')
    for i,row in enumerate(obs.values(),1):
        stage.lens.validate_session(row['lens'],i)
        shot = row['shutter']
        check(shot['serial']==i and all(stage.shutter.matches(shot[k],stage.lens.WORK)
              for k in ('before','during','after')),'changed entry WORK lens')
