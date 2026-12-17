"""Audit continuous physical increments, optical recovery and the original closed checkpoint."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_relax_replay as replay
from phase4_relax_replay import predict,session,live,read,sha,emit,check,SLOTS
from phase4_relax_session import drive,fixture,optical
import phase4_chain_audit as chain
import phase4_smooth_support as smooth
import phase4_relax_audit as prior
from phase4_relax_audit import physical,verified
from phase4_chain_distal_audit import entry_receipts,current

ARMS = drive.ARMS
old = chain.old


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
          and (not r['passed'] or d['state']=='SUPPORT_CONFIRMED_CLOSED' and d['recovery']['complete']
               and d['closed'] and not d['ready'] and r['phase']=='complete'),'wrong episode identity')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<n<=len(nodes)==len(r['monitor'])==len(tcp)<=517 and len(nodes)-n<=int(not r['passed'])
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
        contacts = r['monitor'][-1]['contacts']
        if all(len(contacts[a])>=3 for a in ARMS):
            support = policy.supports(nodes[-1],contacts,*axes[:2],r['effective_grip']['layer_m'])
            stats['last_deep'] = {a:[c['node'] for c in support[a]] for a in ARMS}
    return stats,nodes,tcp,axes


def movement(rec,tcp,u):
    """Prove the requested displacement with every intervening physical TCP and both readbacks."""
    waypoints,records = rec['events'],rec['increments']
    initial = tcp[352]
    check(np.array_equal(rec['initial'],initial) and np.array_equal(rec['axis'],u)
          and len(waypoints)<=42 and len(records)<=156 and rec['steps']==len(tcp),
          'wrong support history')
    at,travel,index,verified = 353,0.,0,0
    def result():
        return dict(verified_pairs=verified,physical_pairs=index//2,net_mm=travel*1000.,
                    actual_mm=(1000.*((tcp[-1,:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())
    def proof(rows,when):
        data = drive.readback(initial,u,travel,tcp[when-1])
        check(all(e['readback'] is e['accepted'] is True and e['end']==when
                  and abs(e['residual_mm']-data['distance_mm'][j])<1.e-8
                  and abs(e['net_mm']-data['displacement_mm'][j])<1.e-8
                  for j,e in enumerate(rows)),'wrong physical position')
    for i in range(0,len(waypoints),2):
        pair = waypoints[i:i+2]
        step,start = pair[0]['step_m'],pair[0]['start']
        check(at<=start<=len(tcp) and np.array_equal(tcp[at-1:start],
              np.broadcast_to(tcp[at-1],tcp[at-1:start].shape)) and len(pair)==2
              and all(x['start']==start and x['step_m']==step and x['first']==index
                      and x['kind']==a and x['closed'] is True and x['closures']==2
                      for a,x in zip(ARMS,pair,strict=True)),'unrecorded grasper movement')
        at = start
        for delta in smooth.increments(step):
            rows = records[index:index+2]
            check(all(e['kind']==a and e['step_m']==delta and abs(delta)<=.00005 and e['start']==at
                      and e['closed'] is True and e['closures']==2 and np.shape(e['q'])==(6,)
                      and np.isfinite(e['q']).all() for a,e in zip(ARMS,rows)),'wrong actuator command')
            if len(rows)<2 or not all(x['readback'] for x in rows):
                check(not rec['complete'] and rec['failed'] and index+len(rows)==len(records)
                      and i+2==len(waypoints) and not any(r['readback'] for r in pair)
                      and at<=len(tcp)<=at+2,'resumed after interrupted interpolation')
                return result()
            travel += delta
            index += 2
            at += 2
            check(at<=len(tcp),'unobserved actuator movement')
            drive.readback(initial,u,travel,tcp[at-2])
            proof(rows,at)
        check(all(x['last']==index for x in pair),'missing pair receipt')
        proof(pair,at)
        verified += 1
    check(index==len(records)==2*rec['epoch'] and np.array_equal(tcp[at-1:],
          np.broadcast_to(tcp[at-1],tcp[at-1:].shape)),'unexplained support motion')
    return result()


def recovery(d,r,repeated,nodes,tcp,u,case):
    source = d.get('recovery')
    out = dict(slot=case.slot,scenario=case.scenario,injected=False,confirmed=False,
               events=[],shots=[],movement=None,updates=0,requested_mm=0.)
    if source is None:
        check(not r['passed'] and not repeated,'missing checkpoint')
        return out
    point = fixture.checkpoint(d)
    check(point==source['checkpoint'] and source['observed']==list(repeated),'unbound rehearsal')
    if 'events' not in source:
        check(not r['passed'] and not repeated,'partial checkpoint')
        return out
    records = source['events']
    out.update(events=records,increments=source['increments'],movement=movement(source,tcp,u))
    if 'fixture_end' not in source:
        check(not r['passed'] and not repeated and not source['complete'],'resumed without injection')
        return out
    index = source['fixture_end']
    out['injected'] = fixture.receipt(case,records[:index])
    check(index==len(fixture.recipe(case)) and all(row['start']==353+12*(i//2)
          for i,row in enumerate(records[:index])),'changed ramp')
    serial = d['third']['sensor']
    def state(k,epoch):
        return optical.Instant(epoch,k,r['monitor'][k-1]['time_s'],serial,True,True,2)
    start = state(353+6*index,index//2)
    check(source['initial_view']==asdict(start),'unbound recovery initial instant')
    fsm = optical.Recovery(d['hold']['arrival']['ids'][0],start)
    prev = d['third']['guards'][-1]['arms']
    for i,(key,fresh) in enumerate(repeated.items()):
        row = d[key]
        actual = row['event']
        item = actual['reply']['current']['measurement']
        before = state(fsm.last.tick+1,fsm.last.epoch)
        check(row['before']==row['after']==asdict(before) and row['stamp']==before.stamp and
              row['arms']['psm2']==prev['psm2'] and all(row['arms'][a][k]==prev[a][k]
              for a in ARMS for k in ('jaw','joints')) and row['digest'] not in [d[k]['digest'] for k in
              source['observed'][:i]] and actual['reply']==fresh['reply'] and actual['ids']==fresh['ids']
              and actual['timing']==live.clock.assess(fresh['timing']['functional'],actual['timing']['ms'])
              and row['timing']==live.clock.assess(row['consumed'],row['timing']['ms'])
              and row['timing']['ms']>=actual['timing']['ms'],'changed support image, response or timer')
        old.shutter.validate(row['shutter'],serial,before.stamp,21+i,'work')
        session.s.session(row['lens'],21+i)
        shot = dict(tick=before.tick,measured=item,physical=physical(item,nodes,before.tick-1),
                    clock=row['timing'],read_clock=actual['timing'],consumed=row['consumed'])
        out['shots'].append(shot)
        try:
            answer = fsm.consume(actual,before,before)
        except ValueError as exc:
            check(not row['consumed'] and not r['passed'] and not source['complete']
                  and i+1==len(repeated) and before.tick==len(nodes)
                  and str(exc)==r['error'],'unexplained refusal')
            shot.update(reason=str(exc))
            break
        check(row['decision']==answer and row['consumed'],'changed support request')
        shot['decision'] = answer
        if answer['transition']=='RECOVER_TENSION':
            def advance(step,instant):
                nonlocal index
                pair = records[index:index+2]
                check(len(pair)==2 and all(e['step_m']==step and e['start']==instant.tick and
                      e['readback'] for e in pair),'unexecuted support step')
                index += 2
                return state(instant.tick+2*len(smooth.increments(step)),instant.epoch+1)
            if source['failed'] and i+1==len(repeated):
                check(not r['passed'] and not source['complete'],'unacknowledged recovery')
                return out
            fsm.execute(answer,before,advance)
    check(index==len(records) and source['complete']==fsm.done and not source['failed'],'incomplete recovery log')
    out.update(updates=fsm.updates,requested_mm=fsm.travel*1000.)
    if fsm.done:
        check(source['travel_m']==fsm.travel and source['requests']==fsm.updates
              and fsm.last.tick==len(nodes) and fsm.last.epoch*2==len(source['events'])
              and r['checkpoints']['visual_recovered']['edges']==r['checkpoints']['visual_follow_2']['edges'],
              'wrong completion evidence')
        last = out['shots'][-2:]
        out['confirmed'] = bool(len(last)==2 and all(v['measured']['action']=='in_band'
            and v['physical']['span'] and v['physical']['span']['agrees']
            and v['physical']['outer_stable'] for v in last))
    return out


def summarize(rows,batch):
    report = prior.summarize(rows,batch)
    counts = []
    for row in rows.values():
        rec = row['recovery']
        motion = rec['movement']
        if motion is None:
            continue
        trace = rec['increments']
        n = motion['physical_pairs']
        check(n*2<=len(trace)<=n*2+2 and all(abs(v['step_m'])<=.00005
              and v['kind']==ARMS[i%2] and v['readback']==(i<2*n) for i,v in enumerate(trace)),
              'unverified motor command')
        if row['verified']:
            expected = [step for pair in rec['events'][::2] for step in smooth.increments(pair['step_m'])]
            check(len(trace)==n*2==2*len(expected) and all(v['step_m']==expected[i//2]
                  and v['accepted'] is True for i,v in enumerate(trace)),'missing interpolation')
        counts.append(n)
    return dict(report,verified_motor_pairs=counts)


def score(exp,pin):
    batch,first,second,pairs,repeat = replay.verify(exp,pin)
    cases = session.conditions(batch)
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (chain.entry.development(),current.development(),session.native.development(),
          patch.object(exp.gate,'valid',live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for n in SLOTS:
            folder = exp.OUT/n
            d,r = read(folder/'run.json'),read(folder/'result.json')
            stats,nodes,tcp,axes = trace(folder,d,r,batch)
            with patch.object(old.stage,'receipts',entry_receipts):
                history = chain.initial(exp,folder,batch,d,r,first[n],runtime,nodes,axes)
            held,_ = chain.continuation(exp,batch,d,r,second[n],{},nodes)
            visits = chain.paired_decisions(exp,batch,d,second[n],pairs[n])
            rec = recovery(d,r,repeat[n],nodes,tcp,axes[0],cases[n])
            item = rows[n] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,
                closures=d['closures'],damage=chain.damage(exp,folder,d,r,nodes,axes),
                entry=history,hold=held,visits=visits,recovery=rec)
            item['verified'] = verified(item)
    report = summarize(rows,batch)
    replay.verify(exp,pin)
    out = exp.OUT/'recovery'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
