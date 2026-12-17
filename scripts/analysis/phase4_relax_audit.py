"""Verify the two-stroke history, physical relaxation, optical recovery and fresh support pair."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_relax_replay as replay
from phase4_relax_replay import predict,session,live,read,sha,emit,check,SLOTS
from phase4_relax_session import drive,fixture,optical
import phase4_chain_audit as chain
import phase4_chain_distal_audit as previous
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
    check(128<n<=len(nodes)==len(r['monitor'])==len(tcp)<=403 and len(nodes)-n<=int(not r['passed'])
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


def physical(m,nodes,index):
    estimate = live.source.review.grade(m,nodes[143],nodes[index])
    def outer(x):
        return np.linalg.norm(nodes[x,4:8,1]-nodes[x,4:8,22],axis=1)*1000.
    change = outer(143)-outer(index)
    value = float(np.median(change))
    mad = float(np.median(abs(change-value)))
    return dict(span=estimate,outer_mm=value,outer_mad_mm=mad,outer_stable=abs(value)<=.12 and mad<=.15)


def movement(rec,tcp,u):
    """Compare all executed increments and intervening stationary frames against raw TCP positions."""
    records = rec['events']
    initial = tcp[352]
    check(np.array_equal(rec['initial'],initial) and np.array_equal(rec['axis'],u)
          and len(records)<=42 and rec['steps']==len(tcp),'changed reference or count')
    at,travel,verified = 353,0.,0
    for i in range(0,len(records),2):
        rows = records[i:i+2]
        start = rows[0]['start']
        check(at<=start<=len(tcp) and np.array_equal(tcp[at-1:start],
              np.broadcast_to(tcp[at-1],tcp[at-1:start].shape)),'unrecorded bilateral movement')
        if not all(x.get('readback') for x in rows) or len(rows)<2:
            check(not rec['complete'] and rec['failed'] and i+2>=len(records),'resumed after partial step')
            break
        step = rows[0]['step_m']
        at = start+2
        check(at<=len(tcp) and (step==-.0003 or 0.<step<=.00015) and
              all(e['accepted'] is e['closed'] is e['readback'] is True and e['closures']==2
                  and e['start']==start and e['end']==at and e['step_m']==step and e['kind']==arm
                  and np.shape(e['q'])==(6,) and np.isfinite(e['q']).all()
                  for e,arm in zip(rows,ARMS,strict=True)),'bad executed pair')
        travel += step
        for index in (start,start+1):
            proof = drive.readback(initial,u,travel,tcp[index])
        check(all(abs(e['residual_mm']-proof['distance_mm'][j])<1.e-8 and
              abs(e['net_mm']-proof['displacement_mm'][j])<1.e-8 for j,e in enumerate(rows)),
              'wrong position receipt')
        verified += 1
    if not rec['failed']:
        check(verified==rec['epoch'] and np.array_equal(tcp[at-1:],
              np.broadcast_to(tcp[at-1],tcp[at-1:].shape)),'unexplained motion after readback')
    return dict(verified_pairs=verified,net_mm=travel*1000.,actual_mm=(
        1000.*((tcp[-1,:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())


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
    out.update(events=records,movement=movement(source,tcp,u))
    if 'fixture_end' not in source:
        check(not r['passed'] and not repeated and not source['complete'],'resumed without injection')
        return out
    index = source['fixture_end']
    out['injected'] = fixture.receipt(case,records[:index])
    check(index==len(fixture.recipe(case)) and all(row['start']==353+2*(i//2)
          for i,row in enumerate(records[:index])),'changed ramp')
    serial = d['third']['sensor']
    def state(k,epoch):
        return optical.Instant(epoch,k,r['monitor'][k-1]['time_s'],serial,True,True,2)
    start = state(353+index,index//2)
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
                return state(instant.tick+2,instant.epoch+1)
            if source['failed'] and i+1==len(repeated):
                check(not r['passed'] and not source['complete'],'unacknowledged recovery')
                return out
            fsm.execute(answer,before,advance)
    check(index==len(records) and source['complete']==fsm.done and not source['failed'],'incomplete recovery log')
    out.update(updates=fsm.updates,requested_mm=fsm.travel*1000.)
    if fsm.done:
        check(source['travel_m']==fsm.travel and source['requests']==fsm.updates
              and fsm.last.tick==len(nodes) and fsm.last.epoch==source['epoch']
              and r['checkpoints']['visual_recovered']['edges']==r['checkpoints']['visual_follow_2']['edges'],
              'wrong completion evidence')
        last = out['shots'][-2:]
        out['confirmed'] = bool(len(last)==2 and all(v['measured']['action']=='in_band'
            and v['physical']['span'] and v['physical']['span']['agrees']
            and v['physical']['outer_stable'] for v in last))
    return out


def verified(row):
    s = row['support']
    rec = row['recovery']
    disturbed = rec['scenario']=='relax_large'
    events = rec['events']
    shots = rec['shots']
    return bool(row['outcome']=='completed' and s['safe'] and not s['torn'] and s['max_drift_mm']<=.5
        and all(s[a]['deepest_mm']>=2.5 and s[a]['retained']>=3 and s[a]['min_deep_nodes']>=2 for a in ARMS)
        and row['closures']==2 and row['damage']['exact'] and row['damage']['lost']==10
        and not row['damage']['off_centre'] and len(row['damage']['events'])==2
        and all(v['passed'] and v['exact'] for v in row['damage']['events'])
        and len(row['visits'])==3 and all(v['matched'] for v in row['visits'].values())
        and len(row['entry'])==8 and all(v['functional'] and v['accurate'] for v in row['entry'].values())
        and len(row['hold'])==18 and all(v['verified'] for v in row['hold'].values())
        and rec['confirmed'] and rec['injected']==disturbed and 2<=len(shots)<=8
        and all(x['consumed'] and x['clock']['functional'] for x in shots)
        and all(x['physical']['outer_stable'] and x['physical']['span']
                and x['physical']['span']['action']==x['measured']['action']=='in_band' for x in shots[-2:])
        and shots[-1]['decision']['transition']=='COMPLETE'
        and shots[-2]['decision']['transition']=='CONFIRM_SECOND_READ'
        and len(events)==rec['movement']['verified_pairs']*2
        and (0<rec['updates']<=4 and 0.<rec['requested_mm']<=1.5 and len(events)>10 if disturbed
             else not events and rec['updates']==rec['requested_mm']==0))


def summarize(rows,batch):
    cases = session.conditions(batch)
    check(list(rows)==list(cases)==list(SLOTS),'incomplete rehearsal')
    for name,row in rows.items():
        case = cases[name]
        item = row['recovery']
        check(item['scenario']==case.scenario and item['slot']==case.slot and row['verified']==verified(row),
              'unverified rehearsal claim')
        if item['injected'] or row['verified']:
            n = len(fixture.recipe(case))
            check(fixture.receipt(case,item['events'][:n])==item['injected'],'wrong disturbance')
        if row['verified']:
            expected = [v for shot in item['shots'] for v in shot['decision']['micro_m']]
            actual = item['events'][len(fixture.recipe(case)):]
            check(len(actual)==len(expected)*2 and abs(1000.*sum(expected)-item['requested_mm'])<1.e-9
                  and all(0.<v<=.00015 for v in expected)
                  and all(x['kind']==ARMS[j%2] and x['readback'] is x['accepted'] is True
                          and x['step_m']==expected[j//2] for j,x in enumerate(actual)),
                  'changed active movement')
    samples = [x for row in rows.values() for x in row['recovery']['shots']]
    controls = sum(v['verified'] and v['recovery']['scenario']=='nominal' for v in rows.values())
    active = sum(v['verified'] and v['recovery']['injected'] for v in rows.values())
    return dict(attempts=len(rows),confirmed_controls=controls,confirmed_active=active,
                injected=sum(v['recovery']['injected'] for v in rows.values()),
                active_requests=sum(v['recovery']['updates'] for v in rows.values()),
                exact_five=sum(v['closures']==2 and v['damage']['exact'] and v['damage']['lost']==10
                               for v in rows.values()),safe=sum(v['support']['safe'] for v in rows.values()),
                off_axis=sum(len(v['damage']['off_centre']) for v in rows.values()),
                min_deepest_mm=min(v['support'][a]['deepest_mm'] for v in rows.values() for a in ARMS),
                observations=len(samples),timely_200_ms=sum(x['clock']['timely_200_ms'] for x in samples),
                support_200_ms=sum(x['read_clock']['timely_200_ms'] for x in samples),
                refused={k:v['error'] for k,v in rows.items() if not v['verified']},
                passed=controls==active==2,complete_cuts=0,qualification=False)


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
