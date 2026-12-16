"""Evaluate central damage and bilateral contact only after an independent camera seal."""
from unittest.mock import patch

import numpy as np

import phase4_first_advance_audit as prior
from phase4_first_advance_audit import (check,read,sha,emit,stage,audit,host,bind,window,shutter,guard,
                                       pairs,grip,SLOTS,geo,reach,gate,Locked,opening,path)
import phase4_open_arrival as optical
import phase4_first_bite as bite


def predict(exp,pin):
    with patch.object(prior,'optical',optical):
        prior.predict(exp,pin)


def support(result,nodes,frame):
    policy = grip.fixture.parent.joint.pilot.parent.policy
    track,monitor = result['tracking'],result['monitor']
    check(len(track)==len(monitor)==len(nodes)>128 and all(
        i['phase']=='preload' for i in track[:128]),'incomplete support history')
    stats = dict(steps=len(track))
    minimum_deep = {k:[] for k in grip.ARMS}
    for i,(row,sample,xyz) in enumerate(zip(track,monitor,nodes,strict=True)):
        check(sample['time_s']==row['time_s'] and (i==0 or sample['time_s']>track[i-1]['time_s'])
              and sample['closures']==row['closures']==int(i>=195)
              and (i<195 or row['phase']=='first_bite'),'unsynchronized support or closure')
        contacts = sample['contacts']
        found = policy.supports(xyz,contacts,*frame[:2],result['effective_grip']['layer_m'])
        for arm in grip.ARMS:
            check(sorted(x['node'] for x in contacts[arm])==sorted(row[arm]['ids'])
                  and len(found[arm])>=2,'unmatched or shallow contact')
            minimum_deep[arm].append(len(found[arm]))
    for arm in grip.ARMS:
        common = set.intersection(*(set(x[arm]['ids']) for x in track))
        minimum = min(x[arm]['deepest_mm'] for x in track)
        check(len(common)>=3 and minimum>=2.5,'lost grasp')
        stats[arm] = dict(retained=len(common),deepest_mm=minimum,min_deep_nodes=min(minimum_deep[arm]))
    return stats


def mechanics(folder,log,r,batch):
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==log['registration_sha256']
          and r['run_sha256']==sha(folder/'run.json') and r['dedicated']['exited']
          and r['dedicated']['ports_free'] and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and log['slot']==folder.name and log['authorized'] is False and log['closures'] in (0,1)
          and log['mode']=='visual_first_bite_only' and not log['returned'] and not log['confirmed']
          and log['spent'] is bool(log.get('opening',{}).get('issued'))
          and bool(log['closures']) is bool(log.get('bite',{}).get('issued'))
          and log['closed'] is bool(log['closures'] or not log['spent'])
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and len(r['moves'])<=4,'invalid live fixture')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        frame = geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])>=128
          and pairs.joint.digest(nodes,tcp,*frame[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name],'changed preload')
    stats = support(r,nodes,frame) if len(nodes)>128 else dict(steps=len(nodes))
    unchanged = read(folder/'uncut.json')==read(folder/'final.json')
    alarms = [a for a in r['rcm'] if a['failures'] or a['collision_blocks'] or a['max_drift_m']>.0005]
    healthy = all(all(h['state']=='stable' for h in m['health'].values()) for m in r['monitor'])
    if not log['closures']:
        check(unchanged and not r['tissue']['cut'] and not r['tissue']['seam_releases']
              and not r['tissue']['cut_events'] and len(nodes)<=195,'damage before closure')
    check(not r['tissue']['torn'] and not alarms and healthy,'mechanical violation')
    return stats,nodes,frame


def damage(before,after):
    first,last = [np.asarray(x).reshape(-1,3) for x in (before,after)]
    check(len(first)==len(last)>0 and np.array_equal(first[:,:2],last[:,:2])
          and np.all(first[:,2]==1) and np.isin(last[:,2],[0,1]).all(),'changed network')
    lost = sorted(sorted(map(int,pair)) for pair in last[last[:,2]==0,:2])
    exact = sorted([i,i+d] for i in (11,35,59) for d in (1,25))
    other = [p for p in lost if p not in exact]
    return dict(lost=lost,exact_three=lost==exact,unexpected=other)


def closure(exp,folder,log,r,stroke):
    row = log['advanced']
    item = log['bite']
    before,after = item['before'],item['after']
    token = bite.Permit(row).spend(row,row['stamp'],195,10,log['pair']['sensor'],
                                   before['psm2']['q'],before['psm2']['joints'])
    check(item['issued'] and item['ticket']==token and item['value']==0. and log['closed']
          and log['closures']==1 and before==log['stroke']['after'] and not log['ready']
          and item['steps']==len(r['monitor'])==203 and item['stamp']==r['monitor'][-1]['time_s']
          and abs(item['stamp']-row['stamp']-.4)<1.e-7 and before['psm2']['q']==after['psm2']['q']
          and all(before[k]==after[k] for k in ('psm1','psm3'))
          and np.allclose(after['psm2']['joints'],0.,rtol=0.,atol=1.e-6),'unbound native closure')
    before_edges,after_edges = read(folder/'uncut.json'),read(folder/'final.json')
    observed = damage(before_edges,after_edges)
    stats = r['tissue']
    events = stats['cut_events']
    checkpoint = r['checkpoints'].get('visual_bite')
    check(sha(folder/'uncut.json')==read(folder.parent/'lock.json')[folder.name+'/uncut.json'],
          'unlocked network')
    state = exp.first.cut.inspect_edges(exp.first.cut.DamageBaseline(before_edges),after_edges,stats,
                                         1,9)
    verified = bool(checkpoint and checkpoint['t']==item['stamp'] and checkpoint['edges']==state
                    and checkpoint['closures']==1 and len(events)==1 and events[0]['t']==row['stamp']
                    and observed['exact_three'] and observed['lost']==stroke['actual']['lost']
                    and state['prefix_rows']==state['farthest_row_end']==3
                    and state['farthest_partial_row_end']==3 and state['newly_dead_edges']==6
                    and not stats['torn'] and stats['cut']+stats['seam_releases']==6)
    return dict(observed,passed=verified,edges=state,events=events,stamp=item['stamp'],
                native_cut=stats['cut'],seam=stats['seam_releases'])


def stroke(folder,log,r,runtime):
    # Only the motion through the tenth shutter is evaluated by the original auditor.
    # All steps including the subsequent native closure are checked by support() above.
    return prior.stroke(folder,log,dict(r,monitor=r['monitor'][:195]),runtime)


def grade_slot(exp,name,batch,pred,models,selection,runtime):
    folder = exp.OUT/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    obs = log['observations']
    stage.receipts(log)
    exp.at(exp.sensor.validate_camera(log['station_audit']),batch['station'])
    check(list(log['guard_records'])==list(obs)==list(pred['work']) and obs and r['controller_sha256']==
          r['physics_sha256']==batch['controllers']['monitored'],'missing mechanical evidence')
    for tag,row in obs.items():
        event = log['guard_records'][tag]
        check(event['visits']==[],'unexpected secondary station')
        if 'parts_ns' in row:
            guard(exp,event,row)
        else:
            check(not row['consumed'] and len(event['work'])==1,'missing closed clock')
            exp.sync.review.validate(event['ordinary'],False,row['stamp'])
            exp.sync.review.validate(event['work'][0],True,row['stamp'])
            check(event['work'][0]['digest']==event['ordinary']['digest'],'guard mismatch')
    pair = log.get('pair')
    check(bool(pair)==bool(pred['pair'])==bool(obs.get('arrival',{}).get('consumed')),'missing first shot')
    original = stage.original.motions
    def prefix(moves,*args):
        check(len(moves)<=4 and (len(moves)<4 or not moves[3]['closed']),'unexpected fourth pose')
        return original(moves[:3],*args)
    with patch.object(stage.original,'motions',prefix):
        grade = stage.original.audit(folder,batch,Locked(pred['work']),runtime)
    grade['binding'] = audit.pair_grade(exp,pair,log,batch,pred['pair'],models,selection) if pair else None
    if not pair or not pair['accepted']:
        check(r['outcome']=='rejected' and len(r['moves'])<=1 and len(obs)<=3
              and not grade['approached'] and grade['support']['steps']<=144,'advanced after refusal')
    moved = 'advanced' in log
    check(bool(log.get('open'))==bool(pred['open'])==log['spent']
          and moved==bool(pred['advanced'])==(len(r['moves'])==4)
          and r['truth']['contact_monitor']['snapshot']==len(obs)+int(log['spent'])+int(moved)+
          (len(pair['guards']) if pair else 0),'missing safety transaction')
    grade.update(opening=None,arrival=None,stroke=None,bite=None)
    if log['spent']:
        grade['opening'] = opening(exp,folder,batch,log,r,pred['open'],False)
    else:
        check(r['outcome']=='rejected' and grade['support']['steps']<=177
              and not log.get('opening',{}).get('issued'),'invalid stop before opening')
    if moved:
        grade['arrival'] = opening(exp,folder,batch,log,r,pred['advanced'],True)
        grade['stroke'] = stroke(folder,log,r,runtime)
        if log['closures']:
            check(log['advanced']['consumed'] and log['state']=='FIRST_BITE_HELD_FOR_SCORING'
                  and r['outcome']=='completed' and r['phase']=='complete' and r['passed'],'incorrect outcome')
            grade['bite'] = closure(exp,folder,log,r,grade['stroke'])
            with np.load(folder/'support.npz',allow_pickle=False) as z:
                origin = z['nodes'][194,0,11:13].mean(0)
            front = path.distance(origin,grade['arrival']['decision']['front_m'])
            grade['bite']['front_mm'] = front
            grade['bite']['passed'] = grade['bite']['passed'] and front<=.4 and grade['arrival']['passed']
        else:
            check(r['outcome']=='rejected' and len(r['monitor'])==195,'unexpected stop after arrival')
    else:
        check(r['outcome']=='rejected' and not log.get('stroke',{}).get('issued')
              and len(r['monitor'])<=180,'unexpected advance')
    return grade


def summarize(grades):
    check(list(grades)==SLOTS,'missing condition')
    prefix = stage.original.summarize(grades)
    pairs = [g['binding'] for g in grades.values() if g['binding']]
    opened = [g['opening'] for g in grades.values() if g['opening']]
    commits = sum(p['accepted'] and p['matched'] and p['negatives']==6 for p in pairs)
    timely = sum(p['elapsed_ms']<=200. for p in pairs)
    valid = sum(o['passed'] for o in opened)
    arrived = [g['arrival'] for g in grades.values() if g['arrival']]
    advances = [g['stroke'] for g in grades.values() if g['stroke']]
    verified = sum(o['passed'] for o in arrived)
    exact = sum(o['passed'] for o in advances)
    bites = [g['bite'] for g in grades.values() if g['bite']]
    confirmed = sum(b['passed'] for b in bites)
    ready = (confirmed==verified==exact==4 and commits==4 and prefix['shots']==prefix['replayed']==prefix['timely']==prefix['accurate']==32
             and prefix['support_steps']==812 and prefix['closures']==4 and prefix['static_passed']==8
             and prefix['near']==prefix['near_accurate']==prefix['q5_directions']==prefix['optical']==16
             and prefix['projected']==prefix['exact']==prefix['intact']==8 and not prefix['off_centre']
             and prefix['min_room_mm']>0. and prefix['longest_mm']<=3. and valid==4)
    return dict(closed_prefix=prefix,pairs=len(pairs),commits=commits,matched=sum(p['matched'] for p in pairs),
                negatives=sum(p['negatives'] for p in pairs),excursion_timely=timely,
                opened=len(opened),replayed=sum(o['matched'] for o in opened),
                timely=sum(o['ms']<=200. for o in opened),verified=valid,
                advanced=len(advances),exact=exact,arrival_replayed=sum(a['matched'] for a in arrived),
                arrival_timely=sum(a['ms']<=200. for a in arrived),arrived=verified,
                native_bites=len(bites),verified_bites=confirmed,bite_passed=ready,
                passed=ready and timely==4,advance_authority=False,cut_authority=False,
                qualification=False,new_families=0)


def score(exp,pin):
    batch = audit.verify(exp,pin)
    out = exp.REPORT
    predictions = read(out/'predictions.json')
    check(list(predictions)==SLOTS,'changed replay coverage')
    models,selection = bind.host.parameters()
    runtime = stage.native.LuaRuntime()
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          patch.multiple(stage.original,mechanics=mechanics,Sequence=stage.control.Sequence)):
        grades = {n:grade_slot(exp,n,batch,predictions[n],models,selection,runtime) for n in SLOTS}
    report = summarize(grades)
    audit.verify(exp,pin)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(report,lock=pin,scores=sha(out/'scores.json'),physical=sha(exp.OUT/'lock.json')))
    print(report,flush=True)
