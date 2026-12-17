"""Verify physical support, the two guarded closures and full-field images at the same checkpoint."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_view_replay as replay
from phase4_view_replay import predict,camera,live,read,sha,emit,check,SLOTS
import phase4_view_session as session
from phase4_view_session import scene,fixture
import phase4_chain_audit as chain
from phase4_chain_distal_audit import entry_receipts,current

ARMS = fixture.SIDES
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
          and (not r['passed'] or d['state']=='WIDE_OBSERVED_CLOSED' and d['field']['complete']
               and d['closed'] and not d['ready'] and r['phase']=='complete'),'wrong episode identity')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<n<=len(nodes)==len(r['monitor'])==len(tcp)<=357 and len(nodes)-n<=int(not r['passed'])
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


def field(d,r,observed,files,folder,model,condition,nodes,tcp):
    rec = d.get('field')
    result = dict(scenario=condition.scenario,complete=False,shots=[],confirmed=False)
    check(list(observed)==(rec['frames'] if rec else [])==list(replay.KEYS[:len(observed)])
          and len(observed)<=3 and len({v['digest'] for v in observed.values()})==len(observed),
          'unmatched field sequence')
    if not rec:
        check(not r['passed'],'absent field')
        return result
    check(rec['checkpoint']==fixture.checkpoint(d) and rec['complete']==r['passed']
          and len(tcp)>=353
          and np.allclose(tcp[352:],tcp[352],atol=1.e-7,rtol=0.),'changed checkpoint or support motion')
    pair = d['third']
    camera_bias = condition.scenario=='view_bias'
    obstacle = condition.scenario.startswith('occlusion_')
    poses = []
    for i,(key,item) in enumerate(observed.items()):
        row = d[key]
        tick = 353+i+int(i>0 and camera_bias)
        at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
        epoch = int(i>0 and camera_bias)
        check(row['serial']==i and at.epoch==epoch and at.ecm==(session.OFFSET if epoch else session.HOME)
              and row['digest']==item['digest'] and at.tick==tick and at.sensor==pair['sensor']
              and at.stamp==r['monitor'][tick-1]['time_s'] and abs(at.stamp-pair['stamp']-.05*(tick-353))<1.e-7
              and row['entropy']==[d['seed'],353,i] and row['before']==row['after']
              and row['clock']==camera.assess(True,row['clock']['ms'])
              and files[folder.name+'/'+key+'.npz']==row['sha256'],'unverified wide frame')
        pose = camera.check_proof(row['before'],at,pair['render_targets']['wide'])
        if not epoch:
            session.s.at(pose,pair['returned'])
        else:
            check(np.linalg.norm(pose[1]-poses[0][1])>.0005 and
                  np.linalg.norm(pose[0]-poses[0][0])>.01,'no physical camera change')
        poses.append(pose)
        result['shots'].append(dict(tick=tick,clock=row['clock'],reading=item['reading']))
    if not rec['complete']:
        return result
    check(len(observed)==3 and rec['steps']==len(nodes)==355+2*int(camera_bias)
          and r['checkpoints']['visual_field']['edges']==r['checkpoints']['visual_follow_2']['edges']
          and len(rec['moves'])==2*int(camera_bias) and len(rec['positions'])==2*int(obstacle)
          and ('obstacle' in rec)==obstacle,'incomplete or mixed fixture')
    shots = result['shots'][1:]
    result['complete'] = True
    if obstacle:
        target = scene.sightline(model,np.asarray(pair['work']['q']))
        for i,(shot,position) in enumerate(zip(shots,rec['positions'],strict=True),1):
            check(position['serial']==i and position['stamp']==r['monitor'][shot['tick']-1]['time_s']
                  and rec['obstacle']['mode']==condition.scenario.split('_')[1],'wrong obstacle or time')
            world = scene.verify_position(rec['obstacle'],position,target,poses[0])
            depth = replay.load(folder,files,replay.KEYS[i])[1]
            proof = scene.depth_evidence(world,poses[i],depth)
            distance = [float(np.linalg.norm(np.subtract(o['center'],proof['pixel'])))
                        for o in shot['reading']['foreground']]
            shot.update(depth=proof,detected=bool(distance and min(distance)<proof['radius_px']/2.))
        result['confirmed'] = all(s['detected'] and s['depth']['visible'] for s in shots)
    else:
        if camera_bias:
            for i,item in enumerate(rec['moves']):
                before,after = (session.HOME,session.OFFSET) if i==0 else (session.OFFSET,session.HOME)
                check(item==dict(start=353+3*i,end=354+3*i,before=list(before),after=list(after),
                                 target=list(after),accepted=True),'wrong bias or inverse')
            check(all(np.allclose(a,b,atol=1.e-7,rtol=0.) for a,b in zip(poses[1],poses[2],strict=True)),
                  'moving field during bias')
        result['confirmed'] = all((np.linalg.norm(s['reading']['delta_px'])>18.)==camera_bias
                                  and s['reading']['correlation']>0. for s in shots)
    return result


def confirm(record):
    """Recompute the optical screen from both sealed responses, including negative results."""
    shots = record['shots']
    check(len(shots)<=3 and all(s['clock']==camera.assess(True,s['clock']['ms']) for s in shots),
          'unverified exposure timing')
    bias = record['scenario']=='view_bias'
    ticks = [353,355,356] if bias else [353,354,355]
    check([s['tick'] for s in shots]==ticks[:len(shots)] and
          (not shots or shots[0]['reading'] is None),'changed field sequence')
    if not record['complete']:
        return False
    check(len(shots)==3,'missing reference or field comparison')
    if record['scenario'].startswith('occlusion_'):
        matches = []
        for shot in shots[1:]:
            proof = shot['depth']
            check(proof['contained'] and 0<=proof['observed']<=proof['rays'] and proof['rays']>0
                  and proof['visible']==(proof['observed']/proof['rays']>=.8),'unverified depth')
            found = any(np.linalg.norm(np.subtract(o['center'],proof['pixel']))<proof['radius_px']/2.
                        for o in shot['reading']['foreground'])
            check(shot['detected']==found,'unverified foreground')
            matches.append(found and proof['visible'])
        return all(matches)
    return all(bool(np.linalg.norm(s['reading']['delta_px'])>18.)==bias
               and s['reading']['correlation']>0. for s in shots[1:])


def verified(row):
    s = row['support']
    return bool(row['outcome']=='completed' and s['safe'] and not s['torn'] and s['max_drift_mm']<=.5
        and all(s[a]['deepest_mm']>=2.5 and s[a]['retained']>=3 and s[a]['min_deep_nodes']>=2 for a in ARMS)
        and row['closures']==2 and row['damage']['exact'] and row['damage']['lost']==10
        and not row['damage']['off_centre'] and len(row['damage']['events'])==2
        and all(v['passed'] and v['exact'] for v in row['damage']['events'])
        and len(row['visits'])==3 and all(v['matched'] for v in row['visits'].values())
        and len(row['entry'])==8 and all(v['functional'] and v['accurate'] for v in row['entry'].values())
        and len(row['hold'])==18 and all(v['verified'] for v in row['hold'].values())
        and row['field']['complete'] and row['field']['confirmed'] and len(row['field']['shots'])==3)


def summarize(rows,batch):
    cases = session.conditions(batch)
    check(list(rows)==list(cases)==list(SLOTS),'incomplete series')
    for key,row in rows.items():
        check(row['field']['confirmed']==confirm(row['field']) and row['verified']==verified(row)
              and row['field']['scenario']==cases[key].scenario
              and row['closures'] in range(3) and (not row['field']['complete'] or row['closures']==2)
              and row['field']['complete']==(row['outcome']=='completed'),'unearned fixture credit')
    samples = [shot for row in rows.values() for shot in row['field']['shots']]
    return dict(slots=len(rows),closures=[r['closures'] for r in rows.values()],
                verified=sum(r['verified'] for r in rows.values()),observations=len(samples),
                timely_200_ms=sum(s['clock']['timely_200_ms'] for s in samples),
                confirmed=[r['field']['scenario'] for r in rows.values() if r['verified']],
                off_axis=sum(len(r['damage']['off_centre']) for r in rows.values()),
                refused={k:r['error'] for k,r in rows.items() if not r['verified']},
                passed=all(r['verified'] for r in rows.values()),complete_cuts=0,
                active_recovery=0,authority=False,qualification=False)


def score(exp,pin):
    batch,first,second,pairs,repeat = replay.verify(exp,pin)
    files = read(exp.OUT/'lock.json')
    model = exp.first.reach.constants()[0]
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
            rec = field(d,r,repeat[n],files,folder,model,cases[n],nodes,tcp)
            item = rows[n] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,
                closures=d['closures'],damage=chain.damage(exp,folder,d,r,nodes,axes),
                entry=history,hold=held,visits=visits,field=rec)
            item['verified'] = verified(item)
    report = summarize(rows,batch)
    replay.verify(exp,pin)
    out = exp.OUT/'field'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
