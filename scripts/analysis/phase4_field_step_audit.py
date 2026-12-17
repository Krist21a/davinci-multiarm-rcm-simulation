"""Check the measured effect of one optical rotation, excluding offset and restoration commands."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_contour_replay as framing
import phase4_field_return_audit as parked
import phase4_field_step as session
from phase4_view_audit import (replay,chain,camera,scene,fixture,check,read,sha,emit,SLOTS,old,
                               entry_receipts,current,live,trace,verified)
from phase4_full_field import matches,REVIEW,FIELD


def predict(exp,pin):
    """Replay each image plus the measured camera log. Keep the fixture and tools out of decisions."""
    initial = replay.one
    with ExitStack() as stack:
        measure = None
        def optical(folder,files):
            nonlocal measure
            rows = initial(folder,files)
            if not rows:
                return rows
            if measure is None:
                measure = stack.enter_context(session.reader.channel())
            check(sha(folder/'run.json')==files[folder.name+'/run.json'],'changed camera receipt')
            data = read(folder/'run.json')
            for i,(key,item) in enumerate(rows.items()):
                pixels = replay.load(folder,files,key)
                item['measurement'] = session.read_image(measure,i,pixels)
                if i==1:
                    row = data[key]
                    q,R,t = framing.projection_context(data,key)
                    at = camera.feedback.Exposure(**dict(row['instant'],ecm=q))
                    try:
                        item['decision'] = session.decide(rows['field_reference']['measurement'],
                                                         item['measurement'],at,R,t)
                    except ValueError:
                        item['decision'] = None
            return rows
        with patch.object(replay,'one',optical):
            replay.predict(exp,pin)


def station(exp,log,batch,pair,n):
    if n!=2 or 'field_reference' not in log:
        return parked.ORIGINAL(exp,log,batch,pair,n)
    # The old comparison uses the final pose because there was no intervening camera command.
    # Here the first wide exposure is recorded at the actual return, before any fixture change.
    ref = log['field_reference']
    at = camera.feedback.Exposure(**dict(ref['instant'],ecm=tuple(ref['instant']['ecm'])))
    check(at.tick==353 and at.epoch==0 and at.ecm==session.HOME and ref['serial']==0
          and at.stamp==pair['stamp'] and at.sensor==pair['sensor'] and ref['before']==ref['after']
          and log['field']['frames'][0]=='field_reference' and 'before_fourth' not in log
          and 'fourth' not in log,'wrong pre-fixture witness')
    pose = camera.check_proof(ref['before'],at,pair['render_targets']['wide'])
    measured = session.s.station(pose)
    check(measured==pair['returned'],'different second return')
    if log['field']['complete']:
        exp.at(exp.sensor.validate_camera(log['station_audit']),batch['station'])
        if not log['field']['moves']:
            check(log['station_audit']==measured,'uncommanded camera drift')
    return parked.ORIGINAL(exp,dict(log,station_audit=measured),batch,pair,n)


def movement(kind,start,before,after):
    return dict(kind=kind,start=start,end=start+1,before=list(before),target=list(after),
                after=list(after),accepted=True)


def validate_moves(record,instants,decision,scenario):
    a,b,c = instants
    moves = []
    if scenario=='view_bias':
        session.check_change('offset',a,b.ecm,False)
        moves.append(movement('offset',a.tick,a.ecm,b.ecm))
    else:
        check(a.ecm==b.ecm==session.HOME,'uncommanded drift')
    if decision['status']=='REQUEST':
        session.check_change('optical',b,c.ecm,False)
        check(c.ecm==tuple(decision['target']),'wrong optical arrival')
        moves.append(movement('optical',b.tick,b.ecm,c.ecm))
    else:
        check(decision==dict(status='STATIONARY') and c.ecm==b.ecm,'unrequested rotation')
    if c.ecm!=session.HOME:
        session.check_change('restore',c,session.HOME,decision['status']=='REQUEST')
        moves.append(movement('restore',c.tick,c.ecm,session.HOME))
    check(record['moves']==moves and record['steps']==c.tick+int(c.ecm!=session.HOME),
          'unverified motion or last tick')
    return moves


def confirm(record):
    shots = record['shots']
    scenario = record['scenario']
    bias = scenario=='view_bias'
    ticks = [353,355,356] if bias else [353,354,355]
    check([s['tick'] for s in shots]==ticks[:len(shots)] and len(shots)<=3 and
          all(s['clock']==camera.assess(True,s['clock']['ms']) for s in shots),
          'different observation order')
    if not record['complete']:
        return False
    check(len(shots)==3 and record['restored']==3 and shots[0]['reading'] is None
          and all(s['reader']==camera.assess(True,s['reader']['ms']) for s in shots),
          'missing fresh observations')
    if not all(s['projection']['inside'] and s['projection']['consistent'] for s in shots):
        return False
    a,b = shots[1:]
    proposal = record['decision']
    actual = [x for x in record['moves'] if x['kind']=='optical']
    if scenario=='nominal':
        return not actual and proposal==dict(status='STATIONARY') and all(
            np.linalg.norm(s['reading']['delta_px'])<=18. and s['reading']['correlation']>0.
            for s in (a,b))
    if len(actual)!=1 or proposal['status']!='REQUEST':
        return False
    step = actual[0]
    check(step['accepted'] and step['after']==step['target']==proposal['target']
          and np.allclose(np.subtract(step['after'],step['before']),[*proposal['delta_deg'],0.],
                          rtol=0.,atol=1.e-12)
          and 0.<np.linalg.norm(proposal['delta_deg'])<=session.eye.policy.MAX_STEP_DEG+1.e-9,
          'wrong angular step')
    if bias:
        before,after = [np.linalg.norm(np.subtract(step[k],session.HOME)) for k in ('before','after')]
        d0,d1 = [np.linalg.norm(s['reading']['delta_px']) for s in (a,b)]
        return bool(proposal['mode']=='tracking' and before>after and d0>18. and d0>d1
                    and min(s['reading']['correlation'] for s in (a,b))>0.)
    distances = []
    for s in (a,b):
        p = s['depth']
        check(p['contained'] and 0<=p['observed']<=p['rays'] and p['rays']>0
              and p['visible']==(p['observed']/p['rays']>=.8),'unverified foreground depth')
        candidates = [o for o in s['reading']['foreground']
                      if np.linalg.norm(np.subtract(o['center'],p['pixel']))<p['radius_px']/2.]
        if len(candidates)!=1 or not p['visible']:
            return False
        distances.append(s['tip_px'][1]-candidates[0]['center'][1])
    return bool(proposal['mode']=='parallax' and distances[1]>distances[0]>0.)


def field(d,r,observed,files,folder,model,condition,nodes,tcp):
    rec = d.get('field')
    result = dict(scenario=condition.scenario,complete=False,shots=[],confirmed=False,restored=0,moves=[])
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
    poses,instants = [],[]
    changes = rec.get('lens',[])
    check(len(observed)<=len(changes)<=len(observed)+int(not r['passed']),'unexpected lens changes')
    result['restored'] = sum(x.get('restored') is True for x in changes)
    pose = model.pose(np.asarray(d['second_park']['q']))
    tip = pose[:,3]
    pivot = tip+pose[:,:3]@model.blade_local()[0][0]
    for i,(key,item) in enumerate(observed.items()):
        row = d[key]
        tick = 353+i+int(i>0 and camera_bias)
        at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
        epoch = int(i>0 and camera_bias)+int(i==2 and rec['decision']['status']=='REQUEST')
        check(row['serial']==i and at.epoch==epoch and (i or at.ecm==session.HOME)
              and row['digest']==item['digest'] and at.tick==tick and at.sensor==pair['sensor']
              and at.stamp==r['monitor'][tick-1]['time_s'] and abs(at.stamp-pair['stamp']-.05*(tick-353))<1.e-7
              and row['entropy']==[d['seed'],353,i] and row['before']==row['after']
              and row['clock']==camera.assess(True,row['clock']['ms'])
              and files[folder.name+'/'+key+'.npz']==row['sha256'],'unverified wide frame')
        pose = camera.check_proof(row['before'],at,pair['render_targets']['wide'])
        change = changes[i]
        proof = row['before']
        check(change['start']==at.stamp and change['restored'] is True and matches(change['original'],REVIEW)
              and matches(change['wide'],FIELD) and change['wide']==[*proof['size'],proof['angle']]
              and matches(change['final'],tuple(change['original'])),'lens mismatch')
        if not epoch:
            session.s.at(pose,pair['returned'])
        if i:
            if instants[-1].ecm==at.ecm:
                check(all(np.allclose(x,y,atol=1.e-7,rtol=0.) for x,y in zip(poses[-1],pose,strict=True)),
                      'uncommanded camera motion')
            else:
                check(np.linalg.norm(pose[1]-poses[-1][1])>.0005 and np.linalg.norm(pose[0]-poses[-1][0])>.01,
                      'no physical camera change')
        poses.append(pose)
        instants.append(at)
        image = item['measurement']
        shot = dict(tick=tick,clock=row['clock'],reading=item['reading'],
                    projection=framing.assess(image['blade'],tip,pivot,*pose),
                    tip_px=image['blade']['tip_px'] if image['blade'] else None)
        if i<len(rec['measurements']):
            receipt = rec['measurements'][i]
            check(receipt['digest']==item['digest'] and receipt['result']==image,'different optical reading')
            shot['reader'] = receipt['clock']
        result['shots'].append(shot)
    result['moves'] = rec['moves']
    if not rec['complete']:
        return result
    check(len(observed)==len(rec['measurements'])==3 and rec['steps']==len(nodes)
          and r['checkpoints']['visual_field']['edges']==r['checkpoints']['visual_follow_2']['edges']
          and len(rec['positions'])==2*int(obstacle) and ('obstacle' in rec)==obstacle,
          'incomplete or mixed fixture')
    decision = observed['field_1']['decision']
    check(decision==rec['decision'] and decision,'different camera decision')
    validate_moves(rec,instants,decision,condition.scenario)
    result['decision'] = decision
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
            shot.update(depth=proof)
    result['confirmed'] = confirm(result)
    return result


def summarize(rows,batch):
    cases = session.conditions(batch)
    check(list(rows)==list(cases)==list(SLOTS),'incomplete series')
    for key,row in rows.items():
        check(row['field']['confirmed']==confirm(row['field']) and row['verified']==verified(row)
              and row['field']['scenario']==cases[key].scenario
              and row['closures'] in range(3) and (not row['field']['complete'] or row['closures']==2)
              and row['field']['complete']==(row['outcome']=='completed'),'unearned fixture credit')
    samples = [shot for row in rows.values() for shot in row['field']['shots']]
    moves = [m for row in rows.values() for m in row['field']['moves'] if m['accepted'] and m['kind']=='optical']
    return dict(actual_moves=len(moves),restored=sum(row['field']['restored'] for row in rows.values()),
                reader_200_ms=sum(bool(s.get('reader',{}).get('timely_200_ms')) for s in samples),
                slots=len(rows),closures=[r['closures'] for r in rows.values()],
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
    with (patch.object(chain,'station',station),chain.entry.development(),current.development(),session.native.development(),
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
