"""Bind individual physical ECM motions and fresh post-disturbance images to their causes."""
import numpy as np

import phase4_field_contour_replay as framing
import phase4_resume_replay as replay
from phase4_resume_replay import action,camera,check
from phase4_full_field import matches,REVIEW,FIELD

TICKS = (353,355,356,357,358)


def field(rec):
    shots = rec['shots']
    bias = rec['scenario']=='view_bias'
    check(rec['scenario'] in action.SCENARIOS and len(shots)<=5
          and [s['tick'] for s in shots]==list(TICKS[:len(shots)])
          and all(s['clock']==camera.assess(True,s['clock']['ms']) for s in shots),
          'inconsistent recovery history')
    if not rec['wide_complete']:
        return False
    check(len(shots)==5 and shots[0]['reading'] is None
          and all(s['reader']==camera.assess(True,s['reader']['ms']) for s in shots)
          and len({s['digest'] for s in shots})==5,'missing fresh observations')
    expected = []
    for i,shot in enumerate(shots):
        target = None
        if not i and bias:
            target = list(action.OFFSET)
        if i:
            decision = shot['decision']
            if decision['status']=='REQUEST':
                check(i<4 and decision['mode'] in ('tracking','register'),'late camera correction')
                target = decision['target']
                check(np.allclose(np.subtract(target,shot['ecm']),[*decision['delta_deg'],0.],
                                  rtol=0.,atol=1.e-12)
                      and 0.<np.linalg.norm(decision['delta_deg'])<=action.eye.policy.MAX_STEP_DEG+1.e-9
                      and shots[i+1]['decision']['error_px']<decision['error_px'],'wrong correction')
            else:
                check(decision['status']=='STATIONARY' and decision['error_px']<=18.
                      and shot['ecm']==shots[0]['ecm'],'unconfirmed camera registration')
        if target:
            expected.append(dict(kind='optical' if i else 'offset',before=shot['ecm'],start=shot['tick'],
                target=target,digest=shot['digest'],end=shot['tick']+1,after=target,accepted=True))
        if i<4:
            check(shots[i+1]['ecm']==(target or shot['ecm']),'wrong physical arrival')
    check(rec['moves']==expected and shots[0]['ecm']==list(action.HOME),'unexplained camera motion')
    delta = [np.linalg.norm(s['reading']['delta_px']) for s in shots[1:]]
    if not all(s['projection']['inside'] and s['projection']['consistent'] for s in shots):
        return False
    if not all(s['reading']['correlation']>0. for s in shots[1:]):
        return False
    if bias:
        return bool(2<=len(expected)<=4 and shots[1]['decision'].get('mode')=='tracking'
                    and delta[-1]<=18.<delta[0])
    return bool(not expected and max(delta)<=18.)


def confirm(rec):
    check(rec['wide_verified']==field(rec),'different wide verdict')
    if not rec['complete']:
        return False
    check(rec['wide_complete'] and len(rec['work'])==2 and rec['prefix']==5
          and all(s['clock']==camera.assess(True,s['clock']['ms']) for s in rec['work'])
          and [s['tick'] for s in rec['work']]==[358,359]
          and len({s['digest'] for s in rec['shots']+rec['work']})==7,'missing fresh restart pair')
    return rec['wide_verified']


def verify_work(result,d,r,pred,files,folder,batch,model):
    pair = d['third']
    source = d.get('resume',{})
    rows = pred['work']
    check(list(rows)==list(action.clock.PARK[:len(rows)])==[k for k in action.clock.PARK if k in d],
          'wrong auxiliary sequence')
    for i,(key,frame) in enumerate(rows.items(),1):
        row = d[key]
        shot = row['shutter']
        tick = 357+i
        lens = shot['before']
        check(shot['serial']==i and shot['sensor']==pair['sensor'] and shot['role']=='resume'
              and row['steps']==tick and row['stamp']==shot['stamp']==r['monitor'][tick-1]['time_s']
              and shot['entropy']==[d['seed'],353,i] and row['main_serial']==20
              and row['sha256']==files[folder.name+'/'+key+'.npz']
              and lens==shot['after'] and (lens['width'],lens['height'])==action.s.lens.window.VIEW[:2]
              and abs(lens['angle']-action.s.lens.WORK['angle'])<1.e-6
              and abs(lens['near']-.002)<1.e-7 and abs(lens['far']-.30)<1.e-7
              and lens['matrix']==d['field_4']['after']['head'],'changed WORK restart')
        online = source['images'][key]
        check(online['result']==frame['result'] and frame['result']['digest']==row['digest']
              and online['timely_200_ms']==(0.<online['ms']<=200.),'changed WORK observation')
        result['work'].append(dict(tick=tick,digest=row['digest'],clock=row['clock']))
    if source.get('complete'):
        check(len(rows)==2 and d['field']['complete'],'premature restart')
        try:
            plan = action.clock.approach(d,2,batch['station'],model,action.s.first.reach.constants()[1])
        except ValueError as exc:
            check(not d['cycles'] and not r['passed'] and str(exc)==r['error'],'unexpected restart refusal')
            result['refusal'] = str(exc)
            return
        check(d['cycles']['2']['approach']==plan,'continued from stale picture')
        result.update(complete=True,prefix=plan['prefix'],repeat_mm=plan['repeat_mm'])


def evaluate(d,r,pred,files,folder,batch,model,tcp):
    scenario = action.conditions(batch)[folder.name]
    rec = d.get('field')
    result = dict(scenario=scenario,wide_complete=False,wide_verified=False,complete=False,
                  shots=[],work=[],confirmed=False,moves=[])
    observed = pred['wide']
    check(list(observed)==(rec['frames'] if rec else [])==list(action.KEYS[:len(observed)])
          and len({v['digest'] for v in observed.values()})==len(observed),'unmatched field sequence')
    if not rec:
        check(not r['passed'] and not pred['work'] and not d['cycles'],'absent field')
        return result
    check(rec['checkpoint']==action.fixture.checkpoint(d) and len(tcp)>=353
          and np.allclose(tcp[352:359],tcp[352],atol=1.e-7,rtol=0.),'support motion during pause')
    pair = d['third']
    changes = rec.get('lens',[])
    check(len(observed)<=len(changes)<=len(observed)+int(not r['passed']),'unexpected lens changes')
    pose = model.pose(np.asarray(d['second_park']['q']))
    tip = pose[:,3]
    pivot = tip+pose[:,:3]@model.blade_local()[0][0]
    result['moves'] = rec['moves']
    previous = None
    for i,(key,item) in enumerate(observed.items()):
        row = d[key]
        tick = TICKS[i]
        at = replay.instant(row)
        epoch = sum(x['accepted'] and x['start']<tick for x in rec['moves'])
        check(row['serial']==i and at.epoch==epoch and row['digest']==item['digest']
              and at.tick==tick and at.sensor==pair['sensor'] and at.stamp==r['monitor'][tick-1]['time_s']
              and abs(at.stamp-pair['stamp']-.05*(tick-353))<1.e-7
              and row['entropy']==[d['seed'],353,i] and row['before']==row['after']
              and files[folder.name+'/'+key+'.npz']==row['sha256'],'unverified wide frame')
        pose = camera.check_proof(row['before'],at,pair['render_targets']['wide'])
        change = changes[i]
        check(change['start']==at.stamp and change['restored'] is True and matches(change['original'],REVIEW)
              and matches(change['wide'],FIELD) and change['wide']==[*row['before']['size'],row['before']['angle']]
              and matches(change['final'],tuple(change['original'])),'lens mismatch')
        if at.ecm==action.HOME:
            action.s.at(pose,batch['station'])
        if previous:
            angle = np.linalg.norm(pose[0]-previous[0])
            distance = np.linalg.norm(pose[1]-previous[1])
            if at.ecm==prior.ecm:
                check(max(angle,distance)<1.e-7,'uncommanded motion')
            else:
                check(min(angle,distance)>1.e-7,'no physical movement')
        prior,previous = at,pose
        image = item['measurement']
        shot = dict(tick=tick,ecm=list(at.ecm),digest=item['digest'],clock=row['clock'],reading=item['reading'],
                    projection=framing.assess(image['blade'],tip,pivot,*pose))
        if i<len(rec['measurements']):
            receipt = rec['measurements'][i]
            check(receipt['digest']==item['digest'] and receipt['result']==image
                  and receipt.get('decision')==item.get('decision'),'different optical reading')
            shot.update(reader=receipt.get('clock'),decision=item.get('decision'))
        result['shots'].append(shot)
    if rec['complete']:
        check(len(observed)==len(rec['measurements'])==5 and rec['steps']==358
              and r['checkpoints']['visual_field']['edges']==r['checkpoints']['visual_follow_2']['edges'],
              'changed tissue during recovery')
        result['wide_complete'] = True
        result['wide_verified'] = field(result)
    verify_work(result,d,r,pred,files,folder,batch,model)
    check(result['complete'] or not r['passed'] and not d['cycles'],'continued after refusal')
    result['confirmed'] = confirm(result)
    return result
