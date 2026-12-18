"""Score V2, keeping tip accuracy unmeasured for every early refusal including adjusted."""
from pathlib import Path
from unittest.mock import patch

import phase4_inner_resume_replay as replay
from phase4_inner_resume_replay import exp,route,independent,read,sha,check
from phase4_inner_resume_audit import recovery,base,stopped
import phase4_inner_resume_audit as initial

VISION = '56ce40305567591bf7ee9143f5ffcc1680baa4eb5a8d2e6835f16097fb35b0df'


def missing(d,r,steps):
    images = d['observations']
    tags = list(images)
    if not tags or tags[-1]!='adjusted' or 'adjusted' in d['scoring_sidecars']:
        return stopped.missing(d,r,steps)
    frame = images['adjusted']
    hold = d['hold']['adjusted']
    measure = hold['reply']['current']['measurement']
    check(tags==['reference','stage','arrival','confirm','near','verify','adjusted']
          and list(d['scoring_sidecars'])==tags[2:-1] and list(d['hold'])==tags[2:]
          and len(r['moves'])==3 and all(m['accepted'] and m['closed'] for m in r['moves'])
          and not r['passed'] and r['outcome']=='rejected' and r['error']=='visual support refused at adjusted'
          and not d['closures'] and not d['spent'] and not d['released'] and not d['cycles']
          and 'recovery' not in d and not d['returned'] and not d['ready']
          and frame['consumed'] and steps==frame['steps']==len(r['monitor'])==176
          and frame['stamp']==r['monitor'][-1]['time_s'] and frame['q']==r['moves'][-1]['q']
          and not hold['timing']['functional'] and not measure['usable']
          and measure['action']=='missing' and measure['e_out_mm'] is None and not measure['rows'],
          'unexplained missing adjusted pose')
    return 'adjusted'


ENTRY = base.review6.initial


def initial_entry(module,folder,batch,d,r,pred,runtime,nodes,axes):
    if missing(d,r,len(nodes))!='adjusted':
        return ENTRY(module,folder,batch,d,r,pred,runtime,nodes,axes)
    # The original chain scores both "near" and "adjusted" as kind "near".
    # Preserve the earlier measured tip. Only the final unmeasured tip is absent.
    grader = base.review6.audit.old.stage.original.old
    original = grader.grade_point
    seen = []

    def score_point(kind,decision,point,frame,model,actual):
        if kind!='near' or actual is not None:
            return original(kind,decision,point,frame,model,actual)
        check(decision==d['observations']['adjusted']['decision'] and not seen,
              'wrong absent adjustment')
        seen.append(kind)
        return dict(accurate=False)

    local = dict(d,scoring_sidecars=dict(d['scoring_sidecars'],adjusted=dict(tcp=None)))
    with patch.object(grader,'grade_point',score_point):
        result = base.review6.refusal.BASE(module,folder,batch,local,r,pred,runtime,nodes,axes)
    check(seen==['near'] and not result['adjusted']['accurate'],'unmeasured adjustment')
    result['adjusted'].update(unscored=base.review6.REASON,pose_measured=False)
    return result


def summarize(rows,batch):
    result = initial.OLD(rows,batch)
    missing = []
    extra = []
    tested = 0
    for name,r in rows.items():
        for tag,grade in r['entry'].items():
            if 'unscored' not in grade:
                continue
            check(tag in ('near','confirm','verify','adjusted') and tag==list(r['entry'])[-1]
                  and grade['pose_measured'] is False and not grade['accurate']
                  and grade['unscored']==base.review6.REASON and not r['verified'] and not r['closures']
                  and r['outcome']=='rejected' and r['error']=='visual support refused at '+tag
                  and not r['hold'][tag]['verified'] and r['hold'][tag]['action']=='missing',
                  'unmeasured pose credited')
            missing.append([name,tag])
        for shot in r['recovery']['shots']:
            proof = shot['inner']
            tested += int(proof['pull'])
            if shot['mode']!='native_inner':
                check(shot['mode']==proof['prior_mode'] and proof['prior_action']==shot['measured']['action'],
                      'changed original mode')
                continue
            check(proof['pull'] and proof['conflicts']==[False,False,False] and proof['prior_mode']=='baseline'
                  and proof['prior_action']==shot['hd']['action']==shot['transverse']['action']=='missing'
                  and proof['width']==shot['measured'] and proof['physical']==shot['physical']['span']
                  and proof['width']['action']==proof['chord']['action']=='would_pull','unverified new mode')
            if shot['consumed']:
                check(shot['decision']['transition']=='RECOVER_TENSION','invalid inner response')
                extra.append([name,shot['tick']])
    return dict(result,unscored_tip_pose=missing,native_proposals=tested,
                new_requests=extra,inner_audit=sha(Path(initial.__file__)),
                refusal_audit=sha(Path(__file__)),reader_scope=sha(Path(replay.__file__)))


def score():
    out = exp.OUT/'recovery'
    check(sha(out/'lock.json')==VISION and not (out/'scores.json').exists()
          and not (out/'summary.json').exists(),'unsealed or scored')
    with (replay.bound(),patch.multiple(base.review6,missing=missing,initial=initial_entry),
          patch.object(independent.independent,'recovery',recovery),
          patch.object(independent,'summarize',summarize)):
        independent.score(exp,VISION)


if __name__=='__main__':
    score()
