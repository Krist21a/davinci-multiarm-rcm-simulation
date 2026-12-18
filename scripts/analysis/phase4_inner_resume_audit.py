"""Audit newly measured support independently while preserving every V1 criterion."""
from pathlib import Path
from unittest.mock import patch

import phase4_support_resume_audit as previous
import phase4_support_resume_stopped as stopped
import phase4_inner_recovery as route
from phase4_support_resume_audit import check,sha,base,independent,live

OLD = previous.summarize
RECOVERY = independent.recovery


def recovery(d,r,repeated,nodes,tcp,u,case):
    value = RECOVERY(d,r,repeated,nodes,tcp,u,case)
    for shot,(key,event) in zip(value['shots'],repeated.items(),strict=True):
        reply = event['reply']
        now = reply['current']
        origin,receipt = now['baseline'],now['transverse']
        alt = receipt['inner']
        original = route.prior(origin,receipt)
        test = alt['test']
        check(alt['landmarks']==[reply['points'],origin['points']]
              and now==route.select(origin,receipt) and shot['mode']==now['mode']
              and d[key]['event']['reply']==reply,'incorrect independent inner replay')
        changed = now['mode']=='native_inner'
        if changed:
            check(original['measurement']['action']==origin['measurement']['action']=='missing'
                  and original['mode']=='baseline' and all(receipt['result'][k]['action']=='missing'
                  for k in ('guarded','corner','chord')) and test['pull']
                  and shot['measured']==test['width'] and test['width']['action']=='would_pull'
                  and (not shot['consumed'] or shot['decision']['transition']=='RECOVER_TENSION'),
                  'unsupported contour request')
        else:
            check(now==original,'changed baseline decision')
        shot['inner'] = dict(test,prior_mode=original['mode'],prior_action=original['measurement']['action'],
                             physical=live.source.review.grade(test['width'],nodes[143],nodes[shot['tick']-1]))
    return value


def summarize(rows,batch):
    result = OLD(rows,batch)
    missing = []
    extra = []
    tested = 0
    for name,r in rows.items():
        for tag,grade in r['entry'].items():
            if 'unscored' not in grade:
                continue
            check(tag in ('near','confirm','verify') and tag==list(r['entry'])[-1]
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
                new_requests=extra,inner_audit=sha(Path(__file__)))


def score(exp,pin):
    with (patch.object(base.review6,'missing',stopped.missing),patch.object(independent,'recovery',recovery),
          patch.object(previous,'summarize',summarize)):
        previous.score(exp,pin)
