"""Score stopped entries without substituting the previous tip pose or granting motion."""
from pathlib import Path
from unittest.mock import patch

import phase4_visibility_rehearsal_audit as replay
from phase4_visibility_rehearsal_audit import exp,action,visual,RAW,sha,check,audit,bound

VISION = '23ca395b7ccb965c8fd660561ea41485a478f84d9a4659ab173d5614333821db'
refusal = exp.refusal
REASON = refusal.REASON


def missing(d,r,steps):
    views = d['observations']
    tags = list(views)
    if not set(tags[2:])-set(d['scoring_sidecars']):
        return None
    if tags[-1]=='confirm':
        check(refusal.refused(d,r,steps),'unexpected missing confirmation')
        return 'confirm'
    check(tags==['reference','stage','arrival','confirm','near','verify']
          and list(d['scoring_sidecars'])==tags[2:-1] and list(d['hold'])==tags[2:]
          and len(r['moves'])==2 and all(m['accepted'] and m['closed'] for m in r['moves'])
          and r['error']=='visual support refused at verify' and not r['passed']
          and r['outcome']=='rejected' and not d['closures'] and not d['spent'] and not d['released']
          and steps==views['verify']['steps']==161 and views['verify']['consumed']
          and views['verify']['q']==views['near']['q'] and not d['hold']['verify']['timing']['functional']
          and d['hold']['verify']['reply']['current']['measurement']['action']=='missing',
          'unexplained absent pose')
    return 'verify'


def initial(module,folder,batch,d,r,pred,runtime,nodes,axes):
    absent = missing(d,r,len(nodes))
    if absent is None:
        return refusal.BASE(module,folder,batch,d,r,pred,runtime,nodes,axes)
    grader = audit.old.stage.original.old
    original = grader.grade_point
    hits = []

    def grade(tag,decision,ref,frame,model,actual):
        if tag!=absent:
            return original(tag,decision,ref,frame,model,actual)
        check(actual is None and decision==d['observations'][tag]['decision'],'unexpected scoring pose')
        hits.append(tag)
        return dict(accurate=False)

    local = dict(d,scoring_sidecars={**d['scoring_sidecars'],absent:dict(tcp=None)})
    with patch.object(grader,'grade_point',grade):
        result = refusal.BASE(module,folder,batch,local,r,pred,runtime,nodes,axes)
    check(hits==[absent] and not result[absent]['accurate'],'wrong missing assessment')
    result[absent].update(pose_measured=False,unscored=REASON)
    return result


def stopped(rows,batch):
    result = refusal.SUMMARY(rows,batch)
    unknown = []
    for name,row in rows.items():
        for tag,item in row['entry'].items():
            if 'unscored' not in item:
                continue
            check(tag in ('confirm','verify') and tag==list(row['entry'])[-1]
                  and item['pose_measured'] is False and item['unscored']==REASON and not item['accurate']
                  and not row['verified'] and not row['closures'] and row['outcome']=='rejected'
                  and row['error']=='visual support refused at '+tag
                  and not row['hold'][tag]['verified'] and row['hold'][tag]['action']=='missing',
                  'claimed unobserved accuracy')
            unknown.append([name,tag])
    return dict(result,unscored_tip_pose=unknown,refusal_audit=sha(Path(__file__)),
                manifest_scope=sha(Path(replay.__file__)))


def summarize(rows,batch):
    with patch.object(refusal,'summarize',stopped):
        return exp.summarize(rows,batch)


def score():
    out = exp.OUT/'recovery'
    check(sha(exp.OUT/'lock.json')==RAW and sha(out/'lock.json')==VISION
          and not (out/'scores.json').exists() and not (out/'summary.json').exists(),'unsealed or scored')
    with (bound(),action.clock.development(),patch.multiple(audit.chain,paired_decisions=exp.paired,
          initial=initial),patch.object(audit,'summarize',summarize)):
        audit.score(exp,VISION)


if __name__=='__main__':
    score()
