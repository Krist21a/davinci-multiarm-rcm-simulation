"""Audit an early optical veto without inventing the pose that was never captured."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_relax_probe_v5 as exp
from run_phase4_relax_probe_v5 import read,sha,check,audit,action,visual

RAW = 'ed2c033762b1897641ca8f6140369b2e62a82db8bd5bffd67141e9cefde3a2cb'
VISION = '084f784df6d3b882aa645ad96442f06f1725c1859207264eccaf205e2c6e6026'
BASE = audit.chain.initial
SUMMARY = audit.summarize
REASON = 'support veto before tip pose was recorded'


def refused(d,r,steps):
    views = d['observations']
    missing = set(list(views)[2:])-set(d['scoring_sidecars'])
    if not missing:
        return False
    check(missing=={'confirm'} and list(views)==['reference','stage','arrival','confirm']
          and set(d['scoring_sidecars'])=={'arrival'} and list(d['hold'])==['arrival','confirm']
          and r['error']=='visual support refused at confirm' and not r['passed']
          and r['outcome']=='rejected' and not d['closures'] and not d['spent']
          and not d['released'] and len(r['moves'])==1 and r['moves'][0]['closed']
          and r['moves'][0]['accepted'] and steps==views['confirm']['steps']==145
          and views['confirm']['consumed'] and views['confirm']['q']==views['arrival']['q']
          and not d['hold']['confirm']['timing']['functional']
          and d['hold']['confirm']['reply']['current']['measurement']['action']=='missing',
          'unexpected missing scoring pose')
    return True


def initial(exp_,folder,batch,d,r,pred,runtime,nodes,axes):
    if not refused(d,r,len(nodes)):
        return BASE(exp_,folder,batch,d,r,pred,runtime,nodes,axes)
    grader = audit.old.stage.original.old
    original = grader.grade_point

    def grade(tag,decision,ref,frame,model,actual):
        if tag!='confirm':
            return original(tag,decision,ref,frame,model,actual)
        check(actual is None and decision==d['observations']['confirm']['decision'],'unexpected pose')
        return dict(accurate=False)

    # Explicit null in a local view only. Replay all shutter, pixel, motion and decision checks.
    local = dict(d,scoring_sidecars=dict(d['scoring_sidecars'],confirm=dict(tcp=None)))
    with patch.object(grader,'grade_point',grade):
        result = BASE(exp_,folder,batch,local,r,pred,runtime,nodes,axes)
    check(not result['confirm']['accurate'],'unmeasured accuracy')
    result['confirm'].update(pose_measured=False,unscored=REASON)
    return result


def summarize(rows,batch):
    report = SUMMARY(rows,batch)
    unknown = []
    for name,row in rows.items():
        for tag,h in row['entry'].items():
            if 'unscored' not in h:
                continue
            check(not h['accurate'] and h['unscored']==REASON and h['pose_measured'] is False
                  and not row['verified'] and not row['closures'] and tag=='confirm'
                  and row['hold'][tag]['action']=='missing' and not row['hold'][tag]['verified']
                  and row['outcome']=='rejected','claimed unobserved pose')
            unknown.append([name,tag])
    return dict(report,unscored_tip_pose=unknown,refusal_audit=sha(Path(__file__)))


def score():
    out = exp.OUT/'recovery'
    check(sha(exp.OUT/'lock.json')==RAW and sha(out/'lock.json')==VISION
          and read(exp.OUT/'registration.json')==exp.registration()
          and not (out/'scores.json').exists() and not (out/'summary.json').exists(),
          'unsealed inputs or previously scored')
    with (exp.optics(),action.paused.development(),action.clock.development(),
          patch.multiple(audit.chain,paired_decisions=visual.control.paired,initial=initial),
          patch.object(audit,'summarize',summarize)):
        audit.score(exp,VISION)


if __name__=='__main__':
    score()
