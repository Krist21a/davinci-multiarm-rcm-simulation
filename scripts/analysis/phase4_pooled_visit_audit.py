"""Audit the already sealed paired shutters against their actual WORK visit, including fourth approach."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_pooled_resume_v2 as run
import phase4_pooled_resume_audit as audit
from phase4_dual_confirmation_audit import camera,packet,session,check,sha,ROOT,START

ORIGINAL = audit.dual.shutter
SUMMARY = audit.summarize
OPTICAL = 'f8acea7db7d9ec696743f6708241d5c92696999047db7380869c592bbad581eb'
PHYSICAL_SCORE = 'd2e629a13bd627ad342d0f47edfdecfcb8e1705f6e0de79f4147fd96f56eb254'


def visits(d):
    """Same chronology as phase4_chain_audit.station. No numeric tolerance on returned poses."""
    third,fourth = d['third'],d['fourth']
    check('fifth' not in d and third['accepted'] and fourth['accepted'] and
          third['returned']==third['guards'][-1]['actual']==d['before_fourth']==fourth['guards'][0]['actual']
          and fourth['returned']==fourth['guards'][-1]['actual']==d['station_audit'] and
          third['sensor']==fourth['sensor'] and third['render_targets']==fourth['render_targets']
          and third['stamp']==d['second_park']['stamp'] and fourth['stamp']==d['third_park']['stamp']
          and third['stamp']<fourth['stamp'] and fourth['work']==d['cycles']['2']['work']
          and d['second_park']['steps']==START,'unbound work visit')


def shutter(d,r,files,name,hd,key,serial):
    if 'fourth' not in d:
        return ORIGINAL(d,r,files,name,hd,key,serial)
    visits(d)
    target = d['fourth']
    tick,stamp = d[hd]['steps'],d[hd]['stamp']
    park = d['third_park']['steps']
    if hd not in session.bridge.chain.tags(3):
        check(tick<=park and stamp<=target['stamp'],'earlier view after fourth review')
        # Third park is exposed before the next review at the same simulation instant.
        return ORIGINAL(dict(d,station_audit=d['before_fourth']),r,files,name,hd,key,serial)
    v = d[key]
    p,lens = v['before'],v['lens']
    check(hd=='fourth_near' and key=='dual_'+hd and serial==30 and tick==park+session.bridge.chain.STEPS[0]
          and v['paired_digest']==d[hd]['digest'] and v['hd']==hd and v['serial']==serial and
          v['steps']==tick and v['stamp']==stamp==r['monitor'][tick-1]['time_s'] and
          abs(stamp-d['third']['stamp']-.05*(tick-START))<1.e-7 and
          abs(stamp-target['stamp']-.05*(tick-park))<1.e-7 and
          v['entropy']==[d['seed'],463,serial] and p==v['after'] and
          v['clock']==camera.assess(True,v['clock']['ms']) and v['sha256']==files[name+'/'+key+'.npz'],
          'unbound fourth shutter')
    session.wide.validate(p,target,stamp)
    matrix = np.asarray(p['head']).reshape(3,4)
    pose = matrix[:,:3],matrix[:,3]
    check(packet.s.station(pose)==target['returned']==d['station_audit'] and lens['start']==stamp
          and lens['restored'] is True and packet.base.matches(lens['original'],packet.REVIEW)
          and packet.base.matches(lens['wide'],packet.FIELD) and lens['wide']==[*p['size'],p['angle']]
          and packet.base.matches(lens['final'],tuple(lens['original'])),'fourth camera changed')
    return v['clock']['ms']


def summarize(rows):
    original = SUMMARY(rows)
    path = Path(__file__)
    return dict(original,visit_audit={path.relative_to(ROOT).as_posix():sha(path)},optical=OPTICAL,
                visit_revision='Bind the recorded returned pose to the next review entry or final audit. '
                'Keep prior cuts, commands, individual cameras, timing and lens checks unchanged.')


if __name__=='__main__':
    parser = run.trial.pilot.parser()
    for mode in ('check','collect','predict','score','observe','compare'):
        parser.add_argument('--'+mode)
    args = parser.parse_args()
    check(args.compare==PHYSICAL_SCORE==sha(run.OUT/'recovery/summary.json')
          and not any((args.check,args.collect,args.predict,args.score,args.observe)) and
          OPTICAL==sha(run.OUT/'dual/lock.json'),'unverified comparison inputs')
    with patch.object(audit.dual,'shutter',shutter),patch.object(audit,'summarize',summarize):
        run.run(args)
