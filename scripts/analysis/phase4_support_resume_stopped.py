"""Complete the independent audit for V1's stopped near exposure. No inferred TCP or credit."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_support_resume_v1 as exp
from run_phase4_support_resume_v1 import read,check,sha,bridge,independent,review6

RAW = '66c3dfb7ab3e17f31d69b4240440fd5b6f1189be55e0c13df842e5ed1d343aa6'
VISION = '9badd3350865168f2888af5651c6964a9204762dac2c4a14bec24320241eaea9'
MISSING = review6.missing
SUMMARIZE = independent.summarize


def missing(d,r,steps):
    images = d['observations']
    tags = list(images)
    if not tags or tags[-1]!='near' or 'near' in d['scoring_sidecars']:
        return MISSING(d,r,steps)
    frame = images['near']
    hold = d['hold']['near']
    measure = hold['reply']['current']['measurement']
    check(tags==['reference','stage','arrival','confirm','near']
          and list(d['scoring_sidecars'])==tags[2:-1] and list(d['hold'])==tags[2:]
          and len(r['moves'])==2 and all(m['accepted'] and m['closed'] for m in r['moves'])
          and not r['passed'] and r['outcome']=='rejected' and r['error']=='visual support refused at near'
          and not d['closures'] and not d['spent'] and not d['released'] and not d['cycles']
          and 'recovery' not in d and not d['returned'] and not d['ready']
          and frame['consumed'] and steps==frame['steps']==len(r['monitor'])==160
          and frame['stamp']==r['monitor'][-1]['time_s']
          and np.allclose(frame['q'],r['moves'][-1]['q'],rtol=0.,atol=1.e-6)
          and not hold['timing']['functional'] and not measure['usable']
          and measure['action']=='missing' and measure['e_out_mm'] is None and not measure['rows'],
          'unexplained missing near pose')
    return 'near'


def summarize(rows,batch):
    result = SUMMARIZE(rows,batch)
    absent = []
    for name,r in rows.items():
        for tag,grade in r['entry'].items():
            if 'unscored' not in grade:
                continue
            check(tag=='near' and tag==list(r['entry'])[-1] and grade['pose_measured'] is False
                  and grade['unscored']==review6.REASON and not grade['accurate']
                  and not r['verified'] and not r['closures'] and r['outcome']=='rejected'
                  and r['error']=='visual support refused at near' and r['support']['steps']==160
                  and r['hold'][tag]['action']=='missing' and not r['hold'][tag]['verified']
                  and not r['recovery']['shots'] and not r['recovery']['restarted'],'incorrect near credit')
            absent.append([name,tag])
    check(absent==[[exp.SLOTS[1],'near']],'unexpected unscored set')
    return dict(result,unscored_tip_pose=absent,refusal_audit=sha(Path(__file__)))


def score():
    out = exp.OUT/'recovery'
    check(sha(exp.OUT/'lock.json')==RAW and sha(out/'lock.json')==VISION
          and exp.registration()==read(exp.OUT/'registration.json')
          and not (out/'scores.json').exists() and not (out/'summary.json').exists(),'changed or scored')
    with (bridge.optics(),patch.object(review6,'missing',missing),
          patch.object(independent,'summarize',summarize)):
        independent.score(exp,VISION)


if __name__=='__main__':
    score()
