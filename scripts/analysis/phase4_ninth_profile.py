"""Learn a separate optical silhouette on the original training split, without evaluation images."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_hold_visible_v2 as base
from phase4_hold_visible_v2 import ROOT,HOME,DATA,TRAIN,training,old,SHAPE,check,sha,read,emit,delta
import phase4_hold_contour_fit as contour

ID = 'phase4_ninth_profile_v1'
OUT = DATA/ID
PIN = '38324910e21f78a418928a00f375399f4825309fab7933f48eb887e8e436d188'
TARGET = (9,)


def plan():
    p = HOME/base.ID
    cfg = read(p/'start.json')
    summary = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and sha(p/'start.json')==summary['start'] and
          sha(p/'profile.json')==summary['profile'] and cfg['columns']==[14]
          and cfg['rows']==[4,5,6,7] and all(sha(ROOT/f)==h for f,h in cfg['files'].items()),
          'changed training control')
    groups,_,_ = training.setup(TRAIN)
    check(len(groups)==48 and len(training.FRAMES)==5 and cfg['train']==sha(TRAIN/'train/summary.json')
          and cfg['family_pins']=={k:sha(TRAIN/'train'/k/'acquired.json') for k in groups},
          'different training population')
    files = [Path(__file__),Path(contour.__file__),Path(base.__file__),Path(base.prior.__file__),
             Path(old.__file__),Path(old.worker.__file__),Path(old.plain.__file__)]
    return dict(id=ID,source=PIN,rows=cfg['rows'],columns=list(TARGET),train=cfg['train'],
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},shape=list(SHAPE),
        authority=False,qualification=False,independent_trials=0,
        design='Family 000 inspected before registration to check feasibility. Refit all 48 '
        'original training groups from scratch. Use the fixed detector and same single-column '
        'training procedure as column 14, changing only the target to column 9. Authenticate '
        'the training RGB, labels and frame stamps. No evaluation or qualification inputs. '
        'All training families must contribute to all rows. Require two optical classes in '
        'every 61 x 61 profile. Only the mean silhouette may be exported, without coordinates, '
        'camera, training labels, episode or stage information. No deployment or action.')


def fit(pin):
    check(pin==PIN,'expected training seal')
    cfg = plan()
    groups,_,_ = training.setup(TRAIN)
    background = delta.dictionary(TRAIN/'dictionary')[0][0]
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    total,count = np.zeros(SHAPE),np.zeros(SHAPE[:2],int)
    scores = {}
    with patch.object(base,'COLS',TARGET):
        for name,group in groups.items():
            parts,used = base.family(name,group,background)
            scores[name] = used.tolist()
            total += parts
            count += used
            if len(scores)%8==0:
                print('fitted',len(scores),flush=True)
    result = base.summarize(scores)
    check(plan()==cfg and result['used']==count.tolist(),'changed training data')
    emit(OUT/'profile.json',base.profile(total,count))
    profile = OUT/'profile.json'
    contour.Localizer(contour.load_profile(profile.read_bytes(),sha(profile)))
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,start=sha(OUT/'start.json'),profile=sha(profile),
                                  scores=sha(OUT/'scores.json')))
    print(result['used'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--fit','expected fit and control seal')
    fit(sys.argv[2])
