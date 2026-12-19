"""Check each camera receipt at its own instant. Preserve the first scorer and input locks."""
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_parallax_paired_v1 as exp
import phase4_parallax_audit as base
import phase4_field_step_audit as steering
from phase4_parallax_audit import camera,check,sha,read,chain,trial

PHYSICAL = '7690fa01472a6a8ad5b58b86fd762f1c0d3cb5690bde103d0b17fd496bee2269'
VISION = '47efbed8146a070680a1186d9cddea2307cff05b4f41a405adc91e797872f568'
PREVIOUS = '957b95bd8fc6517b61c79f2c38e7272c8a91e7300298f17a2e89b6149a10b512'


def witness(d,key):
    row = d[key]
    at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
    i = trial.KEYS.index(key)
    check(i in (0,3) and at.tick==353+i and at.epoch==(0 if not i else 2) and at.ecm==trial.HOME
          and at.sensor==d['third']['sensor'] and row['serial']==i and row['before']==row['after']
          and d['field']['frames'][i]==key,'wrong return witness')
    return trial.s.station(camera.check_proof(row['before'],at,d['third']['render_targets']['wide']))


def station(experiment,d,batch,pair,n):
    if n==2 and d.get('field',{}).get('complete'):
        before = witness(d,'field_reference')
        after = witness(d,'field_3')
        check(before==pair['returned'] and after==d['station_audit'],'mismatched same-tick camera receipt')
        for actual in (before,after):
            experiment.at(experiment.sensor.validate_camera(actual),batch['station'])
    return steering.station(experiment,d,batch,pair,n)


def field(d,*args):
    result = base.field(d,*args)
    if result['complete']:
        first,last = witness(d,'field_reference'),witness(d,'field_3')
        result['return_delta'] = {k:float(np.max(abs(np.subtract(first[k],last[k])))) for k in first}
    return result


def summarize(rows,batch):
    return dict(base.summarize(rows,batch),original=sha(Path(base.__file__)),station_check=PREVIOUS,
        correction='The initial scorer stopped before producing scores. Verify the pre-move return '
          'against the exact tick 353 exposure and the final station against the exact tick 356 '
          'exposure. Apply the same original station envelope to both. Keep all other checks.')


def score(pin):
    root = exp.OUT
    check(pin==VISION and sha(root/'lock.json')==PHYSICAL and sha(root/'field/lock.json')==pin
          and sha(Path(steering.__file__))==PREVIOUS and not (root/'field/scores.json').exists()
          and not (root/'field/summary.json').exists(),'different or scored input')
    batch = read(root/'registration.json')
    check(all(sha(exp.ROOT/k)==v for k,v in batch['acquisition_sources'].items()),
          'changed acquisition or first scorer')
    original = base.score
    bindings = dict(original.__globals__,field=field,summarize=summarize,__file__=__file__)
    with patch.object(chain,'station',station):
        FunctionType(original.__code__,bindings,original.__name__)(exp,pin)


if __name__=='__main__':
    check(len(sys.argv)==2,'expected sealed field observations')
    score(sys.argv[1])
