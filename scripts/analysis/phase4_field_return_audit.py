"""Bind the paired return to the actual same-tick exposure before the independent ECM excursion."""
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_full_field_audit as earlier
from phase4_full_field_audit import chain,replay,check,field,summarize,session
from phase4_view_audit import camera

ORIGINAL = chain.station


def station(exp,log,batch,pair,n):
    if n!=2 or 'field_reference' not in log:
        return ORIGINAL(exp,log,batch,pair,n)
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
    if log['field']['moves']:
        check(session.conditions(batch)[log['slot']].scenario=='view_bias'
              and len(log['field']['moves'])==2 and log['field']['moves'][-1]['accepted']
              and tuple(log['field']['moves'][-1]['after'])==session.HOME,'missing camera return')
        exp.at(exp.sensor.validate_camera(log['station_audit']),batch['station'])
    else:
        check(log['station_audit']==measured,'uncommanded movement')
    return ORIGINAL(exp,dict(log,station_audit=measured),batch,pair,n)


def score(exp,pin):
    method = earlier.previous.score
    bindings = dict(method.__globals__,session=session,field=field,summarize=summarize,__file__=__file__)
    with patch.object(chain,'station',station):
        return FunctionType(method.__code__,bindings,method.__name__)(exp,pin)


if __name__=='__main__':
    import run_phase4_field_probe_v3 as experiment
    check(len(sys.argv)==2 and not (experiment.OUT/'field/scores.json').exists(),'expected unscored field lock')
    score(experiment,sys.argv[1])
