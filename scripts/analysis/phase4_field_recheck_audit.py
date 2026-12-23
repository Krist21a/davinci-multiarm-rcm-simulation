"""Audit the original field maneuver and account for a real extra shutter before restoration."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_recheck as task
import phase4_field_step_paused_audit as audit
from phase4_field_step_paused_audit import base,check,sha
from phase4_field_step_audit import camera,session,scene,replay,read,matches,REVIEW,FIELD

PRIOR = base.field
SUMMARY = audit.summarize


def instant(row):
    return camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))


def sequence(first,last):
    a,b = instant(first),instant(last)
    camera.validate(a)
    camera.validate(b)
    check(a.tick+1==b.tick and abs(b.stamp-a.stamp-.05)<1.e-7 and
          a.sensor==b.sensor and a.epoch==b.epoch and a.ecm==b.ecm and
          first['serial']==2 and last['serial']==3 and first['digest']!=last['digest'] and
          first['before']['target']==last['before']['target'] and
          np.allclose(first['before']['head'],last['before']['head'],atol=1.e-7,rtol=0.),
          'stale shutter or camera change')
    return b


def moves(rec,instants,decision,scenario,extra):
    if extra is None:
        return base_moves(rec,instants,decision,scenario)
    a,b,c = instants
    check(extra.tick==c.tick+1 and c.ecm==extra.ecm and extra.epoch==c.epoch
          and a.ecm==b.ecm==session.HOME and scenario!='view_bias','unavailable stationary interval')
    expected = []
    if decision['status']=='REQUEST':
        session.check_change('optical',b,c.ecm,False)
        check(c.ecm==tuple(decision['target']),'wrong optical arrival')
        expected.append(base.movement('optical',b.tick,b.ecm,c.ecm))
    else:
        check(decision==dict(status='STATIONARY') and c.ecm==b.ecm,'unrequested rotation')
    if extra.ecm!=session.HOME:
        session.check_change('restore',extra,session.HOME,decision['status']=='REQUEST')
        expected.append(base.movement('restore',extra.tick,extra.ecm,session.HOME))
    check(expected==rec['moves'] and rec['steps']==extra.tick+int(extra.ecm!=session.HOME)
          and rec['steps']<=task.LIMIT,'unverified restore after confirmation')
    return expected


base_moves = base.validate_moves


def field(d,r,observed,files,folder,model,condition,nodes,tcp):
    info = d.get('recheck')
    row = d.get('field_3')
    at = sequence(d['field_2'],row) if row else None
    def validate(*args):
        return moves(*args,at)
    with patch.object(base,'validate_moves',validate):
        result = PRIOR(d,r,observed,files,folder,model,condition,nodes,tcp)
    if not result['complete']:
        return result
    keys = list(task.KEYS[:2 if row else 1])
    check(info['complete'] and not info['authority'] and
          list(info['items'])==list(info['rows'])==keys and
          info['end']==instant(d[keys[-1]]).tick and
          bool(row)==('lens' in info)==('wide' in info) and
          ('position' in info)==(bool(row) and condition.scenario.startswith('occlusion_')),
          'unaccounted exposure')
    if not row:
        return result
    lens = info['lens']
    check(at.stamp==r['monitor'][at.tick-1]['time_s']==lens['start'] and row['before']==row['after']
          and row['entropy']==[d['seed'],353,3] and row['digest']==info['wide']['digest'] and
          row['sha256']==files[folder.name+'/field_3.npz'] and
          row['clock']==camera.assess(True,row['clock']['ms']) and
          info['wide']['clock']==camera.assess(True,info['wide']['clock']['ms']) and
          lens['restored'] and matches(lens['original'],REVIEW) and matches(lens['wide'],FIELD) and
          lens['wide']==[*row['before']['size'],row['before']['angle']] and
          matches(lens['final'],tuple(lens['original'])),'unverified second wide exposure')
    pose = camera.check_proof(row['before'],at,d['third']['render_targets']['wide'])
    arrays = replay.load(folder,files,'field_3')
    check(camera.optics.fingerprint(arrays)==row['digest'],'changed second wide image')
    extra = result['extra'] = dict(tick=at.tick,clock=row['clock'],reader=info['wide']['clock'],
                                   stamp=at.stamp,restored=True,digest=row['digest'])
    if 'position' in info:
        position = info['position']
        check(position['stamp']==at.stamp and position['serial']==3,'wrong obstacle time')
        target = scene.sightline(model,np.asarray(d['third']['work']['q']))
        first = base.framing.projection_context(d,'field_reference')[1:]
        world = scene.verify_position(d['field']['obstacle'],position,target,first)
        extra['depth'] = scene.depth_evidence(world,pose,arrays[1])
        extra['offset_m'] = position['offset_m']
        check(extra['depth']['visible'] and extra['depth']['contained'],'lost obstacle')
    return result


def summarize(rows,batch):
    result = SUMMARY(rows,batch)
    additional = [r['field']['extra'] for r in rows.values() if 'extra' in r['field']]
    for x in additional:
        check(x['tick']==356 and x['restored'] and all(x[k]==camera.assess(True,x[k]['ms'])
              for k in ('clock','reader')),'invalid extra receipt')
        if 'depth' in x:
            p = x['depth']
            check(p['visible'] and p['contained'] and 0<p['rays'] and
                  .8<=p['observed']/p['rays']<=1.,'insufficient obstacle evidence')
    return dict(result,extra=len(additional),extra_200_ms=sum(x['clock']['timely_200_ms'] for x in additional),
                extension=sha(Path(__file__)),worker=sha(task.WORKER))


def predict(exp,pin):
    with patch.object(task.reader,'WORKER',task.WORKER):
        audit.predict(exp,pin)


def score(exp,pin):
    with patch.object(base,'field',field),patch.object(audit,'summarize',summarize):
        audit.score(exp,pin)
