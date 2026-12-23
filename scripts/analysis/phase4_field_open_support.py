"""Offline, same-angle reference comparison at the first open shutter. No actuation."""
import numpy as np

from phase4_field_bite import STAGE,STEPS,check,inspect,support,camera
from phase4_field_placement_study import span


def eligible(baseline):
    """Reconsider missing correspondence only. Retain every measured alarm."""
    if not support.missing(baseline) or 'supplement' not in baseline:
        return False
    extra = baseline['supplement']
    tests = [extra['cross'],*(m['measurement'] for m in extra['spans'].values())]
    return bool(not extra['accepted'] and extra['independent']['action']=='in_band'
                and all(x['action'] in ('missing','in_band') for x in tests))


def alternate(ask,reference,previous,work,baseline,shot,placed,frame,proof,station,model):
    """Compare each accepted pre-open image to the same current frame, preserving the original zero."""
    check(shot['steps']==STEPS[0] and shot['shutter']['serial']==25
          and shot['stamp']==shot['shutter']['stamp'] and list(previous)==list(STAGE)
          and shot['epoch']==station['shutter']['epoch'] and shot['digest']==frame['result']['digest']
          and shot['work_digest']==camera.optics.fingerprint(work)
          and np.allclose(shot['jaws'],.5,rtol=0.,atol=1.e-6),'invalid open witness')
    candidates = {}
    for i,k in enumerate(STAGE):
        prior = placed['rows'][k]
        last = previous[k]
        witness = placed['holds'][k]
        check(prior['steps']==387+i and prior['shutter']['serial']==6+i
              and prior['shutter']['epoch']==shot['epoch'] and prior['jaws']==[0.,0.]
              and prior['shutter']['sensor']==shot['shutter']['sensor']
              and abs(shot['stamp']-prior['stamp']-.05*(4-i))<1.e-7
              and prior['stamp']==prior['shutter']['stamp'] and prior['consumed']
              and np.allclose(prior['q'],shot['q'],rtol=0.,atol=1.e-6)
              and witness['accepted'] and witness['measurement']['action']=='in_band'
              and witness['ids']==[baseline['ids'][0],camera.optics.fingerprint(last)],
              'untrusted support reference')
        _,_,event = support.read(ask,reference,last,work,True)
        check(event['ids']==baseline['ids'] and event.get('initial_reply')==baseline.get('initial_reply')
              and ('adjacent' not in event or event['adjacent']['ids']==[witness['ids'][1],baseline['ids'][1]]),
              'changed baseline or wrong pairing')
        candidates[k] = span(event)
    check(len({v['ids'][1] for v in placed['holds'].values()})==2,'repeated staged witness')
    decision,reason = None,None
    try:
        decision = inspect(shot,frame,proof,0,station,model)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        reason = str(exc)
    consider = eligible(baseline)
    both = all(v['accepted'] for v in candidates.values())
    extra = baseline.get('supplement',{})
    return dict(eligible=consider,pair=both,candidates=candidates,decision=decision,reason=reason,
                possible=bool(consider and both and decision),authority=False,
                baseline=baseline['reply']['current']['measurement']['action'],
                direct=extra.get('independent',{}).get('action'),cross=extra.get('cross',{}).get('action'))


def closed_pair(d,frames,station,model):
    """Replay the original transactional read on private copies. No change to the logged verdict."""
    from phase4_field_bite import NAMES,chain
    keys = NAMES[2:]
    if not all(k in frames for k in keys):
        return None
    images,rows,readings = [],[],[]
    cycle = d['camera_stroke']
    try:
        for i,k in enumerate(keys,2):
            evidence = frames[k]
            shot = d[k]
            result = evidence['image']['result']
            check(shot['reason']=='unbound closed exposure' and not shot['consumed']
                  and evidence['reason']==shot['reason'] and not evidence['decision']
                  and evidence['support']['accepted'] and result['bound'] is True and result['jaw']=='closed'
                  and shot['digest']==result['digest'] and shot['jaws']==[0.,0.]
                  and shot['q']==cycle['actions'][-1]['after']['psm2']['q']
                  and shot['stamp']==shot['shutter']['stamp'] and shot['shutter']['serial']==25+i
                  and shot['epoch']==station['shutter']['epoch'] and shot['steps']==STEPS[i],
                  'not exclusively an ordering rejection')
            # Same provisional state as phase4_chain_session.observe_chain. Retain the original refusal.
            local = dict(shot,consumed=True)
            value = inspect(local,evidence['image'],cycle['proof'],i,station,model)
            readings.append(value)
            rows.append(local)
            images.append(evidence['image'])
        chain.path.pair(images,rows,station,model,'remote')
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(reason=str(exc),readings=readings,confirmed=False,authority=False)
    return dict(reason=None,readings=readings,confirmed=True,authority=False)
