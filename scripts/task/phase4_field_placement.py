"""Re-use the third-stroke wall measurement after a measured camera rotation. No actuator."""
from unittest.mock import patch

import numpy as np

import phase4_third_placement as placement
import phase4_wall_channel as wall
from phase4_field_approach import check,axis,KEYS,TAGS,path,support,eyes,camera


def same_pose(a,b):
    return all(np.allclose(a[k],b[k],atol=1.e-7,rtol=0.) for k in ('cam_R','cam_t'))


def prior(remote,near,previous,current,baseline,ask,reference):
    """A changed camera may invalidate optical flow. Only reconsider an absent correspondence."""
    check(remote['steps']==356 and near['steps']==371 and remote['stamp']==remote['shutter']['stamp']
          and near['stamp']==near['shutter']['stamp'] and abs(near['stamp']-remote['stamp']-.75)<1.e-7
          and all(remote['shutter'][k]==near['shutter'][k] for k in ('sensor','epoch','surface'))
          and remote['shutter']['serial']==3 and near['shutter']['serial']==4
          and remote['shutter']['role']=='stationary_native' and near['shutter']['role']=='closed_arrival'
          and remote['digest']!=near['digest'] and remote['jaws']==near['jaws']==[0.,0.],
          'missing parked witness')
    if not support.missing(baseline):
        return None
    before = support.source.select(previous[:2],support.source.axes(support.CHOICE))
    _,_,event = support.read(ask,reference,before,current,True)
    check(event['ids']==baseline['ids'] and event['initial_reply']==baseline['initial_reply']
          and event['adjacent']['ids'][0]==camera.optics.fingerprint(before)
          and event['adjacent']['ids'][0] not in baseline['adjacent']['ids'],'different initial evidence')
    return event



def reverse(rows,baseline,confirmation,arrays,ask,reference):
    """Wait until both frames are in. Never reuse a later decision as an earlier command."""
    check(list(rows)==list(arrays)==list(TAGS),'missing close pair')
    a,b = rows.values()
    check(a['steps']==371 and b['steps']==372 and a['q']==b['q'] and a['jaws']==b['jaws']==[0.,0.]
          and abs(b['stamp']-a['stamp']-.05)<1.e-7 and a['digest']!=b['digest']
          and all(r['shutter']['stamp']==r['stamp'] and r['shutter']['serial']==i+4
                  and r['shutter']['role']=='closed_arrival' for i,r in enumerate((a,b)))
          and all(a['shutter'][k]==b['shutter'][k] for k in ('epoch','sensor','surface')),
          'changed camera, blade or interval')
    if not support.missing(baseline) or not confirmation['timing']['functional']:
        return None
    first,last = [support.source.select(v[:2],support.source.axes(support.CHOICE)) for v in arrays.values()]
    keys = [camera.optics.fingerprint(x) for x in (first,last)]
    check(len(set(keys))==2 and [baseline['ids'][1],confirmation['ids'][1]]==keys
          and baseline['ids'][0]==confirmation['ids'][0]==camera.optics.fingerprint(reference)
          and confirmation['reply']['current']['measurement']['action']=='in_band',
          'unmatched second support')
    _,_,event = support.read(ask,reference,last,arrays[TAGS[0]],True)
    check(event['ids']==baseline['ids'] and event['initial_reply']==baseline['initial_reply']
          and event['adjacent']['ids']==keys[::-1],'wrong flow references')
    return event


def solve(plan,uncut,original,remote,images,rows,constants,settings):
    """Keep the uncut reference in its measured pose, not in the later, rotated camera frame."""
    check(list(images)==list(rows)==list(TAGS) and list(remote)==list(KEYS)
          and same_pose(*remote.values()) and plan['digests']==[r['digest'] for r in remote.values()]
          and plan['stamp']==remote[KEYS[-1]]['stamp'] and plan['prefix']==5
          and all(r['steps']==371+i and r['shutter']['serial']==4+i
                  and r['shutter']['role']=='closed_arrival' and r['shutter']['epoch']==remote[KEYS[-1]]['shutter']['epoch']
                  and r['shutter']['surface']==remote[KEYS[-1]]['shutter']['surface']
                  and r['digest']==images[k]['result']['digest'] for i,(k,r) in enumerate(rows.items())),
          'different observations or camera')
    station = remote[KEYS[-1]]
    reference = axis.direction.adjustment.reference
    anchor = reference.reference(uncut,original)
    check(anchor['digest']==plan['reference'],'different intact reference')

    def fixed(row,pose):
        check(row is uncut and pose is station,'unbound intact pose')
        return anchor

    keys = placement.KEYS
    cycle = dict(images=dict(zip(keys,images.values(),strict=True)),approach=plan)
    d = dict(zip(keys,rows.values(),strict=True))
    d.update(observations=dict(settled=uncut),cycles={'2':cycle})
    with patch.object(reference,'reference',fixed):
        result = placement.near(d,2,station,*constants,settings)
    proposal = result['candidates'][-1]
    check(proposal['sources']==[anchor['digest'],*[r['digest'] for r in rows.values()]]
          and result['goal_q']==proposal['start_q'] and result['min_clearance_mm']>=.40
          and result['travel_mm']<=.40 and proposal['travel_mm']<=2. and not proposal['loss_mm'],
          'unbound fitted movement')
    return result


def candidate(reader,arrays,near,remote,uncut,original,constants,settings):
    frames,rows = {},{}
    for k in TAGS:
        reader.reset()
        frame = frames[k] = eyes.capture(reader,arrays[k])
        m = frame['result']
        check(m['digest']==camera.optics.fingerprint(arrays[k]),'different wall frame')
        rows[k] = dict(near['rows'][k],digest=m['digest'],consumed=m['bound'])
    choice = remote['choice']['selected']
    poses = {k:v['row'] for k,v in remote['items'].items()}
    plan,reason = None,None
    try:
        plan = solve(choice,uncut,original,poses,frames,rows,constants,settings)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        reason = str(exc)
    return dict(plan=plan,reason=reason,frames=frames,rows=rows)
