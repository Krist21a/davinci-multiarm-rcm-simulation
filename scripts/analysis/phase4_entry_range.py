"""Offline range cross-check of an observed blade, without a camera translation or a world target."""
import numpy as np

import phase4_entry_rotation as rotation
from phase4_optical_reach import array,check,in_limits,orthogonal,visible


def offsets(depths_mm):
    """Keep the four photographs of a preparation together when checking the axial fit."""
    data = array(depths_mm,(4,4))
    residual = np.stack([group-np.median(np.delete(data,i,axis=0)) for i,group in enumerate(data)])
    check(np.max(abs(residual))<.05,'inconsistent calibration')
    return dict(offset_mm=float(np.median(data)),groups_mm=data.tolist(),held_mm=residual.tolist())


def projected(config,joints,axes):
    model,limits,plan = config
    q = array(joints,(6,))
    check(in_limits(q,limits,plan['shaft_abs_max_deg']),'outside calibration')
    return float(1000.*model.pose(q)[:,3]@orthogonal(axes)[:,2])


def reproject(call,depth_mm):
    """Return a distinct geometric estimate. The camera record remains unchanged."""
    prefix,advance,_ = visible(call)
    check(prefix==0 and not advance,'not a first entry')
    obs = call['observation']
    raw = array(obs['tip_m'],(3,))
    check(100.<depth_mm<160. and .10<raw[2]<.16,'outside calibrated depth')
    corrected = raw*(depth_mm/(raw[2]*1000.))
    shift = float(np.linalg.norm(corrected-raw)*1000.)
    check(shift<.05,'blade disagreement')
    mark = obs['landmark']
    point = array(mark['point_m'],(3,))
    result = dict(obs,tip_m=corrected.tolist(),chart=dict(obs['chart'],tip_m=corrected.tolist()),
                  landmark=dict(mark,displacement_m=(point-corrected).tolist()),
                  raw_tip_m=raw.tolist(),range_shift_mm=shift,encoder_assisted=True)
    revised = dict(call,observation=result)
    visible(revised)
    return revised


def estimate(config,photo,joints,station,baseline):
    """The independent fixed-rim and optical estimates are both necessary."""
    q = array(joints,(6,))
    edge,blade = photo['edge'],photo['blade']
    check(photo['sha256']==baseline['sha256'] and np.array_equal(q,baseline['joints']),'mixed frame')
    result = dict(sha256=photo['sha256'],joints=q.tolist(),compatible=False,issue='withheld')
    if not baseline['compatible'] or edge['issue'] or blade['issue']:
        return result
    try:
        direction = baseline['estimate']
        check(direction['ok'] and direction['state']=='compatible' and 0.<=direction['angle_deg']<=.10
              and baseline['optical']['ok'] and not baseline['issue'] and not baseline['edge_issue'],
              'original assessment unavailable')
        for view in (edge,blade):
            call = view['call']
            check(call['bound'] and not call['late'] and 0.<=call['reader_ms']<=call['ms']==view['ms']<=200.
                  and call['observation']['bound'] and call['observation']['digest']==photo['digest'],
                  'different or late shutter')
        axes = orthogonal(station['rotation'])
        check(np.allclose(orthogonal(edge['call']['observation']['axes']),
                          orthogonal(blade['call']['observation']['chart']['axes']),rtol=0.,atol=1.e-6),
              'different fixed edges')
        depth = projected(config,q,axes)+station['offset_mm']
        revised = reproject(blade['call'],depth)
        estimate = rotation.solve(*config,q,revised,axes)
        result.update(depth_mm=depth,shift_mm=revised['observation']['range_shift_mm'],
                      optical=estimate,compatible=estimate['ok'],issue=None if estimate['ok'] else 'IK failed')
    except (KeyError,ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError) as exc:
        result['issue'] = str(exc)
    return result
