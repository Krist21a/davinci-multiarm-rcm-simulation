"""Recover missing correspondence from the previous WORK image, without changing the span reference."""
from time import perf_counter_ns

import numpy as np

import phase4_second_session as session
from phase4_second_session import check,source,CHOICE,clock

PRIMARY = session.measurement
REFERENCES = dict(next_near='settled',next_confirm='next_near',staged='next_confirm',
                  staged_confirm='staged',second_open='open',second_arrival='second_open',
                  second_post='park',second_park='second_post')


def span(anchor,observed):
    """Compare like-for-like physical spans on the HD reader's rows 4,5,6,7."""
    a,b = [np.asarray(item['facts']['xyz'],float) for item in (anchor,observed)]
    check(a.shape==b.shape==(4,4,3) and np.isfinite([a,b]).all(),'invalid HD stations')
    values = []
    for xyz in (a,b):
        width = 1000.*np.linalg.norm(xyz[:,0]-xyz[:,2],axis=1)
        values.append(np.where((xyz[:,0,2]>0.)&(xyz[:,2,2]>0.),width,np.nan))
    ref,now = values
    good = np.flatnonzero((ref>=8.)&(ref<=18.)&(now>=8.)&(now<=18.))
    if len(good)<3:
        return dict(action='missing',usable=False,pair=None,rows=[],e_out_mm=None,MAD_out_mm=None,
                    ref_mm=[],cur_mm=[])
    diff = ref[good]-now[good]
    error = float(np.median(diff))
    mad = float(np.median(abs(diff-error)))
    action = ('dispersion' if mad>.15 else 'would_pull' if error>.12 else
              'overstretch_veto' if error<-.12 else 'in_band')
    return dict(action=action,usable=action!='dispersion',pair=[1,14],rows=(good+4).tolist(),
                e_out_mm=error,MAD_out_mm=mad,ref_mm=ref[good].tolist(),cur_mm=now[good].tolist())


def bridge(ask,anchor,previous,current,ids):
    pair = previous,current
    keys = [source.sensor.optics.fingerprint(p) for p in pair]
    check(keys[1]==ids[1] and len(set([*ids,keys[0]]))==3,'reused adjacent frame')
    reply = ask(CHOICE,pair)
    check(reply['alignment']==CHOICE and reply['current'] is not None,'unbound adjacent reading')
    here = reply['current']
    # Independent veto: do not hide an alarm or reset the reference after an earlier action.
    direct = source.sensor.visibility.inspect(here)
    measured = span(anchor,here)
    combined = dict(here,measurement=measured)
    verified = source.sensor.visibility.inspect(combined)
    return dict(ids=keys,reply=reply,anchored=combined,accepted=bool(direct['good'] and verified['good']))


def read(ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    anchor,primary = PRIMARY(ask,reference,arrays)
    current = source.select(arrays[:2],source.axes(CHOICE))
    report = primary['reply']
    if not eligible or report['current']['measurement']['action']!='missing':
        return anchor,current,primary
    check(previous is not None and reference is not None,'missing prior WORK')
    other = bridge(ask,report,previous,current,primary['ids'])
    timing = clock.assess(other['accepted'],(perf_counter_ns()-start)*1.e-6)
    return anchor,current,dict(primary,adjacent=other,original=primary['timing'],timing=timing,
                                reply=dict(report,current=other['anchored']),initial_reply=report)
