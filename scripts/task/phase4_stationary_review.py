"""Functional paired REVIEW at one unchanged simulation instant, with separate timing scores.

The individual optical workers and the original veto retain their own transport
and response checks. No packet, clock or veto result is rewritten.
"""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import phase4_first_open as gate
import phase4_first_review as review
import phase4_stationary_clock as clock
from phase4_entry_bind import check,number,digest,fsm,host

bind = review.bind


def clocks(entry):
    wide,narrow = entry['wide'],entry['narrow']
    times = entry['acquisition_ms']
    total = entry['processing_ms']
    check(len(times)==2 and all(number(t) and t>0. for t in
          (*times,total,wide['ready_to_reply_ms'],narrow['ready_ms']))
          and abs(total-wide['ready_to_reply_ms']-narrow['ready_ms'])<1.e-6,
          'incomplete paired timing')
    return dict(acquisition=[clock.assess(True,t) for t in times],processing=clock.assess(True,total))


def stationary(entry,completed):
    work,guards = entry['work'],entry['guards']
    stamp,sensor = entry['stamp'],entry['sensor']
    pose = {key:entry[key] for key in ('cam_R','cam_t')}
    check(type(completed) is int and 0<=completed<=4 and len(guards) in (4,5,6)
          and number(stamp) and stamp==work['stamp'] and sensor==work['sensor']
          and work['closures']==completed and work['tick']==(3 if not completed else 4+8*completed)
          and entry['pose']==list(fsm.REVIEW)==entry['wide']['ecm']
          and pose['cam_R']==entry['wide']['R'] and pose['cam_t']==entry['wide']['t']
          and entry['wide']['focal']==host.K[2],'unbound review station')
    state = guards[0]['arms']
    check(set(state)=={'psm1','psm2','psm3'} and state['psm2']['q']==work['q']
          and state['psm2']['joints']==work['jaws']==[0.,0.]
          and all(g['arms']==state and g['sample']['stamp']==stamp for g in guards),
          'moving or stale review')
    samples = guards[1:4]
    first = samples[0]['sample']['digest']
    check(digest(first) and all(g['sample']['digest']==first and g['pose']==entry['pose']
          and g['actual']==pose for g in samples),'different station between lenses')
    timing = clocks(entry)
    for i,kind in enumerate(('wide','narrow')):
        frame = entry['frames'][kind]
        shot,parts = frame['shutter'],frame['parts_ns']
        check(shot['sensor']==sensor and shot['serial']==2*completed+1+i and shot['stamp']==stamp
              and shot['work']==work['tick'] and len(parts)==4 and all(type(t) is int and t>0 for t in parts)
              and frame['acquisition_ms']==sum(parts)*1.e-6==entry['acquisition_ms'][i]
              and frame['digest']==entry['narrow_hash' if i else 'wide_digest'],'stale lens or clock')
    return timing


def reference(pair):
    stationary(pair,0)
    check(pair['token']==[0,4] and pair['wide']['action']==pair['narrow']['result']['decision']=='UNCUT',
          'missing intact verdict')
    return deepcopy({k:pair[k] for k in ('token','work','stamp','sensor','pose','wide','narrow',
                                        'wide_hash','narrow_hash','acquisition_ms','processing_ms')})


def reconcile(veto,entry,work,completed):
    """Retain the same first-shot optical veto for the initial and subsequent visits."""
    try:
        stationary(entry,completed)
        check(work==entry['work'] and work['tag']==('closed_secondary' if completed else 'entrance_work_ref')
              and entry['token']==[completed,work['tick']+1],'wrong WORK or REVIEW token')
        keys = [work['digest'],entry['wide_digest'],entry['wide_hash'],entry['narrow_hash']]
        if completed:
            keys.append(work['post_digest'])
        check(len(set(keys))==len(keys) and all(digest(k) for k in keys) and veto.seen.isdisjoint(keys),
              'duplicate exposure')
        result = veto.reconcile(entry['wide'],work,work['post_mm'] if completed else None,completed,
                                tuple(entry['token']),entry['wide_hash'],entry['narrow_hash'],entry['narrow'])
        expected = ('UNCUT','BELOW_CERT','BELOW_CERT','BELOW_CERT','TARGET_CERT')[completed]
        check(result.status==expected and result.prefix==(0,3,5,7,9)[completed]
              and veto.phase==('withdraw' if completed==4 else 'advance')
              and (completed in (0,4) or 0.<result.primary<9.),'wrong optical progress')
        return result
    except Exception:
        veto.phase = 'stopped'
        raise


def checked(veto,entry):
    return reconcile(veto,entry,entry['work'],0)


def after_first(veto,entry,work):
    return reconcile(veto,entry,work,1)


@contextmanager
def development():
    """Only install inside a dedicated stepped worker or its independent replay process."""
    with (patch.object(bind,'checked',checked),patch.object(gate,'reference',reference),
          patch.object(review,'reconcile',after_first)):
        yield
