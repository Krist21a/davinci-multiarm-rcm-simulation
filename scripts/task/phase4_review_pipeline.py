"""Overlapped optical processing. All simulator calls and commitments stay on the owner thread."""
from time import perf_counter_ns

import numpy as np

import phase4_first_review as review
from phase4_first_review import bind,check


def wide_read(pipe,images,token,ref,pose):
    # This worker receives only two immutable optical arrays and the frozen camera pose.
    begin = perf_counter_ns()
    mapped = bind.response.mapped(images[0]),images[1]
    digest = bind.host.optics.fingerprint(mapped)
    row = bind.host.wide_read(pipe,mapped,token,ref,pose)
    return row,digest,begin,perf_counter_ns()


def acquire(pool,pipe,narrow,entry,expose,guard,ref):
    """Overlap one first-shot inference with the stationary check and second shutter."""
    token = (0,4) if ref else (1,13)
    entry.update(token=list(token),accepted=False,acquisition_ms=[])
    wide,meta = expose('wide')
    start = perf_counter_ns()
    check(len(wide)==3 and all(not a.flags.writeable for a in wide),'mutable wide packet')
    pose = dict(R=np.array(entry['cam_R']),t=np.array(entry['cam_t']))
    job = pool.submit(wide_read,pipe,wide[:2],token,ref,pose)
    pending = ref
    try:
        try:
            guard()
            before = perf_counter_ns()
            detail,other = expose('narrow')
            received = perf_counter_ns()
            check(len(detail)==3 and all(not a.flags.writeable for a in detail),'mutable detail packet')
            call = narrow.read(detail)
            done = perf_counter_ns()
        finally:
            # Never issue a discard, another command, or use the shared page while READ is in flight.
            row,digest,begin,end = job.result()
        joined = perf_counter_ns()
        # Charge submission, scheduling and both conversions. No overlap is subtracted
        # from the individual or combined processing deadlines.
        one = end-start+sum(meta['parts_ns'][2:])
        two = done-received+sum(other['parts_ns'][2:])
        row.update(ready_to_reply_ms=one*1.e-6,post_bite_mm=None if ref else entry['work']['post_mm'])
        call.update(ready_ms=two*1.e-6)
        times = dict(wide_start=begin-start,wide_end=end-start,narrow_start=before-start,
                     narrow_ready=received-start,narrow_end=done-start,joined=joined-start)
        entry.update(wide=row,wide_hash=digest,wide_digest=meta['digest'],narrow=call,
                     narrow_hash=other['digest'],processing_ms=(one+two)*1.e-6,
                     acquisition_ms=[meta['acquisition_ms'],other['acquisition_ms']],pipeline_ns=times)
        guard()
        pending = False
    finally:
        if pending:
            discard(pipe)


def discard(pipe):
    check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),
          'reference not discarded')


def first_pair(pool,pipe,narrow,models,selection,entry,expose,guard):
    veto = bind.host.Veto(models,selection)
    pending = False
    entry.update(committed=False,accepted=False)
    try:
        acquire(pool,pipe,narrow,entry,expose,guard,True)
        pending = True
        verdict = bind.checked(veto,entry)
        check(verdict.status=='UNCUT' and veto.phase=='advance','unconfirmed entry')
        pending = False
        check(pipe.request(dict(commit=True,tick=4,state='READ'))==dict(committed=True),'commit failed')
        entry.update(committed=True)
        guard()
        entry.update(accepted=True)
    except bind.fsm.Stop as exc:
        entry.update(refusal=str(exc))
    finally:
        if not entry['accepted']:
            veto.phase = 'stopped'
        if pending:
            discard(pipe)


def second_pair(pool,pipe,narrow,veto,entry,expose,guard,current):
    try:
        check(veto.phase=='review' and veto.last is not None and veto.last.closures==0,
              'no committed reference or stopped')
        acquire(pool,pipe,narrow,entry,expose,guard,False)
        result = review.reconcile(veto,entry,current())
        guard()
        entry.update(accepted=True,verdict=vars(result).copy())
    except bind.fsm.Stop as exc:
        entry.update(accepted=False,refusal=str(exc))
    finally:
        veto.phase = 'stopped'
