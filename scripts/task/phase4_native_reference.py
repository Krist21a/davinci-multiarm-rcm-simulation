"""Passive native first-shot HOLD and WORK checks. This reader exposes no motion interface."""
from time import perf_counter_ns

import numpy as np

from phase4_review_veto import fsm,check,deadline,number,optics
from phase4_dual_review import K

ORDER = ('loaded_ready','loaded_entrance','entrance_work_ref','support')
WORK = 'entrance_work_ref'


def admissible(tag,row):
    """Verify same-exposure data before acknowledging any transient optical reference."""
    check(tag in ORDER,'unexpected role')
    deadline(row['wall_ms'],row['observer_wall_ms'],row['ready_to_reply_ms'])
    check(row['action']==row['raw_action'],'downgraded sensor reply')
    if tag==WORK:
        check(row['action']=='work' and row.get('view') is not None
              and row.get('pose_accepted') is True and row.get('chart') is not None
              and row.get('tool') is not None and row.get('chart_anchor_mm') is None,
              'incomplete native WORK')
        fsm.read_work(row)
        return
    check(row['action']=='in_band','support not in band')
    error,mad = row['e_out_mm'],row['MAD_out_mm']
    check(number(error) and number(mad) and abs(error)<=.12 and 0.<=mad<=.15,'support displacement')
    if tag=='loaded_ready':
        fsm.valid_staging(row.get('staging'))


class Reader:
    """One chronological episode, or a separate isolated WORK observation. Never recover after refusal."""
    def __init__(self,pipe,*,work_only=False):
        self.pipe = pipe
        self.order = (WORK,) if work_only else ORDER
        self.tick = -1
        self.seen = set()
        self.stopped = False

    def observe(self,tag,tick,meta,arrays):
        check(not self.stopped,'closed support episode')
        self.stopped = True
        check(self.order and tag==self.order[0] and type(tick) is int and tick>self.tick
              and number(meta['stamp']) and abs(tick*.05-meta['stamp'])<1.e-7
              and meta['role']=='work' and meta['closed'] is True
              and abs(meta['focal']-K[2])<1.e-8,'unbound reference')
        state,ref = ('WORK' if tag==WORK else 'HOLD'),tag!='support'
        rgb,z,valid = arrays
        check(rgb.dtype==np.uint8 and rgb.shape==(960,1280,3) and z.dtype==np.float32
              and z.shape==valid.shape==(960,1280) and valid.dtype==bool
              and z.min()>=0 and z.max()<K[3] and valid.any() and np.array_equal(z>0.,valid)
              and all(a.flags.c_contiguous for a in arrays),'invalid sensor buffers')
        q = dict(state=state,reference=ref,epoch=int(tag!='loaded_ready'),tick=tick,
                 R=meta['cam_R'],t=meta['cam_t'],K=list(K))
        if tag==WORK:
            q.update(prior_mm=None,tag=tag,closed=True)
        ready = perf_counter_ns()
        digest = optics.fingerprint(arrays)
        check(digest not in self.seen,'repeated exposure')
        self.seen.add(digest)
        check(self.pipe.request({'wake':True})=={'awake':True},'worker unavailable')
        start = perf_counter_ns()
        self.pipe.image[:],self.pipe.depth[:] = rgb,z
        out = self.pipe.request(q)
        end = perf_counter_ns()
        accepted = False
        issue = None
        try:
            check(all(out[k]==q[k] for k in ('epoch','tick','state')),'mismatched reply')
            row = dict(out,observer_wall_ms=out['wall_ms'],wall_ms=(end-start)*1.e-6,
                       ready_to_reply_ms=(end-ready)*1.e-6,tag=tag,digest=digest,reference=ref)
            try:
                admissible(tag,row)
                accepted = True
            except (fsm.Stop,KeyError,TypeError,ValueError,ArithmeticError) as exc:
                issue = str(exc)
        finally:
            if ref:
                ack = self.pipe.request(dict(commit=accepted,tick=tick,state=state))
                check(ack.get('committed') is accepted,'optical commitment mismatch')
        self.tick = tick
        self.order = self.order[1:]
        self.stopped = not accepted or not self.order
        return dict(row=row,accepted=accepted,issue=issue,commit=ref and accepted)
