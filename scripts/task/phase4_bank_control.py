"""Install one supported two-bank endpoint reader, keeping the other four visits unchanged."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_reference_control as control
import phase4_placement_audit as placement
import phase4_terminal_bank_projection as study
from phase4_reference_control import route,paused,check,sha

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_bank_route_worker.py'
BASE = route.development
VALIDATE = control.validate
SUMMARY = placement.summarize


@contextmanager
def active():
    with patch.object(paused,'WORKER',WORKER):
        yield


def validate(row,initial):
    VALIDATE(row,initial)
    if row.get('epoch')!=4:
        check('distal' not in row,'terminal evidence in an earlier view')
        return
    if row.get('raw_action')=='TARGET_CERT':
        p = row.get('distal',{})
        check(not initial and row['tick']==37 and study.inside(p)
              and p['revised']['mm']==row['s_hat_mm'] and p['revised']['interval']==row['interval_mm']
              and p['revised']['status']==row['raw_action'],'unsupported terminal reading')


@contextmanager
def development():
    with patch.object(route,'development',active),patch.object(control,'validate',validate):
        yield


@contextmanager
def historical():
    with patch.object(route,'development',BASE),patch.object(control,'validate',VALIDATE):
        yield


def summarize(rows,batch):
    report = SUMMARY(rows,batch)
    total = accepted = overlap = gained = lost = 0
    for row in rows.values():
        visit = row['visits'].get('fifth')
        if not visit:
            continue
        total += 1
        proof = visit.get('distal') or {}
        if not study.inside(proof):
            check(not visit['accepted'] and not row['verified'],'completion without two projections')
            continue
        new = proof['revised']
        check(new['mm']==visit['measurements'][2] and new['interval']==visit['interval']
              and new['status']==visit['wide']=='TARGET_CERT','different terminal receipt')
        accepted += 1
        narrow = visit['narrow_interval']
        if not narrow:
            check(not visit['accepted'],'missing confirmation')
            continue
        def agrees(interval):
            a,b = interval
            x,y = narrow
            return max(a,x)<=min(b,y)
        old,now = (agrees(proof[k]['interval']) for k in ('original','revised'))
        check(not visit['accepted'] or now,'disjoint endpoint approval')
        overlap += int(now)
        gained += int(now and not old)
        lost += int(old and not now)
    return dict(report,terminal_exposures=total,terminal_projections=accepted,terminal_overlap=overlap,
                terminal_gained=gained,terminal_lost=lost,prior_process=report['reference_process'],
                reference_process=sha(WORKER),bank_controller=sha(Path(__file__)),
                passed=report['passed'] and total==accepted==overlap==4 and not lost)


def score(exp,pin):
    with patch.object(placement,'summarize',summarize):
        placement.score(exp,pin)
