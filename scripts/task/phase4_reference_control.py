"""Bind the experimental reader at the last channel open, leaving all historical plans intact."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_reference_route_live as route
from phase4_reference_route_live import paused
import phase4_resume_view as action
import phase4_cross_audit as audit
from phase4_cross_audit import check,sha

ORIGINAL = paused.ORIGINAL
PAIRED = audit.original.timing.paired_decisions
SUMMARY = audit.summarize


def validate(row,initial):
    paused.check(row['reference'] is initial,'unexpected sampling role')
    route.verify(row)
    if initial and row['raw_action']=='UNCUT':
        paused.check(row['sampling']['rays']>0,'uncut without a measured reference')


def guarded(veto,entry,work,completed):
    try:
        validate(entry['wide'],completed==0)
    except Exception:
        veto.phase = 'stopped'
        raise
    return ORIGINAL(veto,entry,work,completed)


class Active:
    def __getattr__(self,key):
        return getattr(paused,key)

    @contextmanager
    def development(self):
        optical = paused.distal.approach.channel.WIDE.ALIGNED.candidate
        with paused.development():
            open_paused = optical.channel

            def open_integrated():
                # Only this one call resolves the worker executable. Registration and
                # unrelated workers continue to refer to their original dependencies.
                with route.development():
                    return open_paused()

            with patch.object(optical,'channel',open_integrated):
                yield


@contextmanager
def development():
    with patch.object(action,'paused',Active()),patch.object(paused,'ORIGINAL',guarded):
        yield


def paired(exp,batch,d,measured,pred):
    visits = PAIRED(exp,batch,d,measured,pred)
    for key,item in visits.items():
        actual,replay = d[key]['wide'],pred['pairs'][key]['wide']
        for row in (actual,replay):
            validate(row,key=='pair')
        if key=='pair':
            check(actual['sampling']==replay['sampling'] and d[key]['wide_hash']==pred['pairs'][key]['wide_hash'],
                  'unmatched sampling')
            item.update(sampling=actual['sampling'],reference_hash=d[key]['wide_hash'])
    return visits


def summarize(rows,batch):
    result = SUMMARY(rows,batch)
    changed = []
    for row in rows.values():
        first = row['visits'].get('pair')
        if first is None:
            check(row['closures']==0,'cut without reference')
            continue
        validate(dict(reference=True,raw_action=first['wide'],sampling=first['sampling']),True)
        check(paused.digest(first['reference_hash']) and all('sampling' not in v for k,v in row['visits'].items()
              if k!='pair'),'misplaced reference receipt')
        changed.append(first['sampling']['changed'])
    active = sum(n>0 for n in changed)
    return dict(result,reference_reads=len(changed),reference_changes=changed,active_references=active,
                passed=result['passed'] and active==4,reference_controller=sha(Path(__file__)),
                reference_process=sha(route.WORKER))


def score(exp,pin):
    with patch.object(audit.original.timing,'paired_decisions',paired),patch.object(audit,'summarize',summarize):
        audit.score(exp,pin)
