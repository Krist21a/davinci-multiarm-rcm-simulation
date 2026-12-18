"""Bind the sampler at the final optical process, with an explicit per-reference receipt."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_paused_review as paused
from phase4_paused_review import check

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_reference_route_worker.py'


def verify(row):
    if not row['reference']:
        check('sampling' not in row,'reference receipt on post-cut read')
        return
    proof = row.get('sampling')
    check(type(proof) is dict and set(proof)=={'mode','calls','rays','changed'}
          and proof['mode']=='axis' and all(type(proof[k]) is int for k in ('calls','rays','changed'))
          and 0<=proof['calls']<=1 and 0<=proof['changed']<=proof['rays']
          and (proof['calls']==1 or not proof['rays']) and
          (row['raw_action']!='UNCUT' or proof['calls']==1),'invalid initial sampling evidence')


@contextmanager
def development():
    with patch.object(paused,'WORKER',WORKER):
        yield
