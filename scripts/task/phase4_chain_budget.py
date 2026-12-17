"""Use the most recent measured advance allowance to plan the fourth closed placement."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_terminal_budget as budget
from phase4_terminal_budget import live
from phase4_chain_visible import script,seal,MODE,current,session,chain,rim,prepare


def near(d,n,*args):
    if n==3:
        return budget.plan(d,n,*args,'split')
    return live.near(d,n,*args)


@contextmanager
def development():
    with patch.multiple(chain,near=near,prepare=prepare):
        yield


def worker(out,lua,port,jobs):
    with (current.development(),development(),rim.channel(*session.first.archive.constants()) as eye,
          patch.object(live.Trial,'late_eye',eye,create=True),patch.object(session,'Trial',live.Trial)):
        return session.worker(out,lua,port,jobs)
