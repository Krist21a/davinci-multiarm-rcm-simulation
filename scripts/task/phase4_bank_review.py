"""Read the middle of an observed recess during the approach, never at the endpoint."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_chain_budget as prior
from phase4_chain_budget import session,chain,prepare,near,script,seal,MODE,current,development,rim
from phase4_chain_control import paired,check
import run_phase4_inward_review as channel

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_bank_review_worker.py'
ORIGINAL = session.acquire


def use(work):
    return (work.get('tag')=='closed_secondary' and 6.<work['mm']<8.
            and 6.<work['post_mm']<8.)


def acquire(pipe,narrow,entry,expose,guard):
    if not use(entry['work']):
        return ORIGINAL(pipe,narrow,entry,expose,guard)
    def native(rgb,z,setting):
        check(setting==session.aligned.candidate.SETTING and not rgb.flags.writeable
              and not z.flags.writeable,'changed native packet')
        return rgb,z
    with (patch.object(session.aligned.candidate,'response',native),
          patch.object(session.aligned,'POST',paired.host.wide_read)):
        return ORIGINAL(pipe,narrow,entry,expose,guard)


@contextmanager
def optical():
    original = channel.channel
    def open_wide():
        with patch.object(channel.candidate,'WORKER',WORKER):
            return original()
    with patch.object(channel,'channel',open_wide),patch.object(session,'acquire',acquire):
        yield


def worker(out,lua,port,jobs):
    with optical():
        return prior.worker(out,lua,port,jobs)
