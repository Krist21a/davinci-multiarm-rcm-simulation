"""The paired WORK measurements select a single native field before any terminal exposure."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_terminal_receipt as previous
from phase4_terminal_receipt import (chain,check,session,current,script,seal,MODE,prepare,rim,
                                     prior,near,development)
import phase4_bank_review as approach

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_distal_review_worker.py'


EARLY = approach.use


def use(work):
    if work['closures']!=4:
        return EARLY(work)
    return (work.get('tag')=='closed_secondary' and work['tick']==36
            and 8.<work['mm']<=10.5 and 8.<work['post_mm']<=10.5)


@contextmanager
def optical():
    with patch.multiple(approach,use=use,WORKER=WORKER),approach.optical():
        yield


def worker(out,lua,port,jobs):
    with patch.multiple(approach,use=use,WORKER=WORKER):
        return previous.worker(out,lua,port,jobs)
