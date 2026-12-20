"""Bind one new wide optical process for the active read and its independent replay only."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import phase4_bank_control as terminal
import phase4_rim_transfer as transfer
from phase4_bank_control import check,paused

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_rim_return_worker.py'
VISIBILITY = WORKER.with_name('phase4_visibility_route_worker.py')
INSIDE = transfer.bind(terminal.study.inside,projection=SimpleNamespace(
    bank=SimpleNamespace(measure=transfer.measure),CAL=transfer.projection.CAL))


def inside(proof):
    return proof.get('setting')==list(transfer.FIELD) and INSIDE(proof)


validate = transfer.bind(terminal.validate,study=SimpleNamespace(inside=inside))


@contextmanager
def active():
    check(terminal.WORKER==VISIBILITY,'unregistered wide reader')
    with patch.object(paused,'WORKER',WORKER):
        yield


@contextmanager
def development():
    with patch.multiple(terminal,active=active,validate=validate):
        yield
