"""Launch and attest the combined flow and wall reader before accepting any vision reply."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_return_wall as wall
from phase4_second_session import check,hold,CHOICE
from hashlib import sha256

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_hold_calibrated_wall_worker.py'
PIN = '87278785bac7eea3b296e572ba0c16070c00dd57ae4d63ca3ada976ef1582121'
ORIGINAL = wall.WARM
CALIBRATED = WORKER.with_name('phase4_hold_calibrated_worker.py')


def verify(reply):
    has_pair = reply['current'] is not None
    counts = len(reply.get('wall_samples',[]))
    check(reply['alignment']==CHOICE and reply.get('flow_receipt')==dict(
        program=PIN,corrected_pairs=int(has_pair),wall_candidates=counts)
        and ('wall_samples' in reply)==(has_pair and reply['current']['measurement']['action']=='missing'),
        'unverified wall reader or missing flow correction')


@contextmanager
def combined(python,requested):
    check(requested==wall.WORKER and hold.WORKER==CALIBRATED and sha256(WORKER.read_bytes()).hexdigest()==PIN,
          'different support worker')
    with ORIGINAL(python,WORKER) as ask:
        def checked(choice,frames):
            result = ask(choice,frames)
            verify(result)
            return result
        yield checked


@contextmanager
def development():
    check(hold.warm is wall.channel and hold.WORKER==CALIBRATED and wall.WARM is ORIGINAL
          and sha256(WORKER.read_bytes()).hexdigest()==PIN,'incorrect wall integration')
    with patch.object(wall,'WARM',combined):
        yield
