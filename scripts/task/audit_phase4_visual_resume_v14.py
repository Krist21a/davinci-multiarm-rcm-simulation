"""Keep retrospective process-selection probes separate from the active replay process."""
from contextlib import contextmanager
from unittest.mock import patch

import run_phase4_visual_resume_v14 as exp

INNER = exp.parent.WIDE.ALIGNED.candidate
OPEN_INNER,OPEN_OUTER = INNER.channel,exp.parent.channel
REGISTER = exp.registration


@contextmanager
def registration_scope():
    # The registered dry probes each open their own nested legacy/combined wrappers.
    # They must start with the same two unwrapped channel factories as during collection.
    # This scope never surrounds a live sensor request or an independent prediction.
    with patch.object(INNER,'channel',OPEN_INNER),patch.object(exp.parent,'channel',OPEN_OUTER):
        yield


def registration():
    with registration_scope():
        batch = REGISTER()
    exp.check(batch==exp.read(exp.OUT/'registration.json'),'different replay registration')
    return batch


def run(args):
    exp.check(bool(args.predict)!=bool(args.score),'audit only')
    with patch.object(exp,'registration',registration):
        exp.run(args)


if __name__=='__main__':
    parser = exp.pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
