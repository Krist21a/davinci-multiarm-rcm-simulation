"""Opt-in primary optical decision for a single bite. Both outcomes stop at the entrance."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import run_phase3_shadow_cut as shadow
from run_phase3_shadow_cut import check, cut, live, native
import m5_v4_hinge_controller_v1 as controller

original = controller.receipt
CONFIRMED = ('BELOW', 3)
REFUSED = ('UNKNOWN', None)
STEPS = shadow.preview.STEPS+['006_review']


def read(rgb, depth, far):
    if (rgb.shape != (1920, 2560, 3) or depth.shape != (1920, 2560)
            or rgb.dtype != np.uint8 or depth.dtype.kind != 'f' or not np.isfinite(far) or far <= 0):
        return REFUSED
    wall, _ = native.classify(rgb, depth, far, False)
    if (wall['candidate'] and wall['continuous']
            and wall['states'] == ['OPEN']*3+['INTACT']*2):
        return CONFIRMED
    return REFUSED


def receipt(frame, prior, sigma):
    if prior is None:
        return original(frame, prior, sigma)
    if type(prior) is not int or prior != 0 or sigma != 0:
        return REFUSED
    try:
        return read(frame.rgb, frame.depth, frame.far)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        # Invalid optical evidence never authorizes an alternative or another movement.
        return REFUSED


def returned(data, phase, closures, alt):
    if (phase != STEPS[-1] or list(data['captures']) != STEPS or closures != 1 or alt
            or data['receipts'] != {'002_review': dict(prior=None, verdict='UNCUT', prefix=0, alternate=False)}
            or not data['trace'] or not data.get('matched_preview')):
        return False
    trace, moves, meta = data['trace'][-1], data['moves'], data['captures'][phase]
    return bool((trace['state'], trace['prefix'], trace['bites'], trace['tick']) == ('READ', 0, 1, 5)
                and meta['tick'] == 6 and meta['closed'] and meta['closures'] == 1
                and not meta['alternate'] and not meta['shutter'] and meta['sigma'] == 0
                and meta['ecm'] == [0, 4.5, .088] and meta['fov_deg'] == 20
                and meta['moves'] == len(moves) == 5 and all(m['accepted'] for m in moves)
                and [m['closed'] for m in moves] == [True, True, False, True, True]
                and all(np.allclose(moves[i]['q'], moves[4-i]['q'], atol=1e-6, rtol=0) for i in (0, 1))
                and all(np.allclose(q, data['entrance_q'], atol=1e-6, rtol=0)
                        for q in (meta['q'], moves[0]['q'])))


class FirstPort(cut.MatchedPort):
    def log_receipt(self, prior, val, n):
        if self.closures or prior is not None:
            phase = self.optics.phase
            check(prior == 0 and returned(self.report, phase, self.closures, self.alt)
                  and self.stationary(), 'invalid first return')
            self.report['first_review'] = dict(frame_sha256=self.report['captures'][phase]['sha256'],
                                               verdict=val, prefix=n, command_permitted=False)
        # Existing FirstReview exception stops the FSM before it can plan the next bite.
        return super().log_receipt(prior, val, n)

    def move(self, q):
        check(len(self.report['moves']) < 5 and 'first_review' not in self.report, 'first-bite move budget')
        return super().move(q)


@contextmanager
def installed():
    # The simulator uses one independent worker process per active port.
    check(controller.receipt is original and live.first.visual.old.FSM is controller.FSM,
          'unexpected controller binding')
    with patch.object(controller, 'receipt', receipt), patch.object(live, 'Port', FirstPort):
        yield
