"""Bind closed WORK progress to its own closure and parked review. No motion interface."""
from dataclasses import dataclass

from phase4_review_veto import check, digest, number
from phase4_work_gauge import Gauge, Reading


@dataclass(frozen=True)
class Witness:
    closures: int
    post: Reading | None
    parked: Reading
    stamp: float

    def conflict(self, mm):
        return (not number(mm) or abs(self.parked.mm-mm) > .80
                or (self.post is not None and abs(self.post.mm-mm) > .80))


class WorkHistory:
    """One physical episode. Only counts and timestamps from the host, never sent to the reader."""
    def __init__(self):
        self.gauge = Gauge()
        self.phase = 'entry'
        self.stamp = -1.
        self.closures = 0
        self.post = None
        self.parked = None
        self.reviews = set()

    def _begin(self, stamp, closures):
        expected, self.phase = self.phase, 'stopped'
        check(expected != 'stopped' and number(stamp) and stamp >= 0. and stamp > self.stamp
              and type(closures) is int and 0 <= closures <= 5, 'late or invalid WORK sequence')
        self.stamp = stamp
        return expected

    def observe(self, kind, closures, stamp, pixels, call):
        phase = self._begin(stamp, closures)
        check((kind == phase or (phase == 'open' and kind == 'check'))
              and closures == self.closures + (kind == 'post') and pixels not in self.reviews,
              'missing or wrong closure witness')
        value = self.gauge.observe(stamp, pixels, call)
        check((value is None) == (kind == 'open'), 'unexpected jaw')
        if kind in ('entry', 'park'):
            self.parked = value
            self.phase = 'review'
        elif kind == 'post':
            self.closures, self.post = closures, value
            self.phase = 'park'
        elif kind in ('check', 'open'):
            check(closures < 5, 'no remaining closure')
            self.phase = 'post' if kind == 'open' else 'open'
        else:
            check(False, 'invalid WORK role')
        return value

    def consume(self, closures, stamp, wide_pixels, narrow_pixels):
        """Consume even on refusal. The ECM moves between WORK and REVIEW, never between REVIEW lenses."""
        phase = self._begin(stamp, closures)
        keys = (wide_pixels, narrow_pixels)
        check(phase == 'review' and self.closures == closures
              and self.parked is not None and self.gauge.latest == self.parked
              and (self.post is not None) == (closures > 0)
              and all(digest(k) for k in keys) and wide_pixels != narrow_pixels
              and self.reviews.isdisjoint(keys) and self.gauge.seen.isdisjoint(keys),
              'unbound REVIEW or stale WORK')
        self.reviews.update(keys)
        result = Witness(closures, self.post, self.parked, stamp)
        self.post = self.parked = None
        self.phase = 'open' if closures < 5 else 'stopped'
        return result
