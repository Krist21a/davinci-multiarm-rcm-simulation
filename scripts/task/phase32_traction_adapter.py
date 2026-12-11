"""Trusted adapter binding the sealed third-pull rule to the frozen M7 traction dispatcher."""
from types import SimpleNamespace

import m7_marked_hinge_v1 as frozen
from phase32_third_pull import LIMITS, accepted_total, guarded_proposal


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def port(arm, block):
    if arm != 'candidate':
        raise ValueError('unregistered candidate arm')

    class Candidate(frozen.policy('pull', block)):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.report['third_pull_proposals'] = []

        def recover(self, state):
            use = frozen.variant(frozen.m6.Port.recover,
                                 feedback=SimpleNamespace(pull_step=self._proposal))
            return use(self, state)

        def _proposal(self, d, travel, cfg):
            _require(isinstance(cfg, dict) and all(cfg.get(k) == v for k, v in LIMITS.items()),
                     'traction limits changed')
            report = self.report
            prior = report.get('traction')
            proposals = report.get('third_pull_proposals')
            loads = report.get('load')
            _require(type(prior) is list and type(proposals) is list and
                     type(loads) is list and bool(loads), 'unbound traction audit')
            _require(len(proposals) == len(prior), 'proposal and traction ledger mismatch')
            accepted = 0.
            for batch in prior:
                _require(type(batch) is dict, 'malformed prior traction batch')
                accepted += accepted_total(batch.get('step_m'), batch.get('commands'))
            _require(accepted == travel, 'accepted travel does not bind current state')
            load = loads[-1]
            _require(type(load) is dict and load.get('deficit_m') == d and
                     load.get('travel_m') == travel, 'current optical sample mismatch')
            tick = self.optics.tick
            phase = self.optics.phase
            _require(phase == f'{tick:03d}_work', 'work phase is not exposure-bound')
            meta = report.get('captures', {}).get(phase)
            _require(type(meta) is dict and meta.get('tick') == tick and meta.get('closed') is True,
                     'work capture is not closed and current')
            step = guarded_proposal(
                d, travel, len(prior),
                tick=load.get('tick'), expected_tick=tick,
                previous_tick=prior[-1].get('tick') if prior else 0,
                closed=(load.get('closed') is True and bool(self.stationary())),
                guard_ok=True, partial=False)
            old = frozen.m6.feedback.pull_step(d, travel, cfg)
            _require(0 < step <= old, 'candidate correction not bounded by legacy law')
            proposals.append(dict(ordinal=len(prior)+1, tick=load['tick'], exposure_sha256=meta['sha256'],
                                  deficit_m=d, prior_accepted_travel_m=travel, legacy_m=old,
                                  candidate_m=step))
            return step

    return Candidate
