"""Offline orchestration. Only this outer loop holds both the backend and the scorer."""

from dataclasses import dataclass
from types import MappingProxyType

from .benchmark import EpisodeScore, EpisodeScorer
from .control import S, TERMINAL, CutTaskFSM
from .control.fsm import PARK_M
from .perception import BasePerception, CameraMeta, MarkerPerception
from .safety import SafetyDecision, control_context
from .sim import OfflineBackend


@dataclass(frozen=True, slots=True)
class Episode:
    path: tuple[S, ...]
    ticks: int
    handover: bool
    pull_attempts: int
    score: EpisodeScore


def run_episode(scenario="nominal", *, perception: BasePerception | None = None, root=None) -> Episode:
    """Run only the marked synthetic fixture. No historical files or RPC required."""
    estimator = MarkerPerception() if perception is None else perception
    with OfflineBackend(scenario, root=root) as backend:
        scorer = EpisodeScorer(backend, park_m=PARK_M, root=root)
        meta = CameraMeta(backend.metres_per_pixel)
        with control_context():
            fsm = CutTaskFSM(root=root)
            estimator.reset()
        obs = backend.observe()
        last = SafetyDecision(True, "reset", "ok")
        while fsm.state not in TERMINAL:
            support = backend.support_status(cutting=fsm.cutting)
            with control_context():
                vision = estimator.estimate(obs, camera_meta=meta)
                encoders = MappingProxyType(dict(zip(backend.encoder_names, obs.joint_positions, strict=True)))
                action = fsm.tick(vision, encoders, support, last)
            if fsm.state in TERMINAL:
                if not support.allowed and fsm.reason == support.code:
                    scorer.monitor_veto(support)
                break
            last = backend.apply_action(action) if action is not None else last
            if last.allowed:
                last = backend.step()
            after = backend.observe()
            scorer.record(vision, obs, action, after, last)
            if not last.allowed:
                with control_context():
                    fsm.fail(last.code)
            obs = after
        score = scorer.score(done=fsm.state is S.DONE, failure_reason=fsm.reason)
        return Episode(tuple(fsm.path), fsm.ticks, fsm.handover,
                       fsm.attempts[S.RETRACT_ADJUST], score)
