"""Closed-loop guarded evaluation of learned policies vs. the 14-state FSM."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..env import MultiArmCutEnv
from ..episode import run_episode
from ..kinematics import Rig
from ..paths import Assets
from ..safety import control_context
from ..teleop.schema import BOUNDARY
from .codec import ActionCodec
from .policy import ActionChunkPolicy


@dataclass(frozen=True, slots=True)
class EvalRow:
    label: str
    scenario: str
    steps: int
    cut_mm: float
    target_mm: float
    overcut_mm: float
    torn: int
    vetoes: int
    verified_done: bool
    failure_reason: str | None


def evaluate_policy(
    policy: ActionChunkPolicy,
    *,
    scenarios: Sequence[str] = ("nominal", "occlusion_transient", "occlusion_persistent"),
    max_steps: int = 100,
    label: str = "policy",
    exec_steps: int = 1,
    action_noise_std: float = 0.0,
    seed: int = 0,
    root: str | Path | None = None,
) -> list[EvalRow]:
    """Roll out a learned policy inside MultiArmCutEnv under SafetyShield."""
    codec = ActionCodec(Rig(Assets(root)))
    rng = np.random.default_rng(seed)
    rows: list[EvalRow] = []
    for scenario in scenarios:
        with MultiArmCutEnv("offline", max_steps=max_steps, scenario=scenario, root=root) as env:
            obs, _ = env.reset(seed=seed)
            policy.reset()
            steps = 0
            with control_context():
                while True:
                    cmd = policy.act(
                        obs,
                        codec,
                        exec_steps=exec_steps,
                        action_noise_std=action_noise_std,
                        rng=rng,
                    )
                    obs, _, terminated, truncated, _ = env.step(cmd)
                    steps += 1
                    if terminated or truncated:
                        break
            score = env.score_episode()
            rows.append(EvalRow(
                label=label,
                scenario=scenario,
                steps=steps,
                cut_mm=score.cut_mm,
                target_mm=score.target_mm,
                overcut_mm=score.overcut_mm,
                torn=score.torn,
                vetoes=score.safety_vetoes,
                verified_done=score.verified_done,
                failure_reason=score.failure_reason,
            ))
    return rows


def evaluate_fsm(scenarios: Sequence[str], *, root: str | Path | None = None) -> list[EvalRow]:
    """Run the rule-based 14-state CutTaskFSM across the same offline scenarios."""
    rows: list[EvalRow] = []
    for scenario in scenarios:
        ep = run_episode(scenario, backend="offline", root=root)
        s = ep.score
        rows.append(EvalRow(
            label="fsm_expert",
            scenario=scenario,
            steps=ep.ticks,
            cut_mm=s.cut_mm,
            target_mm=s.target_mm,
            overcut_mm=s.overcut_mm,
            torn=s.torn,
            vetoes=s.safety_vetoes,
            verified_done=s.verified_done,
            failure_reason=s.failure_reason,
        ))
    return rows


def format_eval_table(
    policy_rows: Sequence[EvalRow],
    *,
    fsm_rows: Sequence[EvalRow] | None = None,
    ood_rows: Sequence[EvalRow] | None = None,
) -> str:
    """Format an aligned closed-loop comparison report with scientific boundary."""
    header = (
        f"{'policy':<16} {'scenario':<22} {'steps':>5} {'cut_mm':>9} "
        f"{'over':>5} {'torn':>4} {'veto':>4} {'done':>5}  reason"
    )
    lines = [header, "-" * len(header)]
    for group in (fsm_rows or (), policy_rows, ood_rows or ()):
        for r in group:
            cut_str = f"{r.cut_mm:.1f}/{r.target_mm:.1f}"
            lines.append(
                f"{r.label:<16} {r.scenario:<22} {r.steps:>5} {cut_str:>9} "
                f"{r.overcut_mm:>5.1f} {r.torn:>4} {r.vetoes:>4} "
                f"{str(r.verified_done):>5}  {r.failure_reason or '-'}"
            )
    if any(r.scenario == "relax_large" for r in (*policy_rows, *(ood_rows or ()))):
        lines.append(
            "Note: soft tension loss in relax_large is unobserved in MultiArmCutEnv's sensor-only "
            "interface and is not a hard SafetyShield veto on the simplified offline fixture."
        )
    lines.append(BOUNDARY)
    return "\n".join(lines)
