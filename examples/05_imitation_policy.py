"""Example 05: End-to-end offline imitation learning guarded by SafetyShield.

Collects sensor-only demonstrations, builds filtered action-chunk windows
(never opening eval_* arrays), trains a compact NumPy GELU policy, verifies
checkpoint SHA-256 integrity, and evaluates closed-loop inside MultiArmCutEnv
with both in-distribution scenarios and an OOD SafetyShield stress test.
"""

from pathlib import Path
import tempfile

from davinci_rcm.learning import (
    ActionChunkDataset,
    ActionChunkPolicy,
    DEFAULT_TRAIN_SCENARIOS,
    collect_demos,
    evaluate_fsm,
    evaluate_policy,
    format_eval_table,
    train_policy,
)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="davinci-ex05-") as tmp:
        work = Path(tmp)
        episodes = collect_demos(work / "demos", scenarios=DEFAULT_TRAIN_SCENARIOS)
        dataset = ActionChunkDataset.from_episodes(episodes, chunk_size=4, history=12)
        policy, metrics = train_policy(dataset, hidden=128, epochs=500, seed=0)
        ckpt = policy.save(work / "policy")
        reloaded = ActionChunkPolicy.load(ckpt)

        eval_scenarios = (*DEFAULT_TRAIN_SCENARIOS, "relax_large")
        fsm_rows = evaluate_fsm(eval_scenarios)
        policy_rows = evaluate_policy(
            reloaded, scenarios=eval_scenarios, max_steps=100, label="chunk_policy"
        )
        ood_rows = evaluate_policy(
            reloaded,
            scenarios=("nominal",),
            max_steps=40,
            label="policy+ood",
            action_noise_std=2.5,
            seed=0,
        )

        print(
            f"Collected {metrics['dataset']['episodes']} demos | "
            f"windows={metrics['samples']} | "
            f"loss {metrics['initial_loss']:.4f} -> {metrics['final_loss']:.4f} "
            f"({metrics['train_time_s']:.2f}s)"
        )
        print(format_eval_table(policy_rows, fsm_rows=fsm_rows, ood_rows=ood_rows))


if __name__ == "__main__":
    main()
