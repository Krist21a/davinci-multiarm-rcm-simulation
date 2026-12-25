"""Run a guarded autonomous episode. Try --scenario relax_large for the negative control."""

import argparse

from davinci_rcm.episode import run_episode
from davinci_rcm.sim.offline import SCENARIOS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="nominal")
    args = parser.parse_args()
    episode = run_episode(args.scenario)
    print(f"Offline scenario: {args.scenario} | {episode.ticks} decisions")
    print(" -> ".join(state.name for state in episode.path))
    print(f"Handover: {episode.handover} | paired pulls: {episode.pull_attempts}")
    # The structural receipt is returned only to the independent caller.
    score = episode.score
    print(score)

    if args.scenario == "relax_large":
        if score.failure_reason != "retraction_exhausted" or score.verified_done:
            raise RuntimeError("Unexpected recovery outcome")
        print("Expected task failure after exhausting the retraction budget.")
    elif not score.verified_done:
        raise RuntimeError(score.failure_reason)


if __name__ == "__main__":
    main()
