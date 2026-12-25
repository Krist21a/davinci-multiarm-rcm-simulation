"""Record a synthetic keyboard trace and verify it without starting a simulator."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from davinci_rcm import cli
from davinci_rcm.teleop import load_training
from davinci_rcm.teleop.console import smoke


def review(episode):
    if cli.main(["replay", str(episode)]) != 0:
        raise RuntimeError("Episode verification failed")
    training = load_training(episode)
    for key, value in training.items():
        print(f"{key}: {value.shape} {value.dtype}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Record a synthetic trace (default).")
    mode.add_argument("--episode", type=Path, help="Review an existing episode without recording.")
    parser.add_argument("--record", type=Path, help="Keep the synthetic recording in this directory.")
    args = parser.parse_args()
    if args.episode:
        review(args.episode)
    elif args.record:
        review(smoke(args.record))
    else:
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            review(smoke(folder))


if __name__ == "__main__":
    main()
