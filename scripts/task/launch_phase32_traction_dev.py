"""Inert entry point: the simulation RPC client installs helpers into __main__."""
import argparse

from phase32_traction_dev import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-six-development-slots", action="store_true", required=True)
    parser.parse_args()
    raise SystemExit(run())
