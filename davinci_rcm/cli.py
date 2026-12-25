"""Command-line entry point for the v1 package."""

import argparse
import sys
from collections.abc import Sequence

from . import __version__

COMMANDS = {
    "teleop": "Control the simulated arms with a keyboard.",
    "demo": "Run the three-arm cutting demonstration.",
    "bench": "Report the archived M7 benchmark results.",
    "replay": "Replay and score recorded observations offline.",
    "doctor": "Check the Python environment and simulator setup.",
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="davinci",
        description="Research simulation for three instrument arms and an endoscope.",
        epilog="All five commands are placeholders. No simulation or evaluation runs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", title="commands")
    for name, summary in COMMANDS.items():
        commands.add_parser(name, help=summary, description=f"{summary} Placeholder only.")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    print(f"davinci {args.command} is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
