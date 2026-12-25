"""Command-line entry point for the v1 package."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version
from importlib.util import find_spec

from . import __version__
from .paths import Assets

COMMANDS = {
    "teleop": "Control the simulated arms with a keyboard.",
    "demo": "Run the three-arm cutting demonstration.",
    "bench": "Report the archived M7 benchmark results.",
    "replay": "Replay and score recorded observations offline.",
    "doctor": "Check Python, dependencies and local assets offline.",
}


def doctor() -> int:
    print(f"davinci-rcm {__version__} | Python {sys.version.split()[0]} | offline")
    healthy = sys.version_info >= (3, 11)
    for module, package in (("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "pillow"),
                            ("trimesh", "trimesh")):
        if find_spec(module) is None:
            print(f"{package} missing")
            healthy = False
        else:
            print(f"{package} {version(package)}")
    for module in ("coppeliasim_zmqremoteapi_client", "zmq", "cbor", "lupa"):
        print(f"{module} (optional) {'available' if find_spec(module) else 'missing'}")
    if not healthy:
        return 1
    from .kinematics import Rig

    assets = Assets()
    rig = Rig(assets)
    assets.config("instruments/collision_pairs.json")
    assets.scene()
    assets.lua("tissue/tissue.lua")
    assets.lua("tissue/bilateral_contact_v1.lua")
    print(f"OK | {len(rig.arms)} arms, {len(rig.encoders)} encoders, config, scene and Lua sources")
    print("No simulator started or contacted. Live integration remains unverified.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="davinci",
        description="Research simulation for three instrument arms and an endoscope.",
        epilog="bench report and doctor run offline. teleop, demo and replay are placeholders.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", title="commands")
    for name, summary in COMMANDS.items():
        description = summary if name in ("bench", "doctor") else f"{summary} Placeholder only."
        command = commands.add_parser(name, help=summary, description=description)
        if name == "bench":
            reports = command.add_subparsers(dest="operation", required=True)
            reports.add_parser("report", help="Verify and summarize sealed M7 receipts.")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "bench":
            from .benchmark.history import report

            print(report())
            return 0
    except (OSError, ImportError, KeyError, TypeError, ValueError) as exc:
        print(f"davinci {args.command} failed: {exc}", file=sys.stderr)
        return 1
    print(f"davinci {args.command} is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
