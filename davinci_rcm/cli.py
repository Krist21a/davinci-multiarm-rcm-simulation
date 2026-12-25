"""Command-line entry point for the v1 package."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from . import __version__
from .paths import Assets

COMMANDS = {
    "teleop": "Control the simulated arms with a keyboard.",
    "demo": "Run the three-arm cutting demonstration.",
    "bench": "Report the archived M7 benchmark results.",
    "replay": "Verify, review and export a recorded episode offline.",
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
        epilog="Use teleop --offline for the synthetic fixture. Only demo is a placeholder.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", title="commands")
    for name, summary in COMMANDS.items():
        description = summary if name != "demo" else f"{summary} Placeholder only."
        command = commands.add_parser(name, help=summary, description=description)
        if name == "teleop":
            command.add_argument("--record", type=Path, metavar="DIR", help="Start recording on run (F9 toggles).")
            command.add_argument("--no-depth", action="store_true", help="Omit the depth stream.")
            command.add_argument("--exe", type=Path, help="CoppeliaSim executable (or COPPELIASIM_ROOT).")
            command.add_argument("--port", type=int, default=25670, help="Private localhost port (also reserves +20).")
            command.add_argument("--offline", action="store_true", help="Use a synthetic marked coupon.")
            command.add_argument("--smoke", action="store_true", help="Headless key trace, needs --offline --record.")
        elif name == "replay":
            command.add_argument("path", type=Path, help="Directory containing meta.json and episode.npz.")
            command.add_argument("--contact-sheet", type=Path, metavar="PNG", help="Save sampled RGB frames.")
            command.add_argument("--export-hdf5", type=Path, metavar="H5", help="Write grouped demonstrations.")
            command.add_argument("--export-jsonl", type=Path, metavar="JSONL", help="Write a portable NPZ index.")
        elif name == "bench":
            reports = command.add_subparsers(dest="operation", required=True)
            reports.add_parser("report", help="Verify and summarize sealed M7 receipts.")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "teleop":
            if args.smoke:
                if not args.offline or not args.record:
                    parser.error("--smoke requires --offline and --record DIR")
                from .teleop.console import smoke

                smoke(args.record, depth=not args.no_depth)
                return 0
            from .teleop.panel import launch

            return launch(args)
        if args.command == "replay":
            from .teleop import export_hdf5, export_lerobot_manifest, read_episode
            from .teleop.replay import contact_sheet, summary

            meta, arrays = read_episode(args.path)
            print(summary(meta, arrays))
            if args.contact_sheet:
                contact_sheet(arrays, args.contact_sheet)
            del arrays
            if args.export_jsonl:
                export_lerobot_manifest([args.path], args.export_jsonl)
            if args.export_hdf5:
                export_hdf5([args.path], args.export_hdf5)
            return 0
        if args.command == "doctor":
            return doctor()
        if args.command == "bench":
            from .benchmark.history import report

            print(report())
            return 0
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"davinci {args.command} failed: {exc}", file=sys.stderr)
        return 1
    print(f"davinci {args.command} is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
