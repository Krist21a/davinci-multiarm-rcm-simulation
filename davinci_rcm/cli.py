"""Command-line entry point for the v1 package."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from . import __version__
from .paths import Assets
from .scenarios import SCENARIOS

COMMANDS = {
    "teleop": "Control the simulated arms with a keyboard.",
    "demo": "Run the guarded autonomous cutting demonstration.",
    "learn": "Collect demos, train an imitation policy and evaluate under SafetyShield.",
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
    assets.scene()
    for name in ("instruments/collision_pairs", "endoscope/endoscope", "task/bilateral_grip_v1"):
        assets.config(f"{name}.json")
    for name in ("endoscope/rcm_controller", "instruments/capability_guard", "instruments/articulation",
                 "tissue/tissue", "tissue/bilateral_contact_v1", "tissue/bilateral_cut_rim_v1"):
        assets.lua(f"{name}.lua")
    print(f"OK | {len(rig.arms)} arms, {len(rig.encoders)} encoders, config, scene and Lua sources")
    print("No simulator started or contacted. Live integration remains unverified.")
    return 0


def demo(args, scenarios):
    from .episode import run_episode
    from .teleop.schema import BOUNDARY

    print(f"Autonomous cut | {args.backend} | 14-state FSM | SafetyShield")
    if args.backend == "coppeliasim":
        print("Experimental RGB-D guide. Missing optical evidence inhibits cutting. Live success unverified.")
    passed = True
    for case in scenarios:
        episode = run_episode(case, backend=args.backend, record=args.record, exe=args.exe, port=args.port)
        score = episode.score
        expected_failure = (case == "relax_large" and score.failure_reason == "retraction_exhausted"
                            and not score.verified_done and not score.safety_vetoes)
        passed &= expected_failure if case == "relax_large" else score.verified_done
        print(f"{case}: {episode.path[-1].name} | ticks={episode.ticks} | "
              f"cut={score.cut_mm:.1f}/{score.target_mm:.1f} mm | verified_done={score.verified_done}")
        print(f"  overcut={score.overcut_mm:.1f} mm | off_axis_edges={score.off_axis_edges} | "
              f"torn={score.torn} | vetoes={score.safety_vetoes} | reason={score.failure_reason or '-'}")
        if expected_failure:
            print("  Expected recovery budget exhaustion. Task failed.")
        if episode.recording is not None:
            print(f"  Saved {episode.recording}")
    print(BOUNDARY)
    return 0 if passed else 1


def learn(args) -> int:
    import json
    import tempfile

    from .learning import (ActionChunkDataset, ActionChunkPolicy, DEFAULT_TRAIN_SCENARIOS,
                           collect_demos, evaluate_fsm, evaluate_policy, format_eval_table,
                           train_policy)

    if args.operation == "collect":
        created = collect_demos(
            args.out,
            scenarios=args.scenarios,
            repeats=args.repeats,
            include_teleop_smoke=args.include_teleop_smoke,
        )
        print(f"Collected {len(created)} episode(s) in {args.out}")
        for path in created:
            print(f"  {path}")
        return 0
    if args.operation == "train":
        episodes = sorted(p for p in args.data.iterdir() if p.is_dir() and (p / "meta.json").is_file())
        dataset = ActionChunkDataset.from_episodes(episodes, chunk_size=args.chunk_size)
        policy, metrics = train_policy(
            dataset, hidden=args.hidden, epochs=args.epochs, seed=args.seed
        )
        policy.save(args.out)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"Saved policy checkpoint to {args.out}")
        return 0
    if args.operation == "eval":
        policy = ActionChunkPolicy.load(args.policy)
        policy_rows = evaluate_policy(
            policy, scenarios=args.scenarios, max_steps=args.max_steps, label="chunk_policy"
        )
        fsm_rows = evaluate_fsm(args.scenarios) if args.compare_fsm else None
        ood_rows = (
            evaluate_policy(
                policy, scenarios=("nominal",), max_steps=40, label="policy+ood",
                action_noise_std=args.ood_noise,
            )
            if args.ood_noise > 0.0 else None
        )
        print(format_eval_table(policy_rows, fsm_rows=fsm_rows, ood_rows=ood_rows))
        return 0

    def _run_pipeline(work: Path) -> int:
        demos_dir = work / "demos"
        ckpt_dir = work / "policy"
        episodes = collect_demos(demos_dir, scenarios=DEFAULT_TRAIN_SCENARIOS)
        dataset = ActionChunkDataset.from_episodes(episodes, chunk_size=4)
        policy, metrics = train_policy(dataset, hidden=128, epochs=args.epochs, seed=args.seed)
        policy.save(ckpt_dir)
        reloaded = ActionChunkPolicy.load(ckpt_dir)
        eval_scenarios = (*DEFAULT_TRAIN_SCENARIOS, "relax_large")
        fsm_rows = evaluate_fsm(eval_scenarios)
        policy_rows = evaluate_policy(reloaded, scenarios=eval_scenarios, max_steps=100, label="chunk_policy")
        ood_rows = evaluate_policy(
            reloaded, scenarios=("nominal",), max_steps=40, label="policy+ood",
            action_noise_std=2.5, seed=args.seed,
        )
        print(
            f"Imitation pipeline | episodes={metrics['dataset']['episodes']} | "
            f"raw={metrics['dataset']['raw_frames']} -> kept={metrics['dataset']['kept_frames']} "
            f"windows={metrics['samples']} | loss {metrics['initial_loss']:.4f} -> {metrics['final_loss']:.4f} "
            f"({metrics['train_time_s']:.2f}s)"
        )
        print(format_eval_table(policy_rows, fsm_rows=fsm_rows, ood_rows=ood_rows))
        print("Relaxed tension (relax_large) is unobserved by sensor-only policies in this offline fixture.")
        ok_id = all(r.verified_done and r.vetoes == 0 and r.torn == 0 for r in policy_rows[:3])
        ok_ood = all(r.torn == 0 and r.overcut_mm == 0.0 for r in ood_rows)
        return 0 if (ok_id and ok_ood) else 1

    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        return _run_pipeline(args.work_dir)
    with tempfile.TemporaryDirectory(prefix="davinci-learn-") as tmp:
        return _run_pipeline(Path(tmp))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="davinci",
        description="Research simulation for three instrument arms and an endoscope.",
        epilog="demo defaults to offline. Use teleop --offline to practice without a simulator.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", title="commands")
    for name, summary in COMMANDS.items():
        command = commands.add_parser(name, help=summary, description=summary)
        if name == "demo":
            selection = command.add_mutually_exclusive_group()
            selection.add_argument("--scenario", choices=SCENARIOS, default="nominal")
            selection.add_argument("--all-scenarios", action="store_true", help="Run all offline fixtures.")
            command.add_argument("--backend", choices=("offline", "coppeliasim"), default="offline",
                                 help="Live optics are unverified. Unknown views inhibit cutting.")
            command.add_argument("--record", type=Path, metavar="DIR", help="Save autonomous NPZ episodes.")
            command.add_argument("--port", type=int, default=25670, help="Private simulator RPC port.")
            command.add_argument("--exe", type=Path, help="CoppeliaSim executable for a dedicated instance.")
        elif name == "teleop":
            command.add_argument("--backend", choices=("chole",), help="Use the optional GPU gallbladder scene.")
            command.add_argument("--kit", choices=("hook", "scissors"), help="Chole working instrument.")
            command.add_argument("--width", type=int, choices=(480, 640, 960, 1280, 1920), help="Chole frame width.")
            command.add_argument("--quality", choices=("fast", "high"), help="Chole RGB-D preset (default fast).")
            cases = command.add_mutually_exclusive_group()
            cases.add_argument("--seed", type=int, help="First random chole case, then a repeatable sequence.")
            cases.add_argument("--fixed", action="store_true", help="Repeat the reference chole geometry.")
            command.add_argument("--ss", type=int, choices=(1, 2), help="Chole samples per axis.")
            command.add_argument("--fov", type=int, choices=(18, 26, 34, 44), help="Horizontal optical angle.")
            command.add_argument("--open-jaws", action="store_true", help="Start chole without initial traction.")
            command.add_argument("--record", type=Path, metavar="DIR", help="Start recording on run (F9 toggles).")
            command.add_argument("--no-depth", action="store_true", help="Omit the depth stream.")
            command.add_argument("--exe", type=Path, help="CoppeliaSim executable (or COPPELIASIM_ROOT).")
            command.add_argument("--port", type=int, default=25670,
                                 help="Private localhost port (also reserves +20).")
            command.add_argument("--offline", action="store_true", help="Use a synthetic marked coupon.")
            command.add_argument("--smoke", action="store_true",
                                 help="Headless key trace, needs --offline --record.")
            command.add_argument("--ui", choices=("web", "tk"), default="web",
                                 help="Frontend UI: local browser workstation (default) or Tk.")
            command.add_argument("--ui-port", type=int, default=0,
                                 help="Localhost port for the web UI (0 picks a free port).")
            command.add_argument("--no-browser", action="store_true",
                                 help="Start the web UI server without auto-opening a browser.")
        elif name == "replay":
            command.add_argument("--mp4", type=Path, help="Save a chole episode as a silent video.")
            command.add_argument("path", type=Path, help="Directory containing meta.json and episode.npz.")
            command.add_argument("--contact-sheet", type=Path, metavar="PNG", help="Save sampled RGB frames.")
            command.add_argument("--export-hdf5", type=Path, metavar="H5", help="Write grouped demonstrations.")
            command.add_argument("--export-jsonl", type=Path, metavar="JSONL", help="Write a portable NPZ index.")
        elif name == "bench":
            reports = command.add_subparsers(dest="operation", required=True)
            reports.add_parser("report", help="Verify and summarize sealed M7 receipts.")
        elif name == "learn":
            ops = command.add_subparsers(dest="operation", required=True)
            col = ops.add_parser("collect", help="Collect offline expert demonstrations.")
            col.add_argument("--out", type=Path, required=True, metavar="DIR")
            col.add_argument("--scenarios", nargs="+", choices=SCENARIOS,
                             default=["nominal", "occlusion_transient", "occlusion_persistent"])
            col.add_argument("--repeats", type=int, default=1)
            col.add_argument("--include-teleop-smoke", action="store_true")

            trn = ops.add_parser("train", help="Train a NumPy action-chunking policy from demos.")
            trn.add_argument("--data", type=Path, required=True, metavar="DIR")
            trn.add_argument("--out", type=Path, required=True, metavar="DIR")
            trn.add_argument("--epochs", type=int, default=500)
            trn.add_argument("--chunk-size", type=int, default=4)
            trn.add_argument("--hidden", type=int, default=128)
            trn.add_argument("--seed", type=int, default=0)

            ev = ops.add_parser("eval", help="Evaluate a saved policy inside MultiArmCutEnv.")
            ev.add_argument("--policy", type=Path, required=True, metavar="DIR")
            ev.add_argument("--scenarios", nargs="+", choices=SCENARIOS,
                            default=["nominal", "occlusion_transient", "occlusion_persistent", "relax_large"])
            ev.add_argument("--max-steps", type=int, default=100)
            ev.add_argument("--compare-fsm", action="store_true")
            ev.add_argument("--ood-noise", type=float, default=0.0)

            pipe = ops.add_parser("pipeline", help="Run collect -> train -> guarded eval end-to-end.")
            pipe.add_argument("--work-dir", type=Path, metavar="DIR")
            pipe.add_argument("--epochs", type=int, default=500)
            pipe.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "demo":
            if args.backend == "coppeliasim" and (args.all_scenarios or args.scenario != "nominal"):
                parser.error("Fault scenarios are available only on the offline backend")
            return demo(args, SCENARIOS if args.all_scenarios else (args.scenario,))
        if args.command == "teleop":
            if args.backend == "chole":
                if args.offline or args.smoke or args.exe or args.ui != "web":
                    parser.error("chole uses the local Web UI and its own simulation")
                if not all(find_spec(name) for name in ("warp", "moderngl", "glfw")):
                    parser.error('Install the GPU extra with python -m pip install -e ".[chole]"')
                from .sim.chole.backend import Settings
                from .sim.chole.web import serve

                if args.seed is not None and args.seed < 0:
                    parser.error("--seed must be nonnegative")
                if args.quality == "fast" and args.ss == 2:
                    parser.error("--quality fast uses --ss 1")
                fast = args.quality == "fast" or (args.quality is None and args.ss != 2)
                cfg = Settings(args.kit or "hook", args.width or (960 if fast else 1280),
                               args.ss or (1 if fast else 2), not args.open_jaws, args.fov or 44,
                               randomize=not args.fixed, seed=args.seed, fast=fast)
                serve(cfg, args)
                return 0
            if (args.kit or args.width or args.ss or args.fov or args.open_jaws or args.quality
                    or args.fixed or args.seed is not None):
                parser.error("chole scene options require --backend chole")
            if args.smoke:
                if not args.offline or not args.record:
                    parser.error("--smoke requires --offline and --record DIR")
                from .teleop.console import smoke

                smoke(args.record, depth=not args.no_depth)
                return 0
            if args.ui == "tk":
                from .teleop.panel import launch

                return launch(args)
            from .teleop.web import launch_web

            return launch_web(args)
        if args.command == "replay":
            import json

            if json.loads((args.path / "meta.json").read_text(encoding="utf-8")).get("backend") == "chole":
                if args.contact_sheet or args.export_jsonl:
                    parser.error("chole replay supports --mp4 and --export-hdf5")
                from .sim.chole.records import metadata, replay, export

                meta = metadata(args.path)
                print(f"chole {meta['kit']} | {meta['steps']} frames")
                if args.mp4:
                    replay(args.path, args.mp4)
                if args.export_hdf5:
                    export(args.path, args.export_hdf5)
                return 0
            if args.mp4:
                parser.error("--mp4 requires a chole recording")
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
        if args.command == "learn":
            return learn(args)
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"davinci {args.command} failed: {exc}", file=sys.stderr)
        return 1
    raise AssertionError("Unknown parsed command")


if __name__ == "__main__":
    raise SystemExit(main())
