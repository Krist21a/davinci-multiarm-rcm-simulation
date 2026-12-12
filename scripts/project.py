"""Portable entry point. The historical benchmark and simulator scripts stay byte-identical."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "project.local.toml"
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCK = ROOT / "requirements-lock.txt"
M7_ZIP_SHA256 = "b9a5d5e45c2337e8e98accd51ea1c2f3e767f0f7d644be141cfe18f209f16e5e"
BENCH = ROOT / "scripts/bench.py"
SETTINGS = {
    "simulator_appdata": "DAVINCI_SIM_APPDATA",
    "lua_library": "LUA_LIBRARY",
    "external_root": "DAVINCI_M5_LEARN",
}


def child_environment(command, config=LOCAL):
    env = os.environ.copy()
    if command not in ("sim-python", "test", "check-external"):
        return env
    settings = tomllib.loads(config.read_text(encoding="utf-8-sig")) if config.exists() else {}
    unknown = settings.keys() - SETTINGS.keys()
    if unknown:
        raise ValueError(f"unknown settings in {config.name}: {sorted(unknown)}")
    for key, variable in SETTINGS.items():
        if key == "simulator_appdata" and command != "sim-python":
            continue
        if key == "lua_library" and command != "test":
            continue
        if key == "external_root" and command == "sim-python":
            continue
        value = env.get(variable, settings.get(key))
        if value is None:
            continue
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{variable} or {key} must be an absolute path")
        if key == "simulator_appdata":
            if not Path(value).is_dir():
                raise ValueError(f"simulator_appdata directory does not exist: {value}")
            env["APPDATA"] = value
        else:
            env[variable] = value
    return env


def verify_install(python):
    expected = dict(line.split("==") for line in LOCK.read_text(encoding="utf-8").splitlines()
                    if line and not line.startswith("#"))
    query = """import importlib.metadata as m, json, sys
installed = {}
for name in sys.argv[1:]:
    try:
        installed[name] = m.version(name)
    except m.PackageNotFoundError:
        pass
print(json.dumps([sys.version.split()[0], installed]))
"""
    version, packages = json.loads(subprocess.check_output([str(python), "-I", "-B", "-c", query, *expected]))
    missing = [f"{name}=={pin}" for name, pin in expected.items() if packages.get(name) != pin]
    if not version.startswith("3.13.") or missing:
        raise ValueError(f"Expected Python 3.13 and {LOCK.name}. Found {version}, "
                         f"missing or different pins: {missing}. Existing environments are left intact.")
    print(f"Python {version}, {len(expected)} locked packages verified: {python}")


def setup():
    if not VENV.exists():
        if sys.version_info[:2] != (3, 13):
            raise ValueError("Run setup with Python 3.13 (reference version 3.13.5)")
        uv = shutil.which("uv")
        if uv:
            subprocess.run([uv, "venv", "--python", sys.executable, str(VENV)], check=True)
            install = [uv, "pip", "install", "--python", str(PYTHON)]
        else:
            subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
            install = [str(PYTHON), "-m", "pip", "install"]
        subprocess.run([*install, "-r", str(LOCK)], check=True)
    if not PYTHON.is_file():
        raise ValueError(f"Existing {VENV} has no interpreter. Use a fresh checkout for setup.")
    verify_install(PYTHON)
    return 0


def check_replay():
    """Verify the actual M7 scorer inputs before a large raw-data download."""
    from analysis import marked_bench_replay as replay
    _, plan, _ = replay.registration()
    parent = replay.read(replay.OUT.parent / "m6_hinge_support_v3/registration.json",
                         plan["parents"]["registration.json"])
    pins = list(plan["implementations"].items())
    pins.extend((name, pin) for name, pin in parent["sources"].items()
                if Path(name).suffix in (".py", ".json"))
    errors = []
    for name, pin in pins:
        try:
            replay.verified(ROOT / name, pin)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("M7 source check failed:\n" + "\n".join(errors))
    report = replay.report()
    print(json.dumps({"verified_source_pins": len(pins), "receipts": report["scored_slots"],
                      "raw_arrays_checked": False}))
    return 0


def restore_block(archive, block):
    """Restore one registered M7 block without replacing any local files."""
    from data.zenodo_replay_manifest import public_manifest
    prefix = f"validation/task/m7_marked_hinge_v1/b{block:02d}_"
    files = {name: spec["sha256"] for name, spec in public_manifest()["files"].items()
             if name.startswith(prefix) and spec["bundle"] == "m7-marked-replay-public"}
    if not files:
        raise ValueError("block outside registered schedule")
    root = ROOT.resolve()
    missing = []
    for name, pin in files.items():
        target = root / name
        if not target.resolve().is_relative_to(root) or target.is_symlink():
            raise ValueError(f"unsafe destination: {name}")
        if target.exists():
            with target.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != pin:
                    raise ValueError(f"existing file differs, refusing to overwrite: {name}")
        else:
            missing.append(name)
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != M7_ZIP_SHA256:
            raise ValueError("wrong archive SHA-256, expected m7-marked-replay-public-v1.zip")
        src.seek(0)
        with zipfile.ZipFile(src) as bundle:
            for name in missing:
                data = bundle.read(name)
                if hashlib.sha256(data).hexdigest() != files[name]:
                    raise ValueError(f"archive member hash mismatch: {name}")
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(data)
    print(json.dumps({"block": block, "verified": len(files), "restored": len(missing)}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="create .venv or check an existing one without changing it")
    commands.add_parser("check-replay", help="check M7 sources and receipts, no raw arrays needed")
    commands.add_parser("list", help="show the archived M7 schedule")
    commands.add_parser("report", help="summarize the 52 archived receipts")
    restore = commands.add_parser("restore", help="verify the public M7 ZIP and restore one block")
    restore.add_argument("--block", required=True, type=int)
    restore.add_argument("--archive", required=True, type=Path)
    score = commands.add_parser("score", help="rescore one M7 block from local raw files")
    score.add_argument("--block", required=True, type=int)
    external = commands.add_parser("check-external", help="verify the external artifact copy")
    external.add_argument("--external-root", type=Path)
    test = commands.add_parser("test", help="run the offline suite with a fresh report")
    test.add_argument("--require-data", action="store_true")
    test.add_argument("--require-external", action="store_true")
    test.add_argument("--external-root", type=Path)
    test.add_argument("--out", type=Path)
    demo = commands.add_parser("demo", help="run or audit the bilateral three-arm demonstration")
    demo.add_argument("--profile", choices=("nominal", "recovery", "milestone"), default="nominal")
    demo.add_argument("--out", type=Path, required=True, help="fresh output directory, or existing with --verify-only")
    demo.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    demo.add_argument("--launch-simulator", type=Path)
    demo.add_argument("--stage-dir", type=Path)
    demo.add_argument("--verify-only", action="store_true", help="recheck saved evidence without a simulator")
    sim = commands.add_parser("sim-python", help="run an explicit Python command with local APPDATA")
    sim.add_argument("args", nargs=argparse.REMAINDER, help="-- SCRIPT [ARGS...] (uses the caller's Python)")
    args = parser.parse_args(argv)
    try:
        command = args.command
        if command == "setup":
            return setup()
        if command == "check-replay":
            return check_replay()
        if command == "restore":
            return restore_block(args.archive, args.block)
        if command == "demo":
            script = ROOT / "scripts/task/run_bilateral_demo_v2.py"
            params = [sys.executable, "-B", str(script), "--profile", args.profile, "--out", str(args.out),
                      "--workers", str(args.workers)]
            if args.verify_only:
                params.append("--verify-only")
            else:
                for flag, value in (("--launch-simulator", args.launch_simulator), ("--stage-dir", args.stage_dir)):
                    if value is not None:
                        params.extend([flag, str(value)])
            env = child_environment("demo" if args.verify_only else "sim-python")
            return subprocess.run(params, env=env).returncode
        env = child_environment(command)
        if command == "sim-python":
            tail = args.args[1:] if args.args[:1] == ["--"] else args.args
            if not tail:
                parser.error("sim-python requires an explicit Python script or command")
            return subprocess.run([sys.executable, "-B", *tail], env=env).returncode
        python = PYTHON if command in ("test", "score") and PYTHON.is_file() else sys.executable
        params = [command]
        if command == "score":
            params.extend(["--block", str(args.block)])
        if command == "test":
            out = args.out or Path(tempfile.gettempdir()) / f"regressions_{uuid.uuid4().hex}.json"
            params = ["run", "offline", "--out", str(out.absolute())]
            if args.require_data:
                params.append("--require-data")
            if args.require_external:
                params.append("--require-external")
        if command in ("test", "check-external") and args.external_root is not None:
            params.extend(["--external-root", str(args.external_root.absolute())])
        return subprocess.run([str(python), "-B", str(BENCH), *params], env=env).returncode
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
