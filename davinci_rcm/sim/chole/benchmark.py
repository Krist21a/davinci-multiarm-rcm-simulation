"""Counterfactual and fixed-input audits for the optional CUDA environment.

python -m davinci_rcm.sim.chole.benchmark --out chole-results
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from davinci_rcm.kinematics import ARMS
from davinci_rcm.safety import Action, JawAction, control_context
from . import SCENE_VERSION, shears
from .backend import CholeBackend, CholeScorer, Settings
from .distal import rotation
from .robot import Dock, HOME, KITS
from .trace import dispatch, moves, trace
from .verify import frame_stats, movie


@lru_cache(maxsize=2)
def script(kit):
    return tuple(tuple(tick) for tick in moves(Dock(kit)))


def replay(kit, mode, initial):
    """No score/geometry/seed/feedback inputs. Freeze the entire tape at reset."""
    if mode == "absolute":
        return script(kit)
    if mode == "slack":
        return [[a for a in row if a.arm not in ("psm1", "psm3")] for row in script(kit)]
    if mode == "unpowered" and kit == "hook":
        return [[a for a in row if not isinstance(a, JawAction)] for row in script(kit)]
    if mode != "relative":
        raise ValueError(mode)
    dock = Dock(kit)
    q, _ = dock.decode(initial.joint_positions)
    bias = [a - b for a, b in zip(q, dock.initial, strict=True)]
    result = []
    for tick in script(kit):
        batch = []
        for command in tick:
            if isinstance(command, Action):
                i = ARMS.index(command.arm)
                target = np.clip(command.target + bias[i], *dock.limits[i].T)
                command = Action(command.arm, tuple(target))
            batch.append(command)
        result.append(batch)
    return result


def trial(kit, mode, seed, out=None, encode=False):
    reference = seed is None
    cfg = Settings(kit, 960 if out else 480, 1, True, 26, randomize=not reference, seed=seed)
    name = f"m15-{kit}-{mode}"
    path = out / (name + ".mp4") if out and encode else None
    rows, signals = [], {}
    with CholeBackend(cfg) as b, movie(path, cfg.size) as stream:
        scorer = CholeScorer(b)
        with control_context():
            tape = replay(kit, mode, b.observe())
        for j, commands in enumerate(tape, 1):
            decision, _ = dispatch(b, commands)
            for signal in b.advisories:
                signals.setdefault(signal, j)
            if out:
                obs = b.observe()
                if stream is not None:
                    stream.send(obs.rgb.tobytes())
                if j in (20, 72, 105, 138, 200, 325, 470, len(tape)):
                    Image.fromarray(obs.rgb).save(out / f"{name}-{j}.png")
                    if j == 72:
                        np.save(out / f"{name}-72.npy", obs.depth_m, allow_pickle=False)
                state = scorer.score()
                rows.append([j, state["cut"], state["lift_mm"], state["lift_p10_mm"],
                             state["exposed_fraction"], state["load_ratio"]])
            if not decision.allowed:
                break
        s = scorer.score()
        report = dict(kit=kit, mode=mode, seed=s["episode_seed"], frames=j, decision=decision.code,
                      cut=s["cut"], torn=s["torn"], verified=s["verified_done"], stops=s["contact_stops"],
                      vetoes=s["safety_vetoes"], bleed=s["liver_bleed_events"],
                      perforations=s["gallbladder_perforations"], first_signal=signals)
        if out:
            np.savetxt(out / (name + ".csv"), rows, delimiter=",", fmt="%.8g",
                       header="frame,cut,lift_mm,lift_p10_mm,exposed_fraction,load_ratio", comments="")
            report["lift_mm"] = round(s["lift_mm"], 4)
            report["lift_p10_mm"] = round(s["lift_p10_mm"], 4)
            if s["verified_done"]:
                # Open both graspers after an accepted withdrawal and check
                # free motion separately. This cannot affect the scored tape.
                for a in shears.ramp(.058, .58):
                    decision, _ = dispatch(b, [JawAction(k, float(a)) for k in ("psm1", "psm3")])
                    if not decision.allowed:
                        raise RuntimeError(decision.code)
                decision = b.step(60)
                after = scorer.score()
                if not decision.allowed or any(after["contacts"]):
                    raise RuntimeError("Failed to release the two cuffs")
                report["unloaded_lift_mm"] = round(after["lift_mm"], 4)
                Image.fromarray(b.observe().rgb).save(out / f"{name}-let-go.png")
        return report


def random_trials(seeds):
    results = []
    for kit in KITS:
        for seed in seeds:
            for mode in ("absolute", "relative"):
                row = trial(kit, mode, seed)
                print(kit, seed, mode, row["decision"], row["frames"], row["cut"], row["verified"], flush=True)
                results.append(row)
    return dict(trials=len(results), verified=sum(r["verified"] for r in results), rows=results)


class EncoderTracking:
    """A stronger baseline for comparison. Two measured grippers establish a
    rigid frame. No seed, contact map, score, or tissue observations enter it.
    """

    def __init__(self, kit, obs):
        self.dock = Dock(kit)
        self.q0, _ = self.dock.decode(obs.joint_positions)
        self.grips = np.array([self.dock.fk(i, self.q0[i]).tip for i in (0, 2)])
        v = self.grips[1] - self.grips[0]
        v0 = HOME[2] - HOME[0]
        self.axes = rotation(np.arctan2(v[1], v[0]) - np.arctan2(v0[1], v0[0]))
        self.origin = self.grips.mean(0) - self.axes @ np.mean(HOME[[0, 2]], axis=0)

    def track(self, obs, commands):
        q, _ = self.dock.decode(obs.joint_positions)
        out = []
        for a in commands:
            i = ARMS.index(a.arm)
            if isinstance(a, Action):
                if i == 3:
                    target = np.clip(a.target + (self.q0[i] - self.dock.initial[i]), *self.dock.limits[i].T)
                else:
                    ref = self.dock.fk(i, np.asarray(a.target)).tip
                    if i == 1:
                        goal = self.axes @ ref + self.origin
                    else:
                        goal = self.grips[i // 2] + self.axes @ (1.12 * (ref - HOME[i]))
                    current = self.dock.fk(i, q[i]).tip
                    error = goal - current
                    inc = error * min(1., .92 / max(np.linalg.norm(error), .001))
                    target = self.dock.solve(i, q[i], current + inc, 3)
                a = Action(a.arm, tuple(target))
            out.append(a)
        return out


def registered(seeds=range(3)):
    results = []
    for kit in KITS:
        for seed in seeds:
            cfg = Settings(kit, 480, 1, True, 26, seed=seed)
            with CholeBackend(cfg) as b:
                scorer = CholeScorer(b)
                with control_context():
                    controller = EncoderTracking(kit, b.observe())
                    tape = script(kit)
                for commands in tape:
                    with control_context():
                        actions = controller.track(b.observe(), commands)
                    decision, _ = dispatch(b, actions)
                    if not decision.allowed:
                        break
                r = scorer.score()
                row = dict(kit=kit, seed=seed, frames=r["tick"], decision=decision.code,
                           cut=r["cut"], torn=r["torn"], verified=r["verified_done"],
                           bleed=r["liver_bleed_events"], perforations=r["gallbladder_perforations"])
                print(row, flush=True)
                results.append(row)
    return dict(trials=len(results), verified=sum(r["verified"] for r in results), rows=results)


def counterfactual(out, encode):
    reports = []
    for kit, modes in (("hook", ("absolute", "slack", "unpowered")), ("scissors", ("absolute", "slack"))):
        for mode in modes:
            row = trial(kit, mode, None, out, encode and mode == "absolute")
            print(row, flush=True)
            reports.append(row)

    def table(mode):
        return np.loadtxt(out / f"m15-hook-{mode}.csv", delimiter=",", skiprows=1)

    fired, idle = table("absolute"), table("unpowered")
    if len(fired) != len(idle):
        raise RuntimeError("Incomplete paired trajectory")
    # Same clock, poses and breathing. Only the energy pulses differ.
    checkpoints = []
    for target in (272, 544, 816, 1088):
        hit = np.flatnonzero(fired[:, 1] >= target)
        if len(hit):
            i = min(len(fired) - 1, int(hit[0]) + 8)
            checkpoints.append(dict(frame=i + 1, cut=int(fired[i, 1]),
                                    delta_lift_mm=round(float(fired[i, 2] - idle[i, 2]), 4)))
    depth = [np.load(out / f"m15-hook-{mode}-72.npy") for mode in ("absolute", "slack")]
    h, w = depth[0].shape
    # Fixed central crop, prior to firing. Excludes peripheral graspers.
    crop = np.s_[h // 4:3 * h // 4, w // 3:2 * w // 3]
    dz = np.abs(depth[0][crop] - depth[1][crop]) * 1000
    return dict(rows=reports, matched_poses=checkpoints,
                fraction_central_depth_change_over_1mm=round(float(np.mean(dz > 1.0)), 5))


def press(kit, out=None):
    """36 inward requests from actual encoders, then 30 outward requests."""
    dock = Dock(kit)
    with CholeBackend(Settings(kit, 640, 1, True, 26, randomize=False)) as b:
        scorer = CholeScorer(b)
        for j, (_, decision, _) in enumerate(trace(b, "contact"), 1):
            if not decision.allowed:
                raise RuntimeError(decision.code)
            if j == 131:
                break
        start = scorer.score()
        states = []
        for j in range(66):
            with control_context():
                q = dock.decode(b.observe().joint_positions)[0][1]
                p = dock.fk(1, q).tip
                goal = p + [0, .52 if j < 36 else -.52, 0]
                action = Action("psm2", tuple(dock.solve(1, q, goal)))
            decision, _ = dispatch(b, [action])
            if not decision.allowed:
                raise RuntimeError(decision.code)
            states.append(scorer.score())
            if out and j == 35:
                Image.fromarray(b.observe().rgb).save(out / f"m15-press-{kit}.png")

        def y(state):
            return state["contacts_mm"][1][1]

        return dict(kit=kit, requested_mm=18.72,
                    actual_mm=round(y(states[35]) - y(start), 4),
                    creep_last_20_mm=round(y(states[35]) - y(states[15]), 4),
                    retreat_mm=round(y(states[35]) - y(states[-1]), 4),
                    stopped_ticks=sum(s["contact_limited"] for s in states[:36]),
                    peak_residual_mm=max(s["wall_residual_mm"] for s in states),
                    peak_indent_mm=max(s["surface_indent_mm"] for s in states),
                    final_samples=states[-1]["wall_samples"][1],
                    perforations=states[-1]["gallbladder_perforations"])


def contacts(out):
    results = []
    for label in ("contact", "injury", "tear"):
        first, points = {}, {}
        residual = np.zeros(2)
        with CholeBackend(Settings("hook", 960, 1, True, 26, randomize=False)) as b:
            sc = CholeScorer(b)
            for j, (_, decision, _) in enumerate(trace(b, label), 1):
                r = sc.score()
                residual = np.maximum(residual, [r["wall_residual_mm"], r["bed_residual_mm"]])
                for code in b.advisories:
                    first.setdefault(code, j)
                for event in ("liver_bleed_events", "gallbladder_perforations", "torn"):
                    if r[event]:
                        first.setdefault(event, j)
                if label == "contact" and j in (43, 153, 212):
                    Image.fromarray(b.observe().rgb).save(out / f"m15-contact-{j}.png")
                    points[j] = dict(bed_indent_mm=r["bed_indent_mm"], wall_samples=r["wall_samples"][1],
                                     surface_indent_mm=r["surface_indent_mm"], proximity_mm=r["proximity_mm"])
            result = dict(probe=label, frames=j, first=first, stops=r["contact_stops"], decision=decision.code,
                          peak_wall_bed_residual_mm=residual.tolist(),
                          blood=r["liver_bleed_events"], perforations=r["gallbladder_perforations"],
                          torn=r["torn"], checkpoints=points)
            print(result, flush=True)
            results.append(result)
    return dict(probes=results, pressure=[press(kit, out) for kit in KITS])


def performance(width=960, frames=180):
    # Identical controller, FK, solver, RGB-D readback and scoring. Exclude
    # construction, 20 warm-up ticks, disk IO and web delivery in both runs.
    result, histories = {}, []
    for fast in (True, False):
        cfg = Settings("scissors", width, 2, True, 26, randomize=False, fast=fast)
        with CholeBackend(cfg) as b:
            scorer = CholeScorer(b)
            commands = iter(moves(Dock(cfg.kit)))
            history, elapsed = [], []
            for j in range(frames + 20):
                start = perf_counter()
                with control_context():
                    batch = next(commands)
                decision, _ = dispatch(b, batch)
                obs = b.observe()
                state = scorer.score()
                ms = 1000 * (perf_counter() - start)
                if not decision.allowed:
                    raise RuntimeError(decision.code)
                if j >= 20:
                    elapsed.append(ms)
                history.append((state["cut"], state["torn"], state["lift_mm"], state["contact_stops"],
                                state["gallbladder_perforations"], state["liver_bleed_events"],
                                *obs.joint_positions))
            histories.append(np.asarray(history))
            result["fast" if fast else "high"] = dict(frame_stats(np.array(elapsed)), ss=b.settings.ss)
            result.update(size=cfg.size, cuda=state["cuda"], gl=state["gl"])
    result["same_trajectory"] = bool(np.array_equal(*histories))
    result["speedup"] = round(result["fast"]["fps"] / result["high"]["fps"], 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("chole-results"))
    parser.add_argument("--audit", choices=("all", "random", "causal", "contact", "speed", "registered"),
                        default="all")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = dict(random=lambda: random_trials(range(args.seeds)),
                causal=lambda: counterfactual(args.out, args.movie),
                contact=lambda: contacts(args.out), registered=registered,
                speed=lambda: [performance(w) for w in (960, 1280, 1920)])
    for name, work in jobs.items():
        if args.audit in ("all", name):
            result = dict(scene=SCENE_VERSION, audit=name, result=work())
            path = args.out / f"m15-{name}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
            print(path, flush=True)


if __name__ == "__main__":
    main()
