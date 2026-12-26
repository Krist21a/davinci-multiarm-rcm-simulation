"""Reproduce the synthetic regression clips and end-to-end RGB-D timings."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image

from davinci_rcm.safety import control_context
from . import SCENE_VERSION, shears
from .hardware import transforms
from .backend import CholeBackend, CholeScorer, Settings
from .camera import check_image
from .follow import trace
from .lumen import BILE
from .robot import Dock
from .trace import pursue, moves, dispatch

# name, input sequence, kit, horizontal field of view, saved RGB-D pairs
CASES = (
    ("hook", "release", "hook", 44, (1, 138, 353)),
    ("follow", "follow", "hook", 26, (66, 105, 150, 201, 278, 353)),
    ("bite", "bite", "hook", 18, (53, 80, 96, 152)),
    ("spill", "spill", "hook", 26, (66, 110, 135, 145, 163, 211)),
    ("tear", "tear", "hook", 26, (60, 85)),
    ("scissors", "release", "scissors", 26, (81, 88, 92, 94, 100, 138, 459, 474, 532, 628)),
)
FIELDS = (
    "tick",
    "lift_mm",
    "lift_p10_mm",
    "exposed_fraction",
    "load_ratio",
    "tension_warning",
    "contact_stops",
    "wall_residual_mm",
    "bed_residual_mm",
    "cut",
    "total",
    "torn",
    "pole_depth_mm",
    "jaw_bulge_mm",
    "tooth_shear_mm",
    "crown_mark",
    "pole_pallor",
    "respiration_mm",
    "film_mm3",
    "wall_film_mm3",
    "emitted_packets",
    "crosslink_failures",
    "bridge_count",
    "meniscus_mm3",
    "bridge_length_mm",
    "airborne_mm3",
    "removed_faces",
    "verified_done",
    "released",
    "liver_bleed_events",
    "gallbladder_perforations",
    "aperture_mm2",
    "rim_faces",
    "rim_depth_mm",
    "pressure_ratio",
    "reservoir_mm3",
    "discharge_mm3_s",
    "rest_loss_mm3",
    "cavity_volume_mm3",
    "cavity_target_mm3",
    "wall_volume_mm3",
    "critical_structure_injury",
    "thermal_peak",
    "bed_conversion",
    "wall_conversion",
    "bubbles",
    "scope_gain",
    "focus_mm",
    "plate_exposure",
    "lens_film",
    "haze",
    "smoke",
    "residue",
    "volume_error",
    "limited_substeps",
    "withdrawn",
    "closed",
    "energy_off",
)


def tonality(rgb):
    """Encoded Rec.709 luma of the central field, outside timed/control code."""
    h, w = rgb.shape[:2]
    core = rgb[h // 10 : h - h // 10, w // 10 : w - w // 10]
    y = core @ np.array([0.2126, 0.7152, 0.0722])
    valid = y > 12
    if not valid.any():
        raise ValueError("No illuminated tissue or tool pixels in the centre")
    return dict(
        luma_p05_p50_p95_p99=np.percentile(y[valid], (5, 50, 95, 99)).round(3).tolist(),
        near_white_pct=round(float(np.mean(core.min(2)[valid] >= 220) * 100), 4),
    )


def frame_stats(a):
    return dict(
        frames=len(a),
        fps=round(float(1000 / a.mean()), 2),
        mean_ms=round(float(a.mean()), 3),
        p95_ms=round(float(np.percentile(a, 95)), 3),
        over_33ms=int((a > 1000 / 30).sum()),
    )


def measure(cfg, frames, out, prefix="", scenario="release"):
    """Exclude construction, warm-up, file output and browser transport."""
    with CholeBackend(cfg) as backend:
        scorer = CholeScorer(backend)
        for _ in range(45):
            if not backend.step().allowed:
                raise RuntimeError("Warm-up failed")
            backend.observe()
            scorer.score()
        backend.reset()
        scorer = CholeScorer(backend)
        dock = Dock(cfg.kit)
        inputs = iter(moves(dock, scenario))
        elapsed = []
        first = None
        while frames is None or len(elapsed) < frames:
            start = perf_counter()
            with control_context():
                actions = pursue(backend, dock, next(inputs, None), scenario)
            if actions is None:
                if frames is not None:
                    raise RuntimeError("Trajectory ended before timing completed")
                break
            decision, _ = dispatch(backend, actions)
            obs = backend.observe()
            result = scorer.score()
            elapsed.append(1000 * (perf_counter() - start))
            if not decision.allowed:
                raise RuntimeError(decision.code)
            if first is None and result["gallbladder_perforations"]:
                first = len(elapsed) - 1
        check_image((obs.rgb, obs.depth_m))
        a = np.array(elapsed)
        tag = cfg.kit if scenario == "release" else scenario
        np.savetxt(
            out / f"{prefix}{tag}-{cfg.width}-ss{cfg.ss}.csv",
            a,
            header="frame_ms",
            comments="",
            fmt="%.6f",
        )
        row = dict(
            kit=cfg.kit,
            size=cfg.size,
            ss=cfg.ss,
            gpu=result["cuda"],
            gl=result["gl"],
            **frame_stats(a),
            cut=result["cut"],
        )
        if scenario == "spill":
            if first is None or not result["liver_bleed_events"]:
                raise RuntimeError("Injury timing did not exercise bleeding and perforation")
            row.update(
                first_open_frame=first + 1,
                first_open_ms=round(float(a[first]), 3),
                from_opening=frame_stats(a[first:]),
            )
        return row


@contextmanager
def movie(path, size):
    if path is None:
        yield None
        return
    stream = ffmpeg.write_frames(
        str(path),
        size,
        fps=30,
        macro_block_size=1,
        codec="libx264",
        quality=None,
        output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart", "-threads", "5"],
    )
    stream.send(None)
    try:
        yield stream
    finally:
        stream.close()


def capture(case, out, width, encode, prefix=""):
    name, scenario, kit, angle, shots = case
    cfg = Settings(kit, width, 2, True, angle, randomize=False, fast=False)
    path = out / f"{prefix}{name}.mp4" if encode else None
    images = {}
    balance = np.zeros(2)
    reservoir_error = rest_error = 0.0
    flow, cohorts = [], []
    profile = {key: [] for key in (
        "aperture_mm2", "pressure_ratio", "reservoir_mm3", "cavity_volume_mm3",
        "cavity_target_mm3", "wall_volume_mm3", "rim_depth_mm",
    )}
    cavity_error = 0.0
    shear = np.zeros(2)
    lengths = []
    if kit == "scissors":
        dock = Dock(kit)
        blade_log = []
        last_tips = shears.tips(dock.fk(1, dock.initial[1]), dock.default_jaws[1])
    with CholeBackend(cfg) as backend, movie(path, cfg.size) as stream:
        scorer = CholeScorer(backend)
        initial = scorer.score()
        reserve = initial["reservoir_mm3"]
        prior_target = initial["cavity_target_mm3"]
        for number, (_, decision, _) in enumerate(trace(backend, scenario), 1):
            # Independent audit after control, including unsaved frames. The
            # attached bud is pending until its packets actually enter flight.
            state = scorer.score()
            if kit == "scissors":
                q, jaws = dock.decode(backend.observe().joint_positions)
                poses = [dock.fk(i, qi) for i, qi in enumerate(q)]
                mat = transforms(poses, dock.codes, jaws).transpose(0, 2, 1)
                pins = mat[7:10, :3] @ np.r_[shears.PIN, 1.0]
                tips = shears.tips(poses[1], jaws[1])
                blade_log.append((
                    jaws[1], shears.front(jaws[1]), state["cut"],
                    np.max(np.linalg.norm(pins[1:] - pins[0], axis=1)),
                    np.max(np.linalg.norm(tips - last_tips, axis=1)),
                    state["wall_residual_mm"],
                ))
                last_tips = tips
            # Discharge assigns the target for the next solver step.
            cavity_error = max(cavity_error, abs(state["cavity_volume_mm3"] - prior_target))
            prior_target = state["cavity_target_mm3"]
            shear = np.maximum(shear, state["tooth_shear_mm"])
            lengths.append(state["bridge_length_mm"])
            fluid = np.add(state["film_mm3"], state["airborne_mm3"])
            fluid[1] += state["wall_film_mm3"]
            emitted = np.multiply(state["emitted_packets"], (0.046, BILE))
            balance = np.maximum(balance, np.abs(fluid - emitted))
            drained = reserve - state["reservoir_mm3"]
            reservoir_error = max(reservoir_error, abs(drained - state["meniscus_mm3"] - fluid[1]))
            rest_error = max(rest_error, abs(drained - state["rest_loss_mm3"]))
            flow.append(state["discharge_mm3_s"])
            cohorts.append(state["bridge_count"])
            if scenario == "spill":
                for key in profile:
                    profile[key].append(round(float(state[key]), 6))
            if stream is not None or number in shots or not decision.allowed:
                obs = backend.observe()
                if stream is not None:
                    stream.send(obs.rgb)
                if number in shots or not decision.allowed:
                    label = f"{name}-{number}"
                    images[label] = dict(
                        check_image((obs.rgb, obs.depth_m)), **tonality(obs.rgb), **{k: state[k] for k in FIELDS}
                    )
                    Image.fromarray(obs.rgb).save(out / f"{prefix}{label}.png")
                    np.save(out / f"{prefix}{label}_depth_m.npy", obs.depth_m, allow_pickle=False)
        final = scorer.score()
        if scenario == "tear":
            valid = backend.reset_required and final["torn"] > 0 and final["liver_bleed_events"] > 0
        elif scenario == "spill":
            valid = decision.allowed and final["liver_bleed_events"] and final["gallbladder_perforations"]
        elif scenario == "bite":
            valid = decision.allowed and final["contacts"][0] == 0
        else:
            valid = decision.allowed and final["verified_done"]
        if not valid or number < max(shots):
            raise RuntimeError(
                f"Unexpected regression outcome in {name} at frame {number}, {decision.code}"
            )
        result = dict(
            name=name,
            frames=number,
            decision=decision.code,
            reset_required=backend.reset_required,
            max_balance_error_mm3=balance.tolist(),
            max_reservoir_error_mm3=reservoir_error,
            max_rest_error_mm3=rest_error,
            max_cavity_error_mm3=cavity_error,
            peak_tooth_shear_mm=shear.tolist(),
            peak_discharge_mm3_s=max(flow),
            first_discharge_frame=next((i for i, v in enumerate(flow, 1) if v), None),
            last_discharge_frame=max((i for i, v in enumerate(flow, 1) if v), default=None),
            peak_bridge_count=max(cohorts),
            bridge_intervals=int(np.count_nonzero(np.diff(np.sign([0.0] + lengths)) > 0.0)),
            peak_bridge_mm=max(lengths),
            peak_bridge_frame=int(np.argmax(lengths)) + 1 if max(lengths) > 0.0 else None,
            final={k: final[k] for k in FIELDS},
            images=images,
        )
        if kit == "scissors":
            aperture, front, cut, pin, motion, overlap = np.array(blade_log).T
            new = np.diff(cut, prepend=0)
            advance = np.diff(front, prepend=shears.front(dock.default_jaws[1]))
            step = np.diff(aperture, prepend=dock.default_jaws[1])
            if np.any((new > 0) & ((advance <= 0.0) | (step >= 0.0))):
                raise RuntimeError("Cut outside a measured closing stroke")
            result["shears"] = dict(
                jaw_rad=aperture.round(7).tolist(), crossing_from_pin_mm=front.round(6).tolist(),
                cut_delta=new.astype(int).tolist(), peak_pin_error_mm=float(pin.max()),
                peak_tip_step_mm=float(motion.max()), peak_jaw_step_rad=float(abs(step).max()),
                peak_wall_overlap_mm=float(overlap.max()), cutting_ticks=int(np.count_nonzero(new)),
            )
        if scenario == "spill":
            # One sample per committed tick. Index zero corresponds to frame
            # one, even when only selected RGB-D pairs were saved.
            result["profile"] = dict(
                **profile,
                discharge_mm3_s=np.round(flow, 6).tolist(),
                bridge_length_mm=np.round(lengths, 6).tolist(),
                bridge_count=cohorts,
            )
    # The MP4 index is finalized only when the encoder has closed.
    if encode and ffmpeg.count_frames_and_secs(str(path))[0] != number:
        raise RuntimeError(f"Incomplete recording of {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("chole-results"))
    parser.add_argument(
        "--frames", type=int, default=300, help="Timed ticks per configuration, 0 skips timings."
    )
    parser.add_argument("--movie", action="store_true", help="Also encode the six silent 30 Hz clips.")
    parser.add_argument("--time-spill", action="store_true", help="Time the full injury trace at capture resolution.")
    parser.add_argument("--width", type=int, choices=(960, 1280, 1920), default=1280, help="Capture width.")
    parser.add_argument("--prefix", default="", help="Optional filename prefix to retain prior captures.")
    args = parser.parse_args()
    if not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.prefix):
        parser.error("--prefix accepts ASCII letters, digits, dash and underscore")
    if not 0 <= args.frames <= 300:
        parser.error("--frames must be between 0 and 300")
    args.out.mkdir(exist_ok=True, parents=True)
    report = {"scene": SCENE_VERSION, "timings": [], "sequences": []}

    def checkpoint():
        (args.out / f"{args.prefix}verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n",
            encoding="utf-8",
        )

    for kit in ("hook", "scissors"):
        for width, ss in ((1280, 2), (1920, 1), (1920, 2)):
            if args.frames:
                row = measure(Settings(kit, width, ss, randomize=False, fast=False), args.frames, args.out, args.prefix)
                report["timings"].append(row)
                checkpoint()
                print(row, flush=True)
    if args.time_spill:
        cfg = Settings("hook", args.width, 2, True, 26, randomize=False, fast=False)
        report["spill_timing"] = measure(cfg, None, args.out, args.prefix, "spill")
        checkpoint()
        print("spill_timing", report["spill_timing"], flush=True)
    for case in CASES:
        item = capture(case, args.out, args.width, args.movie, args.prefix)
        report["sequences"].append(item)
        checkpoint()
        print(item["name"], item["frames"], item["decision"], item["final"], flush=True)


if __name__ == "__main__":
    main()
