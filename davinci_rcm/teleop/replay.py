"""Read-only verification and sensor-only loading of teleoperation episodes."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageDraw

from .schema import (ACTION_CONVENTION, ACTION_NAMES, ARMS, AUTONOMOUS, BOUNDARY, GOALS, SCHEMA,
                     SOURCE, camera_info, layout)


@contextmanager
def output_file(out):
    """Never overwrite an episode, a previous export or a partially written file."""
    out = Path(out)
    if out.exists() or out.name in ("meta.json", "episode.npz"):
        raise FileExistsError(f"Choose an unused output path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out.parent) as stage:
        tmp = Path(stage) / out.name
        yield tmp
        if os.name == "nt":
            os.rename(tmp, out)
        else:
            os.link(tmp, out)


def _metadata(path):
    m = json.loads((path / "meta.json").read_bytes())
    if (m["schema_version"] != SCHEMA or m["source"] not in (SOURCE, AUTONOMOUS) or m["scope"] != BOUNDARY
            or m["backend"] not in ("synthetic", "coppeliasim")
            or m["action_names"] != list(ACTION_NAMES) or m["action_convention"] != ACTION_CONVENTION
            or m["applied_order"] != list(ARMS) or m["auxiliary_goals"] != list(GOALS)
            or type(m["depth_recorded"]) is not bool or type(m["success"]) is not bool):
        raise ValueError("Unsupported schema or action contract")
    if m["source"] == AUTONOMOUS and (type(m.get("scenario")) is not str or not m["scenario"]):
        raise ValueError("Missing autonomous scenario")
    if m["verification"] != ("optical_and_structural" if m["backend"] == "synthetic"
                             else "unverified_live_optics"):
        raise ValueError("Unknown verification basis")
    names, camera = m["encoder_names"], m["camera"]
    if (not isinstance(names, list) or not names or not all(type(k) is str and k for k in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid encoder_names")
    if camera != camera_info(camera["width"], camera["height"], fov_deg=camera.get("fov_deg"),
                             metres_per_pixel=camera.get("metres_per_pixel")):
        raise ValueError("Inconsistent camera calibration")
    if (any(type(m[k]) is not int or m[k] < 0 for k in ("steps", "veto_count", "torn"))
            or m["steps"] < 1 or m["veto_count"] > m["steps"]
            or any(type(m[k]) not in (int, float) or not np.isfinite(m[k]) or m[k] < 0
                   for k in ("duration_s", "final_cut_mm"))):
        raise ValueError("Invalid episode summary")
    return m


def _read(directory, *, training=False):
    path = Path(directory)
    m = _metadata(path)
    fields = layout(m["camera"], m["encoder_names"], m["depth_recorded"])
    arrays = {}
    with (path / "episode.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != m["episode_sha256"]:
            raise ValueError("episode.npz SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if sorted(archive.files) != sorted(fields):
                raise ValueError("Unexpected fields in episode.npz")
            for key, (dtype, shape) in fields.items():
                if training and not (key.startswith("obs_") or key == "action"):
                    continue
                a = archive[key]
                if (a.shape != (m["steps"], *shape) or a.dtype != dtype
                        or (dtype.kind == "f" and not np.isfinite(a).all())):
                    raise ValueError(f"Invalid shape, dtype or value for {key}")
                arrays[key] = a
    if m["depth_recorded"] and np.any(arrays["obs_depth_m"] < 0):
        raise ValueError("Negative depth")
    if not np.isin(arrays["action"][:, -1], np.arange(len(GOALS))).all():
        raise ValueError("Unknown PSM3 goal")
    if not training:
        ts, veto = arrays["timestamps_s"], arrays["safety_vetoed"]
        codes = arrays["safety_codes"]
        if (ts[0] != 0 or np.any(np.diff(ts) <= 0) or ts[-1] != m["duration_s"]
                or not arrays["segment_start"][0] or veto.sum() != m["veto_count"]
                or np.any(codes == "") or not np.array_equal(codes != "ok", veto)
                or np.any(arrays["eval_cut_mm"] < 0) or np.any(arrays["eval_torn"] < 0)
                or arrays["eval_cut_mm"][-1] != m["final_cut_mm"] or arrays["eval_torn"][-1] != m["torn"]
                or m["success"] != bool(m["backend"] == "synthetic" and arrays["eval_verified_done"][-1]
                                        and not (veto.any() or m["torn"]))):
            raise ValueError("Inconsistent timeline, safety codes or final summary")
    return m, arrays


def read_episode(directory, *, training=False):
    try:
        return _read(directory, training=training)
    except (BadZipFile, EOFError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid episode: {exc}") from exc


def load_training(directory):
    """Only raw obs_* and action. No pickle, metadata, labels or eval array reads."""
    return read_episode(directory, training=True)[1]


def summary(meta, arrays):
    n, duration = meta["steps"], meta["duration_s"]
    rate = f"{(n-1)/duration:.2f} Hz" if duration else "n/a"
    actions = arrays["action"]
    lines = [f"{SCHEMA} | {meta['backend']} | SHA-256 OK",
             f"{n} steps | {duration:.3f} s | mean {rate} | {arrays['segment_start'].sum()} segments",
             f"RGB {arrays['obs_rgb'].shape[2]}x{arrays['obs_rgb'].shape[1]} | "
             f"depth {meta['depth_recorded']} | {arrays['obs_qpos'].shape[1]} encoders",
             f"Verification {meta['verification']}",
             f"Requested actions ({len(ACTION_NAMES)} dimensions, min..max)"]
    if meta["source"] == AUTONOMOUS:
        lines.insert(1, f"Autonomous FSM | {meta['scenario']}")
    for a, i in zip(ARMS[:3], (0, 7, 14), strict=True):
        for label, cols in (("xyz m", actions[:, i:i+3]), ("wrist rad", actions[:, i+3:i+6]),
                            ("jaw rad", actions[:, i+6])):
            lines.append(f"  {a} {label}: {cols.min():.6g}..{cols.max():.6g}")
    lines.append(f"  ecm yaw/pitch deg: {actions[:, 21:23].min():.6g}..{actions[:, 21:23].max():.6g}")
    lines.append("  psm3 goals: " + ", ".join(GOALS[int(i)] for i in np.unique(actions[:, -1])))
    lines.append(f"Vetoed steps {meta['veto_count']} | final cut {meta['final_cut_mm']:.3f} mm | "
                 f"torn {meta['torn']} | verified success {meta['success']}")
    return "\n".join(lines)


def contact_sheet(arrays, out):
    rgb, stamps = arrays["obs_rgb"], arrays["timestamps_s"]
    indices = np.linspace(0, len(rgb)-1, min(12, len(rgb)), dtype=int)
    cols = min(4, len(indices))
    panel = Image.new("RGB", (cols * 248, ((len(indices)+cols-1)//cols) * 210), "#16181B")
    draw = ImageDraw.Draw(panel)
    for j, i in enumerate(indices):
        x, y = (j % cols) * 248, (j // cols) * 210
        draw.rectangle((x+4, y+4, x+244, y+204), fill="#1C1E21", outline="#2E3238")
        frame = Image.fromarray(rgb[i])
        scale = min(232 / frame.width, 172 / frame.height)
        frame = frame.resize((max(1, round(frame.width*scale)), max(1, round(frame.height*scale))))
        panel.paste(frame, (x+(248-frame.width)//2, y+8+(172-frame.height)//2))
        veto = arrays["safety_vetoed"][i]
        draw.text((x+10, y+184), f"#{i}  {stamps[i]:.3f}s  {arrays['safety_codes'][i]}",
                  fill="#F87171" if veto else "#E5E7EB")
    with output_file(out) as tmp:
        panel.save(tmp, format="PNG")
