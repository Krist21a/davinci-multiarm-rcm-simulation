"""Append-only frame spooling and same-filesystem atomic episode publication."""

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..safety import SafetyDecision
from ..sim import SensorObservation
from .schema import (ACTION_CONVENTION, ACTION_NAMES, ARMS, AUTONOMOUS, BOUNDARY, GOALS, SCHEMA,
                     SOURCE, Evaluation, camera_info, layout)


class TrajectoryRecorder:
    """One producer. Raw streams keep capture memory bounded independently of duration."""

    def __init__(self, root, encoder_names, camera, *, depth=True, backend="coppeliasim",
                 source=SOURCE, scenario=None):
        self.root = Path(root)
        self.names = tuple(encoder_names)
        if (not self.names or not all(type(k) is str and k for k in self.names)
                or len(set(self.names)) != len(self.names)):
            raise ValueError("Expected unique encoder names")
        self.camera = camera_info(camera["width"], camera["height"], fov_deg=camera.get("fov_deg"),
                                  metres_per_pixel=camera.get("metres_per_pixel"))
        if backend not in ("coppeliasim", "synthetic") or type(depth) is not bool:
            raise ValueError("Invalid recorder mode")
        if source not in (SOURCE, AUTONOMOUS):
            raise ValueError("Invalid episode source")
        if source == AUTONOMOUS and (type(scenario) is not str or not scenario):
            raise ValueError("An autonomous episode must name its scenario")
        self.source, self.scenario = source, scenario
        self.depth, self.backend = depth, backend
        self.fields = layout(self.camera, self.names, depth)
        self.recording = True
        self._clear()

    def _clear(self):
        self.steps = self.vetoes = 0
        self._streams = {}
        self._stage = None
        self._new_segment = True

    def break_segment(self):
        self._new_segment = True

    def toggle(self):
        self.recording = not self.recording
        self.break_segment()
        return self.recording

    def _begin(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self._stage = Path(tempfile.mkdtemp(prefix=".writing-", dir=self.root))
        for key in self.fields:
            self._streams[key] = (self._stage / key).open("xb")

    def record(self, obs: SensorObservation, action, decision: SafetyDecision, evaluation: Evaluation,
               *, applied, timestamp_s=None):
        if not self.recording:
            return False
        if (type(obs) is not SensorObservation or type(decision) is not SafetyDecision
                or type(evaluation) is not Evaluation or type(decision.allowed) is not bool
                or not isinstance(decision.code, str) or not decision.code.isascii()
                or not 0 < len(decision.code) <= 64
                or decision.allowed != (decision.code == "ok")):
            raise ValueError("Invalid record inputs")
        now = perf_counter() if timestamp_s is None else float(timestamp_s)
        if not np.isfinite(now) or (self.steps and now <= self._last_time):
            raise ValueError("Timestamps must increase strictly")
        if not self.steps:
            self._start = now
        values = dict(obs_rgb=obs.rgb, obs_qpos=obs.joint_positions, action=action,
                      action_applied=applied, timestamps_s=now - self._start,
                      segment_start=self._new_segment, safety_vetoed=not decision.allowed,
                      safety_codes=decision.code, eval_cut_mm=evaluation.cut_mm,
                      eval_strain=evaluation.strain, eval_torn=evaluation.torn,
                      eval_verified_done=evaluation.verified_done)
        if self.depth:
            values["obs_depth_m"] = obs.depth_m
        row = {}
        for key, (dtype, shape) in self.fields.items():
            value = np.asarray(values[key], dtype=dtype)
            if value.shape != shape or (dtype.kind == "f" and not np.isfinite(value).all()):
                raise ValueError(f"Invalid {key}")
            row[key] = value
        if row["action"][-1] not in range(len(GOALS)) or np.asarray(applied).dtype.kind != "b":
            raise ValueError("Invalid auxiliary goal or commit mask")
        try:
            if not self.steps:
                self._begin()
            for key, value in row.items():
                self._streams[key].write(value.tobytes())
        except BaseException:
            self.abort()
            raise
        self._new_segment = False
        self.steps += 1
        self.vetoes += int(not decision.allowed)
        self._last_time, self._final = now, evaluation
        return True

    def _pack(self):
        path = self._stage / "episode.npz"
        with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for key, (dtype, shape) in self.fields.items():
                self._streams[key].close()
                raw = self._stage / key
                if raw.stat().st_size != self.steps * dtype.itemsize * int(np.prod(shape)):
                    raise OSError(f"Truncated spool {key}")
                with archive.open(key + ".npy", "w", force_zip64=True) as dest, raw.open("rb") as src:
                    np.lib.format.write_array_header_2_0(
                        dest, dict(descr=dtype.str, fortran_order=False, shape=(self.steps, *shape)))
                    shutil.copyfileobj(src, dest)
                raw.unlink()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        final = self._final
        meta = dict(schema_version=SCHEMA, source=self.source, backend=self.backend, scope=BOUNDARY,
                    verification=("optical_and_structural" if self.backend == "synthetic"
                                  else "unverified_live_optics"),
                    camera=self.camera, depth_recorded=self.depth, encoder_names=self.names,
                    action_names=ACTION_NAMES, action_convention=ACTION_CONVENTION,
                    applied_order=ARMS, auxiliary_goals=GOALS, steps=self.steps,
                    duration_s=self._last_time - self._start, veto_count=self.vetoes,
                    final_cut_mm=float(final.cut_mm), torn=final.torn,
                    success=self.backend == "synthetic" and final.verified_done and not (self.vetoes or final.torn),
                    episode_sha256=digest)
        if self.source == AUTONOMOUS:
            meta["scenario"] = self.scenario
        with (self._stage / "meta.json").open("x", encoding="utf-8", newline="\n") as file:
            json.dump(meta, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")

    def finish(self):
        """Publish exactly one non-empty episode. Reusable after reset."""
        if not self.steps:
            raise ValueError("Cannot publish an empty episode")
        try:
            self._pack()
            index = 0
            while True:
                target = self.root / f"ep_{index:04d}"
                index += 1
                if target.exists():
                    continue
                try:
                    os.rename(self._stage, target)
                    break
                except OSError:
                    if not target.exists():
                        raise
        except BaseException:
            self.abort()
            raise
        self._clear()
        return target

    def close(self):
        return self.finish() if self.steps else None

    def abort(self):
        for stream in self._streams.values():
            with suppress(OSError):
                stream.close()
        if self._stage is not None:
            shutil.rmtree(self._stage)
        self._clear()

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        if kind is None:
            self.close()
        else:
            self.abort()
