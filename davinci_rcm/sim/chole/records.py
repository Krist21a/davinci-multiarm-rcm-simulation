"""Chole extension of the v1 spool, explicit action and eval separation."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from davinci_rcm.teleop.recorder import TrajectoryRecorder
from davinci_rcm.teleop.schema import Evaluation, ACTION_NAMES, camera_info
from davinci_rcm.safety.truth import require_independent_scoring
from .robot import FOV
from . import DT

VERSION = "davinci.chole.v1"
NAMES = (*ACTION_NAMES[:-1], "psm2_hook_pulse", ACTION_NAMES[-1])
EVAL = {
    "dissection_ratio": "<f8",
    "liver_bleed_events": "<i8",
    "bleed_score": "<f8",
    "gallbladder_perforations": "<i8",
    "critical_structure_injury": "?",
    "slip_events": "<i8",
    "released": "?",
    "withdrawn": "?",
    "volume_error": "<f8",
    "min_det": "<f8",
}
TRAIN = (
    "obs_rgb",
    "obs_qpos",
    "action",
    "action_applied",
    "timestamps_s",
    "segment_start",
    "safety_vetoed",
    "safety_codes",
)


class Recorder(TrajectoryRecorder):
    def __init__(self, root, backend, *, depth=True):
        cfg = backend.settings
        self.cfg = cfg
        super().__init__(
            root,
            backend.encoder_names,
            camera_info(*cfg.size, fov_deg=FOV),
            depth=depth,
            backend="synthetic",
        )
        self.backend = "chole"
        self.fields["action"] = (np.dtype("<f8"), (len(NAMES),))
        self.extra = {"eval_" + k: (np.dtype(dt), ()) for k, dt in EVAL.items()}

    def _begin(self):
        super()._begin()
        for name in self.extra:
            self._streams[name] = (self._stage / name).open("xb")

    def append(self, obs, vector, decision, score, applied, timestamp):
        require_independent_scoring()
        if not self.recording:
            return
        evaluation = Evaluation(
            score["dissection_ratio"] * 31.0, score["median_strain"], score["torn"], score["verified_done"]
        )
        raw = {
            name: np.asarray(bool(score[name]) if fmt == "?" else score[name], dtype=fmt).tobytes()
            for name, fmt in EVAL.items()
        }
        try:
            super().record(obs, vector, decision, evaluation, applied=applied, timestamp_s=timestamp)
            for name, data in raw.items():
                self._streams["eval_" + name].write(data)
        except BaseException:
            self.abort()
            raise
        self.last_score = score

    def _pack(self):
        base = self.fields
        try:
            self.fields = {**base, **self.extra}
            super()._pack()
        finally:
            self.fields = base
        path = self._stage / "meta.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        meta.update(
            schema_version=VERSION,
            kit=self.cfg.kit,
            practice=self.cfg.practice,
            dt_s=DT,
            verification="simulated_attachment_release",
            action_names=NAMES,
            scope="Synthetic local chole field. Virtual RCM setup, 48 simulated channels, no clinical validation.",
            action_convention="Local TCP displacement (m), logical wrist and jaw changes (rad), ECM yaw/pitch increments (deg), per-tick hook request, PSM3 goal. Pre-action sensors, post-step eval.",
            encoder_convention="First two setup channels of each arm encode shaft yaw and pitch radians. Remaining setup channels are static M0 defaults. Fixed hook leaves read zero.",
            cut_definition="31 mm times safe attachment fraction, not physical incision length.",
            success=bool(self.last_score["verified_done"] and not self.vetoes),
        )
        path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
        )


def metadata(ep):
    ep = Path(ep)
    meta = json.loads((ep / "meta.json").read_text(encoding="utf8"))
    if (
        meta["schema_version"] != VERSION
        or meta["backend"] != "chole"
        or tuple(meta["action_names"]) != NAMES
        or not meta["steps"]
        or len(meta["encoder_names"]) != 48
    ):
        raise ValueError("Unexpected recording schema")
    with (ep / "episode.npz").open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != meta["episode_sha256"]:
            raise ValueError("Recording checksum mismatch")
    return meta


def stream(ep, key, meta, *, evaluation=False):
    if key not in TRAIN + ("obs_depth_m",):
        if not evaluation or not key.startswith("eval_"):
            raise KeyError(key)
        require_independent_scoring()
    with ZipFile(Path(ep) / "episode.npz") as archive, archive.open(key + ".npy") as f:
        if np.lib.format.read_magic(f) != (2, 0):
            raise ValueError("Invalid NPY version")
        shape, column, dtype = np.lib.format.read_array_header_2_0(f)
        if column or dtype.hasobject or shape[0] != meta["steps"]:
            raise ValueError("Invalid stream")
        n = int(np.prod(shape[1:])) * dtype.itemsize
        for _ in range(meta["steps"]):
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Short recording")
            yield np.frombuffer(data, dtype=dtype).reshape(shape[1:])
        if f.read(1):
            raise ValueError("Unexpected data")


def training(ep):
    # Explicit allow-list. No eval member is ever opened, even to infer shapes.
    meta = metadata(ep)
    keys = TRAIN + (("obs_depth_m",) if meta["depth_recorded"] else ())
    for row in zip(*(stream(ep, k, meta) for k in keys), strict=True):
        yield dict(zip(keys, row, strict=True))


def export(ep, path):
    require_independent_scoring()
    import h5py

    meta = metadata(ep)
    with ZipFile(Path(ep) / "episode.npz") as z:
        keys = [name[:-4] for name in z.namelist()]
    with h5py.File(path, "x") as h:
        h.attrs["meta_json"] = json.dumps(meta, ensure_ascii=False)
        for key in keys:
            for i, x in enumerate(stream(ep, key, meta, evaluation=True)):
                if x.dtype.kind == "U":
                    x = x.astype("S64")
                if i == 0:
                    dst = h.create_dataset(
                        key,
                        shape=(meta["steps"], *x.shape),
                        dtype=x.dtype,
                        chunks=(1, *x.shape),
                        compression="lzf",
                    )
                dst[i] = x
    return path


def replay(ep, path):
    import imageio_ffmpeg as ffmpeg

    if Path(path).exists():
        raise FileExistsError(path)
    meta = metadata(ep)
    size = tuple(meta["camera"][k] for k in ("width", "height"))
    enc = ffmpeg.write_frames(
        str(path),
        size,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        codec="libx264",
        fps=round(1.0 / DT),
        macro_block_size=1,
        quality=None,
        output_params=["-crf", "16", "-preset", "fast", "-threads", "4"],
    )
    enc.send(None)
    try:
        for x in stream(ep, "obs_rgb", meta):
            enc.send(x)
    finally:
        enc.close()
    if ffmpeg.count_frames_and_secs(str(path))[0] != meta["steps"]:
        raise ValueError("Truncated replay")
    return path
