"""Optional grouped HDF5 and a dependency-free JSONL index of verified NPZ episodes."""

import json
import os
from pathlib import Path

from .replay import output_file, read_episode


def _episodes(dirs):
    expected = None
    for folder in dirs:
        meta, arrays = read_episode(folder)
        signature = tuple(meta[k] for k in ("encoder_names", "action_names", "camera",
                                            "depth_recorded", "backend", "source"))
        if expected is not None and signature != expected:
            raise ValueError("Incompatible episode layouts or sources")
        expected = signature
        yield Path(folder), meta, arrays
    if expected is None:
        raise ValueError("No episodes supplied")


def export_hdf5(episode_dirs, out_path):
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("HDF5 export requires h5py. Run pip install davinci-rcm[export]") from exc
    with output_file(out_path) as tmp, h5py.File(tmp, "w") as file:
        data = file.create_group("data")
        total = 0
        for i, (_, meta, arrays) in enumerate(_episodes(episode_dirs)):
            demo = data.create_group(f"demo_{i}")
            demo.attrs["num_samples"] = meta["steps"]
            demo.attrs["meta_json"] = json.dumps(meta)
            total += meta["steps"]
            obs = demo.create_group("obs")
            evaluation = demo.create_group("eval")
            for key, a in arrays.items():
                if key.startswith("obs_"):
                    obs.create_dataset(key[4:], data=a, compression="gzip")
                elif key.startswith("eval_"):
                    evaluation.create_dataset(key[5:], data=a)
                elif key == "safety_codes":
                    demo.create_dataset(key, data=a.astype("S64"))
                else:
                    demo.create_dataset("actions" if key == "action" else key, data=a)
        data.attrs["total"] = total


def export_lerobot_manifest(episode_dirs, out_path):
    """Portable JSONL/NPZ index for conversion, not a native LeRobot dataset."""
    with output_file(out_path) as tmp, tmp.open("w", encoding="utf-8", newline="\n") as file:
        for i, (folder, meta, arrays) in enumerate(_episodes(episode_dirs)):
            source = folder / "episode.npz"
            try:
                npz = os.path.relpath(source, Path(out_path).parent)
            except ValueError:
                # Windows paths on separate volumes have no relative representation.
                npz = source.resolve(strict=True)
            row = dict(episode_index=i, npz=Path(npz).as_posix(), sha256=meta["episode_sha256"],
                       steps=meta["steps"], schema_version=meta["schema_version"], backend=meta["backend"],
                       source=meta["source"],
                       observation_keys=[k for k in arrays if k.startswith("obs_")],
                       action_key="action", action_names=meta["action_names"], encoder_names=meta["encoder_names"],
                       segment_starts=arrays["segment_start"].nonzero()[0].tolist())
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
