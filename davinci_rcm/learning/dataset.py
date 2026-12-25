"""Sensor-only demonstration collection, veto/segment filtering and chunk windowing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from ..episode import run_episode
from ..teleop.console import smoke
from ..teleop.replay import load_training
from .policy import extract_features

DEFAULT_TRAIN_SCENARIOS = ("nominal", "occlusion_transient", "occlusion_persistent")


def collect_demos(
    out_dir: str | Path,
    *,
    scenarios: Sequence[str] = DEFAULT_TRAIN_SCENARIOS,
    repeats: int = 1,
    include_teleop_smoke: bool = False,
    root: str | Path | None = None,
) -> list[Path]:
    """Collect offline autonomous demonstrations (and optionally one teleop smoke episode)."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for _ in range(repeats):
        for scenario in scenarios:
            ep = run_episode(scenario, backend="offline", record=target, root=root)
            if ep.recording is not None:
                created.append(ep.recording)
    if include_teleop_smoke:
        created.append(smoke(target))
    return created


def _load_filter_masks(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read ONLY safety_vetoed and segment_start. Never open any eval_* array."""
    with (directory / "episode.npz").open("rb") as stream:
        with np.load(stream, allow_pickle=False) as archive:
            vetoed = np.asarray(archive["safety_vetoed"], dtype=bool)
            segment_start = np.asarray(archive["segment_start"], dtype=bool)
    return vetoed, segment_start


def _read_source(directory: Path) -> str:
    meta = json.loads((directory / "meta.json").read_bytes())
    return str(meta.get("source", "unknown"))


@dataclass(frozen=True)
class ActionChunkDataset:
    """Filtered sensor/encoder histories paired with future K-step action chunks."""

    features: np.ndarray
    targets: np.ndarray
    chunk_size: int
    history: int
    stats: dict

    @classmethod
    def from_episodes(
        cls,
        paths: Sequence[str | Path],
        *,
        chunk_size: int = 4,
        history: int = 12,
        drop_vetoed: bool = True,
        compact_idle: bool = True,
    ) -> ActionChunkDataset:
        """Load episodes strictly through load_training() without opening eval_* arrays."""
        if not paths:
            raise ValueError("Expected at least one episode directory")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if type(history) is not int or history < 1:
            raise ValueError("history must be a positive integer")

        feats: list[np.ndarray] = []
        chunks: list[np.ndarray] = []
        sources: dict[str, int] = {}
        raw_frames = 0
        kept_frames = 0
        dropped_idle = 0
        dropped_vetoed = 0
        dropped_cross_segment = 0

        for entry in paths:
            ep = Path(entry)
            data = load_training(ep)
            vetoed, seg_start = _load_filter_masks(ep)
            source = _read_source(ep)
            sources[source] = sources.get(source, 0) + 1

            rgb = data["obs_rgb"]
            qpos = data["obs_qpos"]
            actions = data["action"]
            total = len(actions)
            raw_frames += total

            # Compact visible no-op ticks while carrying segment boundaries forward.
            keep_indices: list[int] = []
            keep_seg: list[bool] = []
            carry_seg = False
            for t in range(total):
                is_seg = bool(seg_start[t])
                is_idle = (
                    compact_idle
                    and bool(np.max(np.abs(actions[t, :23])) < 1e-9)
                    and bool(rgb[t].max() > 0)
                    and not bool(vetoed[t])
                )
                if is_idle:
                    carry_seg = carry_seg or is_seg
                    dropped_idle += 1
                    continue
                keep_indices.append(t)
                keep_seg.append(is_seg or carry_seg or (len(keep_indices) == 1))
                carry_seg = False

            n_kept = len(keep_indices)
            kept_frames += n_kept
            if n_kept == 0:
                continue

            idx_arr = np.asarray(keep_indices, dtype=int)
            k_rgb = rgb[idx_arr]
            k_qpos = qpos[idx_arr]
            k_act = actions[idx_arr]
            k_veto = vetoed[idx_arr]
            k_seg = np.asarray(keep_seg, dtype=bool)

            for t in range(n_kept):
                end = min(n_kept, t + chunk_size)
                # Reject chunks crossing a pause/resume segment boundary.
                if end > t + 1 and bool(np.any(k_seg[t + 1:end])):
                    dropped_cross_segment += 1
                    continue
                # Reject chunks containing any SafetyShield-vetoed action.
                if drop_vetoed and bool(np.any(k_veto[t:end])):
                    dropped_vetoed += 1
                    continue

                # Clamp observation history to the current contiguous segment.
                seg_origin = t
                for j in range(t, -1, -1):
                    if k_seg[j]:
                        seg_origin = j
                        break
                hist_indices = [max(seg_origin, t - k) for k in range(history - 1, -1, -1)]
                rgb_hist = k_rgb[hist_indices]
                qpos_hist = k_qpos[hist_indices]

                chunk = np.zeros((chunk_size, actions.shape[1]), dtype=np.float32)
                chunk[:end - t] = k_act[t:end]

                feats.append(extract_features(rgb_hist, qpos_hist))
                chunks.append(chunk)

        if not feats:
            raise ValueError("No valid action-chunk windows remained after filtering")

        return cls(
            features=np.stack(feats, axis=0).astype(np.float32),
            targets=np.stack(chunks, axis=0).astype(np.float32),
            chunk_size=chunk_size,
            history=history,
            stats={
                "episodes": len(paths),
                "raw_frames": raw_frames,
                "kept_frames": kept_frames,
                "windows": len(feats),
                "dropped_idle": dropped_idle,
                "dropped_vetoed": dropped_vetoed,
                "dropped_cross_segment": dropped_cross_segment,
                "sources": sources,
            },
        )
