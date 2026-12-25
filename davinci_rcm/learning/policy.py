"""Lightweight NumPy Action-Chunking Policy (no extra mandatory dependencies)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from ..safety import Action, JawAction
from ..sim import SensorObservation
from ..teleop.schema import BOUNDARY
from .codec import ActionCodec

if TYPE_CHECKING:
    from .dataset import ActionChunkDataset

POLICY_SCHEMA = "davinci.policy.v1"
_GRID_H = 4
_GRID_W = 12
_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))


def _pool_rgb(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool raw RGB pixels into a 5x12 spatial grid (mean + max to preserve thin tool tips)."""
    arr = np.asarray(frame, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    if h >= _GRID_H and w >= _GRID_W and h % _GRID_H == 0 and w % _GRID_W == 0:
        blocks = arr.reshape(_GRID_H, h // _GRID_H, _GRID_W, w // _GRID_W, 3)
        return blocks.mean(axis=(1, 3)).reshape(-1), blocks.max(axis=(1, 3)).reshape(-1)
    y_edges = np.linspace(0, h, _GRID_H + 1, dtype=int)
    x_edges = np.linspace(0, w, _GRID_W + 1, dtype=int)
    means = np.empty((_GRID_H, _GRID_W, 3), dtype=np.float32)
    maxs = np.empty((_GRID_H, _GRID_W, 3), dtype=np.float32)
    for r in range(_GRID_H):
        y0, y1 = y_edges[r], max(y_edges[r] + 1, y_edges[r + 1])
        for c in range(_GRID_W):
            x0, x1 = x_edges[c], max(x_edges[c] + 1, x_edges[c + 1])
            patch = arr[y0:y1, x0:x1]
            means[r, c] = patch.mean(axis=(0, 1))
            maxs[r, c] = patch.max(axis=(0, 1))
    return means.reshape(-1), maxs.reshape(-1)


def extract_features(rgb_hist: np.ndarray, qpos_hist: np.ndarray) -> np.ndarray:
    """Build a pure sensor + encoder feature vector (no MarkerPerception, no truth reads)."""
    mean_grid, max_grid = _pool_rgb(rgb_hist[-1])
    vis_hist = np.array(
        [[float(f.mean()) / 255.0, float(f.max()) / 255.0] for f in rgb_hist],
        dtype=np.float32,
    ).reshape(-1)
    q_last = np.asarray(qpos_hist[-1], dtype=np.float32)
    q_delta = (np.asarray(qpos_hist[-1], dtype=np.float32)
               - np.asarray(qpos_hist[0], dtype=np.float32))
    return np.concatenate([mean_grid, max_grid, vis_hist, q_last, q_delta], axis=0)


def _gelu(x: np.ndarray) -> np.ndarray:
    u = _SQRT_2_OVER_PI * (x + 0.044715 * (x ** 3))
    return 0.5 * x * (1.0 + np.tanh(u))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    x2 = x * x
    u = _SQRT_2_OVER_PI * (x + 0.044715 * x2 * x)
    t = np.tanh(u)
    du = _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x2)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


@dataclass
class _MLPParams:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray

    def items(self) -> list[tuple[str, np.ndarray]]:
        return [("w1", self.w1), ("b1", self.b1), ("w2", self.w2),
                ("b2", self.b2), ("w3", self.w3), ("b3", self.b3)]


class ActionChunkPolicy:
    """2-hidden-layer GELU MLP predicting K-step 24-D action chunks from raw pixels + encoders."""

    def __init__(
        self,
        params: _MLPParams,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        y_mean: np.ndarray,
        y_std: np.ndarray,
        *,
        chunk_size: int,
        history: int,
        train_summary: dict | None = None,
    ) -> None:
        self.params = params
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.asarray(x_std, dtype=np.float32)
        self.y_mean = np.asarray(y_mean, dtype=np.float32)
        self.y_std = np.asarray(y_std, dtype=np.float32)
        self.chunk_size = int(chunk_size)
        self.history = int(history)
        self.train_summary = dict(train_summary or {})
        self._rgb_hist: deque[np.ndarray] = deque(maxlen=self.history)
        self._qpos_hist: deque[np.ndarray] = deque(maxlen=self.history)
        self._action_queue: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self._rgb_hist.clear()
        self._qpos_hist.clear()
        self._action_queue.clear()

    def _forward_raw(self, x_norm: np.ndarray) -> np.ndarray:
        p = self.params
        h1 = _gelu(x_norm @ p.w1 + p.b1)
        h2 = _gelu(h1 @ p.w2 + p.b2)
        return h2 @ p.w3 + p.b3

    def predict_chunk(self, obs: SensorObservation) -> np.ndarray:
        """Append the latest sensor observation and predict a [chunk_size, 24] action chunk."""
        rgb = np.asarray(obs.rgb, dtype=np.uint8)
        qpos = np.asarray(obs.joint_positions, dtype=np.float32)
        if not self._rgb_hist:
            for _ in range(self.history):
                self._rgb_hist.append(rgb)
                self._qpos_hist.append(qpos)
        else:
            self._rgb_hist.append(rgb)
            self._qpos_hist.append(qpos)

        feat = extract_features(np.stack(self._rgb_hist, axis=0), np.stack(self._qpos_hist, axis=0))
        x_norm = (feat - self.x_mean) / self.x_std
        y_norm = self._forward_raw(x_norm[None, :])[0]
        y = y_norm * self.y_std + self.y_mean
        return y.reshape(self.chunk_size, 24).astype(np.float64)

    def act(
        self,
        obs: SensorObservation,
        codec: ActionCodec,
        *,
        exec_steps: int = 1,
        action_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> Action | JawAction:
        """Predict next action chunk (replanning every exec_steps) and decode one command."""
        if exec_steps < 1 or exec_steps > self.chunk_size:
            raise ValueError("exec_steps must lie in [1, chunk_size]")
        if not self._action_queue:
            chunk = self.predict_chunk(obs)
            self._action_queue.extend(chunk[:exec_steps])
        else:
            # Keep observation history synchronized even while draining a chunk.
            self._rgb_hist.append(np.asarray(obs.rgb, dtype=np.uint8))
            self._qpos_hist.append(np.asarray(obs.joint_positions, dtype=np.float32))
        vec = self._action_queue.popleft().copy()
        if action_noise_std > 0.0:
            gen = np.random.default_rng() if rng is None else rng
            vec[:23] += gen.normal(0.0, action_noise_std, size=23)
        return codec.decode(vec, obs.joint_positions, clamp=False)

    def save(self, directory: str | Path) -> Path:
        """Write verified weights.npz and policy.json checkpoint."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        weights_path = out / "weights.npz"
        arrays = {name: val for name, val in self.params.items()}
        arrays.update(x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std)
        np.savez_compressed(weights_path, **arrays)
        with weights_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        meta = {
            "schema_version": POLICY_SCHEMA,
            "scope": BOUNDARY,
            "weights_sha256": digest,
            "in_dim": int(self.x_mean.shape[0]),
            "hidden": int(self.params.w1.shape[1]),
            "chunk_size": self.chunk_size,
            "history": self.history,
            "train_summary": self.train_summary,
        }
        (out / "policy.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return out

    @classmethod
    def load(cls, directory: str | Path) -> ActionChunkPolicy:
        """Verify SHA-256 integrity and load checkpoint with allow_pickle=False."""
        path = Path(directory)
        meta = json.loads((path / "policy.json").read_text(encoding="utf-8"))
        if meta.get("schema_version") != POLICY_SCHEMA:
            raise ValueError(f"Unsupported policy schema: {meta.get('schema_version')}")
        weights_path = path / "weights.npz"
        with weights_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != meta.get("weights_sha256"):
                raise ValueError("weights.npz SHA-256 mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as arc:
                params = _MLPParams(
                    w1=np.asarray(arc["w1"], dtype=np.float32),
                    b1=np.asarray(arc["b1"], dtype=np.float32),
                    w2=np.asarray(arc["w2"], dtype=np.float32),
                    b2=np.asarray(arc["b2"], dtype=np.float32),
                    w3=np.asarray(arc["w3"], dtype=np.float32),
                    b3=np.asarray(arc["b3"], dtype=np.float32),
                )
                return cls(
                    params,
                    arc["x_mean"],
                    arc["x_std"],
                    arc["y_mean"],
                    arc["y_std"],
                    chunk_size=int(meta["chunk_size"]),
                    history=int(meta["history"]),
                    train_summary=meta.get("train_summary"),
                )


def train_policy(
    dataset: ActionChunkDataset,
    *,
    hidden: int = 128,
    epochs: int = 500,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    batch_size: int = 64,
    seed: int = 0,
    noise_std: float = 0.0,
) -> tuple[ActionChunkPolicy, dict]:
    """Train an ActionChunkPolicy with deterministic AdamW and cosine LR decay in pure NumPy."""
    if hidden < 8 or epochs < 1 or batch_size < 1:
        raise ValueError("Invalid training hyperparameters")
    start = perf_counter()
    rng = np.random.default_rng(seed)

    x_raw = dataset.features.astype(np.float32)
    y_raw = dataset.targets.reshape(len(x_raw), -1).astype(np.float32)
    n, in_dim = x_raw.shape
    out_dim = y_raw.shape[1]

    x_mean = x_raw.mean(axis=0)
    x_raw_std = x_raw.std(axis=0)
    vis_end = 2 * _GRID_H * _GRID_W * 3
    x_std = np.where(x_raw_std > 1e-4, x_raw_std, 1.0).astype(np.float32)
    x_std[:vis_end] = np.maximum(x_raw_std[:vis_end], 0.05).astype(np.float32)
    x_norm = (x_raw - x_mean) / x_std

    y_mean = y_raw.mean(axis=0)
    y_raw_std = y_raw.std(axis=0)
    active_y = y_raw_std > 1e-6
    y_std = np.where(active_y, y_raw_std, 0.0).astype(np.float32)
    y_norm = np.where(active_y, (y_raw - y_mean) / np.where(active_y, y_raw_std, 1.0), 0.0).astype(np.float32)

    # Emphasize step 0 of each chunk so multimodal future branches do not blur immediate control.
    col_weights = np.ones((dataset.chunk_size, 24), dtype=np.float32)
    if dataset.chunk_size > 1:
        col_weights[0, :] = 12.0
    col_weights = (col_weights.reshape(-1) * active_y.astype(np.float32))
    weight_sum = float(max(1.0, col_weights.sum()))

    def init_w(fan_in: int, fan_out: int) -> np.ndarray:
        return (rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))).astype(np.float32)

    params = _MLPParams(
        w1=init_w(in_dim, hidden), b1=np.zeros(hidden, dtype=np.float32),
        w2=init_w(hidden, hidden), b2=np.zeros(hidden, dtype=np.float32),
        w3=init_w(hidden, out_dim), b3=np.zeros(out_dim, dtype=np.float32),
    )
    m = {name: np.zeros_like(val) for name, val in params.items()}
    v = {name: np.zeros_like(val) for name, val in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    def eval_loss() -> float:
        h1 = _gelu(x_norm @ params.w1 + params.b1)
        h2 = _gelu(h1 @ params.w2 + params.b2)
        pred = h2 @ params.w3 + params.b3
        return float(np.sum(((pred - y_norm) ** 2) * col_weights) / (n * weight_sum))

    initial_loss = eval_loss()
    for epoch in range(epochs):
        cos_scale = 0.5 * (1.0 + float(np.cos(np.pi * epoch / max(1, epochs))))
        cur_lr = lr * (0.02 + 0.98 * cos_scale)
        perm = rng.permutation(n)
        for lo in range(0, n, batch_size):
            idx = perm[lo:lo + batch_size]
            xb = x_norm[idx]
            if noise_std > 0.0:
                xb = xb + rng.normal(0.0, noise_std, size=xb.shape).astype(np.float32)
            yb = y_norm[idx]
            bs = float(len(idx))

            # Forward
            z1 = xb @ params.w1 + params.b1
            h1 = _gelu(z1)
            z2 = h1 @ params.w2 + params.b2
            h2 = _gelu(z2)
            pred = h2 @ params.w3 + params.b3

            # Backward (weighted MSE loss over active action channels)
            dpred = (2.0 / (bs * weight_sum)) * (pred - yb) * col_weights
            grads = {
                "w3": h2.T @ dpred,
                "b3": dpred.sum(axis=0),
            }
            dh2 = dpred @ params.w3.T
            dz2 = dh2 * _gelu_grad(z2)
            grads["w2"] = h1.T @ dz2
            grads["b2"] = dz2.sum(axis=0)
            dh1 = dz2 @ params.w2.T
            dz1 = dh1 * _gelu_grad(z1)
            grads["w1"] = xb.T @ dz1
            grads["b1"] = dz1.sum(axis=0)

            step += 1
            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step
            for name, arr in params.items():
                g = grads[name]
                if name.startswith("w") and weight_decay > 0.0:
                    arr *= 1.0 - cur_lr * weight_decay
                m[name] = beta1 * m[name] + (1.0 - beta1) * g
                v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                m_hat = m[name] / b1_corr
                v_hat = v[name] / b2_corr
                arr -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

    final_loss = eval_loss()
    metrics = {
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "epochs": epochs,
        "samples": n,
        "in_dim": in_dim,
        "hidden": hidden,
        "chunk_size": dataset.chunk_size,
        "history": dataset.history,
        "train_time_s": round(perf_counter() - start, 3),
        "seed": seed,
        "dataset": dataset.stats,
    }
    policy = ActionChunkPolicy(
        params,
        x_mean,
        x_std,
        y_mean,
        y_std,
        chunk_size=dataset.chunk_size,
        history=dataset.history,
        train_summary=metrics,
    )
    return policy, metrics
