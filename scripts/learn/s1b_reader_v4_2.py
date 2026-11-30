"""Feature-space out-of-distribution wrapper for the frozen S1-B v4.1 reader."""
import math

import numpy as np
from scipy.linalg import solve_triangular
import torch

import s1b_reader_v4_1 as frozen


class Observer:
    """Capture the current-image feature vector emitted by the paired network."""

    def __init__(self, net):
        self.net = net
        self.vector = None
        self.handle = net.fuse.register_forward_hook(self._capture)

    def _capture(self, mod, args, f):
        if self.vector is not None or f.ndim != 4 or f.shape[:2] != (2, 96):
            raise ValueError('expected one paired 96-channel current feature')
        self.vector = f.chunk(2)[1].detach().float().mean((2, 3))[0].cpu().numpy().astype(np.float64)

    def predict(self, ref, x, k):
        self.vector = None
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            p = self.net.predict_full(ref, x, k)
        if self.vector is None:
            raise RuntimeError('no fresh feature')
        v, self.vector = self.vector, None
        return p, v

    def close(self):
        self.handle.remove()


class Reference:
    """Frozen feature reference and Mahalanobis acceptance distance."""

    def __init__(self, mu, L, tau):
        self.mu = np.asarray(mu, dtype=np.float64)
        self.L = np.asarray(L, dtype=np.float64)
        self.tau = float(tau)
        if self.mu.shape != (96,) or self.L.shape != (96, 96):
            raise ValueError('invalid frozen reference')
        valid = (
            np.isfinite(self.mu).all()
            and np.isfinite(self.L).all()
            and np.array_equal(self.L, np.tril(self.L))
            and (self.L.diagonal() > 0).all()
            and math.isfinite(self.tau)
            and self.tau >= 0
        )
        if not valid:
            raise ValueError('invalid frozen reference')

    def distance(self, vector):
        x = np.asarray(vector, dtype=np.float64)
        if x.shape != (96,):
            raise ValueError('expected one feature vector')
        if not np.isfinite(x).all():
            return math.nan
        with np.errstate(over='ignore', invalid='ignore'):
            return float(np.linalg.norm(solve_triangular(self.L, x - self.mu, lower=True, check_finite=False)))


def measure(chart, reason, pred, z, k, vector, reference):
    original = frozen.measure(chart, reason, pred, z, k)
    d = reference.distance(vector)
    reject = not math.isfinite(d) or d > reference.tau
    # JSON null is the explicit encoding of a nonfinite distance; ood_rejected remains true.
    r = dict(original, ood_mahalanobis=d if math.isfinite(d) else None,
             ood_threshold=reference.tau, ood_rejected=reject)
    if original['s_m'] is not None and reject:
        r.update(s_m=None, reason='feature_ood_abstention', station_pair=None, bridged=None, extended=None)
    return r
