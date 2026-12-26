"""Irreversible face removal on the three embedded sheets of the cystic plate."""

import numpy as np
from .tissue import ROWS, BUNDLES

LAYERS = (1, 4, 6)
SEGMENTS = 9


class Membrane:
    def __init__(self):
        # Storage follows the actual index layout, layer, adjacent pair,
        # lower/upper half, longitudinal cell, winding within the quad.
        self.faces = np.ones((len(LAYERS), BUNDLES - 1, 2, SEGMENTS, 2), bool)
        self.revision = 0
        self.ends = np.arange(BUNDLES - 1)[None, :] * ROWS + np.array(LAYERS)[:, None]
        rng = np.random.default_rng(9049)
        x = np.linspace(0.0, 1.0, BUNDLES - 1)[None, :, None]
        # Correlated fields determine the direction and length of a free tongue.
        self.fray = (
            0.56
            + 0.14 * np.sin(87 * x + rng.random((3, 1, 2)) * 7)
            + rng.uniform(-0.15, 0.19, self.faces.shape[:3])
        )
        self.weakness = rng.uniform(0.53, 1.0, self.faces.shape)
        self.progress = (np.arange(SEGMENTS)[:, None] + np.array([0.34, 0.66])) / SEGMENTS

    @property
    def removed(self):
        return int(self.faces.size - np.count_nonzero(self.faces))

    def advance(self, mask, cracks):
        i = self.ends
        j = i + ROWS
        broken = (mask[i] != 0) | (mask[j] != 0)
        soft = np.maximum(cracks[i, 1], cracks[j, 1])
        if not broken.any() and soft.max() < 0.52:
            return
        # The two sides of a split never share indices. Remove every crossing
        # at a live/dead boundary, then fray the free edges independently.
        paired = (mask[i] != 0) & (mask[j] != 0)
        at = 0.5 * (cracks[i, 0] + cracks[j, 0])
        long = np.stack([at, 1.0 - at], axis=2)
        remain = np.where(paired[..., None], self.fray + 0.23 * long, np.where(broken[..., None], 0.0, 1.0))
        survive = self.progress <= remain[..., None, None]
        # Pre-failure perforation is confined to locally weakened cells.
        failure = soft[..., None, None, None] * self.progress
        survive &= failure < self.weakness
        if np.any(self.faces & ~survive):
            self.faces &= survive
            self.revision += 1
