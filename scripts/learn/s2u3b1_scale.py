"""Add one optical statistic; keep the prior scale objective and certificate unchanged."""
from dataclasses import dataclass,fields

import numpy as np

from s2u3a_detector_world_b import bind
import s2u3b_uncertainty_conformal_v5 as old


@dataclass(frozen=True,slots=True)
class Optical(old.Optical):
    frontier_apex_px:float


FEATURES=tuple(f.name for f in fields(Optical))+('consistent_secondary','secondary_gap_mm')
vector=bind(old.vector,Optical=Optical,FEATURES=FEATURES)
observation=bind(old.observation,vector=vector)
fit_scale=bind(old.fit_scale,FEATURES=FEATURES)
scale=bind(old.scale,FEATURES=FEATURES)
issue=bind(old.issue,FEATURES=FEATURES,scale=scale)
order=old.order
