"""Load the independent full-field model only after the second closed, corroborated return."""
from unittest.mock import patch

import phase4_field_step as base
from phase4_field_step import (camera,fixture,scene,check,script,seal,MODE,native,s,conditions,
                               SCENARIOS,HOME,OFFSET,install,World,reader,eye,check_change)
import phase4_paused_review as paused


class Trial(base.Trial):
    def challenge(self):
        point = fixture.checkpoint(self.data)
        with reader.channel() as measure:
            check(self.w.sim.getSimulationTime()==point['stamp'],'motion during full-field startup')
            self.measure = measure
            try:
                super().challenge()
            finally:
                del self.measure


def worker(out,lua,port,jobs):
    with (paused.development(),patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World)):
        return native.worker(out,lua,port,jobs)
