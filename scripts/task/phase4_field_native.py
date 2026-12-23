"""Keep full-resolution WORK buffers independent of the resident window observer."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import phase4_field_recheck as task
from phase4_field_recheck import eyes,check,paired,fixture,reader,s,WORKER

SOURCE = Path(__file__).resolve().parents[1]/'vision/phase4_work_channel.py'


def native():
    # The resident channel temporarily binds both SHAPE and __file__ to a window.
    # Give the unmodified native reader its own module globals for the whole visit.
    spec = spec_from_file_location('_stationary_full_work',SOURCE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    check(module.SHAPE==eyes.window.FULL==paired.sensor.NATIVE[1::-1]
          and module.CALIBRATION==eyes.work.CALIBRATION and module.chart is eyes.work.chart
          and Path(module.__file__)==SOURCE,'different full WORK reader')
    return module


class Trial(task.Trial):
    def challenge(self):
        point = fixture.checkpoint(self.data)
        original = eyes.work.SHAPE,eyes.work.__file__
        with (patch.object(reader,'WORKER',WORKER),reader.channel() as measure,
              native().channel(*s.first.archive.constants()) as worker):
            check(self.w.sim.getSimulationTime()==point['stamp']
                  and tuple(a.shape for a in worker.buffer)==((1440,1920,3),(1440,1920),(1440,1920))
                  and original==(eyes.work.SHAPE,eyes.work.__file__),'wrong WORK channel at rest')
            self.measure = measure
            try:
                self.observe_field(worker)
            finally:
                del self.measure
        check(original==(eyes.work.SHAPE,eyes.work.__file__),'changed resident WORK calibration')
