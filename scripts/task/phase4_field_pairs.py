"""Pair native WORK images after an unchanged wide view decision, with all PSMs locked."""
from unittest.mock import patch

import phase4_field_step_lazy as base
import phase4_parked_sensor as sensor
from phase4_field_step_lazy import check

VIEWS = (('window',sensor.WINDOW),('native',sensor.NATIVE))
KEYS = ('field_reference','field_1','field_2')


class Trial(base.Trial):
    def see(self,eye,key,i):
        at = super().see(eye,key,i)
        d = self.data
        check(KEYS[i]==key and self.field_state()==at and at.closed and at.parked and at.closures==2
              and d['field']['measurements'][i]['digest']==d[key]['digest']
              and (i!=1 or 'decision' in d['field']),'missing wide decision')
        decoder = dict(sensor.packet.VIEWS)
        for kind,view in VIEWS:
            tag = key+'_'+kind
            check(tag not in self.open_images and tag not in d and self.field_state()==at,'stale pair')
            frames,proof = sensor.render(self.w.sim,eye.surface,at.sensor,view,[d['seed'],353,i])
            check(proof['initial']['stamp']==at.stamp and proof['initial']['pose']==d[key]['before']['head']
                  and self.field_state()==at and sensor.packet.VIEWS==decoder,'shift during auxiliary capture')
            d[tag] = dict(proof,wide=d[key]['digest'],key=key,tick=at.tick)
            self.open_images[tag] = frames
        return at


def worker(out,lua,port,jobs):
    with patch.object(base,'Trial',Trial):
        return base.worker(out,lua,port,jobs)
