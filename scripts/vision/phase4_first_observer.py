"""Fixed-station shutter with an optical distance switch. No time or motion input."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_near_landmark as landmark
from phase4_near_landmark import near,window,work,require


def measure(inputs,constants,geometry):
    entry = near.measure(inputs,constants,geometry)
    if not entry.get('observed') or entry.get('state')!='near':
        return entry

    # The two estimates must use the same exposure. Share only this call's measured entrance.
    def measured(arrays,config,calibration):
        require(arrays is inputs and config is constants and calibration is geometry)
        return entry

    with patch.object(near,'measure',measured):
        detail = landmark.measure(inputs,constants,geometry)
    require(detail.pop('entry') is entry and detail['tip_m']==entry['tip_m']
            and detail['front_m']==entry['front_m'])
    return dict(entry,detail=detail)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    fixed = landmark.surface.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,fixed)):
        work.worker()
