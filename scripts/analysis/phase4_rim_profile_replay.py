"""Apply the frozen three-set blade protocol with a single new optical offset."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_blade_profile_replay as earlier
import phase4_rim_profile_fit as calibration
from phase4_rim_profile_fit import HOME, ID, ROOT, read, sha, require
import phase4_rim_channel as camera

PILOTS = {earlier.pilot.trial.HOME.name:'phase4_rim_projected_v1',
          earlier.pilot.trial.pilot.HOME.name:'phase4_rim_medial_v1'}
FIT = 'c4ec8c5845c0c0f52055c1f8e578d96dcf4eabd63698ece8438d341c325c06df'


@contextmanager
def protocol():
    # The inherited calibration and scorer source hashes are checked by registration().
    require(camera.calibration()['blade']==calibration.camera.calibration(), 'changed tip or flank fit')
    with patch.multiple(earlier,ID=ID,HOME=HOME,FIT=FIT,PILOTS=PILOTS,SCRIPT=Path(__file__),
                        calibration=calibration,camera=camera):
        earlier.sources()
        yield earlier


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    with protocol() as study:
        if args.action=='predict':
            study.predict(args.base,args.views)
        else:
            study.score(args.base,args.views,args.pin)
