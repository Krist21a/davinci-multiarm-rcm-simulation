"""Joint sensor range and pixel-grid development on whole optical packets, with unchanged certificates."""
from unittest.mock import patch
import phase4_wide_stride_worker as stride

track = stride.track
SETTINGS = tuple((i/100,z) for z in (.195,.205) for i in (35,38,41,44,47,50,53,56,59,62))
MODES = stride.MODES


if __name__=='__main__':
    with patch.multiple(track,REFS=(stride.REFERENCE,),MODES=MODES,MEASURE=SETTINGS,select=stride.aligned):
        track.main()
