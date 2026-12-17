"""Fixed post-response comparison. Network input is a pair of unmarked optical packets."""
from itertools import product
from unittest.mock import patch

import phase4_wide_color_stride_worker as grid

track = grid.track
ORIGINAL = (.41,.41,.37)
GAINS = (.35,.39,.41,.43,.47,.51)
COLORS = (ORIGINAL,*product(GAINS,repeat=3))


if __name__=='__main__':
    with (patch.multiple(track,REFS=(grid.stride.REFERENCE,),MODES=(grid.PHASE,),MEASURE=COLORS,
                         select=grid.stride.aligned),patch.object(track.optics,'response',grid.response)):
        track.main()
