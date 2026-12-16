"""Compare the sixteen lattice phases of the frozen stride-four detector on real input tiles."""
from unittest.mock import patch

import phase4_wide_tracking_worker as track

REFERENCE = (.60,.30)
MODES = tuple(f'p{x}{y}' for x in range(4) for y in range(4))


def shift(x,phase):
    # Nearest point, lower coordinate at a tie. The detector's true localizer output
    # remains the anchor, and the same tile must be fully available on both images.
    return (phase-x+2)%4-2


def aligned(value,mode):
    if mode not in MODES or value.shape!=(2,2):
        raise ValueError('unknown lattice phase')
    anchor = value[[1,1]]
    for i,p in enumerate(mode[1:]):
        anchor[:,i] += shift(anchor[:,i],int(p))
    if not bool(((anchor>=0)&(anchor<=384)).all()):
        raise ValueError('tile outside sensor')
    return anchor


if __name__=='__main__':
    with patch.multiple(track,REFS=(REFERENCE,),MODES=MODES,select=aligned):
        track.main()
