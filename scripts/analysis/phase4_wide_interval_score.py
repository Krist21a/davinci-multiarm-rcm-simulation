"""Handle missing distances in the sealed angular comparison. No new observations or fitting rules."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_wide_interval_replay as replay

SOURCE = '7228abd8138ccc64fa44b4ef8b14a6ebc0c9be5e49993f1d7303c831cdb702cc'
PIN = '2f4d636d97fa9525d5ad95c2b0171c30c51ebeff4a94aee90a49f60e18b5e30b'
original = replay.audit_point


def point(*args):
    # The shared summary expects an explicit null when a reading is refused.
    return dict({'error_mm':None,'disagreement_mm':None},**original(*args))


def score(pin):
    require,sha = replay.require,replay.sha
    require(pin==PIN and sha(Path(replay.__file__))==SOURCE,'changed analysis or evidence')
    with patch.object(replay,'audit_point',point):
        replay.score(pin)
    replay.emit(replay.OUT/'score_receipt.json',dict(source=SOURCE,predictions=pin,script=sha(Path(__file__)),
                summary=sha(replay.OUT/'summary.json'),reason='Explicit null errors for absent distances. '
                'Original score stopped before writing either output. Identical inputs and criteria.'))


if __name__=='__main__':
    score(sys.argv[1])
