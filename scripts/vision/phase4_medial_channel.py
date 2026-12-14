"""Run the centre-transect variant in the same restricted single-writer worker."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_medial as surface
import phase4_narrow_channel as bridge


@contextmanager
def channel(models=None,selection=None):
    # Scope the worker entry point, preserving pipe protocol and deadline.
    with patch.object(bridge,'__file__',__file__),bridge.channel(models,selection) as camera:
        yield camera


if __name__=='__main__':
    with patch.object(bridge.optics,'chord',surface):
        bridge.worker()
