"""Use a private stateless reader for the passive experiment after the two near views."""
from types import SimpleNamespace
from unittest.mock import patch

import phase4_repeat_support as repeat
import phase4_static_retry as first
from phase4_static_retry import (ORDERS,SIGNS,OFFSETS,extra_names,fixture,World,TIMES,check,eye,active,s)


class Trial(first.Trial):
    def view_at(self,i):
        seq = first.detector.read
        check(isinstance(seq,repeat.Sequence) and seq.index==2 and seq.first is None and
              self.w.testing and self.w.locked and self.open_interlock.veto.phase=='stopped',
              'passive review outside stationary fixture')
        with patch.object(first,'detector',SimpleNamespace(read=repeat.READ)):
            super().view_at(i)
        check(first.detector.read is seq and seq.index==2 and seq.first is None and
              self.w.testing and self.w.locked and self.open_interlock.veto.phase=='stopped',
              'active sequence consumed a diagnostic frame')
