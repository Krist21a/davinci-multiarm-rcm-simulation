"""A single preselected wide response on the fourth return. No second inference."""
import sys
from unittest.mock import patch

from phase4_visibility_route_worker import Visibility,transport
import phase4_bank_route_worker as baseline
import phase4_rim_transfer as transfer


class Rim(Visibility):
    def observe_read(self,obj,rgb,z,start):
        if obj['reference'] or obj['K'][3]!=.30 or obj['epoch']!=4:
            return super().observe_read(obj,rgb,z,start)
        if baseline.SETTING!=transfer.BASE or baseline.projection is not transfer.projection:
            raise ValueError('changed terminal model')
        with patch.multiple(baseline,SETTING=transfer.FIELD,projection=transfer):
            return super().observe_read(obj,rgb,z,start)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Rim):
        transport.main(sys.argv[1])
