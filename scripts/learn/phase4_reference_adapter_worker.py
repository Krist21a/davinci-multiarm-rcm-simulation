"""Optical reference adapter for projected, class-zero interior rays only."""
import sys
from unittest.mock import patch

import numpy as np

import phase4_entry_raster_worker as frozen
from phase4_entry_interpolation_worker import sample
from phase4_entry_raster_worker import Inward,transport

STANDARD = frozen.project_reference
MODE = 'axis'


class Projection(frozen.Raster):
    def __init__(self,rgb,z,decoded):
        super().__init__()
        x,y = decoded[4]
        self.offset = x,y
        self.labels = decoded[5]
        self.rgb = rgb[y:y+128,x:x+128]
        self.raw = z[y:y+128,x:x+128]
        self.segment = None

    def rint(self,points):
        active = self.pending is not None
        result = super().rint(points)
        if active:
            if self.segment is not None:
                raise ValueError('unused projection')
            self.segment = (points,result)
        return result

    def depths(self,tile,index):
        points,sites = self.segment
        self.segment = None
        if not (isinstance(index,tuple) and len(index)==2
                and np.array_equal(np.column_stack(index[::-1]),sites)):
            raise ValueError('different reference rays')
        result = tile[index].astype(float)
        for j,(x,y) in enumerate(sites.astype(int)):
            if (self.count==1 and j==0) or not (1<=x<127 and 1<=y<127) or self.labels[y,x]!=0:
                continue
            area = np.s_[y-1:y+2,x-1:x+2]
            result[j] = sample(points[j]-sites[j],self.raw[area],tile[area],
                               self.labels[area],self.rgb[area],MODE)
        return result


class DepthTile(np.ndarray):
    """All ordinary tile operations remain native. Only two path lookups have projected rays."""
    def __getitem__(self,key):
        reader = getattr(self,'reader',None)
        data = np.asarray(self)
        if reader is not None and reader.segment is not None:
            return reader.depths(data,key)
        return data[key]


def reference(original,decoded,estimate,k,*,work,prior,rgb,raw):
    view = Projection(rgb,raw,decoded)
    x,y = view.offset
    class Window:
        def __getitem__(self,index):
            if index!=np.s_[y:y+128,x:x+128]:
                raise ValueError('unexpected tile')
            data = estimate[index].view(DepthTile)
            data.reader = view
            return data
    with patch.object(frozen,'Raster',return_value=view):
        result = STANDARD(original,decoded,Window(),k,work=work,prior=prior)
    if view.segment is not None and result['uncut']:
        raise ValueError('missing projected measurement')
    return result


class Adapter(Inward):
    def observe_read(self,obj,rgb,z,start):
        if not obj['reference'] or obj['K'][3]!=.30:
            return super().observe_read(obj,rgb,z,start)
        def read(*args,**kw):
            return reference(*args,**kw,rgb=rgb[transport.window.REGION],raw=z[transport.window.REGION])
        with patch.object(frozen,'project_reference',read):
            return super().observe_read(obj,rgb,z,start)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Adapter):
        transport.main(sys.argv[1])
