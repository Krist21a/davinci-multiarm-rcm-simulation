"""Inspect native, jointly registered, and stride-aligned distal planes on one image."""
from unittest.mock import patch

import phase4_endpoint_wall_worker as source

track = source.study.track
grid = source.study.grid
SETTINGS = tuple((g/100,z) for z in (.30,.20) for g in (40,45,50,55,60,70,85,100))
MODES = ('native','reference','current',*grid.stride.MODES)


def compare(call,net,mode,frame,s,token,args):
    if token is None:
        return source.study.ORIGINAL(call,net,mode,frame,s,token,args)
    vertical = track.select
    def origin(value,key):
        if key in ('reference','current'):
            return value[[0,0] if key=='reference' else [1,1]]
        return vertical(value,key)
    with patch.object(track.optics,'response',grid.NATIVE),patch.object(track,'select',origin):
        return None,[source.study.ORIGINAL(call,net,m,frame,x,token,args)[1]['event']
                     for x in SETTINGS for m in MODES]


if __name__=='__main__':
    with patch.object(source.study,'observed',compare):
        source.main()
