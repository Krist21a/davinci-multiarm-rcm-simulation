"""Longer spatial context for distinguishing material station IDs in the native decoder."""
from torch import nn
from torch.nn import functional as F

from slit_lip_track_net_v2 import TrackerV2, block


class StationContext(nn.Module):
    def __init__(self,fuse):
        super().__init__()
        self.fuse = fuse
        self.context = nn.Sequential(block(32,32,2),block(32,40,2),block(40,40),nn.Conv2d(40,32,1))

    def forward(self,x):
        f = self.fuse(x)
        return f+F.interpolate(self.context(f),size=f.shape[-2:],mode='bilinear',align_corners=False)


class StationTracker(TrackerV2):
    def __init__(self):
        super().__init__()
        self.fuse = StationContext(self.fuse)
