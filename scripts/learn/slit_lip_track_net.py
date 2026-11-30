"""Three-head slit/lip tracking network architecture and training losses.

Architecture and loss mechanics only; data loading, recipes, fitting, evaluation, and
calibration are defined elsewhere.
"""
import torch
from torch import nn
from torch.nn import functional as F


def motion_head(channels):
    return nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
                         nn.Conv2d(32, 2, 3, padding=1))


def warp(x, d):
    h, w = d.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing='ij')
    grid = torch.stack((2*(xx+.5+d[:, 0].float())/w-1, 2*(yy+.5+d[:, 1].float())/h-1), -1)
    return F.grid_sample(x.float(), grid, padding_mode='zeros', align_corners=False).to(x.dtype)


def correlate(a, b, radius):
    a, b = F.normalize(a.float(), dim=1), F.normalize(b.float(), dim=1)
    h, w = a.shape[-2:]
    cat = F.pad(b, (radius,)*4)
    return torch.cat([(a*cat[:, :, y:y+h, x:x+w]).sum(1, keepdim=True)
                      for y in range(2*radius+1) for x in range(2*radius+1)], 1).to(torch.float32)


def sample_flow(flow, xy, extent):
    h, w = extent
    grid = (2*(xy.float()+.5)/xy.new_tensor([w, h])-1)[:, :, None, :]
    return F.grid_sample(flow.float(), grid, align_corners=False).squeeze(3).transpose(1, 2)


class SlitLipTrackNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(nn.Conv2d(4, 24, 5, 2, 2), nn.GroupNorm(6, 24), nn.SiLU(),
                                  nn.Conv2d(24, 32, 3, 2, 1), nn.GroupNorm(8, 32), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.SiLU())
        self.view = nn.Sequential(nn.Linear(4, 8), nn.SiLU())
        self.semantic = nn.Sequential(nn.Conv2d(104, 48, 3, 1, 1), nn.GroupNorm(8, 48), nn.SiLU(),
                                      nn.Conv2d(48, 14, 1))
        self.coarse = motion_head(49)
        self.fine = motion_head(25)

    def _motion(self, a, b):
        coarse = self.coarse(correlate(F.avg_pool2d(a, 2), F.avg_pool2d(b, 2), 3))*2
        coarse = F.interpolate(coarse, size=a.shape[-2:], mode='bilinear', align_corners=False)
        return coarse+self.fine(correlate(a, warp(b, coarse), 2))

    def forward(self, reference, current, k):
        a, b = self.core(reference), self.core(current)
        conditioning = self.view(k.float()/384).to(a.dtype)[:, :, None, None].expand(-1, -1, *a.shape[-2:])
        score = self.semantic(torch.cat((a, b, b-a, conditioning), 1))
        up = F.interpolate(score[:, :11], size=current.shape[-2:], mode='bilinear', align_corners=False)
        return {'mask': up[:, :5], 'heat': up[:, 5:8],
                'log_var': up[:, 8:11].float().clamp(-5, 5),
                'visibility':score[:,11:].amax((2,3)).float(),
                'forward': self._motion(a, b).float()*4,
                'backward': self._motion(b, a).float()*4}


PRED_KEYS = {'mask', 'heat', 'log_var', 'visibility', 'forward', 'backward'}
TARGET_KEYS = {'mask', 'points', 'point_ok', 'from_xy', 'to_xy', 'track_ok'}


def losses(pred, target):
    if set(pred) != PRED_KEYS or set(target) != TARGET_KEYS:
        raise ValueError('prediction/target keys do not match the registered loss interface')

    logits = pred['mask'].float()
    semantic = F.cross_entropy(
        logits, target['mask'].long(),
        weight=logits.new_tensor([.025, 12., 2., 2., 3.]),
        ignore_index=255, reduction='sum') / (target['mask'] != 255).sum().clamp_min(1)

    xy = target['points'].float()
    h_img, w_img = pred['mask'].shape[-2:]
    point_id = xy.round().long()
    flat = (point_id[..., 1]*w_img+point_id[..., 0])[..., None]
    heat_logits = F.log_softmax(pred['heat'].float().flatten(2), 2)
    point_loss = -heat_logits.gather(2, flat).squeeze(2)
    log_var = pred['log_var'].flatten(2).gather(2,flat).squeeze(2)
    point_ok = target['point_ok'].to(point_loss.dtype)
    heteroscedastic = torch.exp(-log_var)*point_loss+log_var
    heat = (heteroscedastic*point_ok).sum()/point_ok.sum().clamp_min(1)

    from_xy = target['from_xy'].float()
    to_xy = target['to_xy'].float()
    track_ok = target['track_ok'].to(from_xy.dtype)
    extent = (h_img, w_img)
    forward_error = sample_flow(pred['forward'], from_xy, extent)-(to_xy-from_xy)
    backward_error = sample_flow(pred['backward'], to_xy, extent)-(from_xy-to_xy)
    denom = track_ok.sum().clamp_min(1)
    forward_loss = (F.smooth_l1_loss(forward_error, torch.zeros_like(forward_error), reduction='none')
                    .sum(-1)*track_ok).sum()/denom
    backward_loss = (F.smooth_l1_loss(backward_error, torch.zeros_like(backward_error), reduction='none')
                     .sum(-1)*track_ok).sum()/denom
    track = (forward_loss+backward_loss)/2
    # Missing optical evidence is not a negative visibility label.
    visibility = (F.softplus(-pred['visibility'])*point_ok).sum()/point_ok.sum().clamp_min(1)
    return dict(mask=semantic, heat=heat, visibility=visibility, track=track)
