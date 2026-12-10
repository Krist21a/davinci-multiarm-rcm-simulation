"""Learn native-pixel bilateral lip keypoints from labelled, aligned clear views."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from m5_lip_calibration_v2 import calibrate
from tip_data import REPO, sha, write_json
from train_visible_slit import SlitUNet, up

PLAN = REPO/'config/learn/m5_lip_keypoints_v2.json'
SIZE = 192


class LipHead(nn.Module):
    def __init__(self, slit):
        super().__init__()
        self.slit = slit.requires_grad_(False).eval()
        self.head = nn.Sequential(nn.Conv2d(60, 16, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(16, 2, 1))

    def features(self, x):
        with torch.no_grad():
            hi = self.slit.high(x)
            mid = self.slit.middle(F.avg_pool2d(hi, 2))
            low = self.slit.low(F.avg_pool2d(mid, 2))
            dense = self.slit.decode_high(up(self.slit.decode_middle(up(low, mid)), hi))
        return torch.cat((x, dense), dim=1)

    def forward(self, pre, post):
        a, b = self.features(pre), self.features(post)
        return self.head(torch.cat((a, b, b-a), dim=1))


def masked_loss(logits, points, visible):
    if logits.shape[:2] != visible.shape or not visible.any():
        raise ValueError('need visible labelled points')
    index = points[..., 1]*logits.shape[-1]+points[..., 0]
    return F.cross_entropy(logits.flatten(2)[visible], index[visible])


def load(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'pre', 'post', 'uv', 'visible', 'episodes'}:
            raise ValueError('expected paired native images and visible-lip annotations only')
        pre, post, uv, visible, episodes = (data[k] for k in ('pre', 'post', 'uv', 'visible', 'episodes'))
    n = len(episodes)
    if (not n or episodes.shape != (n,) or episodes.dtype.kind != 'U' or not np.all(episodes != '')
            or any(f.dtype != np.float32 or f.shape != (n, 4, SIZE, SIZE)
                   or not np.isfinite(f).all() or np.any((f < 0) | (f > 1)) for f in (pre, post))
            or uv.dtype.kind not in 'iu' or uv.shape != (n, 2, 2)
            or visible.dtype != np.bool_ or visible.shape != (n, 2)
            or np.any((uv[visible] < 0) | (uv[visible] >= SIZE))
            or np.any(uv[~visible] != -1) or not visible.any(axis=0).all()):
        raise ValueError('invalid native crops, episode IDs or per-bank annotations')
    return pre, post, uv.astype(np.int64), visible, episodes


def fit(model, train, plan, device):
    pre, post, uv, visible, _ = train
    ids = np.flatnonzero(visible.any(axis=1))
    optim = torch.optim.AdamW(model.head.parameters(), lr=.0003, weight_decay=.01)
    rng = np.random.default_rng(plan['seed'])
    history = []
    for _ in range(plan['epochs']):
        order = rng.permutation(ids)
        losses = []
        for i in range(0, len(order), 4):
            batch = order[i:i+4]
            a, b, p, ok = (torch.from_numpy(x[batch]).to(device) for x in (pre, post, uv, visible))
            optim.zero_grad(set_to_none=True)
            loss = masked_loss(model(a, b), p, ok)
            if not loss.isfinite():
                raise ValueError('nonfinite training loss')
            loss.backward()
            optim.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return history


@torch.no_grad()
def locate(model, pre, post, device):
    points = []
    for i in range(0, len(pre), 4):
        a, b = (torch.from_numpy(x[i:i+4]).to(device) for x in (pre, post))
        grid = model(a, b)
        if not grid.isfinite().all():
            raise ValueError('nonfinite heatmap')
        index = grid.flatten(2).argmax(2).cpu().numpy()
        points.append(np.stack((index % SIZE, index // SIZE), axis=-1))
    return np.concatenate(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'calibration', 'slit', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    train, val = load(args.train), load(args.calibration)
    if set(train[-1]) & set(val[-1]):
        raise ValueError('train and calibration trajectories overlap')
    torch.manual_seed(plan['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    slit = SlitUNet()
    slit.load_state_dict(torch.load(args.slit, weights_only=True, map_location='cpu'))
    model = LipHead(slit).to(device)
    args.out.mkdir(exist_ok=False)
    write_json(args.out/'registration.json', dict(plan=plan, hashes={
        k: sha(p.read_bytes()) for k, p in dict(train=args.train, calibration=args.calibration,
                                               slit=args.slit, trainer=Path(__file__),
                                               calibrator=Path(__file__).with_name('m5_lip_calibration_v2.py'),
                                               slit_source=Path(__file__).with_name('train_visible_slit.py')).items()}))
    history = fit(model, train, plan, device)
    model.eval()
    torch.save(model.head.state_dict(), args.out/'lip_head.pt')
    pred = locate(model, val[0], val[1], device)
    result = calibrate(pred, *val[2:], plan['calibration']['coverage'])
    write_json(args.out/'report.json', dict(history=history, **result))
    return int(not result['calibrated'])


if __name__ == '__main__':
    raise SystemExit(main())
