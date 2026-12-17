"""Predict optical coverage only. No eligibility, steering input or simulator commands."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v9 as source
import phase4_view_fixture as view
import phase4_work_window as window
from phase4_challenge_fixture import require
from run_phase4_visual_chain_v9 import HOME,read,sha,SLOTS

RAW = '9b51d67dd0316e796ccaf975a08a21f83e61379e6792364692133b31fb96c703'


def measure(q,pose):
    target = view.sightline(source.first.reach.constants()[0],q)
    point = view.centre(target,pose)
    work = view.projection(point,pose,window.SHAPE[::-1],window.FOCAL)
    wide = view.projection(point,pose)
    return dict(work=work,wide=wide)


def report(inputs):
    folder = HOME/source.ID
    require(sha(folder/'lock.json')==RAW and list(inputs)==list(SLOTS),'missing or changed history')
    pins = read(folder/'lock.json')
    require(sha(folder/'registration.json')==pins['registration.json'],'changed station')
    reg = read(folder/'registration.json')['station']
    pose = [np.asarray(reg[k]) for k in ('cam_R','cam_t')]
    rows = {}
    for slot in SLOTS:
        sample = inputs[slot]
        require(sample['sha']==pins[slot+'/run.json'] and sample['steps']==353,'wrong sample')
        rows[slot] = dict(sample,**measure(sample['q'],pose))
    return dict(source=source.ID,raw=RAW,work=list(window.VIEW),wide=[*view.SIZE,70.],
                calibrated_only=True,live_obstacles=0,qualification=False,rows=rows)


def collect():
    inputs = {}
    pins = read(HOME/source.ID/'lock.json')
    for slot in SLOTS:
        path = source.OUT/slot/'run.json'
        require(sha(path)==pins[slot+'/run.json'],'modified source')
        record = read(path)
        point = view.fixture.checkpoint(record)
        inputs[slot] = dict(steps=point['steps'],q=record['second_park']['q'],sha=sha(path))
    return report(inputs)


if __name__=='__main__':
    import json
    print(json.dumps(collect(),indent=2,allow_nan=False))
