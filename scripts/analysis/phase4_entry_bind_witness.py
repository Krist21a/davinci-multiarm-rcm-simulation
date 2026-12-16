"""Locate intact-reference disagreement on the four sealed, stationary entrance pairs."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_entry_bind as exp
from run_phase4_entry_bind import host,bind,REPORT,OUT,SLOTS,sensor,sha,read,check,emit

DIAG = REPORT/'witness'
W = ROOT/'scripts/learn/s2q3_refdiag_worker_v1.py'


def window(depth,x,y):
    check(type(x) is int and type(y) is int and 1<=x<1279 and 1<=y<959,'invalid witness coordinates')
    return [[round(float(v)*1000.,3) for v in row] for row in depth[y-1:y+2,x-1:x+2]]


def analyse(pin):
    review = read(REPORT/'summary.json')
    lock = read(OUT/'lock.json')
    prior = exp.PRIOR/'witness'
    check(sha(REPORT/'summary.json')==pin and review['physical']==sha(OUT/'lock.json')
          and review['scores']==sha(REPORT/'scores.json') and review['pairs']==review['replayed']==4
          and read(prior/'lock.json')==dict(start=sha(prior/'start.json'),observations=sha(prior/'evidence.json'))
          and sha(W)==read(prior/'start.json')['script'],'unverified comparison')
    files = [Path(__file__),W,W.with_name('s2q3_refdiag_tap_v1.py'),
             *(prior/(k+'.json') for k in ('lock','start','evidence'))]
    plan = dict(summary=pin,physical=review['physical'],slots=SLOTS,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                method='Use every original sealed first pair from entry_bind. Submit just the exact existing '
                'wide response and depth, same centre crop in both transport fields, and retain only the '
                'first-exposure diagnostic. Require agreement with the wide decision. For every failed '
                'centreline point record measured and expected depth and the surrounding 3x3 depth window. '
                'Compare coordinates with the preceding original-pose study. No depth modification, new '
                'model, authorization, reshooting or reclassification.')
    DIAG.mkdir(exist_ok=False)
    emit(DIAG/'start.json',plan)
    results = {}
    old = read(prior/'evidence.json')
    with (patch.object(sensor,'OUT',OUT),patch.dict(sensor.packet.VIEWS,exp.camera.VIEWS),
          sensor.channel(sensor.ADAPTER.v.optical.PY,W) as ask):
        for name in SLOTS:
            folder = OUT/name
            check(sha(folder/'run.json')==lock[name+'/run.json'],'different record')
            pair = read(folder/'run.json')['pair']
            rgb,z,_ = sensor.load(folder,'arrival',1,'wide',pair['frames'],lock)
            mapped = bind.response.mapped(rgb)
            check(host.optics.fingerprint((mapped,z))==pair['wide_hash'],'changed input')
            crop = mapped[224:736,384:896],z[224:736,384:896]
            observed = ask(host.K[2],[crop,crop])
            row = pair['wide']
            check(observed['uncut'] is (row['action']=='UNCUT') and observed['ref_reason']==row['reason'],
                  'different diagnosis')
            first = old[name]['fixed']['witness']
            same = {(p['x'],p['y']) for p in first.get('bad',[])}
            info = observed['witness']
            for p in info.get('bad',[]):
                x,y = p['x'],p['y']
                check(z[y,x]==p['depth'],'different depth at failed pixel')
                p.update(window_mm=window(z,x,y),repeated=(x,y) in same)
            results[name] = dict(wide=row['action'],reason=row['reason'],accepted=pair['accepted'],
                                 prior_stage=first['stage'],witness=info)
            print(name,results[name],flush=True)
    check(sha(REPORT/'summary.json')==pin and review['physical']==sha(OUT/'lock.json')
          and all(sha(ROOT/k)==v for k,v in plan['sources'].items()),'changed evidence')
    emit(DIAG/'evidence.json',results)
    emit(DIAG/'lock.json',dict(start=sha(DIAG/'start.json'),evidence=sha(DIAG/'evidence.json')))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--summary',required=True)
    analyse(parser.parse_args().summary)
