"""Estimate a single camera-relative instrument profile from the earliest twelve stationary openings."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_open_station_fit as prior
from phase4_open_station_fit import ROOT,HOME,DATA,check,read,sha,emit,window,eye
import phase4_first_advance_audit as archive

ID = 'phase4_open_pool_v1'
OUT = DATA/ID/'calibration'
SLOTS = prior.previous.SLOTS
PINS = {
    'phase4_first_open_v1':'8a660db678252ad14cbf2007a1b39674b1c755fdfd5b67aeeb583a7b88b5de76',
    'phase4_station_open_v1':'c4205f520f71b60b08ed50e5f0d657f04e94615efa9f83b76cd30fd74f157e30',
    'phase4_first_advance_v2':'d1b0c7e9480eac4de57ae5599a60eb64f2b01c5f67f774875a36ca6c2e0d18af',
    'phase4_first_bite_v1':'93f21f60d11df9084ed73f740ab5f9fbd47cb0e41eefd0e6bc86833f31076884',
    'phase4_first_review_v1':'e635b7517bac608e6382432016888793304aaebaa8953d467522175e2d9356b6',
    'phase4_first_review_v2':'938a688a18d7ca2d6ac0248a4cd5c1ecfa97c9fc1bcc5f11beab4dc7d44958d9',
    'phase4_review_pipeline_v1':'d1ab1074a69ea43a4619f491567cec573fba95f80910e512fefbb0c86a88a54a',
    'phase4_span_live_v1':'4c31ae6a8d5cc768d380f0373a3acc94e7b5857bca49df2d810a74f306c786fc',
    'phase4_station_packet_v1':'c1bf70b009a233e21b841063e613255377a97af73dfa3efaaf2e571fbd6fe3e2',
    'phase4_dual_window_v1':'a30be0fa5749143924ab8c63e327a5076ae44c747dfca244ee1a22537e6787bc',
    'phase4_aligned_review_v1':'c7f52e5053d2985bc454c0d35777a289b00f74eea0483199861f4d6741713368',
}
TRAIN = list(PINS)[:3]
TEST = list(PINS)[3:]
MISSING = ('phase4_review_pipeline_v1','probe_0_0')


def inventory():
    files = [Path(__file__),Path(prior.__file__),Path(archive.__file__),Path(eye.blade.__file__)]
    sources = {}
    frames = {}
    for name,pin in PINS.items():
        folder = HOME/name
        audit = folder/'audit'
        lock = read(folder/'lock.json')
        plan = read(audit/'start.json')
        summary = read(audit/'summary.json')
        check(sha(audit/'summary.json')==pin and summary['physical']==plan['lock']==sha(folder/'lock.json')
              and summary['scores']==sha(audit/'scores.json') and summary['lock']==sha(audit/'lock.json')
              and read(audit/'lock.json')==dict(start=sha(audit/'start.json'),
                                                predictions=sha(DATA/name/'audit/predictions.json')),
              'changed source evidence')
        for f in (folder/'lock.json',*(audit/(k+'.json') for k in ('start','lock','scores','summary'))):
            check(sha(f)==sha(DATA/f.relative_to(HOME)),'different report copy')
            files.append(f)
        for k,v in plan['sources'].items():
            check(sources.setdefault(k,v)==v,'inconsistent study sources')
        for slot in SLOTS:
            if (name,slot)==MISSING:
                check(slot+'/open.npz' not in lock,'replacement shot')
                continue
            roles = ['open'] if name in TRAIN else ['settled','open','advanced']
            for key in roles:
                frames['/'.join([name,slot,key])] = lock[slot+'/'+key+'.npz']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()) and len(frames)==len(set(frames.values()))==105,
          'source change or duplicated optical file')
    return dict(id=ID,training=TRAIN,testing=TEST,missing=list(MISSING),sources=sources,frames=frames,
        design='Development only, all cases already inspected. Fit an individual 23-level relative '
               'profile using the original fitting algorithm and all 119 native rows of each of the '
               '12 earliest stationary opening frames, including the original single-frame calibration. '
               'Equal-weight mean of their three fitted coordinates at each fixed height. No absolute '
               'pose, target, image, guide or label in the resulting profile. No substitution. '
               'Exclude all three batches from testing. Preserve the interrupted slot in later batches. '
               'No motion, new families or qualification.',authority=False,qualification=False)


def image(key,pin):
    name,slot,role = key.split('/')
    with patch.dict(archive.host.packet.VIEWS,work=window.VIEW):
        arrays = archive.frame(DATA/name/slot,role,pin)
    for a in arrays:
        a.flags.writeable = False
    return arrays


def reference(key,pin):
    name,slot,role = key.split('/')
    path = DATA/name/slot/'run.json'
    check(role in ('open','advanced') and sha(path)==read(HOME/name/'lock.json')[slot+'/run.json'],
          'unbound mechanical scoring')
    log = read(path)
    shot = log[role]
    side = log[role+'_sidecar']
    check(shot['sha256']==pin and shot['stamp']==side['stamp']==shot['shutter']['stamp']
          and shot['shutter']['serial']==(9 if role=='open' else 10),'wrong tool pose')
    R,t = prior.previous.live.sensor.validate_camera(log['station_audit'])
    actual = archive.geo.array(side['tcp'],(3,4))[:,3]
    return R.T@(actual-t)*1000.


def average(profiles):
    models = np.asarray(profiles,dtype=float)
    check(models.shape==(12,23,4) and np.isfinite(models).all() and np.max(abs(models))<12.
          and np.all(models[:,:,0]==prior.LEVELS) and np.all(models[:,:,1]>models[:,:,2]),
          'invalid profile support')
    return np.column_stack([prior.LEVELS,models[:,:,1:].mean(axis=0)]).tolist()


def calibrate():
    plan = inventory()
    OUT.mkdir(parents=True,exist_ok=False)
    emit(OUT/'start.json',plan)
    models = []
    for key,pin in plan['frames'].items():
        if key.split('/')[0] not in TRAIN:
            continue
        views = tuple(window.Window(a) for a in image(key,pin))
        rows = eye.blade.sections(*views,eye.blade.datum(*views,36))
        profile = prior.fit(rows,reference(key,pin))
        if key=='phase4_first_open_v1/probe_1_0/open':
            source = HOME/prior.ID/'calibration/profile.json'
            check(np.allclose(profile,read(source),rtol=0.,atol=1.e-9),'unreproduced original')
        models.append(profile)
    pooled = average(models)
    check(inventory()==plan,'changed fitting data')
    emit(OUT/'profile.json',pooled)
    emit(OUT/'summary.json',dict(start=sha(OUT/'start.json'),profile=sha(OUT/'profile.json'),n=len(models),
                                  levels=23,rows=119*len(models),authority=False,qualification=False))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    calibrate()
