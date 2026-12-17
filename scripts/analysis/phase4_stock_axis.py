"""Calibrate material offsets in the observed edge frame, using only untouched training inputs."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

import phase4_second_landmark as previous
from phase4_second_landmark import HOME,DATA,ROOT,read,sha,check,emit,eye
from phase4_hold_templates import training,delta,TRAIN
import phase4_stock_basis as vision

ID = 'phase4_stock_axis_v1'
OUT = DATA/ID
BASE = HOME/previous.ID
PIN = 'bc7ace99c16102e5f1937ca401907c7683795cb6378991069046e3c3a0dc8512'
ROWS = (5,7,9)


def registration():
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==previous.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(previous.OUT/'predictions.json'))
          and proof==dict(previous.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                          lock=sha(BASE/'lock.json')),'different baseline')
    groups,_,_ = training.setup(TRAIN)
    check(training.FRAMES[0]==delta.SHOTS[0] and len(groups)==48,'wrong training sources')
    files = [Path(__file__),Path(previous.__file__),Path(vision.__file__),Path(training.__file__),
             Path(delta.__file__),training.PLAN,training.SPEC,Path(eye.window.__file__)]
    for k in ('summary','scores','start','lock'):
        file = BASE/(k+'.json')
        check(sha(file)==sha(previous.OUT/file.name),'changed development evidence')
        files.append(file)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                train=sha(TRAIN/'train/summary.json'),family_pins={n:sha(TRAIN/'train'/n/'acquired.json')
                        for n in groups},rows=list(ROWS),role=training.FRAMES[0],
                design='Use exactly one initial, closed, noisy WORK exposure for every training episode. '
                       'No later image, evaluation, or new material family. Fit the measured fixed edge '
                       'locally with the original 0.25 mm agreement limit. Use the wider inverse-depth '
                       'plane for direction only. Its extrapolated intercept missed the edge test '
                       'during training preflight, before any fit. On this training split only '
                       'project the simultaneous diagonal midpoint for each remaining station into that '
                       'coordinate system. Require every training family and all 384 exposures. Store '
                       'the common arithmetic mean of each local vector. Check leave-one-family-out '
                       'errors. Do not fit by slot, mount, camera or time. No actuation or qualification.')


def family(name,group,bg):
    folder = TRAIN/'train'/name
    doc = read(folder/'acquired.json')
    check(sha(folder/'camera.zip')==doc['camera'] and sha(folder/'mechanical.zip')==doc['mechanical'],
          'changed training archives')
    shot = training.FRAMES[0]
    values = []
    with ZipFile(folder/'camera.zip') as camera,ZipFile(folder/'mechanical.zip') as mechanics:
        for slot,job in group['jobs'].items():
            key = slot+'/'+shot
            log = json.loads(training.content(mechanics,doc,slot+'/run.json'))
            cap = log['captures'][shot[:-4]]
            check(cap['role']=='work' and cap['closed'] and cap['sha256']==doc['frames'][key]
                  and abs(cap['focal']-eye.window.FOCAL)<1.e-8,'changed training observation')
            noisy = delta.Sequence(bg,job['seed']).decode(camera.read(key),shot,cap['sha256'])
            images = eye.window.crop(noisy)
            origin,basis = vision.basis(*(eye.window.Window(a) for a in images))
            raw = training.content(mechanics,doc,slot+'/scoring/'+shot)
            check(sha256(raw).hexdigest()==log['scoring_sidecars'][shot[:-4]]['sha256'],'wrong supervision')
            with np.load(BytesIO(raw),allow_pickle=False) as side:
                check(side['stamp'].item()==cap['stamp'] and side['frame_sha256'].item()==cap['sha256']
                      and np.allclose(side['grip'],0.,rtol=0.,atol=1.e-6),'stale supervision')
                nodes = side['nodes']
            R,t = np.asarray(cap['cam_R']),np.asarray(cap['cam_t'])
            check(nodes.shape==(14,24,3) and np.isfinite(nodes).all() and t.shape==(3,)
                  and np.allclose(R.T@R,np.eye(3),atol=1.e-7,rtol=0.) and np.linalg.det(R)>0.,'wrong geometry')
            truth = np.stack([(nodes[k-1,11]+nodes[k,12])*.5 for k in ROWS])
            local = 1000.*((truth-t)@R-origin)@basis.T
            check(np.isfinite(local).all() and (np.linalg.norm(local,axis=1)<15.).all(),'bad length')
            values.append(local.tolist())
    check(len(values)==8,'missing training sample')
    return values


def summarize(rows):
    check(list(rows)==[f'family_{i:03d}' for i in range(48)],'wrong family list')
    a = np.asarray(list(rows.values()),float)
    check(a.shape==(48,8,3,3) and np.isfinite(a).all() and (np.linalg.norm(a,axis=3)<15.).all(),
          'wrong training count')
    mean = a.mean((0,1))
    other = (a.sum((0,1))-a.sum(1))/(47*8)
    residuals = np.linalg.norm(a-other[:,None],axis=3)
    return dict(families=48,frames=384,rows=list(ROWS),offset_mm=mean.tolist(),
                leave_one_family_out=[dict(median_mm=float(np.median(e)),maximum_mm=float(e.max()),
                                           below_005=int((e<.05).sum())) for e in residuals.transpose(2,0,1)],
                qualification=False,authority=False,new_families=0)


def run(write):
    plan = registration()
    groups,_,_ = training.setup(TRAIN)
    bg = delta.dictionary(TRAIN/'dictionary')
    if write:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',plan)
    rows = {}
    for name,group in groups.items():
        rows[name] = family(name,group,bg)
        if not write:
            print('verified',ID,name,len(rows[name]),flush=True)
            return
        if len(rows)%8==0:
            print('trained',len(rows),flush=True)
    check(plan==registration(),'changed inputs')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(report['leave_one_family_out'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:] in (['--check'],['--fit']),'expected --check or --fit')
    run(sys.argv[1:]==['--fit'])
