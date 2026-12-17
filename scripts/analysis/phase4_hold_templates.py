"""Learn local, translation-equivariant silhouette templates exclusively on the locked training split."""
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import zlib

import numpy as np
from scipy.ndimage import map_coordinates

import phase4_hold_local as trial
from phase4_hold_local import HOME,DATA,ROOT,check,sha,read,emit,CHOICE
from phase4_hold_transfer import worker,axes
import phase4_work_window as work
import phase4_work_training as training
import phase4_plain_read as plain

ID = 'phase4_hold_templates_v1'
OUT = DATA/ID
TRAIN = DATA/'phase4_medial_development_v1'
PIN = '836eb199f3e165a65fe753aee2d07631f4f76a143795c5a90924ccfa88b2ae27'
RADIUS = 30
ROWS = (4,5,6,7)
COLS = (1,14)
SHAPE = (4,2,2*RADIUS+1,2*RADIUS+1)
delta = training.pilot.delta


def registration():
    base = HOME/trial.ID
    proof = read(base/'summary.json')
    check(sha(base/'summary.json')==PIN and proof['near_verified']==0 and proof['calls']==452
          and proof['scores']==sha(base/'scores.json') and proof['lock']==sha(base/'lock.json')
          and read(base/'lock.json')==dict(start=sha(base/'start.json'),
                                            predictions=sha(trial.OUT/'predictions.json')),
          'changed development baseline')
    groups,_,_ = training.setup(TRAIN)
    check(len(groups)==48 and len(training.FRAMES)==5 and CHOICE==10 and delta.SHOTS[::2]==training.FRAMES,
          'wrong training split')
    files = [Path(__file__),Path(training.__file__),Path(plain.__file__),Path(delta.__file__),
             Path(worker.__file__),Path(work.__file__),Path(trial.__file__),training.PLAN,training.SPEC,
             ROOT/'scripts/analysis/phase4_hold_alignment.py',base/'summary.json']
    return dict(id=ID,parent=PIN,files={f.relative_to(ROOT).as_posix():sha(f) for f in files},
                train=sha(TRAIN/'train/summary.json'),family_pins={name:sha(TRAIN/'train'/name/'acquired.json')
                for name in groups},shape=list(SHAPE),rows=list(ROWS),columns=list(COLS),
                design='Use exactly 48 training families, all 384 episodes and 1920 WORK photographs. '
                       'Read authenticated RGB deltas only. Bind the same-frame training labels via '
                       'their capture and stamp. Project four HD rows at columns 1 and 14 using the '
                       'calibrated WORK pitch. Keep patches centred on an observed face pixel only. '
                       'Average bilinear samples of the existing plain surface mask in a 61 by 61 '
                       'window per point. Require every template to have support from every family '
                       'and both optical classes, and no truncated patches. Retain only mean masks '
                       'quantized to bytes, no location prior, pose, labels, frame or sequence IDs '
                       'in the deployed profile. No calibration, evaluation or qualification images, '
                       'no runtime structural input, motion or authority.')


def color(raw,pin,previous):
    check(sha256(raw).hexdigest()==pin and previous.shape==(*work.FULL,3)
          and previous.dtype==np.uint8,'unverified RGB input')
    with np.load(BytesIO(raw),allow_pickle=False) as record:
        check(record.files==['color','planes','mask','locations','values','digest'],'wrong camera payload')
        return previous^delta.unpack(record['color'],previous.shape)


def project(nodes,capture):
    check(nodes.shape==(14,24,3) and np.isfinite(nodes).all() and capture['role']=='work'
          and abs(capture['focal']-work.FOCAL)<1.e-8,'wrong WORK calibration')
    R,t = np.asarray(capture['cam_R']),np.asarray(capture['cam_t'])
    check(R.shape==(3,3) and np.allclose(R.T@R,np.eye(3),atol=1.e-7,rtol=0.) and np.linalg.det(R)>0.
          and t.shape==(3,),'invalid training camera')
    xyz = (nodes[np.ix_(ROWS,COLS)]-t)@R
    k = np.asarray(worker.intrinsics(CHOICE))
    check(np.isfinite(xyz).all() and (xyz[:,:,2]>0.).all(),'training points behind sensor')
    return k[2:]-k[:2]*xyz[:,:,:2]/xyz[:,:,2,None]


def patches(mask,uv):
    check(mask.shape==worker.native.SHAPE and mask.dtype==bool and uv.shape==(4,2,2)
          and np.isfinite(uv).all() and (uv>=RADIUS).all()
          and (uv<=np.asarray(mask.shape[::-1])-1-RADIUS).all(),'missing training margin')
    ix,iy = np.rint(uv).astype(int).transpose(2,0,1)
    visible = mask[iy,ix]
    y,x = np.mgrid[-RADIUS:RADIUS+1,-RADIUS:RADIUS+1]
    yy = uv[:,:,1,None,None]+y
    xx = uv[:,:,0,None,None]+x
    samples = map_coordinates(mask.astype(float),(yy,xx),order=1,mode='constant',cval=-1.)
    check(samples.shape==SHAPE and samples.min()>=0. and samples.max()<=1.+1.e-12,'truncated patch')
    return samples*visible[:,:,None,None],visible


def family(name,group,background):
    folder = TRAIN/'train'/name
    doc = read(folder/'acquired.json')
    check(sha(folder/'camera.zip')==doc['camera'] and sha(folder/'mechanical.zip')==doc['mechanical'],
          'wrong training archives')
    grid = axes(CHOICE)
    total,count = np.zeros(SHAPE),np.zeros(SHAPE[:2],int)
    frames = 0
    with ZipFile(folder/'camera.zip') as camera,ZipFile(folder/'mechanical.zip') as mech:
        for slot in group['jobs']:
            log = json.loads(training.content(mech,doc,slot+'/run.json'))
            rgb = background
            for shot in training.FRAMES:
                key = slot+'/'+shot
                tag = shot[:-4]
                capture = log['captures'][tag]
                check(doc['frames'][key]==capture['sha256'],'unlinked RGB')
                rgb = color(camera.read(key),capture['sha256'],rgb)
                side = training.content(mech,doc,slot+'/scoring/'+shot)
                check(sha256(side).hexdigest()==log['scoring_sidecars'][tag]['sha256'],'wrong training label')
                with np.load(BytesIO(side),allow_pickle=False) as record:
                    check(record['stamp'].item()==capture['stamp'] and
                          record['frame_sha256'].item()==capture['sha256'],'stale label')
                    uv = project(record['nodes'],capture)
                patch,visible = patches(plain.face(rgb[work.REGION][grid]),uv)
                total += patch
                count += visible
                frames += 1
    check(frames==40 and np.all(count>0),'inadequate training coverage')
    return total,count


def profile(total,count):
    check(count.shape==SHAPE[:2] and np.all((count>=48)&(count<=1920)) and total.shape==SHAPE,
          'missing training groups')
    values = total/count[:,:,None,None]
    check(np.isfinite(values).all() and values.min()>=0. and values.max()<=1.+1.e-12
          and (values.min(axis=(2,3))<.5).all() and (values.max(axis=(2,3))>.5).all(),'invalid average')
    data = np.rint(values*255.).astype(np.uint8).tobytes()
    return dict(shape=list(SHAPE),payload=b64encode(zlib.compress(data,9)).decode('ascii'),
                digest=sha256(data).hexdigest())


def summarize(scores):
    check(list(scores)==[f'family_{i:03d}' for i in range(48)],'different families')
    counts = np.array(list(scores.values()))
    check(counts.shape==(48,4,2) and counts.dtype.kind=='i' and np.all((counts>0)&(counts<=40)),
          'bad contribution counts')
    return dict(families=len(scores),episodes=384,frames=1920,used=counts.sum(0).tolist(),
                authority=False,qualification=False,new_families=0)


def fit():
    plan = registration()
    groups,_,_ = training.setup(TRAIN)
    rgb = delta.dictionary(TRAIN/'dictionary')[0][0]
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    total,count = np.zeros(SHAPE),np.zeros(SHAPE[:2],int)
    scores = {}
    for name,group in groups.items():
        patches,used = family(name,group,rgb)
        scores[name] = used.tolist()
        total += patches
        count += used
        if len(scores)%8==0:
            print('training',len(scores),flush=True)
    check(plan==registration(),'changed inputs')
    report = summarize(scores)
    emit(OUT/'profile.json',profile(total,count))
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),profile=sha(OUT/'profile.json'),
                                 scores=sha(OUT/'scores.json')))
    print(count.tolist(),flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        print('verified',ID,len(plan['family_pins']),flush=True)
    else:
        check(sys.argv[1:]==['--fit'],'expected --check or --fit')
        fit()
