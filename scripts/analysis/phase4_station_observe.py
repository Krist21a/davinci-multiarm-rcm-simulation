"""From sealed camera files to isolated HOLD and first-shot READ. No trajectory labels."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_hold_stations as rig
from run_phase4_hold_stations import ROOT,HOME,OUT,ROLES,SLOTS,check,read,emit,sha,prior,packet
from phase4_hold_approach_audit import visibility,host,channel,WORKER,color,LENS,pair,optics
import phase4_dual_review_replay as review

ADAPTER = color.base.ADAPTER
FROZEN = HOME/'phase4_hold_rays_v1'
PIN = 'b0a1f118a07f874f839d9ff2f6281d250a475f6d7ba3bc9eb4af0a2ec2842834'
REPORT = OUT/'observer'
WIDE = 'wide'
NARROW = 'narrow'


def registration(pin):
    lock = read(OUT/'lock.json')
    batch = read(OUT/'registration.json')
    check(sha(OUT/'lock.json')==pin and lock['registration.json']==sha(OUT/'registration.json')
          and batch==rig.registration() and sha(FROZEN/'start.json')==PIN
          and host.packet is packet and review.host is host and host.K[3]==packet.FAR==.30,
          'changed exposure registration or observer')
    models,selection = host.parameters()
    check(selection and models,'unavailable optical calibration')
    paths = [Path(__file__),Path(rig.__file__),FROZEN/'start.json',WORKER,Path(host.projected.__file__),
             Path(host.projected.bridge.__file__),Path(host.projected.pixels.__file__),
             Path(review.__file__),Path(review.optics.__file__),Path(visibility.__file__),
             Path(host.__file__),host.PROOF,host.CALIBRATION,Path(ADAPTER.__file__),ADAPTER.W,
             Path(__file__).with_name('phase4_hold_stations.py'),
             Path(__file__).with_name('phase4_station_physical.py')]
    sources = dict(read(FROZEN/'start.json')['sources'])
    for p in paths:
        k = p.relative_to(ROOT).as_posix()
        check(k not in sources or sources[k]==sha(p),'changed optical source')
        sources[k] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed frozen method')
    return dict(id=rig.ID,lock=pin,registration=lock['registration.json'],sources=sources,
                plan=batch['sweep'],method='One fixed station per complete series. The same native wide '
                'arrival is used by two independently reset readers. No hidden fallback or selection '
                'from later frames. Evaluate the original projected narrow reader only on the simultaneous '
                'arrival image. Original entrance optics only. No assertion that a different station is '
                'the signed REVIEW mount, no WORK credential, commit, control or turnaround credit. '
                'List optical availability and isolated late reads separately. Count as a candidate only '
                'if all physical, visibility, initial reference, per-reader and control requirements pass. '
                'Missing files or incomplete runs cannot be promoted.')


def validate_camera(view):
    R,t = np.asarray(view['cam_R'],float),np.asarray(view['cam_t'],float)
    check(R.shape==(3,3) and t.shape==(3,) and np.isfinite(t).all()
          and np.allclose(R.T@R,np.eye(3),atol=1.e-6,rtol=0.) and abs(np.linalg.det(R)-1.)<=1.e-6,
          'invalid camera')
    return R,t


def load(folder,tag,i,role,view,lock):
    meta = view[role]
    key = f'{i:02}_{tag}_{role}.npz'
    file = folder/'sweep'/key
    check(meta['file']==key and sha(file)==meta['sha256']==lock[file.relative_to(OUT).as_posix()]
          and meta['noise']==[ROLES.index(tag),(WIDE,NARROW).index(role)]
          and meta['acquisition_ms']>0. and meta['store_ms']>=0.,'changed or mismatched image')
    with np.load(file,allow_pickle=False) as z:
        check(z.files==['rgb','depth','valid'],'non-optical payload')
        arrays = packet.packet(role,tuple(z[k] for k in z.files))
    check(optics.fingerprint(arrays)==meta['digest'],'unbound image')
    return arrays


def images(plan,lock,name,index):
    cfg = plan['plan']
    folder = OUT/name
    check(sha(folder/'run.json')==lock[name+'/run.json'],'changed log')
    stops = read(folder/'run.json')['stops']
    check(list(stops)==list(ROLES[:len(stops)]),'skipped stop')
    frames = {}
    narrow = None
    with patch.dict(packet.VIEWS,cfg['views']):
        for tag,stop in stops.items():
            if len(stop['stations'])<=index:
                break
            view = stop['stations'][index]
            check(view['pose']==cfg['poses'][index] and (NARROW in view)==(tag=='arrival')
                  and stop['steps']==cfg['steps'][ROLES.index(tag)],'wrong station or time')
            validate_camera(view)
            wide = load(folder,tag,index,WIDE,view,lock)
            frames[tag] = (dict(stamp=stop['stamp'],cam_R=view['cam_R'],cam_t=view['cam_t'],
                                **view[WIDE]),wide[:2])
            if tag=='arrival':
                narrow = load(folder,tag,index,NARROW,view,lock)
    check(len({m['digest'] for m,_ in frames.values()})==len(frames),'duplicate shutter')
    return frames,narrow


def read_pair(pipe,narrow,frame,detail):
    meta,pixels = frame
    narrow.reset()
    check(pipe.request(dict(reset=True))==dict(reset=True),'dirty READ state')
    R,t = validate_camera(meta)
    start = perf_counter_ns()
    # This is an optics comparison. Do not assign a different physical station the signed ECM pose.
    check(pipe.request(dict(wake=True))==dict(awake=True),'READ failed to wake')
    begin = perf_counter_ns()
    pipe.image[:],pipe.depth[:] = pixels
    row = pipe.request(dict(state='READ',epoch=0,tick=1,reference=True,K=list(host.K),
                            R=R.tolist(),t=t.tolist()))
    end = perf_counter_ns()
    check((row['epoch'],row['tick'],row['state'])==(0,1,'READ'),'wrong response')
    ack = pipe.request(dict(commit=False,tick=1,state='READ'))
    check(ack==dict(committed=False),'unexpected commitment')
    second = perf_counter_ns()
    call = narrow.read(detail)
    final = perf_counter_ns()
    return dict(row=row,wide_digest=meta['digest'],stamp=meta['stamp'],narrow=call,
                wide_ms=(end-start)*1.e-6,transfer_reply_ms=(end-begin)*1.e-6,
                narrow_ms=(final-second)*1.e-6,total_ms=(final-start)*1.e-6,committed=False)


def predict(pin):
    plan = registration(pin)
    lock = read(OUT/'lock.json')
    REPORT.mkdir(exist_ok=False)
    emit(REPORT/'start.json',plan)
    files = {}
    models,selection = host.parameters()
    with (patch.object(visibility.first,'packet',visibility.packet),
          channel(ADAPTER.v.optical.PY,WORKER) as ask,
          ADAPTER.run.__globals__['channel']() as pipe,
          host.projected.channel(models,selection) as narrow):
        for name in SLOTS:
            data = []
            for i in range(len(plan['plan']['poses'])):
                frames,detail = images(plan,lock,name,i)
                events = {t:visibility.first.observe(ask,pair(frames,t),LENS) for t in frames}
                negative = entry = None
                if 'arrival' in frames:
                    negative = visibility.first.observe(ask,[frames['arrival']],LENS,True)
                    entry = read_pair(pipe,narrow,frames['arrival'],detail)
                data.append(dict(rows=events,negative=negative,entry=entry))
            path = REPORT/(name+'.json')
            emit(path,data)
            files[path.name] = sha(path)
            print('sealed',name,flush=True)
    check(sha(OUT/'lock.json')==pin and all(sha(ROOT/k)==v for k,v in plan['sources'].items()),
          'sources changed')
    emit(REPORT/'lock.json',dict(start=sha(REPORT/'start.json'),files=files))
    print('seal',sha(REPORT/'lock.json'),flush=True)
