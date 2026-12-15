"""Optical curve-length experiment on the complete previously scored excursion."""
import argparse
from unittest.mock import patch
from pathlib import Path

import numpy as np

import phase4_sag_entry as sag
from phase4_sag_entry import entry,trial,read,require,sha,write,legacy,seq,readers,projection
import phase4_bent_entry as sensor

ROOT = entry.ROOT
ID = 'phase4_bent_entry_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
OUT = trial.DATA/ID
LIGHT,ESTIMATES = OUT/'optical',OUT/'estimates'
CAL = HOME/'calibration.json'
SLOT,KEYS = sag.SLOT,sag.KEYS


def calibration():
    """Two optical centres from prior images, one length scale across all four load bands."""
    spec = read(SPEC)
    ref = entry.reference
    archive = entry.archive.PROOF/'summary.json'
    require(sha(archive)==spec['calibration_views'] and
            sha(ref.HOME/'optical/lock.json')==spec['calibration_optical'],'changed references')
    ref.verify(ref.LIGHT,spec['calibration_optical'])
    groups = {2.9:[],3.1:[]}
    lengths,seen = [],set()
    slots = read(archive)['slots']
    require([r['name'] for r in slots]==seq.SLOTS and len(slots)==8,'missing reference')
    for record,yaw in zip(slots,read(entry.ANGLES)['yaw_deg'],strict=True):
        name = record['name']
        folder = ref.VIEWS/name
        require(sha(folder/'run.json')==record['run_sha256'],'changed preload')
        log = read(folder/'run.json')
        key = seq.ORDER[0]
        pin = log['captures'][key]['sha256']
        jaw,_,nodes,_ = legacy.labels(folder,log,key,pin)
        require(jaw=='closed' and pin not in seen,'invalid preload')
        seen.add(pin)
        section = nodes[:,11:13].mean(axis=1)[::-1]
        lengths_mm = 1000.*np.linalg.norm(np.diff(section,axis=0),axis=1)
        require(len(lengths_mm)==13 and np.all((lengths_mm>.65) & (lengths_mm<1.1)),'wrong specimen')
        lengths.append([float(lengths_mm[:10].sum()+.5*lengths_mm[10]),float(lengths_mm.sum())])
        frames = read(ref.LIGHT/(name+'.json'))
        for k in ref.NEW:
            frame = frames[k]
            require(frame['issue'] is None and frame['sha256'] not in seen and frame['call']['matched_return'],
                    'unbound calibration')
            seen.add(frame['sha256'])
            groups[yaw].append(frame['call']['observation']['chart']['far_m'])
    centres = []
    for group in groups.values():
        points = projection.array(group,(16,3))
        centre = points.mean(axis=0)
        require(np.linalg.norm(points-centre,axis=1).max()<.000015,'unstable optical station')
        centres.append(centre.tolist())
    require(len(seen)==40 and np.ptp(lengths,axis=0).max()<.05,'unstable arc calibration')
    return dict(centres_m=centres,arc_mm=np.median(lengths,axis=0).tolist(),lengths_mm=lengths,
                plan=sha(SPEC),optical=spec['calibration_optical'],preload=spec['calibration_views'])


def prepare():
    require(not HOME.exists(),'existing calibration')
    data = calibration()
    HOME.mkdir(exist_ok=False)
    write(CAL,data)
    print('calibration',sha(CAL),data['arc_mm'])


def setup(capture):
    spec = read(SPEC)
    source = trial.HOME/'estimates/summary.json'
    require(sha(SPEC)=='fac0e41636e894aa4b0d31c323756af81f867f4dce04a8aeb445d414c0a9e866'
            and spec['id']==ID and spec['source']==sha(source)==sha(sag.ESTIMATES/'summary.json')
            and read(source)['status']=='FAIL' and spec['study']==capture==read(source)['capture']
            and not read(source)['online'] and spec['optical']==read(source)['optical']
            and sha(CAL)==sensor.PIN and sensor.CAL==CAL and read(CAL)['plan']==sha(SPEC),
            'wrong study or calibration')
    original = readers.verify(sag.LIGHT,spec['optical'])
    require(original==sag.setup(capture),'changed reference')
    files = [CAL,SPEC,source,Path(__file__),Path(sensor.__file__),Path(sag.__file__),
             Path(sensor.arc.__file__),Path(sensor.arc.sensor.__file__),Path(sensor.arc.arc.__file__),
             Path(sensor.work.__file__),Path(sensor.arc.previous.sensor.__file__),
             Path(sensor.tip.__file__),Path(sensor.tip.first.__file__),Path(readers.__file__),
             sensor.arc.FIT,sensor.arc.previous.GEOMETRY]
    return dict(sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},capture=capture,
                protocol=spec,prior=original,slots=[SLOT],keys=KEYS)


def observe(pin):
    require(pin==sha(SPEC) and not OUT.exists(),'not a new observation')
    plan = setup(read(SPEC)['study'])
    # Reproduce fixed calibration from a different archive before opening any study image.
    require(calibration()==read(CAL),'calibration does not reproduce')
    LIGHT.mkdir(parents=True,exist_ok=False)
    write(LIGHT/'start.json',plan)
    original = read(sag.LIGHT/(SLOT+'.json'))
    records,seen = {},set()
    with sensor.channel(*readers.archive.constants()) as worker:
        for key in KEYS:
            prior = original[key]
            arrays = seq.frame(sag.FOLDER,key,original)
            digest = entry.pixel_digest(arrays)
            edge = prior['edge']
            require(digest==prior['digest']==edge['call']['observation']['digest']
                    and edge['issue'] is None and digest not in seen,'changed frame or direction')
            seen.add(digest)
            rec = entry.expose(worker,arrays)
            if not rec['issue']:
                result = rec['call']['observation']
                require(result['digest']==digest and result['uncut_hypothesis'] is True,'unbound reading')
            records[key] = dict(sha256=prior['sha256'],digest=digest,edge=edge,blade=rec)
    path = LIGHT/(SLOT+'.json')
    write(path,records)
    readers.lock(LIGHT,{SLOT:sha(path)})


def project(pin):
    with patch.multiple(readers,OUT=sag.OUT,LIGHT=LIGHT,ESTIMATES=ESTIMATES,setup=setup):
        readers.project(pin)


def score(pin):
    light = readers.verify(ESTIMATES,pin)['optical']
    plan = readers.verify(LIGHT,light)
    require(plan==setup(plan['capture']),'changed sensor inputs')
    frame,log,nodes,levels,support = sag.mechanical()
    prior = read(trial.HOME/'estimates/summary.json')
    prior_file = trial.HOME/'estimates/scores.json'
    require(sha(prior_file)==prior['scores'],'changed baseline')
    original = read(prior_file)
    require(support==original['support'],'changed mechanical audit')
    baseline = np.asarray(read(sag.FOLDER/'uncut.json'))
    trace = read(sag.FOLDER/'result.json')['tracking']
    photos,predictions = [read(d/(SLOT+'.json')) for d in (LIGHT,ESTIMATES)]
    config = sag.reach.constants()
    shape = sensor.calibration()[1]
    nominal = float(sensor.arc.previous.sensor.design(0)@shape['along'])
    rows = []
    for before,stop,arms in zip(original['rows'],log['stops'],levels,strict=True):
        key,i = stop['key'],stop['step']
        obs,pred = photos[key],predictions[key]
        material = sag.material(nodes[i],frame)
        require(before['key']==key and before['sha256']==obs['sha256'] and before['arms_mm']==arms
                and before['material']==material and np.allclose(pred['joints'],predictions[KEYS[0]]['joints'],
                rtol=0.,atol=1.e-6),'different exposure or cutter')
        row = sag.judge(config,key,obs,pred,log,frame,baseline,trace[i]['time_s'],nodes[i])
        require(row['angle']==before['angle'],'changed orientation test')
        comparison = dict(previous_ok=before['ok'],previous_issue=before['blade_issue'],
                          fixed_v_error_mm=abs(nominal-material['local_mm'][1]))
        if obs['blade']['issue'] is None:
            chart = obs['blade']['call']['observation']['chart']
            relative = np.array(chart['local_mm'])+[0.,.10,0.]-material['local_mm']
            comparison.update(chart=chart,local_error_mm=relative.tolist())
        rows.append(dict(row,step=i,command_um=stop['down_um'],arms_mm=arms,material=material,
                         comparison=comparison))
    report = sag.summarize(rows)
    require(readers.verify(ESTIMATES,pin)==dict(optical=light) and
            readers.verify(LIGHT,light)==plan==setup(plan['capture']),'changed final inputs')
    write(ESTIMATES/'scores.json',dict(rows=rows,support=support))
    write(ESTIMATES/'summary.json',dict(capture=plan['capture'],optical=light,lock=pin,**report,
          source=sha(trial.HOME/'estimates/summary.json'),scores=sha(ESTIMATES/'scores.json'),
          new_families=0,retrospective=True,online=False,qualification=False,closure_authority=False))
    print('summary',sha(ESTIMATES/'summary.json'),report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    if args.action=='prepare':
        require(args.pin==sha(SPEC),'wrong plan')
        prepare()
    else:
        with sag.layout():
            dict(observe=observe,project=project,score=score)[args.action](args.pin)
