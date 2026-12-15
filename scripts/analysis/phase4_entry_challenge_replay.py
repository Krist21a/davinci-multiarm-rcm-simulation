"""Compare fixed-edge angle and independent blade measurements on fresh closed exposures."""
import argparse
from pathlib import Path

import numpy as np

import phase4_entry_direction_replay as direction
from phase4_entry_direction_replay import entry,archive,correction,legacy,projection,reach,read,require,sha,write,seq
import run_phase4_entry_challenge as trial

OUT,SLOTS,KEYS = trial.OUT,trial.SLOTS,trial.KEYS
LIGHT,ESTIMATES = OUT/'optical',OUT/'estimates'
NORMAL = ('reference','translation','restored')
NEGATIVE = ('reverse_yaw','reverse_pitch','oblique_1','oblique_2')


def setup(pin):
    spec = trial.plan()
    require(sha(OUT/'finish.json')==pin,'missing capture')
    start,done = read(OUT/'start.json'),read(OUT/'finish.json')
    require(sha(OUT/'start.json')==done['start'] and start['protocol']==spec and start['keys']==KEYS
            and list(done['slots'])==start['slots']==SLOTS and sha(OUT/'registration.json')==spec['reference']
            and all(sha(entry.ROOT/k)==v for k,v in start['sources'].items()),'wrong test data')
    require(sha(entry.LIGHT/'start.json')==sha(trial.PARENT/'optical-recovery/start.json')
            and sha(trial.DIRECTION/'orientation/summary.json')==spec['direction']
            and read(trial.DIRECTION/'orientation/summary.json')['passed'],'prior study changed')
    for slot,pins in done['slots'].items():
        require(sha(OUT/slot/'run.json')==pins['run'] and sha(OUT/slot/'result.json')==pins['result'],
                'unbound slot')
    return dict(capture=pin,plan=sha(trial.SPEC),code=sha(Path(__file__)),
                anchors=sha(entry.LIGHT/'start.json'),keys=KEYS,slots=SLOTS)


def lock(folder,files):
    require(list(files)==SLOTS,'partial study')
    write(folder/'lock.json',dict(start=sha(folder/'start.json'),files=files))
    print(folder.name,sha(folder/'lock.json'),flush=True)


def verify(folder,pin):
    seal = read(folder/'lock.json')
    require(sha(folder/'lock.json')==pin and sha(folder/'start.json')==seal['start']
            and list(seal['files'])==SLOTS and all(sha(folder/(name+'.json'))==v
            and list(read(folder/(name+'.json')))==KEYS for name,v in seal['files'].items()),
            'changed or incomplete lock')
    return read(folder/'start.json')


def observe(pin):
    plan = setup(pin)
    LIGHT.mkdir(exist_ok=False)
    write(LIGHT/'start.json',plan)
    files,seen = {},set()
    with direction.sensor.channel(*archive.constants()) as edge, entry.history.camera.channel(
            *archive.constants()) as blade:
        for name in SLOTS:
            folder = OUT/name
            photos = read(folder/'run.json')['captures']
            results = {}
            for key in KEYS:
                image = photos[key]['sha256']
                require(image not in seen,'reused exposure')
                seen.add(image)
                arrays = seq.frame(folder,key,photos)
                digest = entry.pixel_digest(arrays)
                row = results[key] = dict(sha256=image,digest=digest)
                for channel,reader in [('edge',edge),('blade',blade)]:
                    rec = row[channel] = entry.expose(reader,arrays)
                    if rec['issue'] is None:
                        require(rec['call']['observation']['digest']==digest,'observation not bound')
            path = LIGHT/(name+'.json')
            write(path,results)
            files[name] = sha(path)
    lock(LIGHT,files)


def estimate(config,photo,q,rotation):
    edge,blade = photo['edge'],photo['blade']
    row = dict(sha256=photo['sha256'],joints=q.tolist(),issue=blade['issue'],edge_issue=edge['issue'])
    if not row['edge_issue']:
        try:
            row['estimate'] = direction.orient(config,q,edge['call'],rotation)
        except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
            row['edge_issue'] = str(exc)
    if not row['issue']:
        try:
            row['optical'] = correction.solve(*config,q,blade['call'],rotation)
        except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
            row['issue'] = str(exc)
    row['compatible'] = bool(row.get('estimate',{}).get('state')=='compatible'
                             and row['estimate']['ok'] and row.get('optical',{}).get('ok'))
    return row


def project(pin):
    plan = verify(LIGHT,pin)
    require(plan==setup(plan['capture']),'changed sensor')
    config = reach.constants()
    rotations = read(entry.LIGHT/'start.json')['rotations']
    probes = read(OUT/'registration.json')['probes']
    ESTIMATES.mkdir(exist_ok=False)
    write(ESTIMATES/'start.json',dict(optical=pin))
    files = {}
    for slot in SLOTS:
        data = {}
        folder = OUT/slot
        log = read(folder/'run.json')
        yaw = probes[slot]['yaw_deg']
        for key,photo in read(LIGHT/(slot+'.json')).items():
            q = reach.joint(folder,log,key,photo['sha256'])
            data[key] = estimate(config,photo,q,rotations[str(yaw)])
        path = ESTIMATES/(slot+'.json')
        write(path,data)
        files[slot] = sha(path)
    lock(ESTIMATES,files)


def expected(pose):
    if pose in NORMAL:
        return 'compatible'
    if pose in NEGATIVE:
        return 'misaligned'
    require(pose=='boundary','unregistered pose')
    return 'unknown'


def decision(pose,angle,measured,stage,compatible):
    label = expected(pose)
    # The boundary must be withheld even when the true angle happens to be below 0.20.
    if 'angle_deg' not in angle:
        return False
    angular = (angle['state']==label and angle['discrepancy_deg']<=.10 and angle['fk_mm']<=.010
               and angle['fk_deg']<=.20 and angle['solved_deg']<=.20 and angle['shift_mm']<.001
               and angle['solver_ok'] and angle['ms']<=200.)
    if label=='compatible':
        return bool(angular and angle['actual']==label and compatible and measured and stage['ok'])
    return bool(angular and not compatible and (pose=='boundary' or angle['actual']==label))


def assess(config,slot,frame,folder,log,images,predictions,seen):
    poses = trial.plan()['poses']
    initial = np.asarray(read(folder/'uncut.json'))
    reference = None
    rows = []
    for key,pose in zip(KEYS,poses,strict=True):
        photo,row = images[key],predictions[key]
        pin = photo['sha256']
        jaw,tcp,nodes,side = legacy.labels(folder,log,key,pin)
        require(pin==row['sha256'] and pin not in seen and jaw=='closed'
                and np.array_equal(side['edges'],initial) and np.array_equal(side['q'],row['joints'])
                and photo['digest']==entry.pixel_digest(legacy.sensor(folder/(key+'.npz'))),'unbound exposure')
        seen.add(pin)
        if reference is None:
            reference = side['tcp']
        actual = entry.physical(reference,side['tcp'],frame,poses[pose])
        angle = direction.assess(config,dict(row,issue=row['edge_issue']),photo['edge'],side['tcp'],frame)
        angle['solver_ok'] = bool(row.get('estimate',{}).get('ok') and projection.in_limits(
            np.asarray(row['estimate']['q']),config[1],config[2]['shaft_abs_max_deg']))
        blade = photo['blade']
        measurement = dict(correct=False)
        if not blade['issue']:
            axes = frame[:2]@np.asarray(log['captures'][key]['cam_R'])
            measurement = seq.prior.measure(slot,key,dict(result=blade['call']['observation'],ms=blade['ms']),
                                            tcp,nodes,axes,0)
        measured = bool(not row['issue'] and measurement['correct'] and blade['ms']<=200.
                        and max(measurement[k+'_mm'] for k in ('tip','target','vector'))<.05)
        stage = entry.assess(config,row,'optical',side,frame)
        ok = (actual['ok'] and 0.<=blade['ms']<=200. and
              decision(pose,angle,measured,stage,row['compatible']))
        rows.append(dict(slot=slot,key=key,pose=pose,sha256=pin,physical=actual,angle=angle,stage=stage,
                         blade_ms=blade['ms'],blade_issue=row['issue'],measurement=measurement,
                         measured=measured,compatible=row['compatible'],ok=ok))
    return rows


def summarize(rows):
    poses = trial.plan()['poses']
    require([(r['slot'],r['pose'],r['key']) for r in rows]==[
            (s,p,k) for s in SLOTS for k,p in zip(KEYS,poses,strict=True)]
            and len({r['sha256'] for r in rows})==32,'wrong entry coverage')
    counts = {}
    for pose in poses:
        items = [r for r in rows if r['pose']==pose]
        counts[pose] = dict(n=len(items),passed=sum(r['ok'] for r in items),expected=expected(pose),
                            matched=sum(r['angle']['state']==expected(pose) for r in items),
                            edge_missing=sum(r['angle']['issue'] is not None for r in items),
                            blade_missing=sum(r['blade_issue'] is not None for r in items),
                            measured=sum(r['measured'] for r in items),compatible=sum(r['compatible'] for r in items))
    unsafe = sum(r['compatible'] and (r['pose'] not in NORMAL or not r['measured']
                 or r['angle']['actual']!='compatible' or not r['stage']['ok']) for r in rows)
    return dict(poses=counts,total=len(rows),passed=all(x['ok'] for x in rows) and unsafe==0,
                unsafe=unsafe,good=sum(r['ok'] for r in rows),max_edge_ms=max(r['angle']['ms'] for r in rows),
                max_blade_ms=max(r['blade_ms'] for r in rows))


def score(pin):
    light = verify(ESTIMATES,pin)['optical']
    plan = verify(LIGHT,light)
    require(plan==setup(plan['capture']),'changed orientation test')
    config = reach.constants()
    done = read(OUT/'finish.json')
    rows,stats,seen = [],{},set()
    with trial.layout():
        for slot in SLOTS:
            folder = OUT/slot
            frame,stats[slot] = entry.support(folder,slot,done['slots'][slot])
            rows.extend(assess(config,slot,frame,folder,read(folder/'run.json'),read(LIGHT/(slot+'.json')),
                               read(ESTIMATES/(slot+'.json')),seen))
    report = summarize(rows)
    require(verify(ESTIMATES,pin)==dict(optical=light) and verify(LIGHT,light)==plan==setup(plan['capture']),
            'changed data on scoring')
    write(ESTIMATES/'scores.json',dict(rows=rows,support=stats))
    write(ESTIMATES/'summary.json',dict(capture=plan['capture'],optical=light,lock=pin,**report,
                                       scores=sha(ESTIMATES/'scores.json'),new_families=0,
                                       online=False,qualification=False,closure_authority=False))
    print('summary',sha(ESTIMATES/'summary.json'),report['passed'],report['good'],report['unsafe'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(observe=observe,project=project,score=score)[args.action](args.pin)
