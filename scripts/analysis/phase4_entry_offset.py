"""First-exposure, encoder and independent structural checks for the uncut entry fixture."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_entry_rotation as correction
import phase4_return_replay as reference
from phase4_return_replay import ROOT,archive,history,legacy,projection,read,reach,require,seq,sha,write
import run_phase4_entry_offset as fixture

OUT, SLOTS, KEYS = fixture.OUT,fixture.SLOTS,fixture.KEYS
LIGHT, JOINTS = OUT/'optical-recovery', OUT/'reach'
RECOVERY = ROOT/'config/learn/phase4_entry_offset_recovery_v1.json'
ANGLES = ROOT/'config/task/phase4_work_capture_v2.json'
ARMS = ('psm1','psm3')


def calibration():
    """Use the yaw setting as a calibration selector. Never use a recorded camera pose."""
    spec = read(fixture.SPEC)
    prior = read(reference.HOME/'reach/summary.json')
    require(sha(reference.HOME/'reach/summary.json')==spec['prior_score'] and prior['passed']
            and prior['optical']==spec['prior_optical']==sha(reference.LIGHT/'lock.json')
            and prior['lock']==sha(reference.JOINTS/'lock.json'),'changed calibration source')
    lights,joints = [read(d/'lock.json')['files'] for d in (reference.LIGHT,reference.JOINTS)]
    model = reach.constants()[0]
    pairs = {'2.9':[],'3.1':[]}
    seen = set()
    for slot,yaw in zip(SLOTS,read(ANGLES)['yaw_deg'],strict=True):
        a,b = [d/(slot+'.json') for d in (reference.LIGHT,reference.JOINTS)]
        require(sha(a)==lights[slot] and sha(b)==joints[slot],'unbound reference')
        calls,encoders = read(a),read(b)
        for key in reference.NEW:
            rec = calls[key]
            call = rec['call']
            old = encoders[key]
            require(rec['issue'] is None and call['matched_return'] and old['sha256']==rec['sha256']
                    and rec['sha256'] not in seen and rec['ms']<=200.,'unbound aligned anchor')
            seen.add(rec['sha256'])
            projection.visible(call)
            world = projection.aligned_basis(model,model.pose(projection.array(old['joints'],(6,))))
            pairs[str(yaw)].append((world,call['observation']['chart']['axes']))
    return {k:correction.fit_rotation(group).tolist() for k,group in pairs.items()}


def setup(pin):
    require(sha(OUT/'finish.json')==pin,'incorrect capture')
    repair = read(RECOVERY)
    initial = OUT/'optical/start.json'
    require(pin==repair['capture'] and repair['unavailable']==['view_0']
            and list(initial.parent.iterdir())==[initial] and sha(initial)==repair['original_start']
            and read(initial)['capture']==pin,'unverified interruption')
    old = read(initial)
    script = Path(__file__).relative_to(ROOT).as_posix()
    require(old['sources'][script]==repair['original_analysis'] and all(
            sha(ROOT/k)==v for k,v in old['sources'].items() if k!=script),'different observer')
    done,start = read(OUT/'finish.json'),read(OUT/'start.json')
    require(done['start']==sha(OUT/'start.json') and list(done['slots'])==start['slots']==SLOTS
            and start['keys']==KEYS and start['protocol']==read(fixture.SPEC)
            and sha(OUT/'registration.json')==start['protocol']['reference']
            and all(sha(ROOT/k)==v for k,v in start['sources'].items()),'changed fixture')
    # Check file identities only. The pose, nodes, grip and edges remain sealed.
    for name,item in done['slots'].items():
        require(sha(OUT/name/'run.json')==item['run'] and sha(OUT/name/'result.json')==item['result'],
                'different acquisition')
    files = [Path(__file__),Path(correction.__file__),Path(projection.__file__),Path(reach.__file__),
             Path(reference.__file__),Path(seq.__file__),Path(seq.optics.packet.__file__),
             Path(history.camera.__file__),Path(history.camera.original.__file__),Path(legacy.__file__),
             Path(seq.prior.__file__),Path(projection.tool_pose.__file__),reach.CAL,reach.DESIGN,ANGLES,
             reach.ARMS/'roles.json',reach.ARMS/'420179.json',reach.ARMS/'rcm_config.json']
    policy = fixture.parent.joint.pilot.parent.policy
    files.extend(Path(p.__file__) for p in (*history.camera.DATUM,policy,policy.geometry,
                 history.camera.original.work,history.camera.original.closed,archive))
    probes = read(OUT/'registration.json')['probes']
    require([probes[s]['yaw_deg'] for s in SLOTS]==read(ANGLES)['yaw_deg'],'different camera calibration')
    require(old['rotations']==calibration() and old['yaw']==read(ANGLES)['yaw_deg'],'calibration drift')
    return dict(capture=pin,protocol=sha(fixture.SPEC),sources={p.relative_to(ROOT).as_posix():sha(p)
                for p in files+[RECOVERY]},rotations=old['rotations'],yaw=old['yaw'],interruption=repair)


def seal(folder,files):
    require(list(files)==SLOTS,'partial output')
    write(folder/'lock.json',dict(start=sha(folder/'start.json'),files=files))
    return sha(folder/'lock.json')


def verify(folder,pin):
    require(sha(folder/'lock.json')==pin,'unexpected evidence lock')
    lock = read(folder/'lock.json')
    require(sha(folder/'start.json')==lock['start'] and list(lock['files'])==SLOTS
            and all(sha(folder/(s+'.json'))==h and list(read(folder/(s+'.json')))==KEYS
                    for s,h in lock['files'].items()),'changed or incomplete evidence')
    return read(folder/'start.json')


def expose(reader,inputs):
    reader.reset()
    start = perf_counter_ns()
    raw = reader.read(seq.optics.packet.packet('work',inputs))
    ms = (perf_counter_ns()-start)*1.e-6
    if raw['late'] or ms>200.:
        return dict(issue='late',ms=ms)
    if not raw['result']['bound']:
        return dict(issue='refused',ms=ms)
    call = dict(observation=raw['result'],reader_ms=raw['ms'],ms=ms,bound=True,late=False,agreement=False)
    return dict(issue=None,ms=ms,call=call)


def pixel_digest(inputs):
    # The packet packs inverted simulator rows before IPC. Hash the same logical pixels.
    return seq.optics.work.bridge.optics.fingerprint(tuple(np.ascontiguousarray(v) for v in inputs))


def first_read(plan,reader,folder,slot,key,log):
    if slot in plan['interruption']['unavailable']:
        return dict(issue='interrupted_slot',ms=None)
    inputs = seq.frame(folder,key,log)
    rec = expose(reader,inputs)
    if rec['issue'] is None:
        require(rec['call']['observation']['digest']==pixel_digest(inputs),'incorrect pixel digest')
    return rec


def predict(pin):
    plan = setup(pin)
    LIGHT.mkdir(exist_ok=False)
    write(LIGHT/'start.json',plan)
    files,seen = {},set()
    with history.camera.channel(*archive.constants()) as reader:
        for slot in SLOTS:
            folder = OUT/slot
            log = read(folder/'run.json')['captures']
            records = {}
            for key in KEYS:
                image = log[key]['sha256']
                require(image not in seen,'duplicate entry image')
                seen.add(image)
                rec = first_read(plan,reader,folder,slot,key,log)
                records[key] = dict(rec,sha256=image)
            file = LIGHT/(slot+'.json')
            write(file,records)
            files[slot] = sha(file)
    print('optical',seal(LIGHT,files),flush=True)


def project(pin):
    plan = verify(LIGHT,pin)
    require(plan==setup(plan['capture']),'changed calibration')
    JOINTS.mkdir(exist_ok=False)
    write(JOINTS/'start.json',dict(optical=pin))
    files = {}
    config = reach.constants()
    for slot,yaw in zip(SLOTS,plan['yaw'],strict=True):
        folder = OUT/slot
        log = read(folder/'run.json')
        records = {}
        for key,rec in read(LIGHT/(slot+'.json')).items():
            q = reach.joint(folder,log,key,rec['sha256'])
            row = records[key] = dict(sha256=rec['sha256'],joints=q.tolist(),issue=rec['issue'])
            if rec['issue']:
                continue
            call = rec['call']
            try:
                measurement = projection.visible(call)
                require(measurement[:2]==(0,False),'not uncut entry')
            except (ValueError,KeyError,TypeError) as exc:
                row['issue'] = str(exc)
                continue
            for key2,fn in [('aligned',lambda:projection.project(*config,q,measurement)),
                            ('optical',lambda:correction.solve(*config,q,call,plan['rotations'][str(yaw)]))]:
                try:
                    row[key2] = fn()
                except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
                    row[key2] = dict(ok=False,issue=str(exc))
        path = JOINTS/(slot+'.json')
        write(path,records)
        files[slot] = sha(path)
    print('reach',seal(JOINTS,files),flush=True)


def physical(entry,actual,frame,setting):
    du,rotation = fixture.perturb(*frame[:2],setting)
    position = float(1000.*np.linalg.norm(actual[:,3]-entry[:,3]-du))
    angular = reach.rotation_error(actual[:,:3],rotation@entry[:,:3])
    return dict(position_mm=position,orientation_deg=angular,ok=position<=.02 and angular<=.05)


def assess(config,row,method,side,frame):
    model,limits,plan = config
    if method not in row or 'issue' in row[method]:
        return dict(ok=False,issue=row.get(method,{}).get('issue') or row['issue'])
    estimate = row[method]
    q = projection.array(estimate['q'],(6,))
    origin = model.pose(side['q'])
    pose = model.pose(q)
    goal = projection.aligned_basis(model,pose)
    change = 1000.*(pose[:,3]-origin[:,3])
    if method=='aligned':
        request = np.asarray(estimate['delta_mm'])@projection.aligned_basis(model,origin)
    else:
        request = np.asarray(estimate['request_mm'])
    error = float(np.linalg.norm(change-request))
    nodes = side['nodes']
    aim = 500.*(nodes[2,11]+nodes[3,12])-3.10*frame[1]
    miss = float(np.linalg.norm(1000.*pose[:,3]-aim))
    angle = max(reach.angle(a,b) for a,b in zip(frame,goal,strict=True))
    ok = (estimate['ok'] and projection.in_limits(q,limits,plan['shaft_abs_max_deg'])
          and error<.001 and angle<=.20 and change@frame[1]>0. and miss<.05)
    return dict(ok=bool(ok),error_mm=miss,angle_deg=angle,ik_mm=error,converged=estimate['ok'])


def verify_support(result,nodes,frame):
    policy = fixture.parent.joint.pilot.parent.policy
    track,monitor = result['tracking'],result['monitor']
    require(len(track)==len(monitor)==len(nodes)>128 and all(
            i['phase']=='preload' for i in track[:128]),'incomplete support history')
    stats = dict(steps=len(track))
    minimum_deep = {k:[] for k in ARMS}
    for i,(row,sample,xyz) in enumerate(zip(track,monitor,nodes,strict=True)):
        require(sample['time_s']==row['time_s'] and (i==0 or sample['time_s']>track[i-1]['time_s'])
                and not sample['closures'] and not row['closures'],'unsynchronized grip')
        contacts = sample['contacts']
        found = policy.supports(xyz,contacts,*frame[:2],result['effective_grip']['layer_m'])
        for arm in ARMS:
            require(sorted(x['node'] for x in contacts[arm])==sorted(row[arm]['ids'])
                    and len(found[arm])>=2,'unmatched or shallow contact')
            minimum_deep[arm].append(len(found[arm]))
    for arm in ARMS:
        common = set.intersection(*(set(x[arm]['ids']) for x in track))
        minimum = min(x[arm]['deepest_mm'] for x in track)
        require(len(common)>=3 and minimum>=2.5,'grasp lost')
        stats[arm] = dict(retained=len(common),deepest_mm=minimum,min_deep_nodes=min(minimum_deep[arm]))
    return stats


def support(folder,slot,registered):
    require(fixture.verify_slot(folder,slot)==registered,'unbound physical record')
    result = read(folder/'result.json')
    plain = result['plain']
    prior = read(fixture.original.VIEWS/slot/'result.json')
    require(plain['removed']==['psm2_TipMarker'] and plain['axis_spheres']==0
            and plain==prior['plain'] and result['preload_sha256']==prior['preload_sha256']
            and result['controller_sha256']==prior['controller_sha256'],'changed appearance or loading')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        frame = projection.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
        require(len(nodes)==len(tcp) and fixture.parent.joint.digest(nodes,tcp,*frame[:2],128)==registered['preload'],
                'unmatched support history')
    require(all(
            {k for k in row['audit']}==set(ARMS) and row['closures']==0
            for k,row in result['checkpoints'].items() if k.startswith('entry_') or k=='ready'),
            'unexpected actuation')
    return frame,verify_support(result,nodes,frame)


def audit_slot(slot,config,registered,seen):
    folder = OUT/slot
    frame,stats = support(folder,slot,registered)
    log = read(folder/'run.json')
    observations = read(LIGHT/(slot+'.json'))
    estimates = read(JOINTS/(slot+'.json'))
    original = np.asarray(read(folder/'uncut.json'))
    reference_pose = None
    rows = []
    for key,pose in zip(KEYS,fixture.POSES,strict=True):
        rec,pred = observations[key],estimates[key]
        pin = rec['sha256']
        require(pin==pred['sha256'] and pin not in seen,'substituted image')
        seen.add(pin)
        jaw,tcp,nodes,side = legacy.labels(folder,log,key,pin)
        require(jaw=='closed' and np.array_equal(side['q'],pred['joints'])
                and np.array_equal(side['edges'],original),'changed state')
        if reference_pose is None:
            reference_pose = side['tcp']
        actual = physical(reference_pose,side['tcp'],frame,fixture.POSES[pose])
        fk = config[0].pose(side['q'])
        delta = float(np.linalg.norm(1000.*(fk[:,3]-side['tcp'][:,3])))
        angle = reach.rotation_error(fk[:,:3],side['tcp'][:,:3])
        observed = dict(correct=False)
        if rec['issue'] is None:
            call = rec['call']
            obs = call['observation']
            require(obs['digest']==pixel_digest(legacy.sensor(folder/(key+'.npz')))
                    and call['bound'] and not call['late'] and 0.<=call['reader_ms']<=call['ms']==rec['ms']<=200.,
                    'unverified optical call')
            axes = frame[:2]@np.asarray(log['captures'][key]['cam_R'])
            observed = seq.prior.measure(slot,key,dict(result=obs,ms=rec['ms']),tcp,nodes,axes,0)
        usable = bool(pred['issue'] is None and observed['correct'] and
                      max(observed[k+'_mm'] for k in ('tip','target','vector'))<.05)
        valid = bool(actual['ok'] and delta<=.010 and angle<=.20 and usable)
        methods = {k:assess(config,pred,k,side,frame) for k in ('aligned','optical')}
        rows.append(dict(slot=slot,pose=pose,key=key,sha256=pin,actual=actual,
                         fk_mm=delta,fk_deg=angle,measurement=observed,ms=rec['ms'],issue=pred['issue'],
                         usable=usable,valid=valid,**methods,ok=valid and methods['optical']['ok']))
    return rows,stats


def summarize(rows):
    require([(r['slot'],r['pose'],r['key']) for r in rows]==
            [(s,p,k) for s in SLOTS for k,p in zip(KEYS,fixture.POSES,strict=True)]
            and len({r['sha256'] for r in rows})==56,'incomplete entry series')
    def group(items):
        return dict(n=len(items),physical=sum(x['actual']['ok'] for x in items),
                    unavailable=sum(x['issue']=='interrupted_slot' for x in items),
                    read=sum(x['issue'] is None for x in items),usable=sum(x['usable'] for x in items),
                    aligned=sum(x['valid'] and x['aligned']['ok'] for x in items),
                    optical=sum(x['valid'] and x['optical']['ok'] for x in items),
                    worst_ms=max((x['ms'] for x in items if x['ms'] is not None),default=None),
                    maximum_mm=max((x['optical']['error_mm'] for x in items
                                    if 'error_mm' in x['optical']),default=None),
                    maximum_deg=max((x['optical']['angle_deg'] for x in items
                                     if 'angle_deg' in x['optical']),default=None))
    all_cases = group(rows)
    return dict(passed=all_cases['optical']==56,all=all_cases,
                poses={k:group([r for r in rows if r['pose']==k]) for k in fixture.POSES})


def score(pin):
    light = verify(JOINTS,pin)['optical']
    plan = verify(LIGHT,light)
    require(plan==setup(plan['capture']),'changed method')
    done = read(OUT/'finish.json')
    config = reach.constants()
    rows,stats,seen = [],{},set()
    for slot in SLOTS:
        group,stats[slot] = audit_slot(slot,config,done['slots'][slot],seen)
        rows.extend(group)
    report = summarize(rows)
    require(verify(JOINTS,pin)==dict(optical=light) and plan==verify(LIGHT,light)
            and plan==setup(plan['capture']),'post-score drift')
    write(JOINTS/'scores.json',dict(rows=rows,support=stats))
    write(JOINTS/'summary.json',dict(capture=plan['capture'],optical=light,lock=pin,
                                    scores=sha(JOINTS/'scores.json'),**report,new_families=0,
                                    qualification=False,online=False,closure_authority=False))
    print('summary',sha(JOINTS/'summary.json'),report['all'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(predict=predict,project=project,score=score)[args.action](args.pin)
