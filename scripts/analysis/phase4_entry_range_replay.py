"""Audit an optical bearing and a synchronous axial range on two closed, uncut archives."""
import argparse
from pathlib import Path

import numpy as np

import phase4_bent_entry_replay as bent
from phase4_bent_entry_replay import sag,entry,projection,trial,read,require,sha,write,readers,legacy,seq,ROOT
import phase4_entry_range as depth

ID = 'phase4_entry_range_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'ba22339038849d04d60d8c23914e169d945dcb6604a4488a5096067efc841e70'
HOME = ROOT/'validation/task'/ID
OUT = trial.DATA/ID
CAL = HOME/'calibration.json'
REF = entry.reference
PARENTS = {'bend':bent.HOME,'challenge':trial.challenge.HOME}
GROUPS = {'bend':(sag.OUT,bent.LIGHT,[sag.SLOT],sag.KEYS),
          'challenge':(readers.OUT,readers.LIGHT,readers.SLOTS,readers.KEYS)}


def protocol():
    require(sha(SPEC)==PIN and read(SPEC)['id']==ID,'unregistered test')
    return read(SPEC)


def calibration():
    plan = protocol()
    params = read(REF.HOME/'reach/summary.json')
    require(sha(REF.HOME/'reach/summary.json')==plan['anchors'] and params['passed']
            and sha(entry.LIGHT/'start.json')==plan['orientations'],'unbound prior')
    REF.verify(REF.LIGHT,params['optical'])
    REF.verify(REF.JOINTS,params['lock'])
    rotations = entry.calibration()
    require(rotations==read(entry.LIGHT/'start.json')['rotations'],'changed rotation')
    config = sag.reach.constants()
    groups,seen = {k:[] for k in rotations},set()
    for slot,yaw in zip(entry.SLOTS,read(entry.ANGLES)['yaw_deg'],strict=True):
        view = str(yaw)
        images,encoders = [read(d/(slot+'.json')) for d in (REF.LIGHT,REF.JOINTS)]
        part = []
        for key in REF.NEW:
            call,row = images[key]['call'],encoders[key]
            projection.visible(call)
            require(row['sha256']==images[key]['sha256'] and row['sha256'] not in seen
                    and call['matched_return'] and not images[key]['issue'],'reused or invalid reference')
            seen.add(row['sha256'])
            part.append(1000.*call['observation']['tip_m'][2]-
                        depth.projected(config,row['joints'],rotations[view]))
        groups[view].append(part)
    require(len(seen)==32 and set(groups)=={'2.9','3.1'},'missing reference')
    return dict(plan=PIN,source=plan['anchors'],optical=params['optical'],joints=params['lock'],
                stations={v:dict(rotation=rotations[v],**depth.offsets(data)) for v,data in groups.items()})


def setup():
    plan = protocol()
    require(calibration()==read(CAL),'calibration drift')
    locks = {}
    for name,home in PARENTS.items():
        source = home/'estimates/summary.json'
        require(sha(source)==plan[name] and not read(source)['online'],'different study')
        result = read(source)
        raw,optical,_,_ = GROUPS[name]
        require(sha(raw/'finish.json')==result['capture'],'changed acquisition')
        if name=='bend':
            with sag.layout():
                require(readers.verify(optical,result['optical'])==bent.setup(result['capture']),
                        'changed curved record')
        else:
            require(readers.verify(optical,result['optical'])==readers.setup(result['capture']),
                    'changed pose record')
        locks[name] = result['optical']
    files = [SPEC,CAL,Path(__file__),Path(depth.__file__),Path(bent.__file__),Path(sag.__file__),
             Path(readers.__file__),Path(sag.direction.__file__),Path(entry.__file__),
             Path(depth.rotation.__file__),Path(projection.__file__),Path(sag.reach.__file__),
             Path(projection.tool_pose.__file__),sag.reach.CAL,sag.reach.DESIGN,entry.ANGLES]
    return dict(protocol=plan,sources={x.relative_to(ROOT).as_posix():sha(x) for x in files},optical=locks)


def project_slot(folder,images,keys,station,config):
    log = read(folder/'run.json')
    result = {}
    require(list(images)==keys,'partial images')
    for key,image in images.items():
        q = sag.reach.joint(folder,log,key,image['sha256'])
        old = readers.estimate(config,image,q,station['rotation'])
        result[key] = depth.estimate(config,image,q,station,old)
    return result


def project(pin):
    require(pin==sha(CAL) and not OUT.exists(),'changed fit or repeated calculation')
    start = setup()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',start)
    files,seen = {},set()
    config = sag.reach.constants()
    for name,(raw,light,slots,keys) in GROUPS.items():
        probes = read(raw/'registration.json')['probes']
        for slot in slots:
            station = read(CAL)['stations'][str(probes[slot]['yaw_deg'])]
            images = read(light/(slot+'.json'))
            rows = project_slot(raw/slot,images,keys,station,config)
            for record in rows.values():
                require(record['sha256'] not in seen,'duplicate image')
                seen.add(record['sha256'])
            path = OUT/(name+'_'+slot+'.json')
            write(path,rows)
            files[path.name] = sha(path)
    require(len(seen)==41 and start==setup(),'incomplete or changed input')
    write(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==setup(),'changed inputs')
    actual = {}
    for name,(_,_,slots,keys) in GROUPS.items():
        for slot in slots:
            path = OUT/(name+'_'+slot+'.json')
            require(list(read(path))==keys,'incomplete group')
            actual[path.name] = sha(path)
    require(actual==lock['files'],'changed predictions')


def assess(config,folder,log,key,photo,row,frame,initial,normal=True):
    pin = photo['sha256']
    jaw,tcp,xyz,side = legacy.labels(folder,log,key,pin)
    require(pin==row['sha256'] and jaw=='closed' and np.array_equal(row['joints'],side['q'])
            and np.array_equal(initial,side['edges']) and
            photo['digest']==entry.pixel_digest(legacy.sensor(folder/(key+'.npz'))),'mixed reference')
    station = read(CAL)['stations'][str(read(folder.parent/'registration.json')['probes'][folder.name]['yaw_deg'])]
    raw = readers.estimate(config,photo,side['q'],station['rotation'])
    require(row==depth.estimate(config,photo,side['q'],station,raw),'not reproducible')
    angle = sag.direction.assess(config,dict(raw,issue=raw['edge_issue']),photo['edge'],side['tcp'],frame)
    angle['solver_ok'] = bool(raw.get('estimate',{}).get('ok') and projection.in_limits(
        np.asarray(raw['estimate']['q']),config[1],config[2]['shaft_abs_max_deg']))
    blade = photo['blade']
    def measure(call):
        axes = frame[:2]@np.asarray(log['captures'][key]['cam_R'])
        return seq.prior.measure(folder.name,key,dict(result=call['observation'],ms=blade['ms']),tcp,xyz,axes,0)
    original = measure(blade['call']) if not blade['issue'] else dict(correct=False)
    combined = dict(correct=False)
    if 'depth_mm' in row:
        combined = measure(depth.reproject(blade['call'],row['depth_mm']))
        require(original['target_mm']==combined['target_mm'],'target changed')
    stage = entry.assess(config,row,'optical',side,frame)
    old = entry.assess(config,raw,'optical',side,frame)
    good = (row['compatible'] and raw['compatible'] and angle['ok'] and angle['solver_ok']
            and angle['state']=='compatible' and blade['ms']<=200. and original['correct']
            and combined['correct'] and original['tip_mm']<.05
            and max(combined[k+'_mm'] for k in ('tip','target','vector'))<.05 and stage['ok'])
    return dict(slot=folder.name,key=key,sha256=pin,angle=angle,raw=original,raw_stage=old,stage=stage,
                assisted=combined,shift_mm=row.get('shift_mm'),issue=row['issue'],blade_ms=blade['ms'],
                original_compatible=raw['compatible'],compatible=row['compatible'],expected=normal,
                ok=bool(good if normal else not row['compatible']))


def summarize(rows):
    expected = [(name,s,k) for name,(_,_,slots,keys) in GROUPS.items() for s in slots for k in keys]
    require([(r['study'],r['slot'],r['key']) for r in rows]==expected and len(expected)==41
            and len({r['sha256'] for r in rows})==41,'incomplete comparison')
    positive = [r for r in rows if r['expected']]
    negative = [r for r in rows if not r['expected']]
    require(len(positive)==21 and len(negative)==20,'wrong denominator')
    accepted = sum(r['compatible'] for r in positive)
    incorrect = sum(r['compatible'] and (not r['expected'] or not r['ok']) for r in rows)
    held = sum(not r['compatible'] for r in negative)
    good = sum(r['ok'] for r in rows)
    passed = good==41 and accepted==21 and held==20 and not incorrect
    return dict(n=len(rows),normal=accepted,held=held,incorrect=incorrect,correct=good,
                bend_ok=sum(r['ok'] for r in rows if r['study']=='bend'),
                passed=passed,status='PASS' if passed else 'FAIL')


def score(pin):
    verify(pin)
    config = sag.reach.constants()
    rows = []
    for name,(root,light,slots,keys) in GROUPS.items():
        home = PARENTS[name]/'estimates'
        require(sha(home/'scores.json')==read(home/'summary.json')['scores'],'changed prior scores')
        previous = read(home/'scores.json')
        original = {(r.get('slot',sag.SLOT),r['key']):r for r in previous['rows']}
        for slot in slots:
            folder = root/slot
            log = read(folder/'run.json')
            initial = np.asarray(read(folder/'uncut.json'))
            if name=='bend':
                frame,_,nodes,_,stats = sag.mechanical()
                require(stats==previous['support'],'changed excursion')
            else:
                with trial.challenge.layout():
                    frame,stats = entry.support(folder,slot,read(root/'finish.json')['slots'][slot])
                require(stats==previous['support'][slot],'changed grip')
            photos = read(light/(slot+'.json'))
            predictions = read(OUT/(name+'_'+slot+'.json'))
            for i,key in enumerate(keys):
                before = original[slot,key]
                normal = name=='bend' or before['pose'] in readers.NORMAL
                row = assess(config,folder,log,key,photos[key],predictions[key],frame,initial,normal)
                require(row['raw']==before['measurement'] and row['sha256']==before['sha256']
                        and row['raw_stage']==before['stage'] and row['original_compatible']==before['compatible'],
                        'changed original')
                if name=='challenge':
                    pose = list(trial.challenge.plan()['poses'])[i]
                    require(before['pose']==pose and before['physical']['ok'],'wrong pose')
                    row['ok'] &= readers.decision(pose,row['angle'],row['ok'],row['stage'],row['compatible'])
                    row['pose'] = pose
                else:
                    require(before['material']==sag.material(nodes[log['stops'][i]['step']],frame),'changed deflection')
                    row['sag_mm'] = before['material']['target_mm']
                rows.append(dict(row,study=name))
    report = summarize(rows)
    verify(pin)
    write(OUT/'scores.json',dict(rows=rows))
    write(OUT/'summary.json',dict(**report,plan=PIN,calibration=sha(CAL),lock=pin,
          scores=sha(OUT/'scores.json'),retrospective=True,new_families=0,
          online=False,qualification=False,closure_authority=False))
    print('summary',sha(OUT/'summary.json'),report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    if args.action=='prepare':
        require(args.pin==PIN and not HOME.exists(),'wrong plan or existing fit')
        data = calibration()
        HOME.mkdir(exist_ok=False)
        write(CAL,data)
        print('calibration',sha(CAL))
    else:
        dict(project=project,score=score)[args.action](args.pin)
