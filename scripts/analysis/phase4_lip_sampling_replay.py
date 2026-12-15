"""Post-hoc spatial and temporal audit of the same 18 uncut shutters."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import phase4_sag_delay as delay
from phase4_sag_delay import transfer,check,sag,entry,readers,read,require,sha,write
from phase4_sag_transfer import bent,KEYS
import phase4_lip_sampling as sensor

ID = 'phase4_lip_sampling_v1'
ROOT = entry.ROOT
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = '3a9169595d58cd17e130075907ec45763567e4ef1bb522616da7eb87a3c95178'
HOME = ROOT/'validation/task'/ID
OUT = sag.trial.DATA/ID
LIGHT,ESTIMATES = OUT/'optical',OUT/'estimates'
SLOTS = (sag.SLOT,transfer.SLOT)
PRIORS = (bent.LIGHT,transfer.LIGHT)
FOLDERS = (sag.FOLDER,transfer.FOLDER)


@contextmanager
def layout(slot):
    require(slot in SLOTS,'wrong preparation')
    with (sag.layout() if slot==SLOTS[0] else transfer.layout()):
        require(sag.SLOT==slot and sag.FOLDER==FOLDERS[SLOTS.index(slot)],'mixed preparation')
        yield


def setup():
    spec = read(SPEC)
    prior = check.HOME/'summary.json'
    second = transfer.HOME/'estimates/summary.json'
    timing = delay.HOME/'summary.json'
    require(sha(SPEC)==PIN and spec['slots']==list(SLOTS) and spec['id']==ID
            and sha(prior)==spec['position'] and sha(second)==spec['other'] and not read(second)['passed']
            and sha(timing)==spec['timing'] and not read(timing)['passed']
            and sha(check.CAL)==spec['calibration'] and check.calibration()==read(check.CAL),
            'study or calibration drift')
    source = read(bent.HOME/'estimates/summary.json')
    with layout(SLOTS[0]):
        require(readers.verify(bent.LIGHT,source['optical'])==bent.setup(source['capture']),'first archive')
    other = read(second)
    with layout(SLOTS[1]):
        require(readers.verify(transfer.LIGHT,other['optical'])==transfer.setup(other['capture']),'second archive')
    files = [SPEC,Path(__file__),prior,second,timing,check.CAL,bent.sensor.CAL]
    files.extend(Path(m.__file__) for m in (sensor,bent.sensor,check.depth,check,delay,sag,entry,readers,transfer))
    return dict(protocol=spec,keys=KEYS,source=[source['optical'],other['optical']],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def seal(folder,files):
    require(list(files)==list(SLOTS),'missing slot')
    write(folder/'lock.json',dict(start=sha(folder/'start.json'),files=files))
    print(folder.name,sha(folder/'lock.json'),flush=True)


def verify(folder,pin):
    data = read(folder/'lock.json')
    require(sha(folder/'lock.json')==pin and sha(folder/'start.json')==data['start']
            and list(data['files'])==list(SLOTS) and all(sha(folder/(k+'.json'))==v
            and list(read(folder/(k+'.json')))==KEYS for k,v in data['files'].items()),'invalid seal')
    return read(folder/'start.json')


def observe(pin):
    require(pin==PIN and not OUT.exists(),'wrong plan or reused archive')
    plan = setup()
    LIGHT.mkdir(parents=True,exist_ok=False)
    write(LIGHT/'start.json',plan)
    files,seen = {},set()
    with sensor.channel(*entry.archive.constants()) as worker:
        for slot,folder,old in zip(SLOTS,FOLDERS,PRIORS,strict=True):
            photos = read(old/(slot+'.json'))
            records = {}
            for key in KEYS:
                prior = photos[key]
                inputs = sag.seq.frame(folder,key,photos)
                digest = entry.pixel_digest(inputs)
                edge = prior['edge']
                require(edge['issue'] is None and digest==prior['digest']==edge['call']['observation']['digest']
                        and digest not in seen,'wrong optical reference')
                seen.add(digest)
                rec = entry.expose(worker,inputs)
                if not rec['issue']:
                    obs = rec['call']['observation']
                    require(obs['digest']==digest and obs['uncut_hypothesis']
                            and len(obs['chart']['levels_px'])==19,'unsupported exposure')
                records[key] = dict(sha256=prior['sha256'],digest=digest,edge=edge,blade=rec)
            path = LIGHT/(slot+'.json')
            write(path,records)
            files[slot] = sha(path)
    seal(LIGHT,files)


def station(folder):
    view = str(read(folder.parent/'registration.json')['probes'][folder.name]['yaw_deg'])
    return read(check.CAL)['stations'][view]


def project(pin):
    require(verify(LIGHT,pin)==setup(),'changed camera evidence')
    ESTIMATES.mkdir(exist_ok=False)
    write(ESTIMATES/'start.json',dict(optical=pin))
    config = sag.reach.constants()
    files = {}
    for slot,folder in zip(SLOTS,FOLDERS,strict=True):
        images = read(LIGHT/(slot+'.json'))
        records = check.project_slot(folder,images,KEYS,station(folder),config)
        path = ESTIMATES/(slot+'.json')
        write(path,records)
        files[slot] = sha(path)
    seal(ESTIMATES,files)


def assess(slot):
    with layout(slot):
        folder = sag.FOLDER
        frame,log,nodes,arms,stats = sag.mechanical()
        trace = read(folder/'result.json')['tracking']
        initial = np.asarray(read(folder/'uncut.json'))
        config = sag.reach.constants()
        images,estimates = [read(d/(slot+'.json')) for d in (LIGHT,ESTIMATES)]
        rows = []
        for stop,positions in zip(log['stops'],arms,strict=True):
            key,i = stop['key'],stop['step']
            photo,pred = images[key],estimates[key]
            raw = readers.estimate(config,photo,np.asarray(pred['joints']),station(folder)['rotation'])
            original = sag.judge(config,key,photo,raw,log,frame,initial,trace[i]['time_s'],nodes[i])
            row = check.assess(config,folder,log,key,photo,pred,frame,initial)
            require(row['raw']==original['measurement'] and transfer.raw_ok(row)==original['ok'],
                    'different measurement')
            if not photo['blade']['issue']:
                row['chart'] = photo['blade']['call']['observation']['chart']
            rows.append(dict(row,step=i,command_um=stop['down_um'],arms_mm=positions,
                             material=sag.material(nodes[i],frame)))
        time = delay.sample(rows[-1],estimates[KEYS[-1]],slot)
        return dict(rows=rows,support=stats,timing=time)


def summarize(data):
    require(list(data)==list(SLOTS) and len({r['sha256'] for g in data.values() for r in g['rows']})==18,
            'incomplete or reused photographs')
    groups = {}
    for slot,group in data.items():
        require(all(r['slot']==slot for r in group['rows']) and group['timing']['sha256']==group['rows'][-1]['sha256'],
                'wrong preparation')
        groups[slot] = transfer.summarize(group['rows'])
    spatial = all(g['passed'] for g in groups.values())
    temporal = all(group['timing']['passed'] for group in data.values())
    return dict(groups=groups,ok=sum(g['ok'] for g in groups.values()),spatial=spatial,temporal=temporal,
                passed=spatial and temporal,incorrect=sum(g['false_compatible'] for g in groups.values()))


def score(pin):
    optical = verify(ESTIMATES,pin)['optical']
    require(verify(LIGHT,optical)==setup(),'changed sources')
    data = {slot:assess(slot) for slot in SLOTS}
    result = summarize(data)
    require(verify(ESTIMATES,pin)==dict(optical=optical) and verify(LIGHT,optical)==setup(),'changed outputs')
    write(ESTIMATES/'scores.json',data)
    write(ESTIMATES/'summary.json',dict(**result,plan=PIN,optical=optical,lock=pin,
          scores=sha(ESTIMATES/'scores.json'),new_families=0,retrospective=True,online=False,
          qualification=False,closure_authority=False))
    print('summary',sha(ESTIMATES/'summary.json'),{k:v for k,v in result.items() if k!='groups'},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(observe=observe,project=project,score=score)[args.action](args.pin)
