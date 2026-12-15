"""First-exposure transfer audit with mutually isolated camera and joint phases."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_entry_range_replay as check
from phase4_entry_range_replay import sag,bent,entry,read,require,sha,write,readers
import run_phase4_sag_transfer as run
from run_phase4_sag_transfer import SLOT,OUT,SPEC,HOME

FOLDER = OUT/SLOT
LIGHT,ESTIMATES = OUT/'optical',OUT/'estimates'
KEYS = sag.KEYS


def setup(pin):
    original = sag.setup(pin)
    spec = read(SPEC)
    start = read(OUT/'start.json')
    seal = read(check.HOME/'summary.json')
    require(sha(SPEC)==run.PIN and original['plan']==run.PIN and spec['slot']==SLOT
            and spec['preload']==start['preload'] and sha(check.HOME/'summary.json')==spec['range']
            and seal['passed'] and seal['retrospective'] and not seal['online']
            and sha(check.CAL)==spec['depth']==seal['calibration']
            and read(OUT/'registration.json')['probes'][SLOT]['yaw_deg']==2.9
            and read(FOLDER/'run.json')['seed']==spec['seed'],'changed fixture')
    for module in (check,check.depth,bent,bent.sensor,sag.direction.sensor,readers):
        path = Path(module.__file__)
        require(sha(path)==start['sources'][path.relative_to(entry.ROOT).as_posix()],'changed observer')
    return dict(original,analysis=sha(Path(__file__)),range_fit=spec['depth'],prior=spec['range'])


@contextmanager
def layout():
    with run.layout(),patch.multiple(sag,OUT=OUT,SLOT=SLOT,FOLDER=FOLDER,LIGHT=LIGHT,
                                      ESTIMATES=ESTIMATES),sag.layout(),patch.object(readers,'setup',setup):
        yield


def observe(pin):
    require(check.calibration()==read(check.CAL),'cannot reproduce prior depth fit')
    # The two workers see only the pixels. No trajectory or station label goes through IPC.
    with patch.object(entry.history,'camera',bent.sensor):
        readers.observe(pin)


def project(pin):
    plan = readers.verify(LIGHT,pin)
    require(plan==setup(plan['capture']),'changed readings')
    images = read(LIGHT/(SLOT+'.json'))
    for photo in images.values():
        if not photo['blade']['issue']:
            require(photo['blade']['call']['observation']['uncut_hypothesis'] is True,'different observer')
    view = str(read(OUT/'registration.json')['probes'][SLOT]['yaw_deg'])
    station = read(check.CAL)['stations'][view]
    require(view=='2.9' and station['rotation']==read(entry.LIGHT/'start.json')['rotations'][view],
            'different optical calibration')
    ESTIMATES.mkdir(exist_ok=False)
    write(ESTIMATES/'start.json',dict(optical=pin))
    config = sag.reach.constants()
    positions = check.project_slot(FOLDER,images,KEYS,station,config)
    records = {}
    for key,position in positions.items():
        q = np.array(position['joints'])
        raw = readers.estimate(config,images[key],q,station['rotation'])
        records[key] = dict(raw=raw,assisted=position)
    require(readers.verify(LIGHT,pin)==setup(plan['capture']),'changed observations')
    path = ESTIMATES/(SLOT+'.json')
    write(path,records)
    readers.lock(ESTIMATES,{SLOT:sha(path)})


def raw_ok(row):
    optical = row['raw']
    return bool(row['original_compatible'] and row['angle']['ok'] and row['angle']['solver_ok']
                and row['angle']['state']=='compatible' and row['blade_ms']<=200.
                and optical['correct'] and max(optical[k+'_mm'] for k in ('tip','target','vector'))<.05
                and row['raw_stage']['ok'])


def summarize(rows):
    outcome = sag.summarize(rows)
    large = [r for r in rows if r['key'] in outcome['large']]
    return dict(outcome,raw_ok=sum(raw_ok(r) for r in rows),
                raw_false_compatible=sum(r['original_compatible'] and not raw_ok(r) for r in rows),
                large_ok=sum(r['ok'] for r in large))


def score(pin):
    optical = readers.verify(ESTIMATES,pin)['optical']
    plan = readers.verify(LIGHT,optical)
    require(plan==setup(plan['capture']),'changed inputs')
    frame,log,nodes,levels,stats = sag.mechanical()
    trace = read(FOLDER/'result.json')['tracking']
    initial = np.asarray(read(FOLDER/'uncut.json'))
    photos,records = [read(d/(SLOT+'.json')) for d in (LIGHT,ESTIMATES)]
    config = sag.reach.constants()
    rows = []
    station = read(check.CAL)['stations']['2.9']
    for stop,arms in zip(log['stops'],levels,strict=True):
        key,i = stop['key'],stop['step']
        photo,record = photos[key],records[key]
        raw,position = record['raw'],record['assisted']
        q = np.array(position['joints'])
        require(np.allclose(q,records[KEYS[0]]['assisted']['joints'],atol=1.e-6,rtol=0.) and
                raw==readers.estimate(config,photo,q,station['rotation']),'different cutter or original estimate')
        reference = sag.judge(config,key,photo,raw,log,frame,initial,trace[i]['time_s'],nodes[i])
        row = check.assess(config,FOLDER,log,key,photo,position,frame,initial)
        require(reference['stage']==row['raw_stage'] and reference['measurement']==row['raw']
                and reference['ok']==raw_ok(row),'changed baseline')
        if not photo['blade']['issue']:
            chart = photo['blade']['call']['observation']['chart']
            row['surface'] = {k:chart[k] for k in ('arc_mm','local_mm','min_samples','max_scatter_mm')}
        rows.append(dict(row,step=i,command_um=stop['down_um'],arms_mm=arms,material=sag.material(nodes[i],frame)))
    summary = summarize(rows)
    require(readers.verify(ESTIMATES,pin)==dict(optical=optical)
            and readers.verify(LIGHT,optical)==plan==setup(plan['capture']),'changed final inputs')
    write(ESTIMATES/'scores.json',dict(rows=rows,support=stats))
    write(ESTIMATES/'summary.json',dict(**summary,capture=plan['capture'],optical=optical,lock=pin,
          scores=sha(ESTIMATES/'scores.json'),calibration=plan['range_fit'],prior=plan['prior'],
          new_families=0,online=False,qualification=False,closure_authority=False))
    print('summary',sha(ESTIMATES/'summary.json'),summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    with layout():
        dict(observe=observe,project=project,score=score)[args.action](args.pin)
