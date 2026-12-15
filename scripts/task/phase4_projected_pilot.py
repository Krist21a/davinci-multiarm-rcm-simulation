"""Independent unprinted-sheet preflight. No motion from image estimates."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_medial_qualification as earlier
from phase4_medial_qualification import ROOT,read,sha,check,pilot,study,BANDS
import phase4_projected_channel as optical

ID = 'phase4_projected_pilot_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PLAN = HOME/'schedule.json'
ARMS = pilot.ARMS
CAPTURE = pilot.CAPTURE
CAMERA = ROOT/'validation/task/phase4_projected_channel_v1'
CAPACITY = ROOT/'validation/task/phase4_command_capacity_v1/report.json'
OLD = earlier.HOME/'summary.json'
PRE = pilot.previous.PILOT/'summary.json'


@lru_cache(maxsize=1)
def modes():
    mapping = read(SPEC)['residue_to_tangent']
    result = {(x,y):(a,b) for x,y,a,b in mapping}
    check(len(mapping)==len(result)==8 and set(result)<=set(product(range(3),repeat=2))
          and set(result.values())=={(x*i,y*j) for x,y in ((6,12),(12,6))
                                    for i,j in product((-1,1),repeat=2)},'invalid mixed assignment')
    return result


def tangent(point):
    x,y = point
    check(type(x) is type(y) is int and 166<=x<=199 and 178<=y<=199 and x!=y
          and (x%3,y%3) in modes(),'unregistered normal pair')
    return modes()[x%3,y%3]


def loads(job):
    normal = tuple(job['actual_um'][arm] for arm in ARMS)
    along = tangent(normal)
    check(job['along_um']==dict(zip(ARMS,along,strict=True)),'mixed command mismatch')
    return normal,along


def along_step(mm,value):
    check(0<=mm<=.2+1e-10 and value in (-12,-6,6,12),'unregistered loading command')
    return value*1.e-6*max(0.,(mm-.05)/.15)


class Trial(pilot.live.live.Trial):
    def target(self,arm,mm):
        nominal = super().target(arm,mm)
        _,along = loads(self.w.args.probe)
        return nominal+along_step(mm,along[ARMS.index(arm)])*self.w.v

    def handoff(self,data):
        a = self.w.args
        _,along = loads(a.probe)
        self.r['along_um'] = dict(zip(ARMS,along,strict=True))
        bg = pilot.delta.dictionary(a.out.parents[3]/'dictionary')
        encoder = pilot.delta.SensorArrays(bg,a.probe['seed'])
        with patch.object(CAPTURE.sensor,'np',encoder):
            super().handoff(data)
        check(encoder.index==10,'incomplete camera record')


def worker(port,jobs):
    with patch.object(CAPTURE.pairs,'PairTrial',Trial):
        return CAPTURE.speed.worker(port,jobs)


def measured(tcp,u,v,job):
    normal,along = loads(job)
    # Normal magnitudes must differ. The inherited checker verifies the entire
    # vector of each arm, including the other two spatial directions and drift.
    ref = dict(zip(normal,along,strict=True))
    with patch.object(pilot,'shear',ref.__getitem__):
        return pilot.measured(tcp,u,v,job)


def jobs(i,point,offsets,low):
    along = dict(zip(ARMS,tangent(point),strict=True))
    row = pilot.jobs(i,point,offsets,low)
    for job in row['jobs'].values():
        job['along_um'] = dict(along)
    return row


def validate(rows,low,size):
    used,spans,_,_ = pilot.dev.dev.inventory()
    # The config scanner does not traverse historical JSON schedules.
    for schedule in (pilot.PLAN,study.PLAN,earlier.PLAN):
        used.update(job['seed'] for group in read(schedule)['groups'].values() for row in group
                    for job in row['jobs'].values())
    for schedule in (pilot.previous.PLAN,pilot.dev.PLAN,pilot.dev.old.PLAN,
                     pilot.dev.old.second.PLAN,pilot.dev.old.second.PARENT):
        used.update(job['seed'] for job in read(schedule)['jobs'])
    seeds = [j['seed'] for r in rows for j in r['jobs'].values()]
    check(seeds==list(range(low,low+size)) and not used.intersection(seeds)
          and all(b<=low or a>=low+size for a,b in spans),'seed collision')
    points = set()
    for row in rows:
        entries = row['jobs']
        check(len(entries) in (4,8) and list(entries)==pilot.blind.NAMES[::8//len(entries)],'wrong slots')
        point, = {loads(job)[0] for job in entries.values()}
        check(point not in points,'reused normal pair')
        points.add(point)
        for j,b in enumerate(BANDS):
            group = [v for k,v in entries.items() if k.startswith(f'probe_{j}_')]
            check(all(v['band']==b for v in group) and sorted(v['offset_mm'] for v in group)
                  ==([.36,.50] if len(entries)==8 else [.50]),'changed contrast')
    return points


def historical_files():
    return [pilot.HOME/'summary.json',*[study.HOME/(k+'-summary.json') for k in study.PARTS],OLD]


def sources(a):
    spec = read(SPEC)
    report = read(OLD)
    result = read(CAMERA/'summary.json')
    check([sha(p) for p in historical_files()]==spec['prior_stages']+[spec['failure']]
          and report['status']=='FAIL' and not report['qualification'] and not report['online']
          and report['scoring']==sha(earlier.HOME/'audit.json') and sha(earlier.PLAN)==report['schedule']
          and sha(earlier.HOME/'refusals.json')==spec['diagnosis'] and sha(PRE)==spec['earlier_pilot']
          and read(PRE)['passed'],'unsealed earlier study')
    check(sha(CAMERA/'summary.json')==spec['camera'] and result['matched'] and result['posthoc']
          and not result['qualification'] and sha(CAMERA/'lock.json')==result['lock']
          and result['worker']==sha(Path(optical.__file__)) and sha(CAPACITY)==spec['capacity']
          and read(CAPACITY)['mixed']['sufficient'],'changed engineering measurements')
    reg = pilot.sources(a.build,a.height)
    paths = [SPEC,Path(__file__),PRE,earlier.PLAN,study.PLAN,pilot.PLAN,earlier.HOME/'refusals.json',
             earlier.HOME/'audit.json',CAMERA/'summary.json',CAMERA/'lock.json',CAPACITY,*historical_files(),
             *[Path(m.__file__) for m in (optical,optical.pixels,optical.bridge,optical.bridge.optics,
                earlier,study,pilot,pilot.dev.models,pilot.dev.receipt)]]
    reg['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return reg


def register(a):
    spec = read(SPEC)
    check(spec['id']==ID and spec['range']=='4210000..4210031','wrong preflight')
    rows = [jobs(i,p,[[.50,.36][::1-2*((i+j)%2)] for j in range(4)],4210000+8*i)
            for i,p in enumerate(spec['corners_um'])]
    points = validate(rows,4210000,32)
    check(len(points)==4 and all({tangent(p)[j] for p in points}=={-12,-6,6,12} for j in (0,1))
          and {tuple(np.sign(tangent(p))) for p in points}==set(product((-1,1),repeat=2)),'pilot imbalance')
    return dict(sources(a),protocol=spec,groups=dict(pilot=rows))


def history(a):
    prior = pilot.history(a)
    root = a.data_root
    paths = [root/pilot.HOME.name/'pilot',*[root/study.HOME.name/k for k in study.PARTS],
             root/earlier.HOME.name/'qualification']
    for d,f,count in zip(paths,historical_files(),(4,48,16,32,300),strict=True):
        study.append_history(prior,d,f,count)
    check(len(prior)==796,'incomplete formal history')
    # Four older +/-6 um preflight groups were stored without separate cloud files.
    for group in read(PRE)['groups']:
        d = root/pilot.previous.PILOT.name/f"family_{group['family']:03d}"
        check(sha(d/'acquired.json')==group['acquired'],'wrong shear pilot')
        cloud = []
        for j,band in enumerate(BANDS):
            ep = group['episodes'][2*j]
            folder = d/ep['name']
            check(ep['band_m']==band and sha(folder/'result.json')==ep['result_sha256']
                  and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'wrong support')
            with np.load(folder/'support.npz',allow_pickle=False) as z:
                cloud.append(z['nodes'][127])
        prior.append(np.stack(cloud))
    check(len(prior)==800 and all(x.shape==(4,14,24,3) and np.isfinite(x).all() for x in prior),
          'incomplete mixed loading history')
    return prior


def parser():
    p = pilot.parser()
    p.add_argument('--data-root',type=Path,required=True)
    return p


def execute(a,reg,plan,part,model,prior,score):
    # Only substitute the loading, paired measurement and camera implementations
    # in this process. All archived readers and studies remain byte-identical.
    with patch.multiple(pilot,worker=worker,measured=measured,sensor=optical,history=lambda _:prior):
        if pilot.start(a,reg,plan,part,model):
            score(a,reg)


if __name__=='__main__':
    args = parser().parse_args()
    design = register(args)
    previous = history(args)
    execute(args,design,PLAN,'pilot',None,previous,pilot.pilot_result)
