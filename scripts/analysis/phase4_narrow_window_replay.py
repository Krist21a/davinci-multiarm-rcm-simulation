"""Test the centred narrow sensor on every step of the known projected pilot and bound entrances."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

import phase4_camera_packet_replay as archive
from phase4_camera_packet_replay import ROOT,trial,data,sha,read,write
import phase4_dual_review as host
import phase4_narrow_window as roi
from phase4_projected_replay import exercise

ID = 'phase4_narrow_window_v1'
DATA = Path('F:/davinci_m5_learn')
PILOT = DATA/trial.HOME.name
OUT = DATA/ID
BASE = ROOT/'validation/task/phase4_entry_bind_v1'
LIVE = DATA/BASE.name
CONTROL = '1d5e96445dc785051ae8aba0881f62fd9609ef907d83a893a3246778f41b54b1'
SLOTS = [f'probe_{i}_0' for i in range(4)]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def register():
    setup,groups,prior = archive.setup(PILOT)
    host.parameters()
    base = read(BASE/'audit/summary.json')
    check(sha(BASE/'audit/summary.json')==CONTROL and base['replayed']==base['pairs']==4
          and not base['passed'] and base['physical']==sha(BASE/'lock.json')==sha(LIVE/'lock.json')
          and roi.FULL==roi.optics.SHAPE==(1920,2560) and roi.SHAPE==(1280,1728)
          and roi.ORIGIN==(320,416) and trial.optical is roi.projected
          and sum(len(r['jobs']) for r in groups.values())==32,'unexpected comparison')
    paths = [Path(__file__),Path(archive.__file__),Path(trial.__file__),Path(data.__file__),
             Path(roi.__file__),Path(roi.projected.__file__),Path(roi.projected.pixels.__file__),
             Path(roi.bridge.__file__),Path(roi.optics.__file__),Path(roi.optics.wall.__file__),
             Path(host.__file__),host.CALIBRATION,host.PROOF,Path(__file__).with_name('phase4_projected_replay.py'),
             BASE/'audit/summary.json',BASE/'lock.json']
    sources = dict(setup['sources'])
    sources.update(read(trial.PLAN)['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sensor source')
    plan = dict(id=ID,sources=sources,prior=prior,slots=SLOTS,control=CONTROL,pilot=setup['protocol'],
                view=list(roi.VIEW),full=list(roi.FULL),origin=list(roi.ORIGIN),pitch_px=roi.FOCAL,
                protocol='32 already scored development histories with all five ordered review images each '
                'and all four first references from the closed entry_bind trial. Decode the original optical '
                'sequence with no replacement, new training, image scaling or depth interpolation. Two '
                'independent isolated streams. Alternate order per image. The fixed central window must '
                'cover every accessed ray at its original calibrated pixel pitch. Verify each full and '
                'compact digest separately. Require bit-identical verdicts, features, wall, progress, '
                'intervals, probabilities, candidates and history except for the packet digest, 164/164 '
                'bound on each side within 200 ms including IPC and hashing, lower compact median and all '
                'duplicate, missing depth, missing reference and reset controls. No structural score, '
                'camera acquisition, permission, new family or qualification credit.')
    return plan,groups


def without_hash(item):
    return {k:v for k,v in item.items() if k!='digest'}


def compare(readers,arrays,token,index):
    part = roi.crop(arrays)
    hashes = [host.optics.fingerprint(x) for x in (arrays,part)]
    check(hashes[0]==token and hashes[1]!=token,'changed input')
    calls = {}
    for k in (range(2) if index%2==0 else (1,0)):
        c = calls[k] = readers[k].read((arrays,part)[k])
        check(c['result']['digest']==hashes[k],'wrong packet')
    a,b = calls[0],calls[1]
    match = without_hash(a['result'])==without_hash(b['result'])
    output = dict(index=index,full_hash=token,compact_hash=hashes[1],equal=match,
                  full_ms=a['ms'],compact_ms=b['ms'],bound=[q['result']['bound'] for q in (a,b)],
                  late=[q['late'] for q in (a,b)],decision=a['result']['decision'],
                  prefix=a['result']['prefix'],candidate=a['result']['candidate'])
    return output,dict(full=a,compact=b)


def summarize(rows,controls):
    values = list(rows.values())
    check([v['index'] for v in values]==list(range(164)) and len(controls)==2,'missing exposure')
    for key in ('full','compact'):
        check(len({r[key+'_hash'] for r in values})==164,'duplicate input')
    def clock(i,k):
        times = [r[k+'_ms'] for r in values]
        return dict(bound=sum(r['bound'][i] for r in values),
                    timely=sum(0.<t<=200. and not r['late'][i] for r,t in zip(values,times,strict=True)),
                    median_ms=median(times),maximum_ms=max(times))
    a,b = clock(0,'full'),clock(1,'compact')
    count = sum(v['equal'] for v in values)
    safe = all(x['passed'] for x in controls)
    passed = bool(a['bound']==b['bound']==a['timely']==b['timely']==count==164
                  and b['median_ms']<a['median_ms'] and safe)
    return dict(count=len(values),equal=count,full=a,compact=b,controls=safe,passed=passed,
                decisions={k:sum(r['decision']==k for r in values) for k in sorted({v['decision'] for v in values})},
                new_families=0,acquisition=False,authority=False,qualification=False)


def run():
    plan,groups = register()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',plan)
    models,selection = host.parameters()
    bg = data.dictionary(PILOT/'dictionary')
    rows,raw,examples = {},{},[]
    with host.projected.channel(models,selection) as full,roi.channel(models,selection) as compact:
        readers = full,compact
        for name,entry in groups.items():
            folder = PILOT/'pilot'/name
            meta = read(folder/'acquired.json')
            prior = PILOT/'pilot/pred'/(name+'.json')
            check(sha(prior)==plan['prior'][name] and sha(folder/'camera.zip')==meta['camera'],'changed pilot')
            old = read(prior)
            with ZipFile(folder/'camera.zip') as source:
                for slot,job in entry['jobs'].items():
                    stream = data.Sequence(bg,job['seed'])
                    for reader in readers:
                        reader.reset()
                    for frame in data.SHOTS:
                        if not frame.endswith('_review.npz'):
                            stream.step(frame)
                            continue
                        loc = slot+'/'+frame
                        before = old[slot][frame[:-4]]
                        check(before['sha256']==meta['frames'][loc],'wrong slot')
                        arrays = stream.decode(source.read(loc),frame,before['sha256'])
                        if len(examples)<3:
                            examples.append(arrays)
                        key = name+'/'+loc
                        rows[key],raw[key] = compare(readers,arrays,before['optical']['digest'],len(rows))
            print('read',name,len(rows),flush=True)
        lock = read(LIVE/'lock.json')
        for name in SLOTS:
            for reader in readers:
                reader.reset()
            folder = LIVE/name
            check(sha(folder/'run.json')==lock[name+'/run.json'],'changed binding')
            pair = read(folder/'run.json')['pair']
            file = folder/'sweep/01_arrival_narrow.npz'
            check(sha(file)==lock[file.relative_to(LIVE).as_posix()]==pair['frames']['narrow']['sha256'],
                  'changed narrow shot')
            with np.load(file,allow_pickle=False) as z:
                check(z.files==['rgb','depth','valid'],'unexpected image content')
                arrays = host.packet.packet('review',tuple(z[k] for k in z.files))
            rows[name],raw[name] = compare(readers,arrays,pair['narrow_hash'],len(rows))
        controls = [exercise(full,examples),exercise(compact,[roi.crop(x) for x in examples])]
    write(OUT/'predictions.json',dict(calls=raw,controls=controls))
    check(plan==register()[0],'changed during replay')
    write(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    report = summarize(rows,controls)
    write(OUT/'scores.json',dict(rows=rows,controls=controls))
    write(OUT/'summary.json',dict(report,lock=sha(OUT/'lock.json'),scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    check(not OUT.exists(),'existing report')
    if args.check:
        print('verified',len(register()[0]['sources']))
    else:
        run()
