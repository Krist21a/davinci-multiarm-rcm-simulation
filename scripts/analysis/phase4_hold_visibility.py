"""Explain missing HOLD support on known native views without committing any optical state."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_native_support as prior
from phase4_native_support import ROOT,RAW,SLOTS,read,sha,emit,require,host,optics
import phase4_native_balance as color
import s2b_m6a_online_observer as frozen
import s2c_online_perception_v3_4 as staging
from s2q2_pipe_v1 import channel

ID = 'phase4_hold_visibility_v1'
OUT = RAW.parent/ID
HOME = ROOT/'validation/task'/RAW.name
PIN = '286301b044a0ab226c3751394a8f0225f48142b607bc80f56ae89ac29fb136fe'
LIGHT = ROOT/'validation/task'/color.ID
BALANCE = 'fddbf4ae124670d09f04595eac634258b8da90edd580731fe4b66515daeb02e8'
WORKER = ROOT/'scripts/learn/phase4_hold_pixels.py'
TAGS = ('loaded_ready','loaded_entrance','support')


def registration():
    summary = read(HOME/'summary.json')
    require(sha(HOME/'summary.json')==PIN==sha(prior.OUT/'summary.json')
            and sha(HOME/'scores.json')==summary['scores'] and sha(HOME/'lock.json')==summary['lock']
            and sha(HOME/'start.json')==read(HOME/'lock.json')['start']
            and sha(LIGHT/'summary.json')==BALANCE and sha(LIGHT/'scores.json')==read(LIGHT/'summary.json')['scores']
            and sha(LIGHT/'start.json')==read(LIGHT/'lock.json')['start']
            and sha(LIGHT/'lock.json')==read(LIGHT/'summary.json')['lock']
            and read(LIGHT/'start.json')['settings']==color.SETTINGS
            and sha(frozen.CHECKPOINT)==frozen.CHECKPOINT_SHA256,'changed controls')
    prior.verify(summary['lock'])
    raw = read(HOME/'start.json')
    paths = [Path(__file__),Path(prior.__file__),Path(color.__file__),WORKER,
             *(ROOT/'scripts/learn'/(k+'.py') for k in
               ('s2q2_pipe_v1','s2b_m6a_worker_v2','s2b_m6a_online_observer','s2u3a_outboard_reader_v2',
                's2u3a_outboard_net_v2','s2c_optical_assets_v1','detector_v4_1','s1b_planes_v4',
                'slit_lip_track_net_v4')),
             *(p/k for p in (HOME,LIGHT) for k in ('start.json','lock.json','scores.json','summary.json'))]
    sources = dict(raw['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    require(all(sha(ROOT/k)==v for k,v in sources.items()),'changed reader')
    return dict(id=ID,sources=sources,slots=SLOTS,settings=color.SETTINGS,previous=PIN,balance=BALANCE,
                model=frozen.CHECKPOINT_SHA256,tags=list(TAGS),far=host.K[3],inputs=raw['inputs'],
                design='Known loaded ready, entrance and subsequent support photos on four P1 episodes. '
                       'All 12 pre-existing RGB responses across the entire native camera, 300 mm only. '
                       'All noisy depths unchanged. Inspect the first HOLD by itself. Separately inspect '
                       'the second reference and its optical flow to the actual support image even after '
                       'a missing reference. These are isolated diagnostics, never a committed reference '
                       'or a continued control chain. Repeated packet means reference only. At baseline '
                       'also test every ready image with all Z absent. Lock before checking 640 mechanical '
                       'steps, IK and chart error. No motion, added families, training or exposure retakes.',
                gates='Reproduce all four missing loaded ready observations. Require all four absent-Z '
                      'controls missing. Report visible, on-sheet, depth-supported and usable span counts '
                      'separately. Original 3/4 rows, widths, tracking, 0.12 mm error and 0.15 mm MAD. '
                      'One setting must meet all four ready, entrance and support checks plus all four '
                      'original staging solutions <=0.40 mm and <=5 degrees, and 8/8 prior READ references '
                      'at that setting. <=200 ms per diagnostic request including color, crop hashing and '
                      'transport (two exposures together for entrance/support), excluding capture, disk '
                      'and independent scoring. No online or endpoint qualification.')


def images(folder,record):
    frames = []
    for tag in TAGS:
        stop = record['stops'][tag]
        key = stop['native']
        meta = record['frames'][key]
        rgb,z,valid = prior.arrays(folder,key,meta)
        require(meta['stamp']==stop['stamp'] and meta['closed'] and meta['role']=='work'
                and abs(meta['focal']-host.K[2])<1.e-8 and np.array_equal(valid,z>0.)
                and (not frames or meta['stamp']>frames[-1][0]['stamp']),'wrong HOLD frame')
        frames.append((meta,(rgb,z)))
    return frames


def packet(frame,lens,blank):
    meta,pixels = frame
    rgb,z = lens.sample(pixels,None)
    require(z is pixels[1],'changed depth')
    if blank:
        z = np.zeros_like(z)
    crop = rgb[224:736,384:896],z[224:736,384:896]
    return crop,dict(stamp=meta['stamp'],source=meta['sha256'],digest=optics.fingerprint(crop))


def stage(facts,meta):
    xyz = np.asarray(facts['xyz'],float)
    require(xyz.shape==(4,4,3) and np.isfinite(xyz).all()
            and (xyz[...,2]>0.).sum()==facts['lifted'],'missing station')
    xyz[xyz[...,2]<=0.] = np.nan
    return staging.staging_from_xyz(xyz,meta['cam_R'],meta['cam_t'])


def observe(ask,frames,lens,blank=False):
    require(len(frames) in (1,2) and (not blank or len(frames)==1),'bad HOLD pair')
    start = perf_counter_ns()
    packets,ids = zip(*(packet(f,lens,blank) for f in frames))
    value = ask(host.K[2],packets if len(packets)==2 else packets*2)
    require((value['current'] is None)==(len(frames)==1),'duplicate or missing observation')
    if len(frames)==1:
        value['staging'] = stage(value['facts'],frames[0][0])
    return dict(value,ids=list(ids),ms=(perf_counter_ns()-start)*1.e-6)


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    files = {}
    lenses = [color.Response(setting,.30) for setting in color.SETTINGS]
    with channel(color.base.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in SLOTS:
            frames = images(RAW/name,start['inputs'][name])
            rows = [dict(ready=observe(ask,frames[:1],lens),pair=observe(ask,frames[1:],lens))
                    for lens in lenses]
            control = observe(ask,frames[:1],lenses[0],True)
            path = OUT/(name+'.json')
            emit(path,dict(rows=rows,control=control))
            files[path.name] = sha(path)
    require(start==registration(),'source drift')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def check(item,frames,lens,blank=False):
    require([packet(frame,lens,blank)[1] for frame in frames]==item['ids']
            and len({r['digest'] for r in item['ids']})==len(frames)
            and (item['current'] is None)==(len(frames)==1),'changed photos')
    if len(frames)==1:
        require(stage(item['facts'],frames[0][0])==item['staging'],'different staging')


def inspect(item):
    f,m = item['facts'],item['measurement']
    require(0<=f['lifted']<=f['on_sheet']<=f['visible']<=16 and sum(f['by_column'])==f['lifted']
            and len(f['pairs'])==3 and all(0<=n<=4 for n in f['pairs'].values()),'invalid station count')
    good = m['action']=='in_band'
    if good:
        require(len(m['rows'])>=3 and max(f['pairs'].values())>=3
                and abs(m['e_out_mm'])<=.12 and 0<=m['MAD_out_mm']<=.15,'invalid support')
    return dict(**{k:v for k,v in f.items() if k!='xyz'},action=m['action'],good=good,
                error=m['e_out_mm'],mad=m['MAD_out_mm'],rows=m['rows'])


def audit(name,record):
    body = read(OUT/(name+'.json'))
    frames = images(RAW/name,record)
    frame,support,sides = prior.mechanics(RAW/name)
    old = read(HOME/'scores.json')[name]
    require(support==old['support'] and body['rows'][0]['ready']['measurement']['action']
            ==old['chain'][TAGS[0]]['action']=='missing','baseline drift')
    control = body['control']
    check(control,frames[:1],color.Response(color.SETTINGS[0],.30),True)
    require(control['measurement']['action']=='missing' and control['facts']['lifted']==0
            and control['staging'] is None and control['ids']!=body['rows'][0]['ready']['ids'],
            'absent depth accepted')
    rows = []
    for setting,row in zip(color.SETTINGS,body['rows'],strict=True):
        lens = color.Response(setting,.30)
        a,b = row['ready'],row['pair']
        check(a,frames[:1],lens)
        check(b,frames[1:],lens)
        ready,entrance,current = map(inspect,(a,b,b['current']))
        solved = prior.staging(a if ready['good'] else {},sides[TAGS[0]],frame)
        rows.append(dict(ready=ready,entrance=entrance,current=current,staging=solved,
                         ready_ms=a['ms'],pair_ms=b['ms']))
    return dict(control_ms=control['ms'],support=support,rows=rows)


def summarize(data):
    require(list(data)==SLOTS and len(SLOTS)==4 and all(len(d['rows'])==len(color.SETTINGS)
            and d['support']['steps']==160 for d in data.values()),'incomplete HOLD population')
    scores = read(LIGHT/'scores.json')['0.3']
    settings = []
    for i,(setting,wide) in enumerate(zip(color.SETTINGS,scores,strict=True)):
        require(wide['setting']==setting,'unpaired READ response')
        rows = [d['rows'][i] for d in data.values()]
        counts = {tag:sum(r[tag]['good'] for r in rows) for tag in ('ready','entrance','current')}
        accurate = sum(r['staging']['ok'] for r in rows)
        worst = max(max(r['ready_ms'],r['pair_ms']) for r in rows)
        settings.append(dict(setting=setting,**counts,accurate=accurate,worst_ms=worst,read=wide['refs'],
                             passed=min(counts.values())==accurate==4 and wide['refs']==8 and worst<=200.))
    maximum = max([d['control_ms'] for d in data.values()]+[s['worst_ms'] for s in settings])
    return dict(settings=settings,steps=640,controls=4,worst_ms=maximum,
                passed=any(s['passed'] for s in settings) and maximum<=200.,
                authority=False,online=False,qualification=False,new_families=0)


def score(pin):
    start = registration()
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==start and list(lock['files'])==[n+'.json' for n in SLOTS]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed optical outputs')
    data = {n:audit(n,start['inputs'][n]) for n in SLOTS}
    result = summarize(data)
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result['passed'],result['worst_ms'],[(s['ready'],s['entrance'],s['current'],s['accurate'])
                                             for s in result['settings']],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
