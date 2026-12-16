"""Attribute the native column-14 disagreement by post-lock projection on known approach stops."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import phase4_hold_tracking as tracking
from phase4_hold_tracking import live,ROOT,audit,read,sha,check,emit,channel,color,TAGS

ID = 'phase4_hold_drift_v1'
OUT = live.DATA/ID
WORKER = ROOT/'scripts/learn/phase4_hold_drift_pixels.py'
HOME = live.HOME/tracking.ID
PIN = 'cad67a971da4ecd0b8401cbb8a00e7b029eada0dc315a6d885fe292625e30533'
NEAR = TAGS[2:6]


def registration():
    plan = tracking.registration()
    old = read(HOME/'summary.json')
    check(sha(HOME/'summary.json')==PIN==sha(tracking.OUT/'summary.json')
          and old['lock']==sha(HOME/'lock.json') and old['scores']==sha(HOME/'scores.json')
          and sha(HOME/'start.json')==read(HOME/'lock.json')['start']
          and plan==read(HOME/'start.json') and all(sha(tracking.OUT/k)==v
          for k,v in read(HOME/'lock.json')['files'].items()),'changed tracking trial')
    paths = [Path(__file__),WORKER,Path(tracking.__file__),
             *(HOME/k for k in ('start.json','lock.json','scores.json','summary.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(id=ID,previous=PIN,slots=live.SLOTS,settings=[color.SETTINGS[0]],roles=list(TAGS),
                sources=plan['sources'],motion=plan['motion'],optical=plan['optical'],
                design='Reuse the same 28 native stops to localize the observed 64 column-14 disagreements. '
                       'Record the fixed arrival centre, current heat peak and transported centre in the '
                       'same 512 crop before rejection. Require exact agreement with every original '
                       'measurement, visibility, cycle, agreement and depth count. Lock before projecting '
                       'the true stations from the matching PBD step. No commands, model or gate changes.',
                gates='Column 14, rows 4 through 7 at all 16 near stops. Report absolute pixel error, '
                      'error of motion relative to observed arrival, and actual motion. Separately '
                      'report all 32 observations at confirm and park. All 64 discrepancies must be '
                      'reproduced. Attribute each to the closer method only by absolute error, ties '
                      'included. The frozen 4 px limit compares predictions to one another, not to truth. '
                      'Report missing points, no optical promotion, no use of post-lock truth in a reader.')


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    files = {}
    batch = read(live.OUT/'registration.json')
    with channel(color.base.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in live.SLOTS:
            frames = audit.images(live,name,batch)
            path = OUT/(name+'.json')
            emit(path,tracking.sequence(ask,frames,audit.LENS))
            files[path.name] = sha(path)
    check(registration()==start,'changed registration')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def locations(frame,points):
    camera = (points[4:8,14]-np.asarray(frame['cam_t']))@np.asarray(frame['cam_R'])
    check(camera.shape==(4,3) and np.isfinite(camera).all() and (camera[:,2]>0.).all(),'bad material points')
    uv = 255.5-audit.host.K[2]*camera[:,:2]/camera[:,2,None]
    check((uv>=0.).all() and (uv<=511.).all(),'unobservable material projection')
    return uv


def compare(origin,peak,flow,first,now):
    if any(p is None for p in (origin,peak,flow)):
        return None
    a,b,c = (np.asarray(v,float) for v in (origin,peak,flow))
    check(all(v.shape==(2,) and np.isfinite(v).all() for v in (a,b,c,first,now)),'invalid coordinates')
    norm = lambda x:float(np.linalg.norm(x))
    delta = now-first
    ep,ef = norm(b-now),norm(c-now)
    return dict(motion=norm(delta),initial=norm(a-first),peak=ep,flow=ef,
                peak_motion=norm((b-a)-delta),flow_motion=norm((c-a)-delta),separation=norm(b-c),
                peak_offset=(b-now).tolist(),flow_offset=(c-now).tolist(),
                closer='tie' if ep==ef else ('peak' if ep<ef else 'flow'))


def one(name,batch):
    events = read(OUT/(name+'.json'))
    source = read(tracking.OUT/(name+'.json'))[0]
    check(list(events)==list(source)==list(TAGS),'incomplete observations')
    folder = live.OUT/name
    log,r = (read(folder/(k+'.json')) for k in ('run','result'))
    _,nodes,_ = live.control.original.mechanics(folder,log,r,batch)
    data = {}
    for tag,event in events.items():
        old = source[tag]
        meta = log[live.AUX][tag]
        i = meta['steps']-1
        check(event['meta']==old['meta'] and event['measurement']==old['measurement']
              and meta['stamp']==event['meta']['stamp']==r['monitor'][i]['time_s'],'different exposure')
        actual = locations(meta,nodes[i])
        if tag=='arrival':
            check(event['flow'] is None,'unexpected tracking')
            first = actual
            continue
        points = event['flow'].pop('pixels')
        check(event['flow']==old['flow'],'different tracker')
        data[tag] = [dict(row=j+4,common=points['common'][j][2],accepted=points['accepted'][j][2],
                     errors=compare(points['origin'][j][2],points['current'][j][2],points['track'][j][2],
                                    first[j],actual[j])) for j in range(4)]
    return data


def summarize(data):
    check(list(data)==live.SLOTS and all(list(r)==list(TAGS[1:]) and
          all([v['row'] for v in x]==[4,5,6,7] for x in r.values()) for r in data.values()),'bad stops')
    def group(near):
        rows = [v for run in data.values() for k,points in run.items() if (k in NEAR)==near for v in points]
        values = [v['errors'] for v in rows if v['errors'] is not None]
        stats = {}
        for key in ('initial','motion','peak','flow','peak_motion','flow_motion','separation'):
            a = [v[key] for v in values]
            stats[key] = [min(a),float(np.median(a)),max(a)] if a else None
        return dict(total=len(rows),missing=len(rows)-len(values),common=sum(v['common'] for v in rows),
                    accepted=sum(v['accepted'] for v in rows),disagree=sum(v['separation']>4. for v in values),
                    closer={k:sum(v['closer']==k for v in values) for k in ('peak','flow','tie')},
                    min_median_max_px=stats)
    near,remote = group(True),group(False)
    return dict(near=near,remote=remote,reproduced=near['disagree']==near['common']==64
                and not near['accepted'] and remote['total']==32,authority=False,qualification=False,
                online=False,new_families=0)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in live.SLOTS]
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'invalid lock')
    batch = read(live.OUT/'registration.json')
    data = {n:one(n,batch) for n in live.SLOTS}
    stats = summarize(data)
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
