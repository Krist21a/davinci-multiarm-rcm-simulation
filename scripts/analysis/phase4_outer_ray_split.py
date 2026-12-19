"""Separate viewing-ray and axial-depth contributions on identical, previously sealed stations."""
import argparse
from pathlib import Path

import numpy as np

import phase4_outer_identity as parent
from phase4_outer_identity import HOME,DATA,ROOT,read,emit,sha,check,lock,dual,HD,xyz
import phase4_endpoint_motion as optics

ID = 'phase4_outer_ray_split_v1'
OUT = DATA/ID
PIN = '2a923119314007d5c892976b6cd04ab0cc3dafb3469d0960aa7826db36071f60'


def plan():
    p = parent.OUT
    s = read(p/'summary.json')
    cfg = read(p/'start.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json') and
          sha(p/'scores.json')==s['scores']==sha(HOME/parent.ID/'scores.json') and
          sha(p/'lock.json')==s['lock'] and lock(p)==read(p/'lock.json') and cfg==parent.plan(),
          'changed common-row experiment')
    files = (Path(__file__),Path(parent.__file__),Path(optics.__file__))
    return dict(id=ID,source=PIN,lock=s['lock'],physical=cfg['physical'],slots=cfg['slots'],
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Post hoc paired difference on exactly the prior common rows. Cross both measured '
        'viewing rays with both measured depths on the outer endpoint, leaving the common inner '
        'point and loaded row untouched. Average the two orders of replacement. Separate discrepancy '
        'between optical methods from material error, which is assessed only after optical seal. '
        'Use the same camera for the material change of ray and depth. Deduplicate image and '
        'material pairs, retain missing views. Crossed quantities are not valid observations.',
        authority=False,qualification=False,independent_trials=0)


def rays(x):
    p = np.asarray(x,float)
    check(p.shape[-1]==3 and np.isfinite(p).all() and (p[...,2]>0.).all(),'invalid optical station')
    return p/p[...,2:]


def split(outer,inner,loaded):
    check(np.shape(outer)==(2,3) and np.shape(inner)==(3,) and np.shape(loaded)==(2,3),'wrong stations')
    q = rays(outer)
    rays(inner)
    rays(loaded)
    width = float(np.linalg.norm(loaded[1]-loaded[0]))
    mixed = width-np.linalg.norm(q[:,None,:]*outer[None,:,2:]-inner,axis=2)
    ray = float(np.mean(mixed[0]-mixed[1]))
    depth = float(np.mean(mixed[:,0]-mixed[:,1]))
    gap = float(mixed[0,0]-mixed[1,1])
    check(abs(ray+depth-gap)<1.e-9,'unaccounted difference')
    return dict(gap_mm=gap,ray_mm=ray,depth_mm=depth,original_mm=np.diag(mixed).tolist(),
        pixel_gap=float(np.linalg.norm((q[0,:2]-q[1,:2])*optics.K[:2])),
        axial_gap_mm=float(abs(outer[0,2]-outer[1,2])),
        optical_px=((rays(loaded[0])[:2]-q[:,:2])*optics.K[:2]).tolist(),
        optical_z_mm=(outer[:,2]-loaded[0,2]).tolist())


def frames(g,n):
    root = DATA/g
    d = read(dual.evidence(root/n,read(root/'lock.json'),'run.json'))
    if g==parent.retry.ID:
        shots = [q for tag in HD for q in [d['static_retry'][tag]['initial'],*d['static_retry'][tag]['fresh']]]
    elif g==parent.still.ID:
        shots = [d['still']['views'][tag] for tag in parent.still.KEYS]
    else:
        shots = [d['stationary'][tag] for tag in HD]
    return d,shots


def observe(g,n,seq):
    d,shots = frames(g,n)
    anchor = xyz(d['hold']['arrival']['reply'])
    out = []
    for shot,x in zip(shots,seq,strict=True):
        check(x['source']==d['hold']['arrival']['ids'][0],'different loading exposure')
        direct = xyz(shot['direct'])
        item = dict(tick=x['tick'],image=x['image'],rows=[])
        for h in x.get('shared',[]):
            i = h['row']-4
            outer = anchor[i,0]+np.asarray(h['outer_mm'])
            z = split(outer,direct[i,1],anchor[i])
            check(np.allclose(direct[i,0],outer[0],atol=1.e-9,rtol=0.) and
                  np.allclose(z['original_mm'],h['change_mm'],atol=1.e-9,rtol=0.),
                  'different shared endpoints')
            item['rows'].append(dict(row=i+4,**z))
        check(bool(item['rows'])==x['available'],'missing optical pair')
        out.append(item)
    return out


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    source = read(parent.OUT/'predictions.json')
    rows = {g:{n:observe(g,n,seq) for n,seq in group.items()} for g,group in source.items()}
    check(plan()==cfg,'changed projection evidence')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq,original):
    root = DATA/g
    files = read(root/'lock.json')
    rotation,centre = parent.still.attribution.depth.prior.previous.work.sensor.validate_camera(
         read(root/'registration.json')['station'])
    with np.load(dual.evidence(root/n,files,'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    out = []
    for item,old in zip(seq,original,strict=True):
        tick = item['tick']
        check(tick==old['tick'] and item['image']==old['image'],'changed evidence')
        rows = []
        for x,y in zip(item['rows'],old.get('errors',[]),strict=True):
            truth = 1000.*((nodes[[143,tick-1],x['row'],1]-centre)@rotation)
            uv = (rays(truth[0])[:2]-rays(truth[1])[:2])*optics.K[:2]
            dz = float(truth[1,2]-truth[0,2])
            check(x['row']==y['row'] and np.allclose(truth[1]-truth[0],y['actual_outer_mm'],rtol=0.,atol=1.e-8)
                  and abs(x['gap_mm']-np.subtract(*y['width_error_mm']))<1.e-8,'different material pair')
            rows.append(dict(x,pixel_error=np.linalg.norm(np.asarray(x['optical_px'])-uv,axis=1).tolist(),
                depth_error_mm=abs(np.asarray(x['optical_z_mm'])-dz).tolist()))
        out.append(dict(item,geometry=old['geometry'],rows=rows))
    return out


def metrics(rows):
    def med(key):
        return np.median(np.abs([x[key] for x in rows]),axis=0).tolist() if rows else None
    return dict(n=len(rows),ray_larger=sum(abs(x['ray_mm'])>abs(x['depth_mm']) for x in rows),
        opposite=sum(x['ray_mm']*x['depth_mm']<0. for x in rows),
        median_abs={k:med(k) for k in ('gap_mm','ray_mm','depth_mm','pixel_gap','axial_gap_mm',
                                      'pixel_error','depth_error_mm')})


def summarize(rows,cfg):
    check(list(rows)==list(cfg['physical']) and all(list(v)==cfg['slots'] for v in rows.values()),
          'missing groups')
    unique = {}
    seq = [x for g in rows.values() for w in g.values() for x in w]
    for x in seq:
        check(unique.setdefault((x['image'],x['geometry']),x)==x,'different duplicate')
        idx = [y['row'] for y in x['rows']]
        check(idx==sorted(set(idx)) and set(idx)<=set(range(4,8)),'duplicate row')
        for y in x['rows']:
            check(abs(y['ray_mm']+y['depth_mm']-y['gap_mm'])<1.e-8 and
                  abs(np.subtract(*y['original_mm'])-y['gap_mm'])<1.e-8,'changed decomposition')
    pairs = [r for x in unique.values() for r in x['rows']]
    check(len(seq)==46 and len(unique)==34 and len(pairs)==66,'different original population')
    return dict(views=len(seq),unique=len(unique),available=sum(bool(x['rows']) for x in unique.values()),
        pairs=metrics(pairs),by_row={str(k):metrics([p for p in pairs if p['row']==k]) for k in range(4,8)},
        authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed optical input')
    old = read(parent.OUT/'scores.json')
    rows = {g:{n:grade(g,n,w,old[g][n]) for n,w in table.items()}
            for g,table in read(OUT/'predictions.json').items()}
    report = summarize(rows,cfg)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed experiment')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict() if args.predict else score(args.score)
