"""Test the uncut flanks as a simultaneous wide-image ruler. No live interface."""
from pathlib import Path
import sys
import numpy as np

import phase4_terminal_fields as fields
from phase4_terminal_fields import (ROOT,HOME,DATA,read,sha,check,emit,lock,old,paired,SLOTS,TRIALS)
import phase4_terminal_projection_error as attribution

ID = 'phase4_terminal_flanks_v1'
OUT = DATA/ID
SOURCE = HOME/fields.ID
BANK = old.BANK
curve = BANK.curve
MODES = ('angular','chord')
LIMIT = .45
CAL = HOME/'phase4_wide_interval_v1/calibration.json'


def plan():
    group = HOME/attribution.ID
    check(sha(CAL)=='19f494421fa1d1f58ea366a5b8c505b33e2088b2fc66ff21a350f4b8425461a8'
          and sha(group/'summary.json')=='3a7c91382a1ccc26eafaa59938882eb14b68eada2c05801ee5d104f52ac11942'
          and sha(SOURCE/'summary.json')==attribution.PIN,'changed prior study')
    files = [Path(__file__),Path(fields.__file__),Path(attribution.__file__),Path(BANK.__file__),
             Path(curve.__file__),Path(curve.first.__file__),CAL,group/'summary.json',
             SOURCE/'scores.json',SOURCE/'summary.json',SOURCE/'lock.json']
    return dict(id=ID,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        modes=list(MODES),max_side_spread_mm=LIMIT,gradient=read(CAL)['gradient'],
        design='Retrospective. After observing different wing heights in the original ten controls, '
               'compare both uncut outer strips of one exposure as independent rulers. No camera '
               'position, guide identity, earlier depth, narrow observation or structural signal in '
               'measurement. Place the two existing centre bank lengths relative to their own flank, '
               'using the legacy perspective gradient or the full 3D chord. Use the same nominal '
               '13 mm extent, accept only both sides within 0.45 mm. No calibration on outcomes. '
               'Compare 22 old full fifth visits and ten archive images (four incomplete). Keep all '
               'refusals. Look for better mean absolute distance without a loss of coverage or a '
               'single incomplete point above 8.5 mm. Stress test the original half-width only, '
               'never transfer a certificate or authorize withdrawal.')


def flank(mask,wall,z,u,d,start,ref):
    lips = []
    for i in range(start,start+8):
        lane = (u>=i-.5)&(u<i+.5)
        top = lane&mask&(d>0.)&(d<43.)
        side = lane&wall&(d>15.)&(d<43.)
        if top.any() and side.any():
            a,b = d[top].max(),d[side].min()
            if 0.<b-a<1.6:
                lips.append(float((a+b)*.5))
    curve.require(len(lips)>=6)
    h = float(np.median(lips))
    sel = (u>=start-.5)&(u<start+7.5)&mask&(d>=0.)&(d<=h-.75)
    y = z[sel]
    curve.require(len(y)>=90 and ((100.<y)&(y<170.)).all() and 15.<h<43.)
    # Fit the camera-facing material alone. The vertical side identifies its boundary.
    t = (d[sel]+.5)/(h+.5)
    X = np.column_stack([np.ones_like(t),t,t*(1.-t),u[sel]-(start+3.5)])
    coeff,_,rank,_ = np.linalg.lstsq(X,y,rcond=None)
    residual = float(np.std(y-X@coeff))
    curve.require(rank==4 and .25<=residual<=.85)
    c,s = np.cos(ref['angle']),np.sin(ref['angle'])
    def point(v,depth):
        return curve.point(ref['x']+c*(start+3.5)+s*v,ref['y']+s*(start+3.5)-c*v,depth)
    length = float(np.linalg.norm(point(h,coeff[0]+coeff[1])-point(-.5,coeff[0])))
    curve.require(5.<length<18.)
    return dict(height=h+.5,length_mm=length,count=len(lips),rms_mm=residual)


def estimate(item,gradient):
    if not item:
        return dict.fromkeys(MODES)
    result = {}
    for mode in MODES:
        def length(record):
            height = record['height']
            return height/(1.+gradient*height) if mode=='angular' else record['length_mm']
        sides = [13.*(1.-length(c)/length(f)) for c,f in zip(item['centre'],item['flanks'],strict=True)]
        check(len(sides)==2 and np.isfinite(sides).all(),'missing opposite edge')
        ok = min(sides)>0. and max(sides)<13. and abs(sides[0]-sides[1])<=LIMIT
        result[mode] = dict(sides=sides,mm=sum(sides)*.5 if ok else None)
    return result


def measure(rgb,z):
    try:
        raw = curve.transect(tuple(BANK.Plane(a) for a in (rgb,z,z>0.)))
        curve.require(curve.classify(raw)=='GAP')
        x,y,a = raw['x']-384,raw['y']-224,raw['angle']
        c,s = np.cos(a),np.sin(a)
        j,i = np.mgrid[0:512,0:512]
        u = c*(i-x)+s*(j-y)
        d = s*(i-x)-c*(j-y)
        mask,wall = curve.face(rgb),curve.wall(rgb)
        centre = [dict(height=b['lip_px']+.5,length_mm=b['length_mm']) for b in raw['banks']]
        wings = [flank(mask,wall,z.astype(float)*1000.,u,d,k,raw) for k in (-19,10)]
        return dict(centre=centre,flanks=wings)
    except (curve.Unreadable,np.linalg.LinAlgError):
        return {}


def packets():
    yield from fields.packets()
    for key,(ref,post,_) in old.sources():
        yield key,(ref,post)


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {}
    for key,pair in packets():
        digest = paired.host.optics.fingerprint(pair[1])
        raw = measure(*pair[1])
        check(digest==paired.host.optics.fingerprint(pair[1]),'modified shutter')
        rows[key] = dict(raw=raw,digest=digest,values=estimate(raw,info['gradient']))
    check(plan()==info and len(rows)==32,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    original = read(SOURCE/'scores.json')
    check(list(rows)==list(original) and len(rows)==32,'missing frame')
    gradient = read(CAL)['gradient']
    groups = dict(full=[],partial=[],resumed=[])
    for k,row in rows.items():
        ref = original[k]
        check(estimate(row['raw'],gradient)==row['values'] and len(row['digest'])==64,'changed estimate')
        if not ref['archive']:
            check(row['digest']==ref['digest'][1],'different wide image')
            groups['resumed'].append(k)
        groups['full' if ref.get('complete',True) else 'partial'].append(k)
    check(list(map(len,groups.values()))==[28,4,22],'changed population')
    baseline = [abs(original[k]['fields'][fields.REFERENCE][0]-9.) for k in groups['full']]
    stats = {}
    for mode in MODES:
        def value(k):
            record = rows[k]['values'][mode]
            return None if record is None else record['mm']
        usable = [k for k in groups['full'] if value(k) is not None]
        partial = [value(k) for k in groups['partial']]
        errors = [abs(value(k)-9.) for k in usable]
        covered = matched = lost = gained = 0
        for k in groups['resumed']:
            r = original[k]
            mm = value(k)
            _,a,b = r['fields'][fields.REFERENCE]
            half = (b-a)*.5
            x,y = r['narrow']
            good = mm is not None and max(mm-half,x)<=min(mm+half,y)
            covered += int(mm is not None and abs(mm-9.)<=half)
            matched += int(good)
            lost += int(r['accepted'] and not good)
            gained += int(not r['accepted'] and good)
        stats[mode] = dict(complete=len(usable),mae_mm=sum(errors)/len(errors) if errors else None,
            partial_mm=partial,high=sum(x is not None and x>8.5 for x in partial),covered=covered,
            overlap=matched,lost=lost,gained=gained,
            by_mount=[sum(k in usable and k.endswith('/'+s) for k in groups['resumed']) for s in SLOTS])
    mae = sum(baseline)/len(baseline)
    choices = [m for m,x in stats.items() if x['complete']==28 and x['mae_mm']<mae and
               x['high']==0 and x['lost']==0 and x['gained']>0]
    return dict(slots=len(rows),full=28,partial=4,resumed=22,reference_mae_mm=mae,stats=stats,
                measurable=sum(bool(r['raw']) for r in rows.values()),eligible=choices,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed positions')
    rows = read(OUT/'predictions.json')
    for key,pair in packets():
        check(rows[key]['digest']==paired.host.optics.fingerprint(pair[1]) and
              rows[key]['raw']==measure(*pair[1]),'different ruler')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['stats'],sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected position seal')
        score(sys.argv[2])
