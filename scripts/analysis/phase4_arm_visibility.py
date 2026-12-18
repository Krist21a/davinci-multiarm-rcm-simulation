"""Visibility audit only. Lock full-image optical evidence before projecting either arm."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
from phase4_support_opportunities import ROOT,HOME,DATA,SLOTS,ARMS,START,read,sha,emit,check,lock
import phase4_plain_read as stock
import phase4_open_visible_entry as tool

ID = 'phase4_arm_visibility_v1'
OUT = DATA/ID
PARENT = 'phase4_visual_resume_v16'
PIN = '51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'
FIELDS = ['field_reference',*(f'field_{i}' for i in range(1,5))]
FILES = dict(work='second_park.npz',wide='sweep/02_park_wide.npz',narrow='sweep/02_park_narrow.npz',
             **{k:k+'.npz' for k in FIELDS})
RADIUS = .0005
GAP = .005


def plan():
    root = HOME/PARENT
    summary = root/'resume/summary.json'
    check(sha(summary)==PIN and read(summary)['physical']==sha(root/'lock.json')
          and read(summary)['exact']==[4]*4 and START==353 and list(ARMS)==['psm1','psm3'],
          'unexpected V16 source')
    files = [Path(__file__),Path(stock.__file__),Path(tool.__file__),summary,root/'lock.json',
             ROOT/'scripts/analysis/phase4_support_opportunities.py']
    return dict(id=ID,parent=PIN,slots=SLOTS,arms=list(ARMS),exposures=FILES,radius_m=RADIUS,gap_m=GAP,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective visibility only. After inspecting one V16 slot, use every second-park '
               'WORK, wide, narrow and all five field exposures in all four slots. Freeze whole-image '
               'plain face, metal and valid depth maps before post hoc projection. Search a generous '
               '0.5 mm projected radius, at least one pixel. Count any matching face within 5 mm depth '
               'at outer columns 1/22 and interior columns 9/14, rows 4..7. Require three of four rows '
               'and at least one metal pixel near any continuously retained point on the same side, '
               'in the same image, to flag possible direct evidence. Separately count patches entirely '
               'in front by over 5 mm with at least 80 percent valid depth. Separate crop and dropout. '
               'No point identity, slip, motion, force or controller inference. No new test or Q credit.')


def optical(rgb,depth,valid):
    check(rgb.shape==(*depth.shape,3) and depth.ndim==2 and valid.shape==depth.shape
          and rgb.dtype==np.uint8 and valid.dtype==bool and depth.dtype==np.float32,
          'invalid image')
    good = valid & np.isfinite(depth) & (depth>0.)
    label = (stock.face(rgb).astype(np.uint8)+2*tool.metal(rgb).astype(np.uint8))*good
    z = np.where(good,depth,0.)
    rec = dict(shape=list(z.shape),labels=sha256(label.tobytes()).hexdigest(),
               depth=sha256(z.tobytes()).hexdigest(),face=int((label==1).sum()),
               metal=int((label==2).sum()),usable=int(good.sum()))
    return rec,label,z


def sealed(slot,name):
    f = DATA/PARENT/slot/name
    check(sha(f)==read(HOME/PARENT/'lock.json')[slot+'/'+name],'altered V16 input')
    return f


def image(slot,key):
    with np.load(sealed(slot,FILES[key]),allow_pickle=False) as z:
        check(z.files==['rgb','depth','valid'],'unexpected image channels')
        return optical(z['rgb'],z['depth'],z['valid'])


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',{slot:{key:image(slot,key)[0] for key in FILES} for slot in SLOTS})
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def camera(d,key,shape):
    # These records and extrinsics are evaluator-only. The WORK and field reference poses coincide.
    target = d['third']
    if key in FIELDS:
        record = d[key]
        instant,b = record['instant'],record['before']
        check(record['serial']==FIELDS.index(key) and b==record['after'] and instant['closed']
              and instant['parked'] and instant['closures']==2 and instant['stamp']==b['stamp']
              and instant['sensor']==b['sensor']==target['sensor'],'field exposure changed')
        tick = instant['tick']
        matrix = np.asarray(b['matrix']).reshape(3,4)
        R,t = matrix[:,:3],matrix[:,3]
        (w,h),angle = b['size'],b['angle']
    else:
        if key=='work':
            frame = d['second_park']
            pose = target['guards'][0]['actual']
            check(frame['steps']==START and frame['stamp']==d['field_reference']['instant']['stamp']
                  and np.allclose(np.c_[pose['cam_R'],pose['cam_t']].ravel(),
                                  d['field_reference']['before']['matrix'],atol=1.e-7,rtol=0.),
                  'unverified WORK camera')
        else:
            frame = target['frames'][key]
            pose = target
            check('sweep/'+frame['file']==FILES[key],'different review frame')
        tick = START
        shutter = frame['shutter']
        check(shutter['stamp']==target['stamp']==d['second_park']['stamp']
              and shutter['sensor']==target['sensor'],'unmatched park time')
        b = shutter['during']
        w,h,angle = b['width'],b['height'],b['angle']
        R,t = np.asarray(pose['cam_R']),np.asarray(pose['cam_t'])
    check([h,w]==shape and 0.<angle<np.pi and R.shape==(3,3) and t.shape==(3,)
          and np.allclose(R.T@R,np.eye(3),atol=1.e-7,rtol=0.) and np.linalg.det(R)>0.
          and np.isfinite(t).all() and tick>=START,'invalid shutter geometry')
    return tick,R,t,max(h,w)/(2*np.tan(angle/2))


def patch(label,z,xyz,focal,kind):
    h,w = z.shape
    check(np.isfinite(xyz).all() and xyz[2]>0. and np.isfinite(focal) and focal>0.,'invalid projection')
    x,y = (np.array([w,h])-1.)/2.-focal*xyz[:2]/xyz[2]
    radius = max(1.,RADIUS*focal/xyz[2])
    x0,y0 = int(np.ceil(x-radius)),int(np.ceil(y-radius))
    x1,y1 = int(np.floor(x+radius))+1,int(np.floor(y+radius))+1
    if x0<0 or y0<0 or x1>w or y1>h:
        return 'crop'
    v,u = np.ogrid[y0:y1,x0:x1]
    mask = (u-x)**2+(v-y)**2<=radius**2
    depths = z[y0:y1,x0:x1][mask].astype(float)
    good = depths>0.
    delta = depths-xyz[2]
    if np.any(good & (np.abs(delta)<=GAP) & (label[y0:y1,x0:x1][mask]==kind)):
        return 'possible'
    if good.mean()<.8:
        return 'sparse'
    return 'blocked' if np.all(delta[good]<-GAP) else 'other'


def count(results):
    return {key:results.count(key) for key in ('possible','blocked','crop','sparse','other')}


def assess(slot,pred):
    check(list(pred)==list(FILES),'missing optical records')
    d = read(sealed(slot,'run.json'))
    r = read(sealed(slot,'result.json'))
    check(d['field']['frames']==FIELDS and d['field_reference']['instant']['tick']==START
          and d['field']['checkpoint']['steps']==START,'unregistered checkpoint')
    with np.load(sealed(slot,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    check(nodes.shape==(len(r['monitor']),14,24,3),'changed material geometry')
    rows = {}
    for key in FILES:
        rec,label,z = image(slot,key)
        check(rec==pred[key],'altered optical map')
        tick,R,t,focal = camera(d,key,rec['shape'])
        mon = r['monitor'][tick-1]
        check(mon['step_before']==tick-1 and mon['closures']==2,'mismatched support instant')
        xyz = (nodes[tick-1]-t)@R
        row = rows[key] = dict(tick=tick)
        for i,arm in enumerate(ARMS):
            health = mon['health'][arm]
            ids = health['retained']
            check(health['state']=='stable' and len(set(ids))==len(ids)>0 and min(ids)>=0
                  and max(ids)<336,'invalid retained footprint')
            pts = dict(outer=xyz[4:8,(1,22)[i]],interior=xyz[4:8,(9,14)[i]],
                       footprint=xyz.reshape(-1,3)[ids])
            row[arm] = {name:count([patch(label,z,p,focal,2 if name=='footprint' else 1)
                                    for p in group]) for name,group in pts.items()}
    return rows


def possible(record):
    return record['outer']['possible']>=3 and record['footprint']['possible']>0


def stats(items):
    result = dict(images=len(items),both=sum(all(possible(r[a]) for a in ARMS) for r in items))
    for arm in ARMS:
        side = [r[arm] for r in items]
        result[arm] = dict(possible=sum(map(possible,side)),
            outer=sum(r['outer']['possible']>=3 for r in side),
            interior=sum(r['interior']['possible']>=3 for r in side),
            metal=sum(r['footprint']['possible']>0 for r in side),
            outer_all_blocked=sum(r['outer']['blocked']==4 for r in side),
            footprint_all_blocked=sum(r['footprint']['blocked']==sum(r['footprint'].values()) for r in side),
            outer_cropped=sum(r['outer']['crop']>0 for r in side))
    return result


def summarize(rows):
    check(list(rows)==SLOTS and all(list(v)==list(FILES) for v in rows.values()),'incomplete population')
    for slots in rows.values():
        check(all(slots[k]['tick']==START for k in ('work','wide','narrow','field_reference'))
              and all(slots[a]['tick']<slots[b]['tick'] for a,b in zip(FIELDS,FIELDS[1:])),
              'unmatched exposure order')
        for item in slots.values():
            for arm in ARMS:
                rec = item[arm]
                check(list(rec)==['outer','interior','footprint'] and all(
                      list(v)==list(count([])) and all(type(n) is int and n>=0 for n in v.values())
                      and (sum(v.values())>0 if k=='footprint' else sum(v.values())==4)
                      for k,v in rec.items()),'invalid visibility count')
    return dict(overall=stats([r for group in rows.values() for r in group.values()]),
                by_view={k:stats([v[k] for v in rows.values()]) for k in FILES},
                direct_tracking=False,slip_measurement=False,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed maps')
    data = read(OUT/'predictions.json')
    check(list(data)==SLOTS,'missing slots')
    rows = {s:assess(s,data[s]) for s in SLOTS}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report['overall'],sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical seal')
        score(sys.argv[2])
