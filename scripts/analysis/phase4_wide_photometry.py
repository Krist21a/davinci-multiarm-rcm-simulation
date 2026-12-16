"""Single fixed whole-frame responses on historical primary wide exposures. No controller."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

import phase4_native_balance as old
from phase4_native_balance import read,sha,require,emit,host,ROOT,entry,rig,base,trial

ID = 'phase4_wide_photometry_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'
PARENT = 'fddbf4ae124670d09f04595eac634258b8da90edd580731fe4b66515daeb02e8'
TRIPLETS = 'b2b8a79fd70f831b2d468d85bef66d4359bdf753a069a1a67fccdc36653dbedf'
SETTINGS = [dict(gain=g,saturation=s,falloff=k)
            for g in (.45,.60,.75,1.) for s in (.5,1.,1.5) for k in (0.,22.,100.)]


def archives():
    sources = {}
    for name,root,pin in ((old.ID,old.OUT,PARENT),(rig.ID,trial.OUT,TRIPLETS)):
        home = HOME/name
        for key in ('start','lock','summary','scores'):
            file = home/(key+'.json')
            sources[file.relative_to(ROOT).as_posix()] = sha(file)
        lock,report = read(home/'lock.json'),read(home/'summary.json')
        require(sha(home/'summary.json')==pin and sha(home/'lock.json')==report['lock']
                and report['scores']==sha(home/'scores.json') and lock['start']==sha(home/'start.json')
                and sha(root/'lock.json')==report['lock'] and sha(root/'start.json')==lock['start']
                and all(sha(root/k)==h for k,h in lock['files'].items()),'modified witnesses')
        sources.update(read(home/'start.json')['sources'])
    require(all(sha(ROOT/k)==h for k,h in sources.items()),'source drift')
    return sources


class Lens:
    """Luma-preserving saturation adjustment followed by uniform coaxial falloff in depth."""
    basis = np.eye(3)

    def __init__(self,setting):
        require(setting in SETTINGS,'unregistered response')
        self.s = setting['saturation']
        self.gain = setting['gain']
        self.k = setting['falloff']
        self.linear = old.Response(dict(gain=self.gain,balance=[1.,1.,1.]),.30) if (
            self.s==1. and self.k==0. and self.gain in (.6,1.)) else None

    def sample(self,wide,narrow):
        rgb,z = wide
        require(rgb.shape==(*z.shape,3) and z.shape==(960,1280) and rgb.dtype==np.uint8
                and z.dtype==np.float32 and np.isfinite(z).all() and z.min()>=0. and z.max()<.3,
                'wrong camera')
        if self.linear:
            return self.linear.sample(wide,None)
        # A single function of measured RGB and Z. No object masks, coordinate tests,
        # reference lookup, spatial interpolation, filling or editing of Z.
        color = rgb.astype(np.float32)
        if self.s!=1.:
            luma = .299*color[:,:,0]+.587*color[:,:,1]+.114*color[:,:,2]
            color *= self.s
            color += ((1.-self.s)*luma)[:,:,None]
        if self.k:
            depth = np.where(z>0.,z,np.float32(.30))
            gain = self.gain*(1.+self.k*.130**2)/(1.+self.k*depth*depth)
            color *= gain[:,:,None]
        else:
            color *= self.gain
        np.rint(color,out=color)
        np.clip(color,0.,255.,out=color)
        return color.astype(np.uint8),z


def registration():
    sources = archives()
    for path in (Path(__file__),Path(old.__file__),Path(base.__file__),Path(old.previous.__file__)):
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    require(host.K[-1]==.30 and list(read(entry.INPUT/'start.json')['frames'])==rig.NAMES,
            'unexpected optics')
    return dict(id=ID,prior=PARENT,triplets=TRIPLETS,sources=sources,settings=SETTINGS,slots=rig.NAMES,
                method='Reused development data, no new trials. One full-frame gain, luma-based saturation '
                       'and distance falloff per series. Original 300 mm depth and camera matrix, all pixels '
                       'unchanged in position. No image-specific tuning, labels or narrow input for wide. '
                       'Original frozen wide worker, actual first-shot commit and same archived narrow and '
                       'WORK veto history. Stop each sequence immediately on refusal or timeout. A second '
                       'method cannot rescue a refused sequence. Lock before alignment to structural scores.',
                criteria='Require repeat of native and neutral 0.60 exposure controls. Each setting needs '
                         '8/8 references, 24/24 rising intermediate BELOW_CERT within 0.80 mm, reach 8/8 '
                         'endpoints with 4/4 clean permitted and 4/4 partial stopped, zero raw partial '
                         'targets. Require all requests within 200 ms from conversion through reconciliation. '
                         'Camera motion, rendering and previously sealed narrow and WORK timings excluded.',
                new_families=0,authority=False,qualification=False)


def predict():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    models,selection = host.parameters()
    files = {}
    with base.ADAPTER.run.__globals__['channel']() as pipe:
        for name,inputs in base.frames():
            rows = [base.series(pipe,Lens(setting),inputs,models,selection) for setting in SETTINGS]
            file = OUT/(name+'.json')
            emit(file,rows)
            files[file.name] = sha(file)
            print('locked',name,flush=True)
    require(start==registration(),'changed settings')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def trace(rows):
    return [(r['digest'],r['row']['action'],r['row']['reason'],r['accepted']) for r in rows]


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
            and read(OUT/'start.json')==registration() and list(lock['files'])==[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed predictions')
    data = {n:read(OUT/(n+'.json')) for n in rig.NAMES}
    for name,inputs in base.frames():
        controls = read(old.OUT/(name+'.json'))['0.3']
        require(len(inputs)==5,'incomplete recording')
        for setting,rows in zip(SETTINGS,data[name],strict=True):
            lens = Lens(setting)
            if lens.linear:
                i = old.SETTINGS.index(dict(gain=lens.gain,balance=[1.,1.,1.]))
                require(trace(controls[i])==trace(rows),'different direct or fixed reference')
            for event,(tick,i,meta,wide,narrow,pair,digest,call) in zip(rows,inputs):
                rgb,z = lens.sample(wide,None)
                require(z is wide[1] and event['stamp']==pair.stamp and event['narrow']==digest
                        and event['digest']==base.optics.fingerprint((rgb,z))
                        and event['row']['tick']==tick and event['row']['epoch']==i
                        and event['row']['R']==meta['cam_R'] and event['row']['t']==meta['cam_t'],
                        'wrong feedback or camera')
    labels = read(entry.INPUT/'scores.json')
    actual = {n:{(8,8,9):'PARTIAL',(9,9,9):'FULL'}[tuple(labels[n]['reviews'][-1]['state'])] for n in data}
    scores,stops = [],Counter()
    for i,setting in enumerate(SETTINGS):
        seq = {n:rows[i] for n,rows in data.items()}
        result = base.evaluate(seq,actual)
        stages = []
        for j in range(5):
            reached = [r[j] for r in seq.values() if len(r)>j]
            bad = [r['row']['reason'] or r.get('refusal','unaccepted') for r in reached if not r['accepted']]
            if j:
                stops.update(bad)
            stages.append(dict(n=len(reached),accepted=sum(r['accepted'] for r in reached),errors=dict(Counter(bad))))
        scores.append(dict(result,setting=setting,stages=stages))
    summary = dict(
        calls=sum(r['calls'] for r in scores),late=sum(r['late'] for r in scores),
        worst_ms=max(r['max_ms'] for r in scores),counts=[sum(r['stages'][i]['n'] for r in scores) for i in range(5)],
        most={k:max(r[k] for r in scores) for k in ('refs','below','accurate','reached','clean')},
        eligible=[r['setting'] for r in scores if r['passed']],post_refusals=dict(stops))
    emit(OUT/'scores.json',scores)
    report = dict(summary,lock=pin,scores=sha(OUT/'scores.json'),new_families=0,qualification=False,authority=False)
    emit(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--score')
    args = cli.parse_args()
    score(args.score) if args.score else predict()
