"""Image-only ambiguity check. Lock joint peaks before assessing any geometric correspondence."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_ninth_joint as joint
import phase4_ninth_rays as prior
from phase4_ninth_rays import profile,trial,HOME,ROOT,DATA,read,sha,check,emit,lock,GRID,HD,K,SCALE,eye,contour

ID = 'phase4_ninth_joint_v1'
OUT = DATA/ID
PIN = '42b7daf7b22e24afef3674bb5daabec39f25e52bcc3820cd651b628901fe8038'


def plan():
    cfg = prior.plan()
    p = HOME/prior.ID
    check(sha(p/'summary.json')==PIN and sha(prior.OUT/'lock.json')==read(p/'summary.json')['lock']
          and lock(prior.OUT)==read(prior.OUT/'lock.json') and read(p/'start.json')==cfg,'unbound template')
    paths = dict(cfg['inputs'])
    for f in (Path(__file__),Path(joint.__file__)):
        paths[f.relative_to(ROOT).as_posix()] = sha(f)
    return dict(id=ID,source=PIN,inputs=paths,models=cfg['models'],authority=False,qualification=False,
        independent_trials=0,design='Development after seeing all eight loaded frames rejected by '
        'column 9 and qualitatively checking competing peaks. Retain both original templates. '
        'Infer one image offset from at least three measured loaded spans using the station '
        'fraction 5/13. Require a unique original 14 peak. Average simultaneous 9 and shifted '
        '14 responses. Keep original 0.80 score, 0.03 margin, require each score at least 0.80 '
        'and within 4 HD pixels of the observed 14 association. Test the opposite sign as a '
        'negative. Freeze all points before evaluation, retain original 14 scores and previous '
        'tests. Require no reversed reading, no lost matched pairs and three accurate common '
        'rows with median absolute motion error <=0.12 mm at all four V4 endpoints before '
        'investigating optical cycle checks. No replacement of prior direct readings or vetoes.')


def observe(frame,models,d):
    left,right = joint.responses(frame[0][GRID],models)
    points = [joint.pair(a,b,d) for a,b in zip(left,right,strict=True)]
    reversed_hits = [joint.pair(a,b,-d) is not None if d is not None else False
                     for a,b in zip(left,right,strict=True)]
    info = []
    for a in left:
        y,x = np.unravel_index(a.argmax(),a.shape)
        yy,xx = np.indices(a.shape)
        outside = (yy-y)**2+(xx-x)**2>16
        info.append([float(a[y,x]),float(a[y,x]-np.max(a[outside]))])
    xyz = eye.direct(frame,points,HD,K)
    check(not eye.direct((frame[0],np.zeros_like(frame[1])),points,HD,K).any(),'accepted missing depth')
    uv = [None if p is None else (K[2:]+(np.array(p)-HD[2:])*SCALE).tolist() for p in points]
    return dict(xyz=xyz.tolist(),uv=uv,blank=True,reversed_hits=reversed_hits,
                offset=None if d is None else d.tolist(),peaks=info)


def predict(pin):
    check(pin==PIN,'wrong source')
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    models = [contour.Localizer(contour.load_profile((HOME/n/'profile.json').read_bytes(),
              cfg['models'][str(j)])) for j,(n,_) in prior.MODELS.items()]
    raw = read(prior.OUT/'predictions.json')
    frames = {}
    previous = None
    for r in raw['rows']:
        key = r['group'],r['slot']
        if key!=previous:
            p,f,d = profile.keys(*key)
            delta = joint.spacing(d['hold']['arrival']['reply']['facts']['xyz'],HD)
            previous = key
        tags = [k for k,v in d.items() if k.startswith('recovery_') and isinstance(v,dict)
                and v.get('steps')==r['tick'] and 'digest' in v]
        check(len(tags)==1 and d['observations']['arrival']['digest']==r['images'][0],'different timing')
        for tag,h in zip(('arrival',tags[0]),r['images'],strict=True):
            if h not in frames:
                pix,digest = profile.archive.teeth.history.prior.frame(p,f,tag)
                check(h==digest,'changed frame')
                frames[h] = observe(pix,models,delta)
            check(frames[h]['offset']==(None if delta is None else delta.tolist()),'inconsistent loaded anchor')
    check(cfg==plan() and set(frames)==set(raw['frames']),'different observations')
    emit(OUT/'predictions.json',dict(frames=frames))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assemble(frames,reference):
    check(set(frames)==set(reference['frames']),'incomplete images')
    return dict(rows=reference['rows'],frames={h:{'9':v,'14':reference['frames'][h]['14']}
                for h,v in frames.items()})


def summarize(frames,labels,ref):
    data = assemble(frames,ref)
    truth = [{'9':a,'14':b['14']} for a,b in zip(labels,ref['truth'],strict=True)]
    result = prior.summarize(data,truth)
    ids = {r['images'][0] for r in data['rows']}
    peaks = [p for h in ids for p in frames[h]['peaks']]
    def bounds(i):
        return [min(p[i] for p in peaks),max(p[i] for p in peaks)]
    def enough(v):
        return sum(q[2]>0. for q in v['xyz'])>=3
    negative = sum(sum(f['reversed_hits']) for f in frames.values())
    lost = sum(len(a['9']['close'])>=3 and len(b['close'])<3 for a,b in zip(ref['truth'],labels,strict=True))
    return dict(results={k:r['9'] for k,r in result['results'].items()},lost=lost,reversed_hits=negative,
           references=len(ids),accepted=sum(enough(frames[h]) for h in ids),blank=len(frames),
           current=sum(enough(frames[h]) for h in frames if h not in ids),
           best=bounds(0),margin=bounds(1),screen=result['screen']['9'] and not negative and not lost,
           authority=False,qualification=False,independent_trials=0)


def score(pin):
    p = HOME/prior.ID
    def verify():
        check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and
              read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists()
              and sha(p/'scores.json')==read(p/'summary.json')['scores'],'different records')
    verify()
    frames = read(OUT/'predictions.json')['frames']
    ref = read(p/'scores.json')
    truth = prior.grade(assemble(frames,ref))
    check(all(a['14']==b['14'] for a,b in zip(truth,ref['truth'],strict=True)),'changed control')
    labels = [v['9'] for v in truth]
    result = summarize(frames,labels,ref)
    verify()
    emit(OUT/'scores.json',dict(frames=frames,labels=labels))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
