"""Only frozen optical inputs before scoring. Shadow candidates cannot authorize recovery."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_common_strip as eye
import phase4_tooth_request as reader
import phase4_bilateral_warning_audit as archive
from phase4_bilateral_warning_audit import prior,material,HOME,ROOT,DATA,SLOTS,read,sha,check,emit,lock

ID = 'phase4_common_strip_v1'
OUT = DATA/ID
LIVE = 'phase4_optical_bursts_v1'
PIN = 'b4f343e1449f4769b2f404c0ef0505140e3776276e12c0f45dc97cc937411673'
CONTROL = '82316dc713f81a2199793b7eede724ac051fd9f2d5e27182fb3e268e8836118d'


def plan(pin):
    check(pin==PIN,'expected first batch')
    links = {archive.ID:CONTROL,LIVE+'/audit':PIN}
    for g,(k,v) in prior.PINS.items():
        links[g+'/'+k] = v
    links.update({g+'/field':v for g,v in archive.EXTRA.items()})
    for tag,h in links.items():
        p = HOME/tag
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==h==sha(DATA/tag/'summary.json') and
              s['lock']==sha(p/'lock.json')==sha(DATA/tag/'lock.json') and
              lock(DATA/tag)==read(p/'lock.json'),'changed observations')
        if '/' in tag:
            g = tag.split('/')[0]
            key = read(p/'start.json')['physical'] if g==LIVE else s['physical']
            check(sha(HOME/g/'lock.json')==key==sha(DATA/g/'lock.json'),'changed source images')
    modules = (eye,eye.original,eye.local,reader,reader.bounds,archive,prior,material)
    files = [Path(__file__),reader.SPEC,*(Path(m.__file__) for m in modules),
             ROOT/'scripts/vision/phase4_corner_depth.py',ROOT/'scripts/learn/s1b_planes_v4.py']
    return dict(id=ID,links=links,offsets=list(eye.OFFSETS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                authority=False,qualification=False,independent_trials=0,
                design='Double missing observations only. Apply the same angular offset to the two '
                'left tissue samples along the measured width direction before and after the '
                'observed corner translation. Use the three previous local radii. No interpolation '
                'at a covered centre. Require at least two complete bands, original row count, '
                'dispersion, dual axes, jaw and corner checks on every available band and a '
                'simultaneous inward optical interval. No change to prior observations or vetoes. '
                'Report unsupported suggestions also outside the eligible subset and collisions '
                'with any physical span. No quiet declaration or command.')


def observation(folder,files,ref,key,event,wide):
    image,digest = prior.frame(folder,files,key)
    reply = event['reply']
    current = reply['current']
    t = current['transverse']
    obs = t['result']
    hd = current['baseline']
    check(t['ids']==[ref[1],digest] and digest!=ref[1],'different exposure')
    inner = np.asarray(hd['facts']['xyz'])[:,2]
    result = eye.evaluate(ref[0],image,reply['facts']['xyz'],inner,t['u'],t['chord'],obs)
    label = hd['measurement']['action']
    brief = dict(jaw_mm=obs['jaw_mm'],corner_mm=obs['corner_mm'],
                 jaw=dict(valid=bool(obs['jaw'] and obs['jaw']['valid'])),
                 **{k:dict(action=obs[k]['action']) for k in ('guarded','corner','chord')})
    screen = eye.screen(label,brief,result['samples'],wide)
    return dict(images=t['ids'],hd=label,reference=brief,wide=wide,decision=screen,**result)


def direction(channels):
    if not channels:
        return 'unpaired'
    radii = reader.calibration()[1]
    values = {k:channels[k]['mm'] for k in radii}
    return reader.bounds.screen(values,radii)['labels']['combined']


def live_rows(group):
    raw = read(DATA/group/'audit/predictions.json')
    files = read(HOME/group/'lock.json')
    rows = []
    for n,x in raw.items():
        folder = DATA/group/n
        check(sha(folder/'run.json')==files[n+'/run.json'],'changed exposure record')
        d = read(folder/'run.json')
        ref = prior.frame(folder,files,'arrival')
        for i,a in enumerate(x['observations']):
            key = 'recovery_'+str(i)
            event = d[key]['event']
            if i<2:
                v = x['allocation']['samples'][i]
                channels = v['channels']
            else:
                v = x['gates'][i-1]['view']
                channels = v['measurements']
            rec = observation(folder,files,ref,key,event,direction(channels))
            check(rec['images']==a['images']==[v['images'][0],v['images'][3]],'unpaired image')
            rows.append(dict(group=group,slot=n,index=i,observation=rec))
    return rows


def predict(pin):
    cfg = plan(pin)
    records = read(archive.OUT/'predictions.json')
    rows = []
    for g,slots in records.items():
        tag = 'field' if g in archive.EXTRA else prior.PINS[g][0]
        hd = read(DATA/g/tag/'predictions.json')
        files = read(HOME/g/'lock.json')
        for n,r in slots.items():
            folder = DATA/g/n
            ref = prior.frame(folder,files,'arrival')
            series = hd[n]['hd' if tag=='field' else 'support']
            check(len(series)==len(r['samples']),'incomplete history')
            for i,item in enumerate(r['samples']):
                key = 'recovery_'+str(i)
                rec = observation(folder,files,ref,key,series[key],direction(item['channels']))
                check(rec['images']==item['images'],'changed history')
                rows.append(dict(group=g,slot=n,index=i,observation=rec))
        print(g,len(rows),flush=True)
    check(len(rows)==218,'incorrect historical cohort')
    rows += live_rows(LIVE)
    check(len(rows)==230 and cfg==plan(pin),'different cohort')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def physical(raw):
    rows = []
    cache = {}
    for item in raw:
        g,n,i = item['group'],item['slot'],item['index']
        if (g,n) not in cache:
            files = read(HOME/g/'lock.json')
            p = DATA/g/n
            check(all(sha(p/k)==files[n+'/'+k] for k in ('run.json','support.npz')),'changed ground truth')
            with np.load(p/'support.npz',allow_pickle=False) as f:
                cache[g,n] = read(p/'run.json'),f['nodes']
        d,x = cache[g,n]
        q = d['recovery_'+str(i)]
        t = q['steps']
        check(q['digest']==item['observation']['images'][1] and 353<=t<=len(x),'unpaired scoring')
        spans = material.spans(x[143],x[t-1])
        rows.append(dict(item,tick=t,geometry=sha256(x[t-1].tobytes()).hexdigest(),spans=spans))
    return rows


def summarize(rows):
    result = {}
    for label in ('history','burst'):
        seq = [r for r in rows if (r['group']==LIVE)==(label=='burst')]
        for r in seq:
            a = r['observation']
            check(a['decision']==eye.screen(a['hd'],a['reference'],a['samples'],a['wide'])
                  and [s['offset'] for s in a['samples']] in ([],list(eye.OFFSETS))
                  and len(a['images'])==len(set(a['images']))==2 and
                  list(r['spans'])==['left','right','full'],'different observation')
            for s in a['samples']:
                for m in (s['primary'],s['chord']):
                    if m['usable']:
                        check(3<=len(m['rows'])<=4 and m['rows']==sorted(set(m['rows']))
                              and m['MAD_out_mm']<=.15 and m['action']==eye.original.action(m['e_out_mm']),
                              'insufficient material observations')
        def flag(r,k):
            return r['observation']['decision'][k]
        def valid(r):
            return all(x['action']==eye.PULL for x in r['spans'].values())
        considered = [r for r in seq if flag(r,'candidate')]
        positive = [r for r in seq if flag(r,'supported') and flag(r,'inward')]
        result[label] = dict(total=len(seq),unique=len({r['geometry'] for r in seq}),
            eligible=sum(flag(r,'eligible') for r in seq),proposed=len(considered),
            incorrect=sum(not valid(r) for r in considered),if_used_alone=len(positive),
            alone_incorrect=sum(not valid(r) for r in positive),
            unique_proposed=len({r['geometry'] for r in considered}),
            metal=sum(any(a[2]=='metal' for a in r['observation']['reasons']) for r in seq))
    return dict(results=result,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(PIN)
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
              cfg==read(OUT/'start.json') and not (OUT/'scores.json').exists(),'changed optical seal')
    verify()
    rows = physical(read(OUT/'predictions.json'))
    result = summarize(rows)
    verify()
    emit(OUT/'scores.json',dict(records=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply archive or prediction seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
