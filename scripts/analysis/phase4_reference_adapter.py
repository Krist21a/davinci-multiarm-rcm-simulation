"""Exercise the deployed optical reference path on new and historical sensor packets, no motion."""
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_entry_interpolation as recent
import phase4_entry_raster as earlier
from phase4_entry_interpolation import ROOT,HOME,DATA,read,sha,check,emit,lock,load_slot,TRIAL_NAMES,SLOTS
from phase4_entry_raster import host,study,trial

ID = 'phase4_reference_adapter_v1'
OUT = DATA/ID
WORKER = recent.WORKER.with_name('phase4_reference_adapter_worker.py')
OLD = HOME/earlier.ID
NEW = HOME/recent.ID
PINS = ('b8a96c7587988e4d5cff8ca2ee252077d7f44752483137f266ad8cc836873f4c',
        '825042fb19ec039ebebc6508c9e689045fe88ac4299bcf7cc6fb89f5d1cbb2f8')
KEYS = [k+'/'+n for k,n in earlier.NAMES]+[k+'/'+n for k in TRIAL_NAMES for n in SLOTS]


def plan():
    files = [Path(__file__),WORKER,earlier.WORKER,Path(earlier.__file__),Path(host.__file__),
             Path(study.__file__),recent.WORKER,Path(recent.__file__)]
    for folder,pin in zip((OLD,NEW),PINS,strict=True):
        r = read(folder/'summary.json')
        check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==r['scores']
              and sha(folder/'lock.json')==r['lock'],'changed parent')
        files.extend([folder/'summary.json',folder/'scores.json'])
    check(read(NEW/'start.json')==recent.plan() and read(NEW/'summary.json')['chosen']=='axis'
          and read(OLD/'summary.json')['passed'] and len(set(KEYS))==len(KEYS)==92,'changed selection')
    return dict(id=ID,keys=KEYS,parents=list(PINS),mode='axis',
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Reset the actual isolated wide adapter and discard the token after every exposure. '
               'Use the measured native packet at 0.30 m including all available cut images as '
               'negative challenges. No narrow, postcut recognition or motion change. Require '
               'all 48 earlier and 44 recent intact reads, zero false intact among 44 earlier and '
               '123 recent cut frames, exact matching to the registered dominant-axis trial on '
               'every recent frame and no reader error. Report latency separately. No Q credit.')


def observations(key):
    name,slot = key.split('/')
    if name in TRIAL_NAMES:
        folder,files,d,_ = load_slot(name,slot)
        for tag in recent.VISITS:
            if tag in d:
                yield tag,d[tag],recent.image(folder,files,d,tag)[0]
    else:
        check(sha(DATA/name/'lock.json')==sha(HOME/name/'lock.json'),'changed archived source')
        d,frames = earlier.images(name,slot)
        for tag,images in frames.items():
            yield tag,d[tag],earlier.base.response(*images,earlier.REFERENCE)


def predict():
    initial = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',initial)
    rows = {}
    with study.channel(WORKER)() as pipe:
        for key in KEYS:
            item = rows[key] = {}
            for tag,frame,pixels in observations(key):
                check(pipe.request(dict(reset=True))==dict(reset=True),'stale session')
                R,t = trial.sensor.validate_camera(frame)
                h = host.optics.fingerprint(pixels)
                start = perf_counter_ns()
                out = host.wide_read(pipe,pixels,(0,4),True,dict(R=R,t=t))
                check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),
                      'token not discarded')
                item[tag] = dict(report=out,ms=(perf_counter_ns()-start)*1.e-6,digest=h)
    check(initial==plan(),'source changes')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,items,history):
    data = {}
    for tag,frame,pixels in observations(key):
        rec = items[tag]
        r,h = rec['report'],rec['digest']
        check(host.optics.fingerprint(pixels)==h and r['R']==frame['cam_R'] and r['t']==frame['cam_t']
              and r['state']=='READ' and r['reference'] is True and (r['epoch'],r['tick'])==(0,4)
              and r['attempt_at_pause']==1 and r['retry_cause'] is None and r['focal']==earlier.base.window.FOCAL,
              'wrong optical read')
        if key in history:
            p = history[key][tag]
            check(p['digest']==h and (p['prefix']==0)==(tag=='pair'),'wrong history')
            expected = p['tests']['axis']['intact']
        else:
            expected = tag=='pair'
        data[tag] = dict(expected=expected,raw=r['raw_action'],action=r['action'],reason=r['reason'],
                         ms=max(rec['ms'],r['wall_ms'],r['ready_to_reply_ms']),digest=h)
    check(list(data)==list(items),'mismatched sequence')
    return data


def summarize(rows):
    check(list(rows)==KEYS,'missing attempt')
    groups = {}
    for name,keys in (('earlier',KEYS[:48]),('recent',KEYS[48:])):
        refs = [rows[k]['pair'] for k in keys]
        posts = [v for k in keys for t,v in rows[k].items() if t!='pair']
        items = refs+posts
        check(all(r['ms']>0. and len(r['digest'])==64 for r in items),'invalid frame')
        groups[name] = dict(initial=len(refs),post=len(posts),
            intact=sum(r['action']==r['raw']=='UNCUT' for r in refs),
            false_intact=sum('UNCUT' in (r['action'],r['raw']) for r in posts),
            disagree=sum(r['expected']!=(r['raw']=='UNCUT') for r in items),
            errors=sum(r['reason'] in ('unexpected_inference_error','read_inference_error')
                       or r['raw'] not in ('UNCUT','UNKNOWN','BELOW_CERT') for r in items),
            timely=sum(r['ms']<=200. for r in items))
    passed = all(v['initial']==v['intact'] and v['post']==count and not
                 (v['false_intact'] or v['disagree'] or v['errors'])
                 for v,count in zip(groups.values(),(44,123),strict=True))
    return dict(groups=groups,passed=passed,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed reads')
    history = read(NEW/'scores.json')
    rows = {k:grade(k,v,history) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
