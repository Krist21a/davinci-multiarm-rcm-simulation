"""Recover one missing side-wall depth only on the last passive HOLD. No motion or authority."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_return_support as history
import phase4_return_wall as optical
import phase4_resume_timeline as resumed
from phase4_return_support import HOME,DATA,SLOTS,read,sha,emit,check,replay,load_slot,hold
from phase4_second_session import io,SHAPE,source,CHOICE
from phase4_chain_replay import old,chain,live
from phase4_second_registration_replay import ROOT,first
from phase4_resume_surface import sensor

ID = 'phase4_return_wall_v1'
OUT = DATA/ID
STUDIES = history.former.STUDIES[1:4]+history.STUDIES
PINS = history.former.PINS[1:4]+history.PINS
TAGS = history.WINDOWS['3']
NEG = ('blank','reused','missing','jump','short','long','wrong_face','active','bad_motion')


def registration():
    for study,pin in zip(STUDIES,PINS,strict=True):
        root = HOME/study
        report = root/('resume' if 'resume' in study else 'chain')/'summary.json'
        info = read(report)
        check(sha(report)==pin and sha(root/'lock.json')==info['physical']
              and sha(report.with_name('scores.json'))==info['scores'],'different trial')
    prior = HOME/history.ID/'summary.json'
    check(sha(prior)=='999b2c9c363a1816a5636dbd9925fb7065b905e156345442ca7cf47a69a8527b','changed return analysis')
    files = [Path(__file__),prior,optical.WORKER,optical.hold.WORKER,
             ROOT/'scripts/learn/s2u3a_outboard_reader_v2.py',ROOT/'scripts/learn/s1b_planes_v4.py',
             ROOT/'scripts/vision/phase4_plain_read.py']
    files.extend(Path(m.__file__) for m in (optical,optical.terminal,resumed,history,source,
                                          optical.terminal.current.supplement.primary,sensor,hold))
    return dict(id=ID,studies=STUDIES,pins=list(PINS),slots=SLOTS,negative=list(NEG),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Development after inspecting the two missed V2/V4 returns. Include every registered '
          'passive pair from chain V8-10 and resume V2-5. Keep all absent opportunities. Independent '
          'optical worker, unchanged direct tracks, visibility and depth criteria. Only at tick 36, '
          'when one of the same three previously visible left rays is missing depth, fit its measured '
          'side wall with the native robust inverse-depth plane. Require two-direction flow, current '
          'centre depth, consecutive ray identity, stationary relative measurement, distinct rows and '
          'no request for traction. Compare to all original decisions and closed blade readings. Seal '
          'before grading against the exact material rows and outer span. Require both missing cases '
          'recovered with no lost permissions, no false passive permission, reduced width error on '
          'both, and no accepted negative. Distinguish passive no-pull from full action agreement. '
          'Include raw blank depth, repeated identity, missing or shifted sample, +/-0.7 mm measured '
          'width, mislabelled wall, active request and adjacent motion veto. No physical slip validation.')


def challenges(ask,packets,event):
    a,b,c = packets
    r = ask.call(CHOICE,(a,c))
    samples = r.pop('wall_samples')
    x,y = ask(CHOICE,(a,b)),ask(CHOICE,(b,c))
    proof = event['reply']['wall']
    args = [r,x,y,samples,proof['ids']]
    check(optical.replace(*args)==event['reply'],'decision not reproducible')
    blank = ask.call(CHOICE,(a,(c[0],np.zeros_like(c[1]))))
    outcomes = dict(blank=blank['current']['measurement']['action']=='missing' and
                    not any(s['xyz'] for s in blank.get('wall_samples',[])))
    for variant in NEG[1:]:
        q,p,adj,items,ids = deepcopy(args)
        item = next(s for s in items if s['row']==proof['sample']['row'])
        if variant=='reused':
            ids[-1] = ids[1]
        elif variant=='missing':
            item['centre_m'] = 0.
        elif variant=='jump':
            item['pixel'][1] += 3.
        elif variant in ('short','long'):
            xyz = np.array(q['current']['facts']['xyz'])
            left = np.array(p['current']['facts']['xyz'])[:,0]
            for j in proof['rows']:
                i = j-4
                axis = xyz[i,2]-left[i]
                xyz[i,2] += (.0007 if variant=='long' else -.0007)*axis/np.linalg.norm(axis)
            q['current']['facts']['xyz'] = xyz.tolist()
        elif variant=='wrong_face':
            item['on_wall'] = False
        elif variant=='active':
            q['current']['measurement'].update(action='would_pull',usable=True)
        elif variant=='bad_motion':
            adj['current']['measurement'].update(action='dispersion',usable=False)
        try:
            optical.replace(q,p,adj,items,ids)
        except ValueError:
            outcomes[variant] = True
        else:
            outcomes[variant] = False
    return outcomes


def predict_slot(study,slot,ask,eye,model):
    folder,files,d,station = load_slot(study,slot)
    cycle = d['cycles'].get('3',{})
    if TAGS[0] not in cycle.get('hold',{}):
        return {}
    check(all(k in cycle['hold'] for k in TAGS) and d['closures']==4,'incomplete return')
    def frame(k):
        raw = old.frame(folder,k,files[slot+'/'+k+'.npz'])
        row = d['observations'].get(k) or d[k]
        check(old.optics.fingerprint(raw)==row['digest'] and np.array_equal(raw[1]>0,raw[2]),
              'unbound current packet')
        for part in raw:
            part.flags.writeable = False
        return raw
    def crop(k):
        return source.select(frame(k)[:2],source.axes(CHOICE))
    ref = crop('arrival')
    prev = crop(chain.adjacent(3,6))
    result = {}
    for i,tag in enumerate(TAGS):
        raw = frame(tag)
        original = cycle['hold'][tag]
        _,current,event = optical.observe(35+i)(ask,ref,prev,raw,True)
        changed = 'wall' in event['reply']
        check(original['ids']==event['ids'] and event['passive']['requested_m']==0.,'changed input')
        if changed:
            check(i==1 and event['reply']['wall']['original']==original['initial_reply']['current']
                  and event['reply']['wall']['previous']==result[TAGS[0]]['current']
                  and not original['passive']['accepted'],'wrong recovered ray')
        else:
            check(original['reply']==event['reply'] and original['passive']==event['passive'],
                  'changed unmodified packet')
        eye.reset()
        chart = live.eyes.capture(eye,raw)
        test = resumed if 'resume' in study else chain
        try:
            blade = test.inspect(d[tag],chart,cycle['proof'],3,i+6,station,model)
        except ValueError:
            blade = None
        if not changed:
            check(blade==d[tag].get('decision'),'changed blade reading')
        result[tag] = dict(current=event['reply']['current'],old=original['reply']['current']['measurement'],
                ids=event['ids'],accepted=event['passive']['accepted'],prior=original['passive']['accepted'],
                timing=event['timing'],changed=changed,blade=blade is not None,tick=d[tag]['steps'],
                proof=event['reply'].get('wall'),negative=challenges(ask,(ref,prev,current),event) if changed else {})
        prev = current
    return result


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model = first.reach.constants()[0]
    with (patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),
          patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),
          optical.channel(source.sensor.ADAPTER.v.optical.PY,optical.hold.WORKER) as ask,
          sensor.channel(*first.archive.constants()) as eye):
        rows = {s+'/'+k:predict_slot(s,k,ask,eye,model) for s in STUDIES for k in SLOTS}
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,record):
    study,slot = key.split('/')
    path = DATA/key/'support.npz'
    check(sha(path)==read(HOME/study/'lock.json')[slot+'/support.npz'],'unbound geometry')
    with np.load(path,allow_pickle=False) as z:
        xyz = z['nodes']
    result = {}
    for tag,item in record.items():
        view = item['current']['measurement']
        a,b = xyz[143],xyz[item['tick']-1]
        def span(x):
            return 1000.*np.linalg.norm(x[4:8,1]-x[4:8,22],axis=1)
        delta = span(a)-span(b)
        e = float(np.median(delta))
        mad = float(np.median(abs(delta-e)))
        physical = hold.grade(view,a,b)
        old_value = hold.grade(item['old'],a,b)
        proof = item['proof']
        result[tag] = dict(accepted=item['accepted'],prior=item['prior'],ids=item['ids'],
                  timing=item['timing'],changed=item['changed'],blade=item['blade'],negative=item['negative'],
                  sample=proof['sample'] if proof else None,rows=view['rows'],action=view['action'],
                  estimate_mm=view['e_out_mm'],mad_mm=view['MAD_out_mm'],physical=physical,
                  prior_error_mm=old_value['error_mm'] if old_value else None,outer_mm=e,outer_mad_mm=mad)
    return result


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in STUDIES for k in SLOTS],'different schedule')
    all_views,changed = [],[]
    unsafe,lost = 0,0
    for pair in rows.values():
        if not pair:
            continue
        check(list(pair)==TAGS and pair[TAGS[0]]['ids'][0]==pair[TAGS[1]]['ids'][0]
              and len({i for r in pair.values() for i in r['ids']})==3,'missing passive frame')
        for tag,r in pair.items():
            all_views.append(r)
            m = r['physical']
            check(r['timing']==optical.terminal.CLOCK.assess(r['accepted'],r['timing']['ms'])
                  and r['action']==hold.action(r['estimate_mm'],r['mad_mm'])
                  and abs(r['estimate_mm']-m['width_deficit_mm']-m['error_mm'])<1.e-9,
                  'different width or time')
            good = optical.terminal.no_pull(m['action'],m['width_deficit_mm'],m['mad_mm'])
            good &= abs(r['outer_mm'])<=.12 and r['outer_mad_mm']<=.15
            unsafe += int(r['accepted'] and not good)
            lost += int(r['prior'] and not r['accepted'])
            if r['changed']:
                check(tag==TAGS[1] and not r['prior'] and list(r['negative'])==list(NEG)
                      and len(r['rows'])==3 and r['sample']['row'] in r['rows']
                      and r['sample']['on_wall'] and abs(r['sample']['xyz'][2]-r['sample']['centre_m'])<=.003
                      and np.linalg.norm(optical.ray(r['sample']['xyz'])-r['sample']['pixel'])<=1.e-5,
                      'unverified restored wall')
                changed.append(r)
            else:
                check(r['prior']==r['accepted'] and not r['negative'] and r['sample'] is None,'different verdict')
    success = sum(v['accepted'] and v['blade'] and abs(v['physical']['error_mm'])<abs(v['prior_error_mm'])
                  and all(v['negative'].values()) for v in changed)
    return dict(slots=len(rows),views=len(all_views),prior=sum(r['prior'] for r in all_views),
            accepted=sum(r['accepted'] for r in all_views),modified=len(changed),improved=success,
            negative_rejections=sum(sum(r['negative'].values()) for r in changed),lost=lost,unsafe=unsafe,
            action_matches=sum(r['physical']['agrees'] for r in all_views),
            timely_200_ms=sum(r['timing']['timely_200_ms'] for r in all_views),
            passed=len(all_views)==30 and len(changed)==success==2 and unsafe==lost==0,
            authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'unsealed optical observations')
    rows = {k:grade(k,v) if v else {} for k,v in read(OUT/'predictions.json').items()}
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed comparison')
        score(sys.argv[2])
