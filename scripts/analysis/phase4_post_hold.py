"""Test the original two-sided HOLD on the exact first-cut REVIEW rays. No control path."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_inward_review as live
from run_phase4_inward_review import ROOT,DATA,HOME,read,sha,emit,check,SLOTS,sensor
import phase4_wide_window as window
import s2b_m6a_online_observer as frozen

ID = 'phase4_post_hold_v1'
OUT = DATA/ID
GROUPS = (live.previous.previous.previous,live.previous.previous,live.previous,live)
PINS = ('7408ae751c28763f274b67fe08e19d9f9800869e9f1f2ac2652a87774e093e80',
        '5061c7803adc269ba3f31b0b4dcbca884e9642e6466c707a0dbf35cf5d89e70c',
        'bd5b4dae4e79e1c83ed35783fee32813d9f7010873dbc96aa84dda0b8783232d',
        'b74a687b93bef56136d0ef4bb8e1af46fd1a7fcb1fcebd2e8c701adb0085bdf5')
MISSING = ((0,3),(2,3),(3,0),(3,2))
NAMES = [m.ID+'/'+s for m in GROUPS for s in SLOTS]
# The HD checkpoint overrides the generic row labels in frozen.optical_bindings.
ROWS = [4,5,6,7]
PAIRS = [[1,22],[1,14],[9,22]]


def registration():
    files = [Path(__file__),Path(window.__file__),Path(sensor.__file__),Path(sensor.visibility.first.__file__),
             sensor.WORKER,Path(frozen.__file__)]
    files += [sensor.WORKER.with_name(k+'.py') for k in
              ('s2q2_pipe_v1','s2o1_local_pipe_v1_5','s2b_m6a_worker_v2','s2u3a_outboard_reader_v2',
               's2u3a_outboard_net_v2','s2c_optical_assets_v1','detector_v4_1','s1b_planes_v4','slit_lip_track_net_v4')]
    window.verify_camera(*window.VIEW)
    check(sensor.host.K[2:]==(window.FOCAL,.30) and live.camera.VIEWS['wide']==window.VIEW
          and sha(frozen.CHECKPOINT)==frozen.CHECKPOINT_SHA256,'changed camera or model')
    for i,(m,pin) in enumerate(zip(GROUPS,PINS,strict=True)):
        folder = HOME/m.ID
        lock = read(folder/'lock.json')
        summary = read(folder/'audit/summary.json')
        check(sha(folder/'audit/summary.json')==pin and summary['physical']==sha(folder/'lock.json')
              and lock['registration.json']==sha(folder/'registration.json')
              and summary['lock']==sha(folder/'audit/lock.json') and summary['scores']==sha(folder/'audit/scores.json')
              and read(folder/'registration.json')['binding']['seed_base']==4241012+4*i,'changed trial')
        for key in ('registration','lock','audit/summary','audit/scores','audit/lock'):
            p = folder/(key+'.json')
            check(sha(p)==sha(m.OUT/(key+'.json')),'different archive')
            files.append(p)
        for j,s in enumerate(SLOTS):
            check(s+'/sweep/01_arrival_wide.npz' in lock and
                  (s+'/sweep/01_park_wide.npz' in lock)==((i,j) not in MISSING),'wrong history')
    return dict(id=ID,sources={f.relative_to(ROOT).as_posix():sha(f) for f in files},model=frozen.CHECKPOINT_SHA256,
                names=NAMES,missing=[GROUPS[i].ID+'/'+SLOTS[j] for i,j in MISSING],parents=list(PINS),
                design='Diagnostic only. Use the unchanged optical HOLD at calibrated REVIEW pitch on the '
                       'raw noisy wide RGB-D without the slit-reader color response. Observe 16 separate '
                       'references, 12 genuine post-cut images and all 16 uncut controls from the next '
                       'cohort at identical mount and view. Test empty depth at each reference and after '
                       'every real cut. Never replace an absent exposure. Lock before opening support '
                       'arrays. Compare the very same rows and column pair against independent physical '
                       'width deltas at steps 144 and 249. Require all available readings in band, '
                       'physical agreement, every missing-depth control refused and every call <=200 ms. '
                       'A usable reference by itself is never evidence of tracking. No additional '
                       'exposure, actuator, command, qualification or end-to-end timing claim.')


def frame(m,name,post):
    folder = m.OUT/name
    lock = read(m.OUT/'lock.json')
    check(sha(folder/'run.json')==lock[name+'/run.json'],'unbound event')
    log = read(folder/'run.json')
    row = log['second' if post else 'pair']
    tag = 'park' if post else 'arrival'
    check(log['slot']==name and row['work']['stamp']==row['stamp'] and row['work']['closures']==int(post)
          and row['sensor']==row['work']['sensor'],'wrong review')
    pose = sensor.validate_camera(row)
    with patch.object(sensor,'OUT',m.OUT),patch.dict(sensor.packet.VIEWS,live.camera.VIEWS):
        rgb,z,valid = sensor.load(folder,tag,1,'wide',row['frames'],lock)
    check(rgb.shape==(512,512,3) and z.shape==(512,512) and np.array_equal(z>0.,valid)
          and valid.any() and z.max()<.30,'wrong optical input')
    return (rgb,z),pose,float(row['stamp'])


def images(i,j):
    name = SLOTS[j]
    a,pose,t = frame(GROUPS[i],name,False)
    b,control,u = frame(GROUPS[(i+1)%len(GROUPS)],name,False)
    def same(other):
        return all(np.allclose(x,y,rtol=0.,atol=1.e-8) for x,y in zip(pose,other,strict=True))
    check(same(control) and abs(t-u)<1.e-7,'unaligned control')
    cases = dict(reference=(a,a),uncut=(a,b),absent=((a[0],np.zeros_like(a[1])),)*2)
    if (i,j) not in MISSING:
        c,after,v = frame(GROUPS[i],name,True)
        check(same(after) and abs(v-t-5.25)<1.e-7,'unaligned post')
        cases.update(post=(a,c),lost=(a,(c[0],np.zeros_like(c[1]))))
    return cases


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,sensor.WORKER) as ask:
        for i,m in enumerate(GROUPS):
            for j,name in enumerate(SLOTS):
                record = rows[m.ID+'/'+name] = {}
                for role,pair in images(i,j).items():
                    t0 = perf_counter_ns()
                    ids = [sensor.optics.fingerprint(p) for p in pair]
                    reply = ask(window.FOCAL,pair)
                    record[role] = dict(ids=ids,reply=reply,ms=(perf_counter_ns()-t0)*1.e-6)
            print(m.ID,flush=True)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)

def support(i,j,post):
    m,name = GROUPS[i],SLOTS[j]
    path = m.OUT/name/'support.npz'
    check(sha(path)==read(m.OUT/'lock.json')[name+'/support.npz'],'changed support')
    with np.load(path,allow_pickle=False) as data:
        nodes = data['nodes']
    score = read(HOME/m.ID/'audit/scores.json')[name]
    steps = score['support']['steps']
    check(nodes.shape==(steps,14,24,3) and steps>=144 and np.isfinite(nodes).all()
          and all(score['support'][a]['deepest_mm']>=2.5 for a in ('psm1','psm3'))
          and (not post or (steps==249 and score['bite']['exact_three'] and score['closures']==1)),
          'unverified support')
    return nodes[248 if post else 143]


def action(delta,mad):
    if mad>.15:
        return 'dispersion'
    return 'would_pull' if delta>.12 else 'overstretch_veto' if delta<-.12 else 'in_band'


def grade(m,before,after):
    rows,pair = m['rows'],m['pair']
    if pair is None:
        check(m['action']=='missing' and not rows and m['e_out_mm'] is None and m['MAD_out_mm'] is None,
              'invented width')
        return None
    check(pair in PAIRS and 3<=len(rows)<=4 and rows==sorted(set(rows)) and set(rows)<=set(ROWS),
          'wrong HD support points')
    a,b = [np.asarray(m[k],float) for k in ('ref_mm','cur_mm')]
    check(a.shape==b.shape==(len(rows),) and np.isfinite([a,b]).all(),'invalid span')
    def measure(width):
        value = float(np.median(width))
        return value,float(np.median(np.abs(width-value)))
    delta,mad = measure(a-b)
    check(m['e_out_mm']==delta and m['MAD_out_mm']==mad and action(delta,mad)==m['action'],
          'inconsistent decision')
    def span(nodes):
        return 1000.*np.linalg.norm(nodes[rows,pair[0]]-nodes[rows,pair[1]],axis=1)
    truth,dispersion = measure(span(before)-span(after))
    return dict(width_deficit_mm=truth,mad_mm=dispersion,error_mm=delta-truth,
                action=action(truth,dispersion),agrees=action(truth,dispersion)==m['action'])


def one(i,j,records):
    sources = images(i,j)
    check(list(records)==list(sources),'missing or added exposure')
    first = records['reference']['reply']
    base = support(i,j,False)
    results = {}
    for key,pair in sources.items():
        event = records[key]
        reply = event['reply']
        single = key in ('reference','absent')
        ids = [sensor.optics.fingerprint(p) for p in pair]
        check(ids==event['ids'] and (ids[0]==ids[1])==single and (reply['current'] is None)==single
              and 0.<event['ms'] and np.isfinite(event['ms']),'wrong optical packet')
        if not single:
            check(all(reply[k]==first[k] for k in ('facts','measurement')),'reference drift')
        sample = reply if single else reply['current']
        result = sensor.visibility.inspect(sample)
        m = sample['measurement']
        if key in ('lost','absent'):
            check(not result['lifted'] and result['action']=='missing','accepted absent depth')
            physical = None
        else:
            other = base if single else support((i+1)%len(GROUPS),j,False) if key=='uncut' else support(i,j,True)
            physical = grade(m,base,other)
        results[key] = dict(result,pair=m['pair'],ms=event['ms'],ids=ids,physical=physical)
    return results


def summarize(rows):
    check(list(rows)==NAMES,'missing trial')
    for n,row in enumerate(rows.values()):
        want = ['reference','uncut','absent']+([] if divmod(n,4) in MISSING else ['post','lost'])
        check(list(row)==want,'changed comparison set')
        start = row['reference']['ids'][0]
        control = rows[NAMES[(n+4)%len(NAMES)]]['reference']['ids'][0]
        check(row['reference']['ids']==[start,start] and row['uncut']['ids']==[start,control]
              and start!=control and row['absent']['ids'][0]!=start and
              ('post' not in row or (row['post']['ids'][0]==row['lost']['ids'][0]==start and
                                     row['post']['ids'][1]!=row['lost']['ids'][1])),'wrong comparison')
    report = {}
    good = True
    for key in ('reference','uncut','post','absent','lost'):
        items = [r[key] for r in rows.values() if key in r]
        negative = key in ('absent','lost')
        check(len(items)==(12 if key in ('post','lost') else 16),'wrong denominator')
        counts = Counter()
        errors = []
        for item in items:
            name = item['action']
            physical = item['physical']
            check((name=='missing')==(physical is None) and item['good']==(name=='in_band')
                  and np.isfinite(item['ms']) and item['ms']>0.,'invalid measurement')
            if physical:
                check(not negative and physical['agrees']==(name==physical['action']),'wrong width comparison')
                errors.append(abs(physical['error_mm']))
            counts[name] += 1
            good &= (name=='missing' if negative else name=='in_band' and physical['agrees']) and item['ms']<=200.
        report[key] = dict(n=len(items),actions=dict(counts),comparable=len(errors),
                           same_action=sum(bool(r['physical'] and r['physical']['agrees']) for r in items),
                           max_error_mm=max(errors,default=None),max_ms=max(v['ms'] for v in items))
    return dict(report,calls=sum(v['n'] for v in report.values()),missing_post=len(MISSING),
                passed=bool(good),authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==NAMES,'incomplete history')
    rows = {name:one(*divmod(n,4),predictions[name]) for n,name in enumerate(NAMES)}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        for n in range(len(NAMES)):
            images(*divmod(n,4))
        print('verified',plan['id'],len(plan['sources']),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
