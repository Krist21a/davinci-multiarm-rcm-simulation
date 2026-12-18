"""Compare transverse support at fixed optical correspondences and with free-corner transport."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_relax_depth_effect as depth
from phase4_direct_contours import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,physical,
                                    PINS,history,K,SCALE,span,source,MODES)
import phase4_transverse_observer as optical

prior = depth.prior
ID = 'phase4_transverse_hold_v1'
OUT = DATA/ID
PIN = '2ae21a9dc084b6b29d6a934a9541c810fbcdac30b897fa85fcd861226cab2e95'
METHODS = ('euclidean','component','corner','guarded')


def plan():
    p = HOME/depth.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and sha(p/'scores.json')==s['scores']
          and sha(p/'lock.json')==s['lock'] and sha(p/'start.json')==read(p/'lock.json')['start']
          and sha(HOME/prior.ID/'summary.json')==depth.PIN and read(HOME/prior.ID/'start.json')==prior.plan()
          and sha(HOME/prior.ID/'lock.json')==read(HOME/prior.ID/'summary.json')['lock'],
          'different previous evidence')
    paths = [Path(__file__),Path(optical.__file__),Path(depth.__file__),Path(prior.__file__),
             ROOT/'scripts/vision/phase4_bisector_observer.py',ROOT/'scripts/vision/phase4_entry_direction.py']
    paths.extend(HOME/n/'audit/lock.json' for n in PINS)
    return dict(id=ID,parent=PIN,sources={f.relative_to(ROOT).as_posix():sha(f) for f in paths},
        modes=list(MODES),methods=list(METHODS),
        design='Exploratory reuse of V7 and V8. All original post-park frames, including waypoints. '
               'Compare the exact earlier joint matches in 3D and along the optical loaded width axis. '
               'Then use a sheet corner translation, re-fit depth planes and veto unless both optical '
               'axes, the metal and the corner agree in direction, with 0.15 mm axis and 0.30 mm '
               'motion disagreement limits. Keep the original length, MAD and row gates. Swap one '
               'channel at a time. Also reverse observed pairs using the transported support as the '
               'new origin. Reversal tests direction only, not an actual overstretch challenge. '
               'No independent validation, recovery, motion or qualification.')


def axes(folder,arrival):
    p = folder.parent/'audit'
    check(sha(p/'lock.json')==sha(HOME/folder.parent.name/'audit/lock.json')
          and read(p/'lock.json')==lock(p),'unsealed camera axes')
    a = read(p/'predictions.json')[folder.name]['work']['arrival']['result']
    check(a==arrival['call']['result'] and a['observed'] and a['bound']
          and a['digest']==arrival['digest'],'wrong optical axes')
    return a['u'],a['chord'][0]


def measure(ref,cur,reply,axis,old):
    anchor = np.asarray(reply['facts']['xyz'],float)
    current = np.asarray(reply['current']['facts']['xyz'],float)
    rows = {}
    for mode in MODES:
        stock = ref if mode=='jaw_only' else cur
        jaw = ref if mode=='stock_only' else cur
        inner = (anchor if mode=='jaw_only' else current)[:,2]
        rows[mode] = optical.observe(ref,stock,jaw,anchor,inner,K,SCALE,*axis)
        m = old[mode]
        rows[mode].update(euclidean=m['values']['fused'],
                          component=optical.span(m['reference'],m['fused'],axis[0]))
    rows['reverse'] = optical.observe(cur,ref,ref,rows['real']['current'],anchor[:,2],K,SCALE,*axis)
    return dict(axes=axis,results=rows)


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    check(read(HOME/prior.ID/'lock.json')==lock(prior.OUT),'changed previous predictions')
    initial = read(prior.OUT/'predictions.json')
    raw = {}
    for name in PINS:
        for slot in SLOTS:
            key = name+'/'+slot
            p,files,d,records = history(key)
            row = raw[key] = {}
            if not records:
                continue

            def frame(tag):
                path = p/(tag+'.npz')
                check(sha(path)==files[slot+'/'+path.name],'changed WORK')
                with np.load(path,allow_pickle=False) as z:
                    check(z.files==['rgb','depth','valid'],'non-optical data')
                    rgb,depth,valid = arrays = tuple(z[k] for k in z.files)
                f = d['observations'][tag] if tag=='arrival' else d[tag]
                check(np.array_equal(depth>0,valid) and np.isfinite(depth).all()
                      and source.sensor.optics.fingerprint(arrays)==f['digest'],'changed photo')
                return rgb,depth

            ref = frame('arrival')
            axis = axes(p,d['observations']['arrival'])
            for tag,event in records.items():
                cur = frame(tag)
                check(event['ids']==[source.sensor.optics.fingerprint(source.select(a,source.axes(10)))
                      for a in (ref,cur)],'changed pair')
                reply = event['reply']
                row[tag] = measure(ref,cur,reply,axis,initial[key][tag])
    check(plan()==spec,'different inputs')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(obs,axis):
    a,b = obs['reference'],obs['current']
    m,n = (optical.span(a,b,u) for u in axis)
    check(m==obs['corner'] and n==obs['chord'],'inconsistent stations')
    passed = obs['jaw'] and obs['jaw']['valid'] and optical.agrees(m,n,obs['jaw_mm'],obs['corner_mm'])
    check(obs['guarded']==(m if passed else optical.missing()),'inconsistent veto')


def grade(raw):
    check(read(HOME/prior.ID/'lock.json')==lock(prior.OUT),'wrong prior')
    previous = read(prior.OUT/'predictions.json')
    check(list(raw)==list(previous),'different series')
    rows = {}
    for key,packets in raw.items():
        p,files,d,records = history(key)
        check(list(packets)==list(previous[key])==list(records),'omitted exposure')
        row = rows[key] = {}
        if not packets:
            continue
        axis = list(axes(p,d['observations']['arrival']))
        check(sha(p/'support.npz')==files[p.name+'/support.npz'],'changed positions')
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes = f['nodes']
        def width(i):
            x = nodes[i,4:8]
            return 1000.*np.linalg.norm(x[:,1]-x[:,14],axis=1)
        for tag,packet in packets.items():
            values = packet['results']
            check(packet['axes']==axis and tuple(values)==(*MODES,'reverse'),'missing control')
            i = d[tag]['before']['tick']-1
            delta = width(143)-width(i)
            mm = float(np.median(delta))
            mad = float(np.median(abs(delta-mm)))
            entry = row[tag] = dict(expected=physical.action(mm,mad),material_mm=mm,tick=i+1)
            for mode,obs in values.items():
                verify(obs,axis)
                tests = entry[mode] = {}
                reverse = mode=='reverse'
                if not reverse:
                    old = previous[key][tag][mode]
                    check(obs['euclidean']==old['values']['fused'] and obs['component']==optical.span(
                          old['reference'],old['fused'],axis[0]),'different joint correspondences')
                for method in (('guarded',) if reverse else METHODS):
                    m = obs[method]
                    truth = None
                    if mode=='real':
                        truth = physical.grade(m,nodes[143],nodes[i])
                    elif reverse:
                        truth = physical.grade(m,nodes[i],nodes[143])
                    expected = physical.action(-mm if reverse else mm,mad)
                    tests[method] = dict(action=m['action'],mm=m['e_out_mm'],rows=m['rows'],truth=truth,
                        correct=bool(truth and truth['agrees'] and m['action']==expected))
                tests.update(jaw_mm=obs['jaw_mm'],corner_mm=obs['corner_mm'])
    return rows


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'wrong comparison')
    entries = [v for r in rows.values() for v in r.values()]

    def summary(items,mode,method):
        results = [v[mode][method] for v in items]
        report = dict(actions=dict(Counter(v['action'] for v in results)))
        if mode in ('real','reverse'):
            errors = [abs(v['truth']['error_mm']) for v in results if v['truth']]
            report.update(correct=sum(v['correct'] for v in results),
                          mae_mm=float(np.mean(errors)) if errors else None)
        return report

    groups = {}
    for label in sorted({v['expected'] for v in entries}):
        group = [v for v in entries if v['expected']==label]
        groups[label] = {mode:{k:summary(group,mode,k) for k in METHODS} for mode in MODES}
        groups[label]['reverse'] = summary(group,'reverse','guarded')
    return dict(n=len(entries),episodes=sum(bool(r) for r in rows.values()),swaps=2*len(entries),classes=groups,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
