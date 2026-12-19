"""Independent pixel replay before examining the support trajectory and three material spans."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_feedback as task
import phase4_third_fixture_audit as base
from phase4_third_fixture_audit import (ROOT,HOME,sha,read,source,check,spans,lab,ARMS,KEY,START,END,ORDERS,
    SIGNS,SLOTS,edge_audit,checked_arms,read_case,prefix)

MIDPOINT = 469
TIMES = [(task.PARK,task.wide.KEYS[0],START,0),(task.MID,task.FIELD,MIDPOINT,2),(KEY,task.wide.KEYS[1],END,1)]
REGISTER = base.registration


def registration(exp,pin):
    spec = REGISTER(exp,pin)
    for mod in (task,task.eye,task.eye.aperture,task.eye.peaks,task.wide,lab,lab.policy):
        path = Path(mod.__file__)
        spec['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    spec['inputs'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    spec.update(design=read(exp.SPEC)['design'],methods=['aperture','texture','outline'],
                windows=[MIDPOINT-1,MIDPOINT,END-1,END],qualification=False,independent_trials=0)
    return spec


def observe(exp,name,files,ask):
    folder = exp.OUT/name
    d = read(source(folder,files,'run.json'))
    if not d.get('fixture',{}).get('complete'):
        return None
    def pixels(k):
        with np.load(source(folder,files,k+'.npz'),allow_pickle=False) as z:
            check(z.files==list(task.eye.FIELDS),'extra fields')
            return tuple(z[f] for f in z.files)
    a = pixels('arrival')
    check(task.eye.fingerprint(a)==d['observations']['arrival']['digest'],'changed reference')
    _,loaded = exp.adjacent.PRIMARY(ask,None,a)
    check(loaded['reply']==d['hold']['arrival']['reply'] and loaded['ids']==d['hold']['arrival']['ids'],
          'changed loading landmarks')
    frames = {k:pixels(k) for k in (task.ORIGIN,*(k for p in TIMES for k in p[:2]))}
    result = {}
    for label,(hd,field,_,_) in zip(('middle','end'),TIMES[1:],strict=True):
        view = task.assess(d,frames,hd,field)
        check(not view['choice']['cut'] and not view['choice']['release'],'unexpected authority')
        result[label] = view
    check(len(set(result['middle']['images']+result['end']['images']))==7,'stale frame')
    return result


def exposures(exp,name,d,r):
    pair = d['fourth']
    files = read(exp.OUT/'lock.json')
    for k,key,t,i in TIMES:
        hd,x = d[k],d[key]
        a,lens,stamp = x['before'],x['lens'],x['stamp']
        check(x['serial']==i and x['closures']==3 and x['steps']==t==hd['steps'] and x['anchor']==k
              and stamp==hd['stamp']==r['monitor'][t-1]['time_s'] and x['paired']==hd['digest']
              and x['entropy']==[d['seed'],START,i] and a==x['after']
              and x['clock']==task.wide.camera.assess(True,x['clock']['ms'])
              and sha(source(exp.OUT/name,files,key+'.npz'))==x['sha256'],'unbound wide frame')
        task.wide.validate(a,pair,stamp)
        check(a['head']==d[task.wide.KEYS[0]]['before']['head'] and lens['start']==stamp
              and lens['restored'] is True and task.wide.field.base.matches(lens['original'],task.wide.field.REVIEW)
              and lens['wide']==[*a['size'],a['angle']]
              and task.wide.field.base.matches(lens['final'],tuple(lens['original'])),'changed camera')
        if i:
            exp.fixture.lens.validate(hd['lens'],stamp)
            check(hd['shutter']==dict(sensor=pair['sensor'],stamp=stamp,serial=i,role='support',
                                      entropy=[d['seed'],353,i]),'unbound exposure')


# Reconstruct actual positions relative to the measured origin. Re-evaluate contact,
# slip, tissue damage and command checks on the outward AND return parts of each path.
def physical(exp,name,d,r,arrays,order):
    cfg = d['fixture']
    events = cfg['events']
    verify = d['fourth']
    parked = verify['guards'][-1]['arms']
    shutter = d[KEY]
    check(cfg['complete'] and cfg['order']==order and not cfg['authority'] and len(events)==6
          and d['closures']==3 and d['closed'] and not d['ready'] and not d['returned'] and not d['released']
          and 'withdrawal' not in d and list(d['cycles'])==['2'] and verify['accepted']
          and verify['verdict']['prefix']==7 and verify['token']==[3,29]
          and d['third_park']['steps']==START and shutter['steps']==END
          and abs(shutter['stamp']-verify['stamp']-.6)<1.e-7 and
          shutter['shutter']==dict(sensor=verify['sensor'],stamp=shutter['stamp'],serial=1,role='support',
                                   entropy=[d['seed'],353,1]),'unexpected trial or timing')
    exp.fixture.lens.validate(shutter['lens'],shutter['stamp'])
    files = read(exp.OUT/'lock.json')
    root = exp.OUT/name
    edges = edge_audit(*(read(source(root,files,k+'.json')) for k in ('uncut','final')),r)
    nodes,tcp,u,v = (arrays[k] for k in ('nodes','tcp','u','v'))
    initial = tcp[START-1]
    check(r['outcome']=='completed' and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and all(a['failures']==a['collision_blocks']==0 and a['max_drift_m']<=.0005 for a in r['rcm'])
          and len(r['monitor'])==len(r['tracking'])==len(tcp)==len(nodes)==END and
          r['effective_grip']['layer_m']==.000575 and np.allclose(cfg['initial'],initial,atol=1.e-7,rtol=0.)
          and np.allclose(cfg['axis'],u,atol=1.e-9,rtol=0.) and abs(u@u-1.)<1.e-7,
          'incomplete or unverified physical evidence')
    signs = np.asarray(SIGNS[ORDERS.index(order)])
    review = cfg['review']
    result = review['result']
    decision = result['choice']
    sides = decision['return_sides']
    check(len(sides)==2 and all(type(a) is bool for a in sides) and not decision['cut']
          and not decision['release'] and review['tick']==MIDPOINT and review['elapsed_ms']>0.,
          'invalid proposal')
    expected = 'stay' if not any(sides) else 'reverse' if sides==signs.astype(bool).tolist() else 'veto'
    check(review['action']==expected,'motion without matching proposal')
    schedule = [1,2,3]+([2,1,0] if expected=='reverse' else [3,3,3])
    recorded = r['checkpoints']['closed']['contacts']
    ids = {a:[c['node'] for c in recorded[a]] for a in ARMS}
    origins = {a:np.array([c['local_xyz'] for c in recorded[a]]) for a in ARMS}
    kept = {a:set(r['monitor'][START-1]['health'][a]['retained']) for a in ARMS}
    samples = []
    prior = parked
    for i,event in enumerate(events):
        j = START+2*i
        pos = signs*(schedule[i]*.000025)
        check(event['start']==j and event['end']==j+2 and event['before']==prior
              and event['accepted']==list(ARMS) and event['readback']
              and np.allclose(pos,event['target_m'],atol=1.e-15,rtol=0.) and
              all(np.allclose(event['after'][a]['q'],event['q'][k],rtol=0.,atol=1.e-6)
                  for k,a in enumerate(ARMS)),'unbound position')
        prior = event['after']
        checked_arms(prior,parked)
        for t in (j,j+1):
            m = r['monitor'][t]
            xyz,pose = nodes[t],tcp[t]
            q = pose[:,:,3]-initial[:,:,3]
            mm = 1000.*((q@u)*[-1.,1.])
            error = np.linalg.norm(q-np.outer(pos*[-1.,1.],u),axis=1)
            check((error<=1.e-5).all() and (np.sum(pose[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all()
                  and m['step_before']==t and m['closures']==r['tracking'][t]['closures']==3,
                  'incorrect executed posture')
            if t==j+1:
                check(np.allclose(event['proof']['displacement_mm'],mm,rtol=0.,atol=1.e-4),
                      'inconsistent feedback')
            deep = lab.policy.supports(xyz,m['contacts'],u,v,.000575)
            row = dict(tick=t+1,mm=mm.tolist(),error_mm=(1000.*error).tolist())
            for k,a in enumerate(ARMS):
                mapped = (xyz.reshape(-1,3)-pose[k,:,3])@pose[k,:,:3]
                contacts = m['contacts'][a]
                live = [c['node'] for c in contacts]
                check(len(live)==len(set(live)) and all(np.linalg.norm(mapped[c['node']]-c['local_xyz'])
                      <1.e-7 for c in contacts),'unbound active contact')
                kept[a].intersection_update(live)
                delta = mapped[ids[a]]-origins[a]
                slip = float(1000.*np.median(np.linalg.norm(delta[:,[0,2]],axis=1)))
                health = m['health'][a]
                check(slip<.15 and abs(slip-health['drift_mm'])<1.e-6 and health['state']=='stable'
                      and len(kept[a])>=3 and sorted(kept[a])==sorted(health['retained'])
                      and len(deep[a])>=2 and health['deepest_mm']>=2.5,'lost grasp or slip')
                row[a] = dict(kept=len(kept[a]),deep=len(deep[a]),drift_mm=slip,deepest_mm=health['deepest_mm'])
            samples.append(row)
    check(prior==shutter['arms'],'changed before image')
    check(d[task.MID]['arms']==events[2]['after']==events[3]['before'],'changed during decision')
    windows = {tag:[spans(nodes[143],nodes[t-2]),spans(nodes[143],nodes[t-1])]
               for tag,t in (('middle',MIDPOINT),('end',END))}
    return dict(windows=windows,edges=edges,samples=samples,initial=spans(nodes[143],nodes[START-1]),
                final=spans(nodes[143],nodes[-1]),capture_ms=shutter['capture_ms'])

def independent(view):
    # Recompute classification using the four bank differences and signed peak
    # intervals. This audit never receives an order or a grasper readback.
    widths = []
    for cut in view['views']:
        rows = [q for q in cut['sections'] if q is not None]
        distinct = all(len({tuple(r['banks'][j]) for r in rows})==len(rows) for j in range(2))
        value = None
        if len(rows)>=3 and distinct:
            w = np.array([r['right']-r['left'] for r in rows])
            check(np.isfinite(w).all() and (w>0.).all(),'invalid aperture')
            if np.median(abs(w-np.median(w)))<=.15:
                value = float(np.median(w))
        widths.append(value)
    check(view['widths']==widths,'changed aperture')
    for j,key in enumerate(('change','increment')):
        left,right = view['views'][j],view['views'][2]
        same = [(u,v) for u,v in zip(left['sections'],right['sections'],strict=True) if u and v]
        delta = view[key]
        if len(same)<3 or any(len({tuple(x[i]['banks'][a]) for x in same})!=len(same)
                              for i in (0,1) for a in (0,1)):
            check(delta['opening_mm'] is None,'interpolated missing data')
            continue
        levels = np.array([[v[k]-u[k] for k in ('left','right','width')] for u,v in same])
        estimate = np.median(levels,axis=0)
        mad = np.median(abs(levels-estimate),axis=0)
        check(mad.tolist()==delta['scatter_mm'] and
              delta['opening_mm']==(float(estimate[2]) if mad.max()<=.15 else None),'different opening change')
    sides = []
    for i,side in enumerate(('left','right')):
        probe = view['screen']['sides'][side]
        label = 'unknown'
        if probe['observed']:
            features = [probe['channels'][k] for k in ('outline','texture')]
            if all(q['mm']<0. and (q['span_px'][0]>0. if i==0 else q['span_px'][1]<0.) for q in features):
                label = 'out'
            elif all(q['peak']<.5 and q['span_px'][0]<=0.<=q['span_px'][1] for q in features):
                label = 'still'
        sides.append(label)
    level = read(HOME/'phase4_return_transfer_v1/start.json')['upper']
    inc = view['increment']
    gap,change = inc['opening_mm'],view['change']['opening_mm']
    valid = None not in (*widths,gap,change)
    wider = valid and widths[-1]>widths[1] and gap>inc['scatter_mm'][2] and (
            widths[-1]>level['proximal'] or change>level['change'])
    request = [wider and 'unknown' not in sides and q=='out' for q in sides]
    check(view['choice']==dict(wider=wider,sides=sides,return_sides=request,cut=False,release=False),
          'unreproducible proposal')
    return valid and 'unknown' not in sides


def grade(exp,name,order,pred):
    if pred is None:
        result = read(source(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
        check(result['outcome']!='completed','missing completed slot')
        return dict(order=order,complete=False,error=result.get('error'),steps=len(result.get('monitor',[])))
    d,r,arrays,images = read_case(exp.OUT,name)
    pair = prefix(exp,name,d,r,arrays,images)
    check(pair['matched'],'unmatched prefix')
    review = d['fixture']['review']
    check(pred['middle']==review['result'],'unreproducible optical decision')
    available = {k:independent(v) for k,v in pred.items()}
    exposures(exp,name,d,r)
    physical_result = physical(exp,name,d,r,arrays,order)
    expected = [bool(x) for x in SIGNS[ORDERS.index(order)]]
    views = {k:{m:q[m] for m in ('images','widths','increment','choice','change')} for k,q in pred.items()}
    return dict(order=order,complete=True,pair=pair,steps=END,physical=physical_result,views=views,
                available=available,expected=expected,action=review['action'],ms=review['elapsed_ms'])


def summarize(rows):
    check(list(rows)==list(SLOTS) and [x['order'] for x in rows.values()]==list(ORDERS),'changed cohort')
    done = [x for x in rows.values() if x['complete']]
    corrected = matched = moved = normal = alarms = veto = unknown = quiet = sides = residual = 0
    drift = []
    for x in done:
        truth = [bool(v) for v in SIGNS[ORDERS.index(x['order'])]]
        a = x['views']['middle']['choice']
        b = x['views']['end']['choice']
        p = x['physical']
        proposed = a['return_sides']
        action = 'stay' if not any(proposed) else 'reverse' if proposed==truth else 'veto'
        check(truth==x['expected'] and action==x['action'] and not (a['cut'] or a['release'] or b['cut'] or b['release'])
              and x['steps']==END and x['pair']['matched'] and all(x['pair']['flags'].values())
              and len(p['edges'])==14 and len(p['samples'])==12 and x['ms']>0.,
              'unverified intervention')
        for i,sample in enumerate(p['samples']):
            for arm in ARMS:
                z = sample[arm]
                check(sample['tick']==START+i+1 and z['drift_mm']<.15 and z['deepest_mm']>=2.5
                      and z['deep']>=2 and z['kept']>=3,'invalid contact')
                drift.append(z['drift_mm'])
        w = p['windows']
        check(all(len(w[k])==2 for k in ('middle','end')) and w['end'][-1]==p['final'],'missing window')
        ok = all(v['action']=='in_band' for step in w['end'] for v in step.values())
        stress = all(step['right']['action']=='overstretch_veto' for step in w['middle'])
        sensing = ['out' if v else 'still' for v in truth]
        sides += sum(q==j for q,j in zip(a['sides'],sensing,strict=True))
        matched += int(x['available']['middle'] and proposed==truth and a['sides']==sensing and a['wider']==any(truth))
        moved += int(action=='reverse')
        veto += int(action=='veto')
        unknown += int('unknown' in a['sides'])
        residual += int(b['wider'])
        normal += int(ok)
        alarms += int(stress)
        if any(truth):
            corrected += int(stress and action=='reverse' and ok)
        else:
            quiet += int(not stress and not a['wider'] and not any(proposed) and action=='stay' and ok)
    final_read = sum(x['available']['end'] for x in done)
    return dict(attempts=len(rows),complete=len(done),matched_prefix=sum(x['pair']['steps'] for x in done),
        images=sum(x['pair']['images'] for x in done),steps=sum(x['steps'] for x in rows.values()),
        side_matches=sides,exact=matched,unresolved=unknown,middle_alarms=alarms,reversed=moved,veto=veto,
        restored=corrected,hold=quiet,end_normal=normal,final_read=final_read,final_wider=residual,max_slip_mm=max(drift,default=None),
        timely_200_ms=sum(x['ms']<=200. for x in done),ms=[x['ms'] for x in done],
        fixture_passed=matched==normal==final_read==4 and corrected==3 and quiet==1 and not residual,
        full_cuts=0,qualification=False,independent_trials=0,release=False)


def predict(exp,pin):
    with patch.multiple(base,registration=registration,observe=observe):
        base.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(base,registration=registration,grade=grade,summarize=summarize):
        base.score(exp,pin)
