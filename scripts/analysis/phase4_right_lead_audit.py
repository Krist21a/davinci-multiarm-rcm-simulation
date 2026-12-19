"""Grade a paired intervention only after both optical replays have been locked."""
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_dual_confirmation_audit as dual
from phase4_dual_confirmation_audit import baseline,check,read,sha,ROOT,HOME,SLOTS
from phase4_support_resume_audit import ARMS

ORIGINAL = dual.plan
LIMIT = .00005


def plan(exp,pin):
    spec = ORIGINAL(exp,pin)
    spec['inputs'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return spec


def expected_steps(step):
    """Reconstruct from the signed waypoint alone. Do not reference controller allocation."""
    check(type(step) is float and (step==-.0003 or 0.<step<=.00015),'invalid waypoint')
    n = 6 if step<0. else math.ceil(step/LIMIT)
    mean = step/n
    equal = (mean,mean)
    if step<0. or n!=3 or LIMIT-mean<=1.e-15:
        return (equal,)*n
    lead = min(mean/2.,LIMIT-mean)
    return ((mean-lead,mean+lead),equal,(mean+lead,mean-lead))


def position(initial,u,travel,observed):
    sign = np.array([-1.,1.])
    actual = observed[:,:,3]-initial[:,:,3]
    difference = actual-(travel*sign)[:,None]*u
    error = np.linalg.norm(difference,axis=1)
    check(np.isfinite(observed).all() and (error<=1.e-5).all() and
          (np.sum(initial[:,:,1:3]*observed[:,:,1:3],axis=1)>.9999).all(),'incorrect physical TCP')
    return dict(displacement_mm=1000.*(actual@u)*sign,distance_mm=1000.*error)


def movement(rec,tcp,u):
    """Prove the requested displacement with every intervening physical TCP and both readbacks."""
    waypoints,records = rec['events'],rec['increments']
    initial = tcp[352]
    check(np.array_equal(rec['initial'],initial) and np.array_equal(rec['axis'],u)
          and len(waypoints)<=42 and len(records)<=156 and rec['steps']==len(tcp),
          'wrong support history')
    at,travel,index,verified = 353,np.zeros(2),0,0
    leading = 0
    def result():
        return dict(verified_pairs=verified,physical_pairs=index//2,net_mm=float(travel.mean()*1000.),
                    leading_pairs=leading,
                    actual_mm=(1000.*((tcp[-1,:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())
    def proof(rows,when):
        data = position(initial,u,travel,tcp[when-1])
        check(all(e['readback'] is e['accepted'] is True and e['end']==when
                  and abs(e['residual_mm']-data['distance_mm'][j])<1.e-8
                  and abs(e['net_mm']-data['displacement_mm'][j])<1.e-8
                  for j,e in enumerate(rows)),'wrong physical position')
    for i in range(0,len(waypoints),2):
        pair = waypoints[i:i+2]
        step,start = pair[0]['step_m'],pair[0]['start']
        check(at<=start<=len(tcp) and np.array_equal(tcp[at-1:start],
              np.broadcast_to(tcp[at-1],tcp[at-1:start].shape)) and len(pair)==2
              and all(x['start']==start and x['step_m']==step and x['first']==index
                      and x['kind']==a and x['closed'] is True and x['closures']==2
                      for a,x in zip(ARMS,pair,strict=True)),'unrecorded grasper movement')
        at = start
        end = travel+step
        for expected in expected_steps(step):
            rows = records[index:index+2]
            check(all(e['kind']==a and abs(e['step_m']-delta)<1.e-15 and abs(e['step_m'])<=LIMIT and e['start']==at
                      and e['closed'] is True and e['closures']==2 and np.shape(e['q'])==(6,)
                      and np.isfinite(e['q']).all() for a,e,delta in zip(ARMS,rows,expected)),'wrong actuator command')
            if len(rows)<2 or not all(x['readback'] for x in rows):
                check(not rec['complete'] and rec['failed'] and index+len(rows)==len(records)
                      and i+2==len(waypoints) and not any(r['readback'] for r in pair)
                      and at<=len(tcp)<=at+2,'resumed after interrupted interpolation')
                return result()
            check(len(rows)==2 and (expected[0]==expected[1] or at>=464),'early or incomplete intervention')
            leading += int(expected[1]>expected[0])
            travel += expected
            index += 2
            at += 2
            check(at<=len(tcp),'unobserved actuator movement')
            position(initial,u,travel,tcp[at-2])
            proof(rows,at)
        check(all(x['last']==index for x in pair) and np.allclose(travel,end,rtol=0.,atol=1.e-15),
              'missing pair receipt or unequal travel')
        proof(pair,at)
        verified += 1
    check(index==len(records)==2*rec['epoch'] and np.array_equal(tcp[at-1:],
          np.broadcast_to(tcp[at-1],tcp[at-1:].shape)),'unexplained support motion')
    return result()


def paired_images(root,name,files,d,n):
    images = {}
    for key,digest in files.items():
        if not key.startswith(name+'/') or not key.endswith('.npz'):
            continue
        path = key[len(name)+1:]
        if path=='support.npz' or path.startswith(('psm1_','psm3_','sweep/03_','sweep/04_')):
            continue
        tag = path[:-4]
        row = d.get(tag,{})
        if row.get('hd'):
            row = d[row['hd']]
        if row.get('steps',0)>n:
            continue
        check(sha(root/key)==digest,'changed comparison frame')
        images[path] = digest
    check(all(k+'.npz' in images for k in ('arrival','second_park','split_wide_0',
          'recovery_0','recovery_1','recovery_2','split_wide_1','split_wide_2','split_wide_3')),
          'missing paired exposures')
    return images


def prefix(exp,name,d):
    cfg = read(exp.SPEC)
    n = cfg['prefix_steps']
    old = exp.control
    check(cfg['controls'][SLOTS.index(name)]==old.ID and n==464 and
          sha(old.OUT/'lock.json')==cfg['physical']==sha(HOME/old.ID/'lock.json'),'wrong control')
    def extract(root):
        files = read(root/'lock.json')
        def item(k):
            return dual.evidence(root/name,files,k)
        run,result = read(item('run.json')),read(item('result.json'))
        with np.load(item('support.npz'),allow_pickle=False) as f:
            a = {k:f[k][:n] for k in ('nodes','tcp')}
            a.update(u=f['u'],v=f['v'])
        return run,result,a,paired_images(root,name,files,run,n)
    x,a,arrays,before = extract(old.OUT)
    y,b,new,after = extract(exp.OUT)
    check(y==d and min(len(a['monitor']),len(b['monitor']))>=n and
          x['recovery_2']['steps']==d['recovery_2']['steps']==n,'incomplete paired history')
    diff = sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
    rec = x['recovery']
    def early(run):
        return {k:v for k,v in baseline.decisions(run).items() if k in run['hold']
                or k in ('recovery_0','recovery_1','recovery_2')}
    def wide(run):
        return [(run[k]['consumed'],run[k].get('decision'),v['accepted'],dual.content(v['view']))
                for k,v in list(run['dual_evidence'].items())[:3]]
    flags = {k:np.array_equal(v,new[k]) for k,v in arrays.items()}
    flags.update(seed=x['seed']==d['seed'],pixels=not diff,contacts=a['monitor'][:n]==b['monitor'][:n],
        tracking=a['tracking'][:n]==b['tracking'][:n],movements=a['moves'][:13]==b['moves'][:13],
        increments=rec['increments'][:108]==d['recovery']['increments'][:108],
        waypoints=rec['events'][:26]==d['recovery']['events'][:26],
        readings=early(x)==early(d),wide=wide(x)==wide(d),
        physics=a['physics_sha256']==b['physics_sha256']==a['controller_sha256']==b['controller_sha256'])
    prior = read(HOME/old.ID/'recovery/scores.json')[name]
    check(prior['recovery']['injected'] and prior['support']['steps']==len(a['monitor'])
          and len(a['moves'])>=13 and len(rec['increments'])>=108 and rec['events'][25]['end']==n-1,
          'different control window')
    return dict(source=old.ID,steps=n,additional_steps=len(b['monitor'])-n,images=len(before),
        comparisons=len(early(x)),mismatched=diff,matched=all(flags.values()),flags=flags,old_error=a['error'],
        old_confirmed=prior['recovery']['confirmed'],old_restart=prior['recovery']['restarted'],
        old_closures=prior['closures'])


def predict(exp,pin):
    with patch.object(dual,'plan',plan):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.object(dual,'plan',plan):
        dual.compare(exp,pin)
