"""Audit preload displacements, measured compression, slip and clean release independently."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_left_preload as initial
import bilateral_grip_monitor as monitor
from run_phase4_left_preload import read,sha,emit,check,SLOTS,joint,screen

ARMS = ('psm1','psm3')


def sample(folder,r,key,arm):
    with np.load(folder/(arm+'_'+key+'.npz'),allow_pickle=False) as z:
        points,pose = z['nodes'],z['tcp']
        meshes = [(z[p],z[p+'_faces']) for p in screen.geometry.FACES]
    contacts = r['checkpoints'][key]['contacts'][arm]
    screen.geometry.audit.verify(points,pose,*meshes,contacts,r['effective_grip']['layer_m'],3)
    return points,pose,contacts


def preload(folder,r):
    check(len(r['tracking'])==len(r['monitor'])==128 and r['pull_m']==.0002 and
          r['support_sha256']==sha(folder/'support.npz') and r['setup_sha256']==sha(folder/'setup.npz')
          and r['setup']['actions']==[dict(kind='reseat',arm='psm1',start=0,end=14,previous=3.45,
               previous_shift=1.3375,target=4.,target_shift=1.5)],'unverified load')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes,tcp,u,v = [z[k] for k in ('nodes','tcp','u','v')]
    check(len(nodes)==len(tcp)==128 and joint.digest(nodes,tcp,u,v,128)==r['preload_sha256'],
          'unmatched preload')
    grip = r['effective_grip']
    check(grip['layer_m']==.000575 and grip['friction']==.65 and grip['arms']['psm1']==dict(
        angle_deg=20,depth_mm=4.,shift_mm=1.5,close_rad=.00975) and grip['arms']['psm3']==dict(
        angle_deg=55,depth_mm=2.6,shift_mm=3.2125,close_rad=.00775),'unregistered grip')
    with np.load(folder/'psm1_entry.npz',allow_pickle=False) as z:
        origin = z['tcp'][:,3]
    stats = {}
    for j,arm in enumerate(ARMS):
        start,pose,contacts = sample(folder,r,'closed',arm)
        loaded,actual,_ = sample(folder,r,'loaded',arm)
        check(np.allclose(nodes[-1].reshape(-1,3),loaded,rtol=0.,atol=1.e-8)
              and np.allclose(actual,tcp[-1,j],rtol=0.,atol=1.e-8),'unmatched load pose')
        if j==0:
            check(np.linalg.norm(pose[:,3]-origin-.001*(.55*u+.1625*v))<1.e-5
                  and np.linalg.norm(pose[:,3]-origin)<=.0007,'wrong entry pose')
        ref = monitor.reference(contacts)
        retained = set(ref)
        sign,col = ((1,0),(-1,-1))[j]
        counts,depths,drift,deep = [],[],[],[]
        for i,(log,measured) in enumerate(zip(r['tracking'],r['monitor'],strict=True)):
            found = measured['contacts']
            supported = screen.physical.supports(nodes[i],found,u,v,grip['layer_m'])[arm]
            state = monitor.measure(nodes[i],tcp[i,j],found[arm],ref,retained,sign*u,v,col,
                                    grip['layer_m'],3,2.5,.15)
            retained = set(state['retained'])
            check(state['state']==measured['health'][arm]['state']=='stable' and
                  abs(state['drift_mm']-measured['health'][arm]['drift_mm'])<1.e-8
                  and log['phase']=='preload' and log['closures']==measured['closures']==0 and
                  log['time_s']==measured['time_s'] and (not i or log['time_s']>r['tracking'][i-1]['time_s'])
                  and {c['node'] for c in found[arm]}==set(log[arm]['ids'])
                  and np.linalg.norm(tcp[i,j,:,3]-pose[:,3]+sign*.00005*min(i//2+1,4)*u)<1.e-5,
                  'unverified compression or motion')
            counts.append(len(supported))
            depths.append(state['deepest_mm'])
            drift.append(state['drift_mm'])
            deep.append({point['node'] for point in supported})
        ids = sorted(retained)
        moved = float(np.median((loaded[ids]-start[ids])@(-sign*u))*1000.)
        check(ids==r['preload_ids'][arm] and abs(moved-r['transport_mm'][arm])<1.e-8,
              'unverified transfer')
        stats[arm] = dict(minimum_deep=min(counts),continuous_deep=sorted(set.intersection(*deep)),
                          retained=len(ids),transfer_mm=moved,depth_mm=min(depths),slip_mm=max(drift))
    return stats


def grade(exp,key,batch):
    folder = exp.OUT/key
    d,r = read(folder/'run.json'),read(folder/'result.json')
    check(r['batch_sha256']==sha(exp.OUT/'registration.json')==d['registration_sha256']
          and d['slot']==key and r['run_sha256']==sha(folder/'run.json') and r['dedicated']['exited']
          and r['dedicated']['ports_free'] and r['outcome']==read(exp.OUT/'outcomes.json')[key]
          and r['physics_sha256']==r['controller_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and not r['moves']
          and not r['tissue']['torn'] and len(r['rcm'])==4
          and all(not s['failures'] and not s['collision_blocks'] and s['max_drift_m']<=.0005 for s in r['rcm'])
          and r['final_sha256']==sha(folder/'final.json') and read(folder/'uncut.json')==read(folder/'final.json'),
          'invalid episode or damage')
    stats = None
    if r.get('preload_sha256'):
        expected = batch['joint']['preload_sha256'][key]
        check(expected==r['expected_preload'] and (expected is None or r['preload_sha256']==expected),
              'unmatched repeat')
        check(d['closed'] and d['ready'] and not d['authorized'] and d['closures']==0
              and r['plain']['axis_spheres']==0 and r['plain']['removed']==['psm2_TipMarker']
              and r['plain']['skins']==[1196,144],'unverified resting state')
        stats = preload(folder,r)
    releases = [v for k,v in r['checkpoints'].items() if k.startswith('release_')]
    clear = all(x['closures']==0 and all(x['counts'][arm]==0 for arm in ARMS) for x in releases)
    released = bool(d.get('released') and d.get('state')=='RELEASED' and len(releases)==5 and clear)
    check(r['passed']==(r['outcome']=='completed')==released,'unverified release')
    return dict(arms=stats,preload=r.get('preload_sha256'),released=released,clear_samples=len(releases) if clear else 0,
                phase=r['phase'],error=r.get('error'),outcome=r['outcome'],max_rcm_mm=1000.*max(
                x['max_drift_m'] for x in r['rcm']))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing stage')
    qualified = {}
    for name,row in rows.items():
        arms = row['arms']
        supported = bool(arms and all(arms[a]['minimum_deep']>=limit and arms[a]['retained']>=3
                 and arms[a]['depth_mm']>=2.5 and arms[a]['transfer_mm']>=.16
                 and arms[a]['slip_mm']<.15 for a,limit in zip(ARMS,(3,2),strict=True)))
        check(row['released']==(row['outcome']=='completed' and row['phase']=='complete' and
              row['error'] is None and row['clear_samples']==5) and row['max_rcm_mm']<=.5,
              'changed release or RCM status')
        if supported:
            check(isinstance(row['preload'],str) and len(row['preload'])==64,'no support record')
            qualified[name] = row['preload']
    passed = len(qualified)==4 and all(r['released'] for r in rows.values())
    return dict(loaded=len(qualified),released=sum(x['released'] for x in rows.values()),passed=passed,
                preload=qualified if passed else {},cuts=0,qualification=False,
                refusals={k:r['error'] for k,r in rows.items() if not r['released']})


def score(exp,pin):
    root = exp.OUT
    check(sha(root/'lock.json')==pin and read(root/'lock.json')==exp.seal(),'changed raw data')
    batch = read(root/'registration.json')
    check(batch==exp.registration() and batch['shutter']==sha(root/'combined.lua'),'changed setup')
    rows = {key:grade(exp,key,batch) for key in SLOTS}
    result = summarize(rows)
    check(read(root/'lock.json')==exp.seal(),'changed raw data')
    emit(root/'scores.json',rows)
    emit(root/'summary.json',dict(result,raw=pin,scores=sha(root/'scores.json'),audit=sha(Path(__file__))))
    print(result,flush=True)
    print('seal',sha(root/'summary.json'),flush=True)
