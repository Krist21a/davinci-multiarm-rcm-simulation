"""Write-once, split-locked S1-B v4.2 study. No checkpoint updates or threshold search."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO/'validation/task/markerless_stage1_v1'
STORE = Path('F:/davinci_m5_learn/markerless_stage1_v1')
RAW = BASE/'development_v2_continued'
OLD = BASE/'s1b_dev_v4'
DEV = BASE/'s1b_dev_v4_2'
CAL = BASE/'s1b_calibration_v4_2'
VAL = BASE/'stage1_eval_dval_v3'
PRE = DEV/'preflight_16ep_v4_2.json'
REF = DEV/'ood_reference_v4_2.json'
REG = DEV/'registration.json'
CRES = CAL/'calibration.json'
VRES = VAL/'evaluation.json'
OLD_PRE = OLD/'preflight_16ep_v4_1.json'
DIAG = OLD/'diag_uncertainty_and_fold_prevalence_v4_1.json'
DIAG_CODE = HERE/'diag_uncertainty_and_fold_prevalence_v4_1.py'
OLD_CAL = BASE/'s1b_calibration_v4_1/calibration.json'
TOOL = BASE/'stage1_eval_dval_v1/evaluation.json'
V41 = BASE/'stage1_eval_dval_v2/evaluation.json'
CACHE = STORE/'_cache_s1b_v4'
ARCH = REPO/'validation/perception/frames'
SAFETY = REPO/'validation/safety'
REGRESSION = SAFETY/'regressions_markerless_stage1_v1_3_1_dval_v3.json'
COVERAGE = SAFETY/'fsm_unit_coverage_markerless_stage1_v1_3_1_dval_v3.json'
STAGES = ('fit_ood','preflight','D_cal','D_val','seal')
SPLITS = {'fit_ood':'d_train','preflight':'d_train','D_cal':'d_cal','D_val':'d_val'}
G5 = ('stationary_hold','closed_eligible')
HOLD = frozenset((0,1,2,3,4,5,6,7,8,10,12,13,14,15,16,18))
FIT = frozenset(range(320))-HOLD
WEIGHTS = {'main':'763796f499a71ed27612b6932475d8f189cc4abda5886a4782029eda69db687c',
           'hd':'712239ba2f029ffc6b6b45da65399e178f49283487a1161a81a867513666470e'}
PINS = {
    **{OLD/f's1b_tracker_v4_{v}.pt':h for v,h in WEIGHTS.items()},
    HERE/'s1b_reader_v4_1.py':'6816c21e3e43801cbf6ed51b8e434f8cbe40a8aa149005aba0755bfc6046dc68',
    HERE/'slit_lip_track_net_v4.py':'8d7802029a627d326ac7c5e86f76dee8bf7360fd7c2fd9a113f10f96a1e13a52',
    OLD_PRE:'11eaa8bf61d13b69d60493da07ad5948083a317fc6375535d10f4720304bfdfb',
    DIAG:'334326ded836931b757e0896777320f371331f94bc0368155d478dde84ddc67d',
    TOOL:'b08ce2ed8bb0cd41aa2d330b7643f480da4db4e1fd70594a219bd61ce74f0cac',
    V41:'e4b7c5d04b43f14a05de7d8e721bd9a1ed74b9ff6582dc88f31dfe84d6c92057',
    DIAG_CODE:'79a6e4b72495b8c8e9cc2cbf9cc348f98fa09214129f473b1a9857155adebcb5',
    OLD/'training_registration.json':'dd40f03b33f2dbded91381fc5ed4b71509be2bbd4bf9c925bc3f4600b9df4276',
    OLD/'cache.json':'225c5be164dc0bcccb14d85ff6ae78d791bad1041f3d09ae6235a17ab021e44d',
    RAW/'capture.json':'fb949d7784f6ad429f22e2ebab910c73a39d974cb3650227fe9dda8d07a3cbee',
    RAW/'audit_v2.json':'c156b8c7a76e9485b85b35c654092bf5006e76af23c4ff144e9e1e6a2b98a8c4'}
CAL_PIN = '36aa03e9a7d5e14b82f6200019f6a308c7992e3a938d2bd37658bf81394c6441'
GROUP = 'feature_ood_abstention'
SCOPE = dict(
    feature='Frozen TrackerV4; current half of net.fuse only, spatial mean in float32, promoted to float64. '
            'G6 motivated this model choice. Four separate 96-dimensional OAS references; no classifier training.',
    alpha='One fixed alpha_ood=0.05 in all four domains. Tau is the exact one-based k-th comparator frame '
          'distance. No search, no use of G6 to set tau. Frames within an episode are correlated: not an '
          'independent-trajectory 95% OOD coverage guarantee.',
    G6='OOD rejection, where observed, is epistemic abstention intended to protect the conformal '
       'exchangeability assumption. It does not establish exchangeability or physically identify an '
       'in-distribution fold from one image. An accepted spanning interval is not OOD abstention.',
    diagnostics_sha256=PINS[DIAG],validation='D_val has already undergone v1 and v2 review. It is not a new blind '
       'test. H1_holdout remains the ungenerated blind split; never opened, listed or released.')
RULES = dict(
    fit='All cut sheet frames from the registered 304 fit episodes. Within each of four bands, sort by '
        'sha256(ASCII "41017/{index}"), first floor(3*n/4) episodes for OAS, rest comparator: 228/76. '
        'Model covariance=(1-lambda)*emp+(lambda+1e-10)*trace(emp)/96*I. Exact k=(95*(Ncmp+1)+99)//100.',
    reconstruction_authorization='User authorized independent reconstruction because the historical report '
        'did not serialize training mu. In a separate read-only process use the hash-pinned historical '
        'Observer, input constructor, ordered fit cut inventory and original float64 arithmetic mean. '
        'Compare both Main mu componentwise with abs tolerance 1e-9 (zero relative tolerance). Compare '
        'historically serialized shrinkage, mean variance, Mahalanobis p10/p50/p90/max at the same '
        'tolerance. Never describe this as comparison to a stored historical mu.',
    apply='First measure with unchanged v4.1. Only finite estimates with nonfinite distance or strictly '
        'd>tau become feature_ood_abstention. Keep aperture, chord and earlier refusal reasons. Nonfinite '
        'distances are represented as JSON null, ood_rejected=true.',
    preflight='One replay of 16 held-out episodes (271 frames, all 168 uncut). Zero aperture and finite '
        'uncut FPs; effective episode minima 14/14/15/15; episode-maximum error medians strictly better '
        'than paired archived v3.1; both stereo G5 medians <0.25mm, and both G5 cohorts bit-identical '
        'to v4.1. No thresholds or training chosen on these previously reviewed episodes.',
    calibration='One 40-episode/670-frame D_cal, simultaneous trajectory maxima; alpha=.05, exact '
        'one-based rank k=(95*(n+1)+99)//100<=n. All four domains calibrated and n>=30, zero loaded '
        'uncut TARGETs; report aperture and length FPs separately. Both stereo G5 cohorts <0.25mm.',
    validation='One conditional D_val (40 episodes/693 frames); frozen radii, G1/G2 from pinned S1-C; '
        'G3 zero false TARGET; G4 >=90% per domain among non-abstaining episodes, all accepted frames '
        'covered; G5 both stereo stationary_hold medians <0.25mm; report closed_eligible as well. '
        'G6 only native Main 7/8/10mm identical optical states, abstain or span both 7mm and 10mm. '
        'Even zero issued TARGETs does not establish positive stopping. No holdout release.')


def pathkey(p):
    return Path(os.path.abspath(os.fsdecode(p)))


class SplitLock:
    """Raw exposure/cache paths are exact allowlist entries, never directory globs."""
    events = ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.remove','os.rmdir',
              'os.link','os.symlink','os.truncate','os.chmod')

    def __init__(self,stage):
        self.stage = stage
        self.active = None
        self.reads,self.archive,self.files,self.dirs = set(),set(),set(),set()

    def __call__(self,event,args):
        if event not in self.events:
            return
        for entry in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(entry,(str,bytes,os.PathLike)):
                continue
            p = pathkey(entry)
            parts = {s.lower() for s in p.parts}
            split = parts & {'d_train','d_cal','d_val'}
            if any('h1_holdout' in s for s in parts):
                raise PermissionError('forbidden blind split')
            if split and (split!={self.active} or self.active!=SPLITS.get(self.stage)):
                raise PermissionError('split not released')
            flags = args[2] if event=='open' else 0
            write = event not in ('open','os.listdir','os.scandir') or flags&(
                os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
            if split or p.is_relative_to(STORE) or p.is_relative_to(ARCH) or p in self.archive:
                if write or event!='open' or p not in self.reads:
                    raise PermissionError(f'raw path outside read-only stage inventory: {p}')
            if write and p.is_relative_to(REPO):
                if not (event=='os.mkdir' and p in self.dirs or
                        event=='open' and flags&os.O_EXCL and p in self.files):
                    raise PermissionError(f'not a fresh output of this stage: {p}')

    def reserve_dir(self,p):
        self.dirs.add(p)
        try:
            p.mkdir(exist_ok=False)
        finally:
            self.dirs.remove(p)

    def put(self,p,obj):
        self.files.add(p)
        try:
            with p.open('x',encoding='utf-8',newline='\n') as f:
                json.dump(obj,f,indent=2,allow_nan=False)
                f.write('\n')
        finally:
            self.files.remove(p)


def regression_only(event,args):
    if event not in SplitLock.events:
        return
    for entry in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
        if not isinstance(entry,(str,bytes,os.PathLike)):
            continue
        p = pathkey(entry)
        if (any('h1_holdout' in s.lower() or s.lower() in ('d_train','d_cal','d_val') for s in p.parts)
            or p.is_relative_to(STORE) or p.is_relative_to(ARCH)):
            raise PermissionError('no raw research data in offline regressions')
        flags = args[2] if event=='open' else 0
        write = event not in ('open','os.scandir','os.listdir') or flags&(
            os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
        if write and p.is_relative_to(REPO) and not (
                event=='os.mkdir' and p==SAFETY or event=='open' and p in (REGRESSION,COVERAGE)):
            raise PermissionError('historical files are read only')


# Use the historical runner's Python environment, under a data-free audit hook.
if __name__=='__main__' and sys.argv[1:]==['_offline_regression']:
    sys.addaudithook(regression_only)
    if not (VAL/'seal_attempt.json').is_file() or not VRES.is_file():
        raise PermissionError('no terminal validation to seal')
    runner = REPO/'scripts/tests/run_regressions.py'
    sys.argv = [str(runner),'--out',str(REGRESSION)]
    sys.path[0] = str(runner.parent)
    runpy.run_path(str(runner),run_name='__main__')
    raise SystemExit(1)

LOCK = SplitLock('fit_ood' if sys.argv[1:]==['_historical_mu'] else (sys.argv[1:2] or ['locked'])[0])
if __name__=='__main__':
    sys.addaudithook(LOCK)

import numpy as np
from scipy.linalg import solve_triangular
import torch

import run_s1b_v4_1_authorized as previous
import s1b_reader_v4_2 as reader

study,base,data,io = previous.study,previous.base,previous.data,previous.io
DOMAINS = base.DOMAINS
PINS.update({data.PROTOCOL_PATH.with_name(f'markerless_stage1_{v}.json'):h for v,h in previous.PROTOCOLS.items()})
LOCK.archive.update(base.prior.G6_PINS)


def relative(p):
    return p.relative_to(REPO).as_posix()


def check(condition,message):
    if not condition:
        raise ValueError(message)


def same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def spec():
    for p,h in PINS.items():
        data.checked(p,h)
    audit = io.read(RAW/'audit_v2.json')
    check(audit['passed'] and all(audit['gates'].values()) and audit['capture_sha256']==PINS[RAW/'capture.json'],
          'unqualified development collection')
    for name,h in io.read(OLD/'training_registration.json')['sources'].items():
        data.checked(HERE/name,h)
    for name,h in io.read(DIAG)['input_sha256'].items():
        if name.startswith('scripts/'):
            data.checked(REPO/name,h)
    # The capture root binds every raw frame transitively through its per-episode
    # manifest. No unopened split has to be traversed to register those inputs.
    code = {relative(p):data.sha(p) for p in sorted((REPO/'scripts').rglob('*.py'))}
    return dict(study='S1-B v4.2',rules=RULES,honest_scope_and_provenance=SCOPE,weights=WEIGHTS,
        alpha_ood=.05,alpha_conformal=.05,gradient_updates=0,threshold_search=False,release_h1=False,
        effective_preflight_min=dict(zip(DOMAINS,(14,14,15,15),strict=True)),held_out=sorted(HOLD),
        input_sha256={relative(p):h for p,h in PINS.items()},code_sha256=code,
        conditional_inputs_sha256={relative(p):h for p,h in {OLD_CAL:CAL_PIN,**base.prior.G6_PINS}.items()},
        raw_binding='capture.json -> exact split/episode manifest SHA -> frame SHA, checked before loading. '
                    'cache.json -> exact (fit episode,view) receipt SHA and exposure fingerprint.')


def networks(views):
    nets = {}
    for v in views:
        state = torch.load(data.checked(OLD/f's1b_tracker_v4_{v}.pt',WEIGHTS[v]),map_location='cpu',weights_only=True)
        check((state['registration_sha256'],state['epoch'],state['view'])==
              (PINS[OLD/'training_registration.json'],18,v),'invalid frozen endpoint')
        net = base.TrackerV4(v).cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
        net.load_state_dict(state['model'])
        nets[v] = net
    return nets


def cohort(split,ids,stage):
    expected = {'fit_ood':('D_train',FIT),'preflight':('D_train',HOLD),'D_cal':('D_cal',set(range(40))),
                'D_val':('D_val',set(range(40)))}
    check((split,set(ids))==expected[stage] and LOCK.stage==stage and LOCK.active==split.lower(),'invalid cohort')
    capture = io.read(data.checked(RAW/'capture.json',PINS[RAW/'capture.json']))['outcomes']
    result,hashes = [],{}
    for i in sorted(ids):
        tag = f'{split}/ep{i:05d}.json'
        p,h = RAW/tag,capture[tag]['manifest_sha256']
        LOCK.reads.add(p)
        e = io.read(data.checked(p,h))
        folder = STORE/split/f'ep{i:05d}'/'markerless_v2_continued'
        check(Path(e['out'])==folder and (e['episode']['split'],e['episode']['index'])==(split,i),'unbound episode')
        frames = e['frames']
        names = [r['name'] for r in frames]
        check(len(names)==len(set(names)) and all(n.startswith('frame_') and Path(n).name==n and n.endswith('.npz')
              for n in names),'invalid exposure path')
        ref = names.index(e['reference_frame'])
        check(frames[ref]['has_sheet'],'not a loaded I0')
        LOCK.reads.update(folder/n for n in names)
        result.append(dict(index=i,folder=folder,frames=frames,reference=ref,guide_band_m=e['episode']['guide_band_m']))
        hashes[tag] = h
    check(all(sum(e['guide_band_m']==b for e in result)==len(result)//4 for b in base.BANDS),'unbalanced split')
    return result,hashes


def partition(eps):
    ordered = {}
    for b in base.BANDS:
        ids = [e['index'] for e in eps if e['guide_band_m']==b]
        ordered[str(b) if b is not None else 'null'] = sorted(ids,key=lambda i:hashlib.sha256(f'41017/{i}'.encode()).hexdigest())
    moment = set().union(*(ids[:3*len(ids)//4] for ids in ordered.values()))
    check(len(moment)==228 and len(FIT-moment)==76,'incorrect 228/76 split')
    return ordered,moment


def cache_receipts():
    reg = io.read(OLD/'training_registration.json')
    check(set(reg['held_out'])==HOLD and set(reg['fit'])==FIT and reg['cache_sha256']==PINS[OLD/'cache.json'],
          'wrong gradient population')
    receipts = io.read(OLD/'cache.json')['receipts']
    index = {(r['index'],r['view']):r for r in receipts}
    check(len(index)==len(receipts)==640,'wrong cache cardinality')
    return index


def cache_path(e,v,index):
    i = e['index']
    r = index[i,v]
    check(i in FIT and r['role']=='fit' and r['file']==f'ep{i:05d}_{v}.npz'
          and (r['ref'],r['frames'])==(e['reference'],len(e['frames']))
          and r['frame_sha256']==io.fingerprint(e['frames']),'unbound fit inputs')
    p = CACHE/r['file']
    LOCK.reads.add(p)
    return p,r['sha256']


def sensor_cache(p,h,ref):
    with np.load(data.checked(p,h),allow_pickle=False) as a:
        check(int(a['ref'])==ref,'mismatched cache reference')
        return a['rgb'],a['z'],a['k']


def tensor(rgb,z):
    return torch.from_numpy(data.image_channels(rgb,z))[None].cuda().contiguous(memory_format=torch.channels_last)


def historic_mu():
    # Isolate the ORIGINAL module's permanent read-only audit hook in a child.
    # Derive membership independently from its pinned cut census, not from any
    # new feature array. The child cannot write the study outputs.
    check(LOCK.stage=='fit_ood' and REG.is_file() and not REF.exists(),'no active single fit')
    info = io.read(data.checked(DIAG,PINS[DIAG]))
    data.checked(DIAG_CODE,PINS[DIAG_CODE])
    LOCK.active = 'd_train'
    eps,_ = cohort('D_train',FIT,'fit_ood')
    index = cache_receipts()
    moment = set(info['training_cut_reference']['moment_episodes'])
    check(len(moment)==228 and moment<=FIT,'historical moment identity')
    by_id = {i:[] for i in moment}
    for row in info['train_geometry_frames']:
        if row['episode'] in moment:
            by_id[row['episode']].append((row['j'],row['frame']))
    jobs = [(e,cache_path(e,'main',index)) for e in eps if e['index'] in moment]
    net = networks(['main'])['main']
    import diag_uncertainty_and_fold_prevalence_v4_1 as hist
    hist.LOCK.allow.update(p for _,(p,_) in jobs)
    obs = hist.Observer(net)
    arrays = {s:[] for s in data.STREAMS}
    try:
        for e,(p,h) in jobs:
            rgb,z,k = sensor_cache(p,h,e['reference'])
            refs,_ = hist.inputs(rgb,z,k,e['reference'])
            for j,name in by_id[e['index']]:
                check(e['frames'][j]['name']==name,'historical exposure mismatch')
                cur,K = hist.inputs(rgb,z,k,j)
                for s in data.STREAMS:
                    arrays[s].append(obs.predict(refs[s],cur[s],K)[1][0])
    finally:
        obs.close()
    check(all(len(x)==1580 for x in arrays.values()),'historical moment frames')
    print(json.dumps({s:np.asarray(x,np.float64).mean(0).tolist() for s,x in arrays.items()},allow_nan=False))


def fit_reference(train,comparator):
    x,y = np.asarray(train,np.float64),np.asarray(comparator,np.float64)
    check(x.ndim==y.ndim==2 and x.shape[1]==y.shape[1]==96 and np.isfinite(x).all() and np.isfinite(y).all(),
          'invalid embedding array')
    mu = x.mean(axis=0)
    delta = x-mu
    emp = delta.T@delta/len(x)
    tr,alpha = float(emp.trace()/96),float(np.mean(emp**2))
    den = (len(x)+1)*(alpha-tr*tr/96)
    lam = min(1.,(alpha+tr*tr)/den) if den>0 else 1.
    check(tr>0 and 0<=lam<=1,'degenerate OAS reference')
    sigma = (1-lam)*emp+(lam+1e-10)*tr*np.eye(96)
    L = np.linalg.cholesky(sigma)
    ds = np.linalg.norm(solve_triangular(L,(y-mu).T,lower=True),axis=0)
    k = (95*(len(y)+1)+99)//100
    check(np.isfinite(ds).all() and 1<=k<=len(y),'invalid comparator distances or rank')
    sorted_d = np.sort(ds)
    summary = {q:float(d) for q,d in zip(('p10','p50','p90','max'),np.percentile(ds,[10,50,90,100]),strict=True)}
    return dict(mu=mu.tolist(),Sigma=sigma.tolist(),L=L.tolist(),shrinkage=lam,mean_variance=tr,
        n_moment=len(x),n_cmp=len(y),alpha_ood=.05,k_ood=k,tau=float(sorted_d[k-1]),sorted_d=sorted_d.tolist(),
        comparator_mahalanobis=summary),ds


def fit():
    if any(p.exists() for p in (DEV,CAL,VAL,REGRESSION,COVERAGE)):
        raise FileExistsError('study or terminal output already exists; no retries')
    registration = spec()
    LOCK.reserve_dir(DEV)
    LOCK.put(REG,registration)
    LOCK.active = 'd_train'
    eps,hashes = cohort('D_train',FIT,'fit_ood')
    bands,moment = partition(eps)
    diag = io.read(DIAG)
    baseline = diag['training_cut_reference']
    check(set(baseline['moment_episodes'])==moment and set(baseline['comparator_episodes'])==FIT-moment,
          'different historical partition')
    check(diag['source_sha256']==PINS[DIAG_CODE],'unbound historical reconstruction algorithm')
    child = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'_historical_mu'],
                           check=True,stdout=subprocess.PIPE,text=True)
    hist_mu = json.loads(child.stdout)
    print('Independently reconstructed both Main moment vectors (not stored historical mu).',flush=True)
    index = cache_receipts()
    nets = networks(data.VIEWS)
    obs = {v:reader.Observer(n) for v,n in nets.items()}
    feats = {k:[] for k in DOMAINS}
    inventory = []
    try:
        for order,e in enumerate(eps,1):
            i,ref = e['index'],e['reference']
            cuts = []
            for j,r in enumerate(e['frames']):
                with np.load(data.checked(e['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                    truth = float(a['label_cut_length'])
                check(math.isfinite(truth) and truth>=0 and (not truth or r['has_sheet'] and j>ref),'invalid cut label')
                if truth>0:
                    cuts.append(j)
                    inventory.append(dict(episode=i,frame=r['name'],sha256=r['sha256']))
            for v in data.VIEWS:
                rgb,z,k = sensor_cache(*cache_path(e,v,index),ref)
                for s in data.STREAMS:
                    zs = z if s=='stream_rgbd' else None
                    x0 = tensor(rgb[ref],None if zs is None else zs[ref])
                    for j in cuts:
                        _,vec = obs[v].predict(x0,tensor(rgb[j],None if zs is None else zs[j]),torch.from_numpy(k[j])[None].cuda())
                        feats[v+'_'+s].append(vec)
            if order%50==0:
                print('OOD fit episodes:',order,'/ 304',flush=True)
    finally:
        for o in obs.values():
            o.close()
    identity = [(r['episode'],r['frame']) for r in inventory]
    check(identity==[(r['episode'],r['frame']) for r in diag['train_geometry_frames']] and len(identity)==len(set(identity)),
          'fit cut population differs from pinned census')
    choose = np.array([r['episode'] in moment for r in inventory])
    check((int(choose.sum()),int((~choose).sum()))==(1580,548),'incomplete fit population')
    domains,errors = {},{}
    for key,rows in feats.items():
        x = np.stack(rows)
        d,ds = fit_reference(x[choose],x[~choose])
        domains[key] = d
        d['comparator_d_in_inventory_order'] = ds.tolist()
        if key.startswith('main_'):
            s = key[len('main_'):]
            old = baseline['models'][s]['mean']
            check(old['features']==96 and old['reference_frames']==1580 and old['comparator']['mahalanobis']['n']==548,
                  'wrong historical Main reference')
            errors[key] = dict(reconstructed_mu_max_abs=float(np.max(np.abs(np.array(d['mu'])-hist_mu[s]))),
                shrinkage=abs(old['shrinkage']-d['shrinkage']),mean_variance=abs(old['mean_variance']-d['mean_variance']),
                **{q:abs(old['comparator']['mahalanobis'][q]-a) for q,a in d['comparator_mahalanobis'].items()})
    ok = len(errors)==2 and all(math.isfinite(x) and x<=1e-9 for err in errors.values() for x in err.values())
    LOCK.put(REF,dict(registration_sha256=data.sha(REG),domains=domains,checks_abs_error=errors,all_checks_passed=ok,
        reconstructed_main_mu=hist_mu,mu_provenance=RULES['reconstruction_authorization'],ordered_episodes_by_band=bands,
        moment_episodes=sorted(moment),comparator_episodes=sorted(FIT-moment),manifest_sha256=hashes,fit_cut_inventory=inventory))
    LOCK.put(DEV/'fit_decision.json',dict(status='RELEASE_PREFLIGHT_ONCE' if ok else 'BLOCKED_AT_OOD_FIT',
        reference_sha256=data.sha(REF),registration_sha256=data.sha(REG),release_h1=False))
    print('OOD fit:',ok,{k:(d['k_ood'],d['tau']) for k,d in domains.items()},flush=True)
    return ok


def gate_reference():
    decision = io.read(DEV/'fit_decision.json')
    check(decision['status']=='RELEASE_PREFLIGHT_ONCE' and decision['registration_sha256']==data.sha(REG),'fit not released')
    ref = io.read(data.checked(REF,decision['reference_sha256']))
    check(ref['all_checks_passed'] and ref['registration_sha256']==decision['registration_sha256']
          and set(ref['domains'])==set(DOMAINS),'reference identity')
    refs = {}
    for k,d in ref['domains'].items():
        ds,rank = d['sorted_d'],d['k_ood']
        check(ds==sorted(d['comparator_d_in_inventory_order']) and len(ds)==d['n_cmp']==548
              and rank==(95*(len(ds)+1)+99)//100 and d['tau']==ds[rank-1] and d['alpha_ood']==.05,'unbound tau')
        refs[k] = reader.Reference(d['mu'],d['L'],d['tau'])
        check(np.allclose(refs[k].L@refs[k].L.T,d['Sigma'],rtol=1e-12,atol=1e-14),'invalid covariance factor')
    return refs


class Replay:
    def __init__(self,refs):
        self.nets = networks(data.VIEWS)
        self.observers = {n:reader.Observer(n) for n in self.nets.values()}
        self.view = {n:v for v,n in self.nets.items()}
        self.refs = refs
        # v4.1 exposes a private scorer instance; change its predictor only.
        self.engine = study.scorer()
        self.engine.predict = self.predict

    def predict(self,model,reference,rgb,z,k):
        x = tensor(rgb,z)
        source = x if reference is None else reference[0]
        pred,vec = self.observers[model].predict(source,x,torch.from_numpy(k)[None].cuda())
        if reference is None:
            reference = source,reader.frozen.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),z,k)
        domain = self.view[model]+('_stream_rgb_fk' if z is None else '_stream_rgbd')
        return reference,reader.measure(*reference[1],pred,z,k,vec,self.refs[domain])

    def close(self):
        for o in self.observers.values():
            o.close()


def transitions(records,baseline):
    out = {}
    for k,eps in records.items():
        old = {e['index']:e for e in baseline[k]}
        check(set(old)=={e['index'] for e in eps},'episode pairing mismatch')
        matrix,details,losses = Counter(),[],[]
        flags = unchanged = 0
        for e in eps:
            i = e['index']
            prev = old[i]
            check(prev['guide_band_m']==e['guide_band_m'],'changed guide band')
            if e['max_abs_error_m'] is None and prev['max_abs_error_m'] is not None:
                losses.append(i)
            for a,b in zip(prev['frames'],e['frames'],strict=True):
                finite = a['s_m'] is not None
                removed = b['reason']==GROUP
                accepted = b['s_m'] is not None
                check(removed==(finite and b['ood_rejected']) and accepted==(finite and not removed),'unexpected OOD transition')
                check(b['ood_rejected']==(b['ood_mahalanobis'] is None or b['ood_mahalanobis']>b['ood_threshold']),
                      'threshold or nonfinite policy changed')
                # Only interval calibration and the explicitly contracted reader fields may differ.
                for name,value in a.items():
                    if name=='interval_m' or removed and name in ('s_m','reason','station_pair','bridged','extended'):
                        continue
                    check(name in b and same(b[name],value),f'v4.1 replay mismatch {k} ep{i} {a["frame"]} {name}')
                flags += b['ood_rejected']
                unchanged += b['ood_rejected'] and not finite
                value = ('finite' if finite else 'abstain')+'_to_'+('finite' if accepted else 'abstain')
                matrix[value] += 1
                b['transition_v41_to_v42'] = value
                if removed:
                    check(all(b[q] is None for q in ('station_pair','bridged','extended')),'uncleared station result')
                    details.append(dict(episode=i,frame=b['frame'],old_s_m=a['s_m'],old_pair=a['station_pair'],
                        truth_m=b['truth_m'],d=b['ood_mahalanobis'],tau=b['ood_threshold'],reason=b['reason']))
        out[k] = dict(matrix={a+'_to_'+b:matrix[a+'_to_'+b] for a in ('abstain','finite') for b in ('abstain','finite')},
            distance_flagged_frames=flags,already_abstained_and_flagged=unchanged,new_ood_abstentions=len(details),
            episodes_with_new_ood_abstentions=sorted({r['episode'] for r in details}),lost_effective_episodes=losses,details=details)
    return out


def pre_checks(stats,old):
    result = {}
    for k,m in zip(DOMAINS,(14,14,15,15),strict=True):
        s = stats[k]
        a = s['episode_max_error_mm']
        checks = dict(population=(s['episodes'],s['frames'],s['uncut']['frames'])==(16,271,168),
            zero_uncut=s['uncut']['aperture_fp']==s['uncut']['finite_length_fp']==0,coverage=a['n']>=m,
            median_better_than_v31=a['n']>0 and a['p50']<old['original_v31'][k]['episode_max_error_mm']['p50'])
        if k.endswith('rgbd'):
            checks.update({t:bool(s[t]['error_mm']['n'] and s[t]['error_mm']['p50']<.25 and
                                  same(s[t],old['summary'][k][t])) for t in G5})
        result[k] = checks
    return result


def preflight(refs):
    if PRE.exists() or (DEV/'preflight_decision.json').exists() or CAL.exists() or VAL.exists():
        raise FileExistsError('preflight or later stage already exists')
    LOCK.put(DEV/'preflight_attempt.json',dict(reference_sha256=data.sha(REF),registration_sha256=data.sha(REG)))
    LOCK.active = 'd_train'
    eps,hashes = cohort('D_train',HOLD,'preflight')
    old = io.read(OLD_PRE)
    engine = Replay(refs)
    try:
        rs = previous.collect(eps,engine.nets,engine.engine)
    finally:
        engine.close()
    change = transitions(rs,old['records'])
    stats = base.summarize(rs,6)
    checks = pre_checks(stats,old)
    ok = base.passed(checks)
    LOCK.put(PRE,dict(registration_sha256=data.sha(REG),reference_sha256=data.sha(REF),manifest_sha256=hashes,
        records=rs,summary=stats,paired=change,checks=checks,passed=ok))
    LOCK.put(DEV/'preflight_decision.json',dict(status='RELEASE_D_CAL_ONCE' if ok else 'BLOCKED_AT_D_TRAIN',
        preflight_sha256=data.sha(PRE),checks=checks,release_h1=False))
    print('Preflight:',ok,checks,flush=True)
    return ok


def allow_cal():
    dec = io.read(DEV/'preflight_decision.json')
    check(dec['status']=='RELEASE_D_CAL_ONCE','D_cal not released')
    p = io.read(data.checked(PRE,dec['preflight_sha256']))
    stats = base.summarize(p['records'],6)
    checks = pre_checks(stats,io.read(OLD_PRE))
    check(p['registration_sha256']==data.sha(REG) and p['reference_sha256']==data.sha(REF) and same(p['summary'],stats)
          and p['passed'] is True and checks==p['checks']==dec['checks'] and base.passed(checks),'preflight seal mismatch')


def cal_checks(ds,stats,scored):
    checks = {}
    for k in DOMAINS:
        d,s,g = ds[k],stats[k],scored[k]['G3']['uncut_loaded']
        k1,n = d['k'],d['n']
        t = dict(population=(s['episodes'],s['frames'])==(40,670) and n==s['episode_max_error_mm']['n'],
            calibrated=d['status']=='calibrated' and d['alpha']==.05 and d['radius_m'] is not None and
            math.isfinite(d['radius_m']) and d['radius_m']>=0 and 1<=k1==(95*(n+1)+99)//100<=n<=40,
            effective_ge30=n>=30,zero_false_target=g['frames']==178 and g['false_targets']==0)
        if k.endswith('rgbd'):
            t.update({q:bool(s[q]['error_mm']['n'] and s[q]['error_mm']['p50']<.25) for q in G5})
        checks[k] = t
    return checks


def calibrate(refs):
    allow_cal()
    if VAL.exists():
        raise FileExistsError('later stage exists')
    LOCK.reserve_dir(CAL)
    LOCK.put(CAL/'registration.json',dict(study_sha256=data.sha(REG),reference_sha256=data.sha(REF),
        preflight_decision_sha256=data.sha(DEV/'preflight_decision.json'),baseline_sha256=CAL_PIN,rules=RULES['calibration']))
    LOCK.active = 'd_cal'
    eps,hashes = cohort('D_cal',range(40),'D_cal')
    old = io.read(data.checked(OLD_CAL,CAL_PIN))
    ids = {str(e['index']):io.fingerprint(e['frames']) for e in eps}
    check(ids==old['episode_frame_sha256'],'not the archived calibration exposures')
    engine = Replay(refs)
    try:
        rs = previous.collect(eps,engine.nets,engine.engine)
    finally:
        engine.close()
    paired = transitions(rs,old['records'])
    ds = study.calibration_data(rs)
    radii = {k:d['radius_m'] for k,d in ds.items()}
    stats = base.summarize(rs,6)
    residuals = {k:sorted(e['max_abs_error_m'] for e in es if e['max_abs_error_m'] is not None) for k,es in rs.items()}
    for es in rs.values():
        for e in es:
            e['calibration_episode_score_m'] = e['max_abs_error_m']
    scored = previous.score(rs,radii)
    checks = cal_checks(ds,stats,scored)
    ok = base.passed(checks)
    changes = {}
    for k,d in ds.items():
        o = old['domains'][k]
        changes[k] = dict(v41=o,delta_n=d['n']-o['n'],delta_radius_m=None if radii[k] is None else radii[k]-o['radius_m'],
            delta_effective_fraction=(d['n']-o['n'])/40,v41_G4=old['scored'][k]['G4'],v42_G4=scored[k]['G4'])
    LOCK.put(CRES,dict(registration_sha256=data.sha(CAL/'registration.json'),reference_sha256=data.sha(REF),
        manifest_sha256=hashes,episode_frame_sha256=ids,domains=ds,summary=stats,scored=scored,records=rs,
        sorted_episode_residuals_m=residuals,paired=paired,versus_v41=changes,checks=checks,passed=ok,executions=1))
    LOCK.put(CAL/'decision.json',dict(status='RELEASE_D_VAL_ONCE' if ok else 'BLOCKED_AT_D_CAL',
        calibration_sha256=data.sha(CRES),checks=checks,release_h1=False))
    print('D_cal:',ok,ds,checks,flush=True)
    return ok


def frozen_radii():
    dec = io.read(CAL/'decision.json')
    check(dec['status']=='RELEASE_D_VAL_ONCE','D_val not released')
    c = io.read(data.checked(CRES,dec['calibration_sha256']))
    reg = io.read(data.checked(CAL/'registration.json',c['registration_sha256']))
    checks = cal_checks(c['domains'],c['summary'],c['scored'])
    check(reg['study_sha256']==data.sha(REG) and reg['reference_sha256']==c['reference_sha256']==data.sha(REF)
          and reg['preflight_decision_sha256']==data.sha(DEV/'preflight_decision.json') and c['passed'] is True
          and c['checks']==dec['checks']==checks and base.passed(checks),'calibration seal mismatch')
    for k,d in c['domains'].items():
        x = sorted(e['calibration_episode_score_m'] for e in c['records'][k] if e['calibration_episode_score_m'] is not None)
        check(x==c['sorted_episode_residuals_m'][k] and len(x)==d['n'] and x[d['k']-1]==d['radius_m'],'radius not frozen rank')
    return {k:d['radius_m'] for k,d in c['domains'].items()}


def validate(refs):
    allow_cal()
    radii = frozen_radii()
    LOCK.reserve_dir(VAL)
    LOCK.put(VAL/'registration.json',dict(study_sha256=data.sha(REG),reference_sha256=data.sha(REF),calibration_sha256=data.sha(CRES),
        decision_sha256=data.sha(CAL/'decision.json'),radii_m=radii,G6_pins={relative(p):h for p,h in base.prior.G6_PINS.items()},
        tool_sha256=PINS[TOOL],scope=SCOPE,rules=RULES['validation']))
    LOCK.active = 'd_val'
    old = io.read(TOOL)
    check(all(old['gates'][g] is True for g in ('G1','G2')) and all(
        set(sub)==set(DOMAINS) and all(d['G1'] and d['G2'] for d in sub.values()) for sub in old['S1_C'].values()),
        'unqualified S1-C reference')
    eps,hashes = cohort('D_val',range(40),'D_val')
    ids = {str(e['index']):io.fingerprint(e['frames']) for e in eps}
    check(ids==old['episode_frame_sha256'] and sum(len(e['frames']) for e in eps)==693,'D_val exposure mismatch')
    engine = Replay(refs)
    try:
        rs = previous.collect(eps,engine.nets,engine.engine)
        paired = transitions(rs,io.read(V41)['records'])
        scored = previous.score(rs,radii)
        LOCK.reads.update(base.prior.G6_PINS)
        g6 = engine.engine.counterfactual(engine.nets,radii)
    finally:
        engine.close()
    states = {r['truth_m']:(r['rgb_sha256'],r['z_sha256']) for r in g6['cases']}
    actual = {r['structural_m']:(r['unprinted_rgb_sha256'],r['decoded_z_sha256']) for r in old['G6']['cases']}
    check(len(g6['cases'])==3 and set(states)=={.007,.008,.010} and states==actual and len(set(states.values()))==1
          and all(set(r['domains'])==set(DOMAINS[:2]) and same(r['domains'],g6['cases'][0]['domains'])
                  for r in g6['cases']),'G6 optical or output identity failed')
    gates = dict(G1=old['gates']['G1'],G2=old['gates']['G2'],G3=all(d['G3']['passed'] for d in scored.values()),
        G4=all(d['G4']['pass_ge_0p90'] is True for d in scored.values()),
        G5=all(scored[k]['G5']['stationary_hold']['pass_median_lt_0p25mm'] is True for k in DOMAINS if k.endswith('rgbd')),
        G6=g6['passed'])
    LOCK.put(VRES,dict(registration_sha256=data.sha(VAL/'registration.json'),executions=1,reference_sha256=data.sha(REF),
        calibration_sha256=data.sha(CRES),frozen_radii_m=radii,manifest_sha256=hashes,episode_frame_sha256=ids,
        honest_scope_and_provenance=SCOPE,S1_C_source_sha256=PINS[TOOL],S1_C=old['S1_C'],S1_B=scored,G6=g6,
        gates=gates,all_gates_passed=all(gates.values()),records=rs,paired=paired,hard_stop='D_val',release_h1=False))
    print('D_val terminal gates:',gates,flush=True)
    return True  # Seal the result, including a negative one. Never release another split.


def seal():
    allow_cal()
    radii = frozen_radii()
    v = io.read(VRES)
    check(v['registration_sha256']==data.sha(VAL/'registration.json') and v['frozen_radii_m']==radii and
          v['honest_scope_and_provenance']==SCOPE and v['S1_C_source_sha256']==PINS[TOOL] and v['release_h1'] is False
          and v['reference_sha256']==data.sha(REF) and v['calibration_sha256']==data.sha(CRES),'invalid terminal study')
    if any(p.exists() for p in (REGRESSION,COVERAGE,VAL/'delivery_sha256.json')):
        raise FileExistsError('terminal outputs exist')
    LOCK.put(VAL/'seal_attempt.json',dict(evaluation_sha256=data.sha(VRES),no_raw_data=True))
    subprocess.run([str(REPO/'.venv/Scripts/python.exe'),'-B',str(Path(__file__).resolve()),'_offline_regression'],check=True)
    r = io.read(REGRESSION)
    check(r['success'] and r['failures']==r['errors']==0 and not r['skipped'] and not r['static_checks']['errors'],
          'offline regressions not clean')
    files = [Path(__file__).resolve(),HERE/'s1b_reader_v4_2.py',HERE/'test_s1b_reader_v4_2.py',REG,REF,
        DEV/'fit_decision.json',DEV/'preflight_attempt.json',PRE,DEV/'preflight_decision.json',CAL/'registration.json',
        CRES,CAL/'decision.json',VAL/'registration.json',VRES,VAL/'seal_attempt.json',REGRESSION,COVERAGE]
    for p in files[:3]:
        data.checked(p,r['source_sha256'][relative(p)])
    check(all(b'\r' not in p.read_bytes() for p in files),'non-LF output')
    LOCK.put(VAL/'delivery_sha256.json',dict(files_sha256={relative(p):data.sha(p) for p in files},
        baseline_sha256={relative(p):h for p,h in PINS.items()},gates=v['gates'],regression_tests=r['tests_run'],
        hard_stop='D_val',release_h1=False))
    return True


@torch.inference_mode()
def main():
    if sys.argv[1:]==['_historical_mu']:
        torch.set_num_threads(2)
        historic_mu()
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=STAGES)
    stage = ap.parse_args().stage
    torch.set_num_threads(2)
    if stage=='fit_ood':
        return 0 if fit() else 2
    check(io.read(REG)==spec(),'registered code, inputs, or criteria changed')
    refs = gate_reference()
    if stage=='seal':
        return 0 if seal() else 2
    done = {'preflight':preflight,'D_cal':calibrate,'D_val':validate}[stage](refs)
    return 0 if done else 2


if __name__=='__main__':
    raise SystemExit(main())
