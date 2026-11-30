"""Offline description only: observe frozen Main heads and count weak-label visible terminal rows."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO/'validation/task/markerless_stage1_v1'
DEV = BASE/'s1b_dev_v4'
STORE = Path('F:/davinci_m5_learn/markerless_stage1_v1')
DEST = DEV/'diag_uncertainty_and_fold_prevalence_v4_1.json'


class Boundary:
    def __init__(self):
        self.allow = set()

    def __call__(self,event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir'):
            return
        for name in args[:2 if event=='os.rename' else 1]:
            if not isinstance(name,(str,bytes)):
                continue
            p = Path(os.path.abspath(os.fsdecode(name)))
            if any(q.lower() in ('d_cal','d_val') or 'h1_holdout' in q.lower() for q in p.parts):
                raise PermissionError('forbidden split')
            flags = args[2] if event=='open' else 0
            mutating = event not in ('open','os.listdir','os.scandir') or flags&(
                os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND|os.O_WRONLY)
            if mutating and (p.is_relative_to(REPO) or p.is_relative_to(STORE)):
                if p!=DEST or event!='open' or not flags&os.O_EXCL:
                    raise PermissionError('only one fresh diagnostic report may be written')
            elif p.is_relative_to(REPO/'validation') or p.is_relative_to(STORE):
                if event!='open' or p not in self.allow:
                    raise PermissionError(f'outside read allowlist: {p}')


LOCK = Boundary()
sys.addaudithook(LOCK)

import numpy as np
from scipy.linalg import solve_triangular
import torch

import diag_current_frame_fold_v4_1 as prior
import markerless_stage1_supervision as sup

data,reader = prior.data,prior.reader
OLD = prior.DEST
FIT = set(range(320))-set(prior.HOLD)
BANDS = (.0001,.0005,.0015,None)
T = (1.,1.5,2.,3.)
GROUPS = ('normal','middle','large_under','large_over','abstained')
STREAMS = data.STREAMS
ROWS = prior.STATIONS_V4
KEYS = ['lip_left','lip_right','apex']+[f'row{j}_{b}' for j in ROWS for b in ('left','right')]
PINS = {**prior.PINS,OLD:'a7916636aad0ca817b95912893109d4f55367aff0238370951705ec37f6a42af',
    HERE/'diag_current_frame_fold_v4_1.py':'ec2508a0099033c234b01af53716cd17b4fadbf6926f9f8725fc16e5d2eebb10',
    DEV/'training_registration.json':prior.TRAIN_REG,DEV/'cache.json':'225c5be164dc0bcccb14d85ff6ae78d791bad1041f3d09ae6235a17ab021e44d',
    HERE/'markerless_stage1_supervision.py':'e980f37026efb8f571a8c1faf8f941500990234b4ece3d61da6c97b307634769',
    HERE/'build_visible_slit_labels.py':'3af66f55edbf2e26a93559ec2a789278d7796d8d142658cd2991662a56ce7a4f'}
CHAIN = '7ebf59d9bea644dbb7b573be82daa219975f27faf51d76894e5ed67c8ec6ab58'
SPEC = dict(cohort='Primary: 34 Main RGB-D finite cuts, paired by exposure, both streams, RGB-D error bins. '
    'Also each stream on its own finite cuts with its own error. Frozen decisions and optical regions verified. '
    'No weak/structural targets enter model, region definitions, or embedding vectors.',
    heads='Temperature 1, nats, frozen logits promoted to float64. All 15 visibility channels. Heat: full-field '
    'peak, softmax in centered 9x9, central moments about its probability centroid; trace=var_x+var_y, px^2. '
    'Mask: mean per-pixel 6-class entropy, 11x11 centered on rounded DSNT apex and native forward 2-6px '
    'half-annulus using supported row0->10 axis. Null if no reliable axis. Report learned-tile sample counts.',
    feature='Independent per stream: current half of fuse output f.chunk(2)[1], spatial average and maximum '
    '(96 each) and their concatenation. Every cut frame of the 304 fitting episodes regardless of reader '
    'acceptance. Deterministic within-band SHA256 ordering with seed 41017; first floor(3*n/4) episodes '
    'supply moment estimates, remainder a disjoint distance comparator. Report ECDF (<=), not p-values. '
    'Cosine distance to reference mean, sqrt quadratic distance with OAS covariance (MLE, spherical target) '
    '+ 1e-10 * mean variance on diagonal. No feature normalization, label-based tuning, or model updates.',
    geometry='All 304 fit episodes, every structurally cut sheet exposure, Main and HD separately. Use '
    'source-verified six-class weak training mask, not tracker predictions. Class 1 requires a dead seam '
    'face with >2mm raw-depth background, supported banks, non-live foreground and >=2 connected pixels. '
    'Reproject broken central triangles with original perspective z-buffer; assign each positive pixel its '
    'nearest broken face row. s_visible_mm=max(row+1) (distal cell boundary, not connected-prefix proof). '
    'Empty positive mask means 0 mm of demonstrated opening, counted explicitly; also report partial-visible '
    'denominators (positive_visible means at least one supported opening pixel). hidden=s_true-s_visible '
    'signed, no clipping. Only the optical shortfall is measured: '
    'self-occlusion, instrument occlusion, pixel resolution, depth support and weak-label misses are not '
    'causally distinguished. Row lengths integral mm, so >=1.5 and >=2.0 coincide. No threshold search.',
    denominators='Primary frame denominator: all cut sheet frames in stratum. Episode denominator: episodes '
    'with >=1 cut sheet frame; numerator: >=1 qualifying frame. Also give all enrolled episodes denominator. '
    'Frames from a trajectory are correlated. G6 is one native Main observation, not multiple samples.')


def read(p):
    return json.loads(p.read_bytes())


def digest(text):
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def stats(values):
    return prior.distribution(values)


def manifests():
    paths = [data.ROOT/f'D_train/ep{i:05d}.json' for i in range(320)]
    LOCK.allow.update(paths)
    cache = read(DEV/'cache.json')
    receipts = {(r['index'],r['view']):r for r in cache['receipts']}
    reg = read(DEV/'training_registration.json')
    if (set(reg['fit'])!=FIT or set(reg['held_out'])!=set(prior.HOLD) or len(receipts)!=640
        or reg['cache_sha256']!=PINS[DEV/'cache.json'] or digest(''.join(data.sha(p) for p in paths))!=CHAIN):
        raise ValueError('wrong frozen experiment')
    eps = []
    for i,p in enumerate(paths):
        e = read(p)
        folder = STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
        rs = e['frames']
        names = [r['name'] for r in rs]
        if (Path(e['out'])!=folder or e['episode']['split']!='D_train' or e['episode']['index']!=i or
            e['episode']['guide_band_m'] not in BANDS or len(set(names))!=len(names) or any(Path(n).name!=n for n in names)):
            raise ValueError('ambiguous episode')
        ref = names.index(e['reference_frame'])
        files = {}
        for v in data.VIEWS:
            item = receipts[i,v]
            if (item['file']!=f'ep{i:05d}_{v}.npz' or item['role']!=('fit' if i in FIT else 'held_out') or
                item['frame_sha256']!=digest(''.join(r['sha256'] for r in rs)) or (item['ref'],item['frames'])!=(ref,len(rs))):
                raise ValueError('cache/manifest identity disagreement')
            if i in FIT or v=='main':
                path = STORE/'_cache_s1b_v4'/item['file']
                LOCK.allow.add(path)
                files[v] = path,item['sha256']
        if i in FIT:
            LOCK.allow.update(folder/n for n in names)
        eps.append(dict(i=i,ref=ref,folder=folder,rows=rs,band=e['episode']['guide_band_m'],files=files))
    return eps


def visible_rows(a,prefix,positive):
    ys,xs = np.where(positive)
    if not len(ys):
        return dict(visible_mm=0,positive_px=0,row_px={})
    nodes = a['label_nodes'].reshape(sup.NV*sup.NU,3)
    cam = (nodes-a[prefix+'cam_t'])@a[prefix+'cam_R']
    intr = a[prefix+'intrinsics']
    _,k = data.native_crop(intr)
    uv = sup.project(cam,k)
    alive = {(min(x,y),max(x,y)):bool(b) for x,y,b in a['label_tissue_alive']}
    zz = np.full(positive.shape,np.inf)
    rows = np.full(positive.shape,-1,np.int8)
    for ix,edges in sup._SURFACE_TRIS:
        j,col = divmod(ix[0],sup.NU)
        if col!=sup.SEAM or all(alive.get(e,False) for e in edges):
            continue
        z = cam[list(ix),2]
        if not ((z>0)&(z<intr[3])).all():
            continue
        y,x,d = sup.pixel_hits(uv[list(ix)]+.5,z)
        win = d<zz[y,x]
        yy,xx = y[win],x[win]
        zz[yy,xx],rows[yy,xx] = d[win],j
    observed = rows[ys,xs]
    if (observed<0).any():
        raise ValueError('positive mask pixels without a projected broken face')
    ids,counts = np.unique(observed,return_counts=True)
    return dict(visible_mm=int(ids[-1])+1,positive_px=len(ys),row_px={str(j):int(n) for j,n in zip(ids,counts)})


def geometry(e,masks):
    rows = []
    for j,r in enumerate(e['rows']):
        with np.load(data.checked(e['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
            truth = float(a['label_cut_length'])*1000
            if not np.isfinite(truth) or truth<0 or (truth>0 and not r['has_sheet']):
                raise ValueError('invalid signed structural truth')
            if not truth:
                continue
            if j<e['ref'] or abs(round(truth)-truth)>=1e-8:
                raise ValueError('unexpected cut or nonintegral structural row')
            views = {}
            for v,prefix in zip(data.VIEWS,('','hd_'),strict=True):
                m = visible_rows(a,prefix,masks[v][j]==1)
                views[v] = dict(m,hidden_mm=round(truth)-m['visible_mm'])
            rows.append(dict(episode=e['i'],j=j,frame=r['name'],band=e['band'],true_mm=truth,views=views))
    return rows


def rates(rs,episodes,view):
    ids = {r['episode'] for r in rs}
    has = [r for r in rs if r['views'][view]['positive_px']]
    def counts(sub):
        den = len(sub)
        eps = {r['episode'] for r in sub}
        def frac(n,total):
            return n/total if total else None
        ans = {}
        for t in T:
            hit = [r for r in sub if r['views'][view]['hidden_mm']>=t]
            n = len({r['episode'] for r in hit})
            ans[str(t)] = dict(frames=len(hit),frame_fraction=frac(len(hit),den),episodes=n,
                episode_fraction=frac(n,len(eps)),fraction_all_enrolled=frac(n,len(episodes)))
        return dict(frames=den,episodes=len(eps),thresholds_mm=ans)
    return dict(enrolled_episodes=len(episodes),cut_episodes=len(ids),no_positive_frames=len(rs)-len(has),
        no_positive_episodes=len({r['episode'] for r in rs if not r['views'][view]['positive_px']}),
        beyond_truth_frames=sum(r['views'][view]['hidden_mm']<0 for r in rs),all_cut=counts(rs),positive_visible=counts(has))


class Observer:
    def __init__(self,net):
        self.net = net
        self.current = self.tile = None
        self.hooks = [net.fuse.register_forward_hook(self.feature),net.register_forward_hook(self.head)]

    def feature(self,module,inputs,out):
        f = out.chunk(2)[1].detach().float()
        self.current = np.stack([f.mean((2,3))[0].cpu().numpy(),f.amax((2,3))[0].cpu().numpy()])

    def head(self,module,inputs,out):
        self.tile = out['origin'][1].tolist(),out['mask'].shape[-1]

    def predict(self,source,x,k):
        self.current = self.tile = None
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = self.net.predict_full(source,x,k)
        if self.current.shape!=(2,96) or self.tile is None:
            raise ValueError('missing current-frame features')
        return pred,self.current.copy(),self.tile

    def close(self):
        for hook in self.hooks:
            hook.remove()


def moments(logits):
    l = np.asarray(logits,np.float64)
    p = np.exp(l-l.max())
    p /= p.sum()
    y,x = np.indices(p.shape)
    dx,dy = x-(p*x).sum(),y-(p*y).sum()
    vx,vy = (p*dx**2).sum(),(p*dy**2).sum()
    return dict(entropy_nats=float(-(p*np.log(np.maximum(p,1e-300))).sum()),var_x_px2=vx,var_y_px2=vy,
                cov_xy_px2=(p*dx*dy).sum(),variance_trace_px2=vx+vy)


def entropy_region(mask,pts,tile):
    if pts is None or not len(pts):
        return dict(pixels=0,learned_pixels=0,mean_nats=None)
    x,y = pts.T
    l = mask[:,y,x].astype('f8')
    l -= l.max(axis=0)
    exp = np.exp(l)
    z = exp.sum(axis=0)
    h = np.log(z)-(exp*l).sum(axis=0)/z
    (tx,ty),size = tile
    return dict(pixels=len(pts),learned_pixels=int(((x>=tx)&(x<tx+size)&(y>=ty)&(y<ty+size)).sum()),
                mean_nats=float(h.mean()))


def head_stats(pred,chart,k,tile):
    heat = pred['heat'][0].float().cpu().numpy()
    vis = pred['visibility'][0].float()
    ps,vs = vis.sigmoid().tolist(),vis.tolist()
    keyed = {n:dict(logit=v,sigmoid=p) for n,v,p in zip(KEYS,vs,ps,strict=True)}
    heatstats = {}
    (tx,ty),size = tile
    for j,name in enumerate(KEYS):
        a = heat[j]
        y,x = np.unravel_index(np.argmax(a),a.shape)
        y0,y1,x0,x1 = max(y-4,0),min(y+5,a.shape[0]),max(x-4,0),min(x+5,a.shape[1])
        heatstats[name] = dict(peak_logit=float(a[y,x]),peak_crop_xy=[int(x),int(y)],pixels=(x1-x0)*(y1-y0),
            learned_pixels=max(0,min(x1,tx+size)-max(x0,tx))*max(0,min(y1,ty+size)-max(y0,ty)),
            **moments(a[y0:y1,x0:x1]))
    logits = pred['mask'][0].float().cpu().numpy()
    mask = logits.argmax(0)
    peaks,_ = reader.optical.peaks(pred,True)
    apex = peaks[2]
    direction = None
    if chart is not None:
        src,paired,_,_ = chart
        dst = src+reader.optical.old.v1._flow_at(pred['forward'],src)
        inside = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<data.SIZE-1).all(-1)
        dst = np.where(inside[...,None],dst,0.)
        cycle = np.linalg.norm(dst+reader.optical.old.v1._flow_at(pred['backward'],dst)-src,axis=-1)
        keep = paired&(inside&(cycle<=1.5)).all(1)&reader.optical.paired_banks(mask,dst,max(1,round(k[0]/457.2)))
        direction = prior.axis(dst.mean(1),keep)
    x,y = np.rint(apex).astype(int)
    yy,xx = np.mgrid[max(0,y-5):min(data.SIZE,y+6),max(0,x-5):min(data.SIZE,x+6)]
    ann = prior.forward_annulus(apex,direction,mask.shape)
    return dict(visibility=keyed,heat=heatstats,apex_crop_xy=apex.tolist(),axis_unit=prior.clean(direction),
        mask_entropy=dict(apex_11x11=entropy_region(logits,np.column_stack((xx.ravel(),yy.ravel())),tile),
                          distal_half_annulus=entropy_region(logits,ann,tile)))


def tensor(rgb,z):
    return torch.from_numpy(data.image_channels(rgb,z))[None].cuda().contiguous(memory_format=torch.channels_last)


def inputs(rgb,z,k,j):
    return {s:tensor(rgb[j],z[j] if s=='stream_rgbd' else None) for s in STREAMS},torch.from_numpy(k[j])[None].cuda()


def held(e,obs,sensors,old,previous,primary):
    rgb,z,k = (sensors[q] for q in ('rgb','z','k'))
    ix = e['i']
    ref = e['ref']
    refs,K = inputs(rgb,z,k,ref)
    charts = {}
    for s in STREAMS:
        pred,_,_ = obs.predict(refs[s],refs[s],K)
        charts[s] = reader.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),z[ref] if s==STREAMS[0] else None,k[ref])
    records = []
    for j,r in enumerate(e['rows']):
        key = (ix,r['name'])
        if not any(key in previous[s] for s in STREAMS):
            continue
        cur,K = inputs(rgb,z,k,j)
        for s in STREAMS:
            pred,vector,tile = obs.predict(refs[s],cur[s],K)
            res = reader.measure(*charts[s],pred,z[j] if s==STREAMS[0] else None,k[j])
            proof = old[s][key]
            sm = res['s_m']
            if (res['reason']!=proof['reason'] or (sm is None)!=(proof['s_m'] is None)
                or sm is not None and abs(sm-proof['s_m'])>1e-9):
                raise ValueError(f'frozen readout mismatch: {key} {s}')
            metrics = head_stats(pred,charts[s][0],k[j],tile)
            g = previous[s].get(key)
            if g and not np.allclose(metrics['apex_crop_xy'],g['optics']['apex_crop_xy'],rtol=0,atol=1e-4):
                raise ValueError('different optical apex')
            records.append(dict(episode=ix,frame=r['name'],stream=s,s_hat_mm=None if sm is None else sm*1000,
                truth_mm=proof['truth_m']*1000,reader_reason=res['reason'],own_group=g['group'] if g else 'abstained',
                paired_rgbd_group=primary[key]['group'] if key in primary else None,heads=metrics,vector=vector))
    return records


def get_g6(obs,frozen):
    meta = read(prior.ARCH/'meta.json')
    intr = np.array([meta[k] for k in ('W','H','f','far')])
    refs,out = {},{}
    for tick in ('007','016'):
        rgb,z,k,_,hashes = prior.archive_image(prior.ARCH/f'tick_{tick}.npz',intr)
        if hashes!=frozen['G6']['sensor_hashes_rgb_depth'][tick]:
            raise ValueError('different archived optics')
        for s in STREAMS:
            zs = z if s==STREAMS[0] else None
            x = tensor(rgb,zs)
            pred,vec,tile = obs.predict(x if tick=='007' else refs[s][0],x,torch.from_numpy(k)[None].cuda())
            if tick=='007':
                refs[s] = x,reader.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),zs,k)
            else:
                res = reader.measure(*refs[s][1],pred,zs,k)
                if abs(res['s_m']*1000-frozen['G6']['optics']['main_'+s]['s_hat_mm'])>1e-6:
                    raise ValueError('different archived inference')
                out[s] = dict(stream=s,s_hat_mm=res['s_m']*1000,vector=vec,heads=head_stats(pred,refs[s][1][0],k,tile))
    return out


def distances(train,query):
    x,y = np.asarray(train,np.float64),np.asarray(query,np.float64)
    mu = x.mean(0)
    xc = x-mu
    emp = xc.T@xc/len(x)
    p = len(mu)
    tr = np.trace(emp)/p
    alpha = np.mean(emp**2)
    den = (len(x)+1)*(alpha-tr**2/p)
    lam = min(1.,(alpha+tr**2)/den) if den>0 else 1.
    if tr<=0 or np.linalg.norm(mu)==0 or (np.linalg.norm(y,axis=1)==0).any():
        raise ValueError('degenerate embedding')
    cov = (1-lam)*emp+(lam+1e-10)*tr*np.eye(p)
    w = solve_triangular(np.linalg.cholesky(cov),(y-mu).T,lower=True)
    cos = 1-y@mu/(np.linalg.norm(y,axis=1)*np.linalg.norm(mu))
    return dict(cosine=np.clip(cos,0,2),mahalanobis=np.linalg.norm(w,axis=0)),dict(
        shrinkage=lam,mean_variance=tr,features=p,reference_frames=len(x))


def ood(features,heldout,g6,moment_ids):
    desc = {}
    for s in STREAMS:
        ref = np.array([r[s] for r in features if r['episode'] in moment_ids])
        cmp = [r for r in features if r['episode'] not in moment_ids]
        obs = [r for r in heldout if r['stream']==s]+[g6[s]]
        n = len(cmp)
        query = np.array([r[s] for r in cmp]+[r['vector'] for r in obs])
        desc[s] = {}
        for name,select in [('mean',lambda a:a[:,0]),('max',lambda a:a[:,1]),('concat',lambda a:a.reshape(len(a),-1))]:
            ds,spec = distances(select(ref),select(query))
            desc[s][name] = dict(spec,comparator={})
            for metric,vals in ds.items():
                comp = vals[:n]
                desc[s][name]['comparator'][metric] = dict(stats(comp),min=comp.min(),max=comp.max())
                for r,d in zip(obs,vals[n:],strict=True):
                    r.setdefault('ood',{})[f'{name}_{metric}'] = dict(distance=float(d),comparator_ECDF=float(np.mean(comp<=d)))
        for r in obs:
            # Full current-frame vectors are retained for held-out/G6 observations.
            v = r.pop('vector')
            r['bottleneck'] = dict(mean=v[0].tolist(),max=v[1].tolist())
    return desc


def summarize(records):
    def flat(r):
        h = r['heads']
        return {**{f'visibility.{k}.{q}':v for k,a in h['visibility'].items() for q,v in a.items()},
                **{f'heat.{k}.{q}':v for k,a in h['heat'].items() for q,v in a.items() if q not in ('peak_crop_xy','pixels','learned_pixels')},
                **{f'mask.{k}.entropy_nats':a['mean_nats'] for k,a in h['mask_entropy'].items()},
                **{f'ood.{k}.{q}':v for k,a in r['ood'].items() for q,v in a.items()}}
    out = {}
    for s in STREAMS:
        rs = [r for r in records if r['stream']==s]
        keys = flat(rs[0]).keys()
        out[s] = {}
        for cohort,field in [('paired_34','paired_rgbd_group'),('own_finite','own_group')]:
            out[s][cohort] = {}
            for g in GROUPS[:4]:
                sub = [r for r in rs if r[field]==g]
                vals = [flat(r) for r in sub]
                out[s][cohort][g] = dict(frames=len(sub),episodes=len({r['episode'] for r in sub}),
                    metrics={k:stats([v[k] for v in vals]) for k in keys})
    return out


@torch.inference_mode()
def main():
    if DEST.exists():
        raise FileExistsError('diagnostic already exists')
    LOCK.allow.update(PINS)
    for p,h in PINS.items():
        data.checked(p,h)
    eps = manifests()
    frozen = read(OLD)
    pf = read(prior.DEV/'preflight_16ep_v4_1.json')['records']
    old = {s:{(e['index'],f['frame']):f for e in pf['main_'+s] for f in e['frames']} for s in STREAMS}
    prev = {s:{(f['episode'],f['frame']):f for f in frozen['cut_finite_frames']['main_'+s]} for s in STREAMS}
    if [len(prev[s]) for s in STREAMS]!=[34,41]:
        raise ValueError('wrong finite populations')
    torch.set_num_threads(2)
    state = torch.load(DEV/'s1b_tracker_v4_main.pt',map_location='cpu',weights_only=True)
    if state['view']!='main' or state['epoch']!=18 or state['registration_sha256']!=prior.TRAIN_REG:
        raise ValueError('wrong frozen Main network')
    net = prior.TrackerV4('main').cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    net.load_state_dict(state['model'])
    obs = Observer(net)
    records,features,survey = [],[],[]
    for e in eps:
        i = e['i']
        sensors,masks = {},{}
        for v,(p,h) in e['files'].items():
            with np.load(data.checked(p,h),allow_pickle=False) as a:
                if int(a['ref'])!=e['ref']:
                    raise ValueError('wrong I0')
                if v=='main':
                    sensors = {k:a[k] for k in ('rgb','z','k')}
                if i in FIT:
                    masks[v] = a['mask']
        if i not in FIT:
            records.extend(held(e,obs,sensors,old,prev,prev[STREAMS[0]]))
        else:
            cuts = geometry(e,masks)
            survey.extend(cuts)
            if cuts:
                rgb,z,k = (sensors[q] for q in ('rgb','z','k'))
                refs,_ = inputs(rgb,z,k,e['ref'])
                for r in cuts:
                    cur,K = inputs(rgb,z,k,r['j'])
                    f = {s:obs.predict(refs[s],cur[s],K)[1] for s in STREAMS}
                    features.append(dict(episode=i,frame=r['frame'],**f))
        if (i+1)%40==0:
            print('D_train only:',i+1,'/ 320 manifests;',len(survey),'fit cut frames',flush=True)
    g6 = get_g6(obs,frozen)
    obs.close()
    strata = {('null' if band is None else str(band)):[e['i'] for e in eps if e['i'] in FIT and e['band']==band] for band in BANDS}
    moment_ids = set()
    for ids in strata.values():
        moment_ids.update(sorted(ids,key=lambda i:digest(f'41017/{i}'))[:3*len(ids)//4])
    o = ood(features,records,g6,moment_ids)
    pop = {}
    for v in data.VIEWS:
        pop[v] = {b:rates([r for r in survey if r['episode'] in ids],ids,v) for b,ids in strata.items()}
        pop[v]['all'] = rates(survey,FIT,v)
    if len(survey)!=len({(r['episode'],r['frame']) for r in survey}) or len(features)!=len(survey):
        raise ValueError('geometry or OOD census incomplete')
    for s in STREAMS:
        rs = [r for r in records if r['stream']==s]
        if (set((r['episode'],r['frame']) for r in rs)!=set.union(*[set(x) for x in prev.values()])
            or len([r for r in rs if r['paired_rgbd_group']])!=34):
            raise ValueError('paired exposure population incomplete')
    out = dict(specification=SPEC,source_sha256=data.sha(Path(__file__)),input_sha256={p.relative_to(REPO).as_posix():h for p,h in PINS.items()},
        D_train_manifest_chain_sha256=CHAIN,fit_episodes_by_band=strata,held_out=prior.HOLD,
        training_cut_reference=dict(moment_episodes=sorted(moment_ids),comparator_episodes=sorted(FIT-moment_ids),
            moment_frames=sum(r['episode'] in moment_ids for r in features),comparator_frames=sum(r['episode'] not in moment_ids for r in features),
            moment_cut_episodes=len({r['episode'] for r in features}&moment_ids),comparator_cut_episodes=len({r['episode'] for r in features}-moment_ids),
            models=o),held_out_groups=summarize(records),held_out_records=records,G6=g6,prevalence=pop,
        train_geometry_frames=survey,hard_stop='diagnostic only',trained=False,threshold_search=False)
    with DEST.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(prior.clean(out),f,indent=2,allow_nan=False)
        f.write('\n')
    print('Completed one write-once report',flush=True)


if __name__=='__main__':
    main()
