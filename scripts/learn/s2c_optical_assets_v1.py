"""Pinned optical deployment loader and isolated numeric dependency shims for S2-C."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO/'validation/task/markerless_stage2_v1/s2c_closed_loop_v1/optical_deployment.json'
BUNDLE_SHA256 = 'd29fc259917afd3376565f631a110f292dc032f8bbeb495e5f77e0b6a5a87690'
ASSET_KINDS = ('outboard','detector','slit','cad','raster')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(path,digest):
    path = Path(path)
    if not path.is_absolute() or sha256(path)!=digest:
        raise ValueError('pinned optical asset SHA-256 mismatch')
    return path


def load_deployment():
    if sha256(BUNDLE)!=BUNDLE_SHA256:
        raise ValueError('optical deployment bundle SHA-256 mismatch')
    with BUNDLE.open('r',encoding='ascii') as stream:
        bundle = json.load(stream)
    if set(bundle)!={'head','q_single','features','assets'}:
        raise ValueError('optical deployment schema mismatch')
    if bundle['q_single']!=3.105427690933453:
        raise ValueError('single-view conformal quantile mismatch')
    if set(bundle['assets'])!=set(ASSET_KINDS):
        raise ValueError('optical asset schema mismatch')
    assets = {};digests = {}
    for kind in ASSET_KINDS:
        item = bundle['assets'][kind]
        if set(item)!={'path','sha256'}:
            raise ValueError('optical asset entry schema mismatch')
        assets[kind] = checked(item['path'],item['sha256']);digests[kind] = item['sha256']
    features = bundle['features']
    if len(features)!=32 or len({x.get('name') for x in features})!=32:
        raise ValueError('32 distinct CAD vertex features required')
    for item in features:
        if set(item)!={'name','side','xyz_closed_yaw_mm'} or item['side'] not in (-1,1):
            raise ValueError('sanitized CAD feature schema mismatch')
    with np.load(assets['cad'],allow_pickle=False) as raw:
        prefix = '420179_'
        cad = {k[len(prefix):]:raw[k].copy() for k in raw.files if k.startswith(prefix)}
    required = {'hinge_Y','tip_Y','T_PY','T_Y_tip','hinge_slope_m_per_rad','jaw_max','yaw_mesh_V','yaw_mesh_F',
                'pitch_mesh_V','pitch_mesh_F','jaw_plus_V','jaw_plus_F','jaw_minus_V','jaw_minus_F'}
    if not required<=set(cad):
        raise ValueError('420179 CAD asset incomplete')
    return dict(head=bundle['head'],q_single=float(bundle['q_single']),features=features,assets=assets,digests=digests,cad=cad)


def image_channels(rgb,depth):
    z = np.zeros(rgb.shape[:2],np.float32) if depth is None else depth
    return np.concatenate((rgb.transpose(2,0,1).astype(np.float32)/255,z[None]*4),axis=0)


def native_crop_384(intr):
    w,h,f,far = map(float,intr)
    if (w,h) not in ((640.,480.),(1280.,960.)) or min(f,far)<=0:
        raise ValueError('unregistered camera')
    size = 384
    x,y = (int(w)-size)//2,(int(h)-size)//2
    return np.s_[y:y+size,x:x+size],np.array([f,f,w/2-x-.5,h/2-y-.5],dtype=np.float32)


def local_peaks(logits):
    import torch
    heat = logits.detach().float()
    n,h,w = heat.shape
    index = heat.flatten(1).argmax(1)
    cy,cx = index//w,index%w
    off = torch.arange(-2,3,device=heat.device)
    dy,dx = torch.meshgrid(off,off,indexing='ij')
    y,x = cy[:,None]+dy.flatten(),cx[:,None]+dx.flatten()
    valid = (y>=0)&(y<h)&(x>=0)&(x<w)
    patch = heat[torch.arange(n,device=heat.device)[:,None],y.clamp(0,h-1),x.clamp(0,w-1)]
    prob = patch.masked_fill(~valid,-torch.inf).softmax(1)
    return torch.stack(((prob*x).sum(1),(prob*y).sum(1)),1).cpu().numpy()


def peaks(pred):
    heat = pred['heat'][0].float()
    index = heat.flatten(1).argmax(1).cpu().numpy()
    xy = np.column_stack((index%heat.shape[2],index//heat.shape[2]))
    visible = ((pred['visibility'][0]>0)&(heat.flatten(1).amax(1)>0)).cpu().numpy()
    return xy,visible


def near_mask(mask,xy,radius):
    if not mask.any():
        return False
    x,y = np.asarray(xy).round().astype(int)
    lo = np.maximum((x-radius,y-radius),0)
    hi = np.minimum((x+radius+1,y+radius+1),mask.shape[::-1])
    yy,xx = np.where(mask[lo[1]:hi[1],lo[0]:hi[0]])
    return bool(np.any((xx+lo[0]-x)**2+(yy+lo[1]-y)**2<=radius**2))


def flow_at(flow,xy):
    import torch
    from slit_lip_track_net import sample_flow
    arg = torch.as_tensor(xy.reshape(1,-1,2),device=flow.device,dtype=torch.float32)
    return sample_flow(flow,arg,(512,512))[0].cpu().numpy().reshape(xy.shape)


def bracket(mask,gap):
    offsets = [(x,y) for x in range(-3,4) for y in range(-3,4) if 0<x*x+y*y<=9]
    h,w = mask.shape
    for p in gap:
        x,y = p
        left,right = [],[]
        for dx,dy in offsets:
            if 0<=x+dx<w and 0<=y+dy<h:
                label = mask[y+dy,x+dx]
                if label==2:
                    left.append((dx,dy))
                elif label==3:
                    right.append((dx,dy))
        for a in left:
            for b in right:
                if a[0]*b[0]+a[1]*b[1]<0:
                    yield p,p+a,p+b


def _module(name,**attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def install_numeric_shims():
    """Replace data-oriented modules with their pure numeric symbols before optical imports."""
    if 'torch' not in sys.modules:
        import torch
    else:
        torch = sys.modules['torch']
    data_ns = SimpleNamespace(SIZE=512,PROTOCOL_PATH=Path('denied-protocol.json'))
    def denied_io_read(path):
        if str(path).endswith('denied-protocol.json'):
            return {'splits_and_budget':{'storage':{'root':str(REPO/'scripts/learn')}}}
        raise PermissionError('deployment raster registration reads denied')
    io_ns = SimpleNamespace(read=denied_io_read,ROOT=REPO,HERE=REPO/'scripts/learn')
    _module('markerless_stage1_data',SIZE=384,native_crop=native_crop_384,image_channels=image_channels)
    _module('stage1_errata_v1_2',local_peaks=local_peaks,data=data_ns,io=io_ns)
    _module('s1c_support_v2',KEEP=(0,1,3,6,8,4,7))
    class ToolDetector(torch.nn.Module):
        pass
    _module('s1c_features_v1',ToolDetector=ToolDetector,native_crop=native_crop_384,
            landmarks=lambda cad: (_ for _ in ()).throw(PermissionError('legacy detector landmarks denied')),
            jaws_depth=lambda *a,**k: (_ for _ in ()).throw(PermissionError('legacy raster path denied')))
    v1 = SimpleNamespace(_flow_at=flow_at,FB_LIMIT_PX=1.5)
    _module('calibrate_conformal_stage1_v2',peaks=peaks,near_mask=near_mask,data=data_ns,v1=v1)
    _module('stage1_diag_v2_optics',bracket=bracket)
    from dataclasses import dataclass
    @dataclass(frozen=True)
    class WorkChart:
        prefix_mm:int
        front:np.ndarray
        direction:np.ndarray
        opening:np.ndarray
        aim:np.ndarray
        limit:np.ndarray
    _module('m5_v3_perception',WorkChart=WorkChart)


def bind_native_raster(raster,path,digest):
    import ctypes
    if sha256(path)!=digest:
        raise ValueError('pinned raster DLL SHA-256 mismatch')
    lib = ctypes.CDLL(str(path))
    fn = lib.draw_jaw
    arr = np.ctypeslib.ndpointer
    fn.argtypes = [arr(np.float64,ndim=2,flags='C_CONTIGUOUS'),arr(np.int32,ndim=2,flags='C_CONTIGUOUS'),
                   ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,arr(np.float64,ndim=2,flags='C_CONTIGUOUS')]
    fn.restype = None
    raster.kernel = lambda: fn
    return fn


def import_optics(deployment):
    """Import frozen numeric modules after installing only local numerical shims."""
    install_numeric_shims()
    vision = str(REPO/'scripts/vision')
    if vision not in sys.path:
        sys.path.insert(0,vision)
    import raster_v3_1 as raster
    item = deployment['assets']['raster']
    bind_native_raster(raster,item,deployment['digests']['raster'])
    import s2u3a1_fast_pose_reader as fast
    import s2u3a_detector_world_b as detector_mod
    import s2u3b_slit_net_v5 as slit_net_mod
    import s2u3b1_slit_reader_v5_1 as slit_reader
    import s2u3b1_scale as scale
    if fast.kernel is not raster.kernel:
        raise RuntimeError('fast pose reader did not bind the deployed raster kernel')
    forbidden = ('sim_world','ground_truth','markerless_stage1_supervision','stage1_amendment_io','eval_stage2','s2c_protocol','s2b_protocol')
    loaded = [name for name in sys.modules if any(token in name for token in forbidden)]
    if loaded:
        raise PermissionError('prohibited transitive optical dependency: '+','.join(sorted(loaded)))
    for shim in ('markerless_stage1_data','stage1_errata_v1_2','s1c_features_v1','s1c_support_v2',
                 'calibrate_conformal_stage1_v2','stage1_diag_v2_optics','m5_v3_perception'):
        if getattr(sys.modules[shim],'__file__',None) is not None:
            raise PermissionError('numeric shim was replaced by a file module')
    return SimpleNamespace(raster=raster,fast=fast,detector_mod=detector_mod,slit_net_mod=slit_net_mod,
                           slit_reader=slit_reader,scale=scale)

