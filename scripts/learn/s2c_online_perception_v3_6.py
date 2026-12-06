"""V3.6 isolated optical-only S2-C perception worker."""
import json
import math
from multiprocessing import shared_memory
from types import FunctionType,SimpleNamespace

import numpy as np

import s2c_online_perception_v1 as frozen
import s2c_online_perception_v2 as v2
import s2c_online_perception_v3_3 as v3_3
import s2c_online_perception_v3_4 as v3_4

POSE_DLL = v3_4.POSE_DLL
POSE_DLL_SHA256 = v3_4.POSE_DLL_SHA256
BUNDLE_SHA256 = v3_4.BUNDLE_SHA256
staging_from_xyz = v3_4.staging_from_xyz
install_boundary = v3_4.install_boundary
ROWS=(0,2,4,6,8,10)
WORK_TAG_RULES={
    'entrance_work_ref':(True,True),
    'work_entrance':(True,False),
    'closed_secondary':(True,False),
    'post_bite_view':(True,False),
    'closed_alignment':(True,False),
    'view_recheck':(True,False),
    'open_closure_gate':(False,False),
}
PRIOR_TAGS={'closed_alignment','open_closure_gate'}


def _valid_prior(prior):
    return type(prior) is float and math.isfinite(prior) and 0<=prior<=10.5


def validate_request(obj):
    if type(obj) is not dict or 'state' not in obj:
        return False
    base_keys=v2.REQUEST_KEYS
    if obj['state'] in ('HOLD','READ'):
        return set(obj)==base_keys and v2.validate_request(obj)
    if obj['state']!='WORK' or set(obj)!=base_keys|{'prior_mm','tag','closed'}:
        return False
    stripped={k:v for k,v in obj.items() if k not in ('tag','closed')}
    if not v2.validate_request(stripped):
        return False
    tag=obj.get('tag');closed=obj.get('closed');ref=obj.get('reference')
    if type(tag) is not str:
        return False
    rule=WORK_TAG_RULES.get(tag)
    if rule is None or type(closed) is not bool or (closed,ref)!=rule:
        return False
    prior=obj.get('prior_mm')
    if tag in PRIOR_TAGS:
        return _valid_prior(prior)
    return prior is None


def _chart_with_opening(chart,opening):
    if chart is None:
        return None
    if type(chart) is dict:
        return dict(chart,opening=opening)
    names=('prefix_mm','front','direction','opening','aim','limit')
    if not all(hasattr(chart,k) for k in names):
        return None
    vals=[getattr(chart,k) for k in names]
    vals[3]=opening
    try:
        return type(chart)(*vals)
    except Exception:
        return None


def _observed_opening(pairs,valid,d,observed_mask=None):
    mask=np.asarray(valid,dtype=bool).copy() if observed_mask is None else np.asarray(observed_mask,dtype=bool).copy()
    chords=[]
    for i in np.flatnonzero(mask):
        if i>=len(pairs) or not np.isfinite(pairs[i]).all():
            continue
        chords.append(np.asarray(pairs[i,1]-pairs[i,0],dtype=float))
    if len(chords)<1:
        return None
    opening=np.mean(chords,axis=0)
    opening=opening-float(opening@d)*d
    norm=float(np.linalg.norm(opening))
    if not np.isfinite(norm) or norm<1e-6:
        return None
    return opening/norm


def _chart_object(factory,prefix,front,d,opening,aim,limit):
    vals=(int(np.floor(prefix+.5)),np.asarray(front,dtype=float),np.asarray(d,dtype=float),
        np.asarray(opening,dtype=float),np.asarray(aim,dtype=float),np.asarray(limit,dtype=float))
    if factory is not None:
        try:
            return factory(*vals)
        except Exception:
            return None
    return SimpleNamespace(prefix_mm=vals[0],front=vals[1],direction=vals[2],opening=vals[3],aim=vals[4],limit=vals[5])


def _station_chart(pairs,valid,mm,original_chart,*,opening_mask=None,row8_clamped=False):
    try:
        pairs=np.asarray(pairs,dtype=float).copy();valid=np.asarray(valid,dtype=bool).copy()
        if pairs.shape!=(6,2,3) or valid.shape!=(6,):
            return None
        ids=np.flatnonzero(valid)
        if len(ids)<3:
            return None
        rows=np.asarray(ROWS,dtype=float)[ids]
        a=pairs[ids];rs=rows;mid=a.mean(1)
        axis=mid[-1]-mid[0];norm=float(np.linalg.norm(axis))
        if not np.isfinite(norm) or norm<1e-6:
            return None
        d=axis/norm
        if not np.isfinite(mid).all() or np.any(np.diff(mid@d)<=0):
            return None
        def at(x):
            j=int(np.clip(np.searchsorted(rs,x),1,len(rs)-1))
            f=(x-rs[j-1])/(rs[j]-rs[j-1])
            if not 0<=f<=(1.08 if rs[j]==10 else 1.):
                return None
            return a[j-1]+f*(a[j]-a[j-1])
        front_pair=at(float(mm))
        if front_pair is None:
            return None
        if row8_clamped:
            if 4 not in ids:
                return None
            row8=list(ids).index(4)
            aim_point=limit_point=mid[row8]
        else:
            aim_pair=at(9.)
            if aim_pair is None:
                return None
            aim_point=aim_pair.mean(0);limit_point=mid[-1]
        opening=_observed_opening(pairs,valid,d,opening_mask)
        if opening is None:
            return None
        factory=getattr(original_chart,'__globals__',{}).get('WorkChart')
        return _chart_object(factory,float(mm),front_pair.mean(0),d,opening,aim_point,limit_point)
    except Exception:
        return None


def _ordinary_chart(pairs,valid,mm,original_chart):
    if isinstance(mm,(bool,str,bytes)):
        return None
    try:
        mm=float(mm)
    except (TypeError,ValueError,OverflowError):
        return None
    if not math.isfinite(mm) or not 0<=mm<=10.5:
        return None
    try:
        valid_arr=np.asarray(valid,dtype=bool)
        ids=np.flatnonzero(valid_arr)
        if valid_arr.shape!=(6,) or len(ids)<3:
            return None
        rows=np.asarray(ROWS,dtype=float)[ids]
        if rows[-1]!=10 or mm<float(rows[0]):
            return None
    except Exception:
        return None
    return _station_chart(pairs,valid_arr,mm,original_chart)


def _general_prior_chart(pairs,valid,prior,original_chart,*,closed,tag):
    pairs=np.asarray(pairs,dtype=float).copy();valid=np.asarray(valid,dtype=bool).copy()
    if pairs.shape!=(6,2,3) or valid.shape!=(6,) or len(np.flatnonzero(valid))<3:
        return None,None
    observed_valid=valid.copy()
    ids=np.flatnonzero(valid);rows=np.asarray(ROWS,dtype=float)
    first=float(rows[ids[0]])
    extrapolated=False
    if prior<first:
        if not (not closed and tag=='open_closure_gate' and prior==0.0 and
                not valid[0] and valid[1] and valid[2]):
            return None,None
        pairs[0]=2*pairs[1]-pairs[2]
        valid[0]=True
        extrapolated=True
    row8_clamped=not bool(valid[5])
    if row8_clamped and not (prior<6 and valid[3] and valid[4]):
        return None,None
    ids=np.flatnonzero(valid)
    if len(ids)<3 or prior<float(rows[ids[0]]):
        return None,None
    chart=_station_chart(pairs,valid,prior,original_chart,opening_mask=observed_valid,row8_clamped=row8_clamped)
    if chart is None:
        return None,None
    if extrapolated and row8_clamped:
        route='certified_uncut_open_extrapolated_row8_clamped'
    elif extrapolated:
        route='certified_uncut_open_extrapolated'
    elif row8_clamped:
        route='certified_prior_row8_clamped'
    else:
        route='certified_prior_state'
    return chart,route


def work_geometry(reader,decoded,zc,k,prior,*,closed,tag):
    if prior is not None and not _valid_prior(prior):
        raise ValueError('invalid certified prior')
    fn=reader.read_geometry
    original_chart=reader.make_chart;original_project=reader.project
    globs=dict(fn.__globals__)
    original_planes=globs.get('planes_with_quality',getattr(reader,'planes_with_quality',None))
    first_planes=[];first_direct=[]
    def planes_closure(mask,z,xy,kk,valid):
        lifted,quality=original_planes(mask,z,xy,kk,valid)
        if not first_planes:
            combined=(np.asarray(valid,dtype=bool)&np.isfinite(lifted).all((1,2))).copy()
            first_planes.append((lifted.copy(),combined))
        return lifted,quality
    constructed=[]
    def chart_closure(lifted,valid,mm):
        chart=_ordinary_chart(lifted,valid,mm,original_chart) if first_planes else None
        constructed.append(chart)
        return chart
    def project_closure(target,ids,uv,centres,supported,scale,apex=None):
        got=original_project(target,ids,uv,centres,supported,scale,apex)
        if apex is None and not first_direct:
            first_direct.append(None if got is None else float(got[1]))
        return got
    if original_planes is not None:
        globs['planes_with_quality']=planes_closure
    globs['make_chart']=chart_closure;globs['project']=project_closure
    clone=FunctionType(fn.__code__,globs,fn.__name__,fn.__defaults__,fn.__closure__)
    clone.__kwdefaults__=fn.__kwdefaults__
    out=clone(decoded,zc,k,work=True,prior=prior)
    raw_route=out.get('chart_route')
    direct=first_direct[0] if first_direct else None
    valid_rows=[]
    if first_planes:
        valid_rows=[int(ROWS[i]) for i in np.flatnonzero(first_planes[0][1])]
    chart=out.get('chart');route=raw_route;anchor=None
    if prior is None:
        if chart is not None and (not first_planes or not any(chart is made for made in constructed)):
            chart=None
        if chart is None:
            route=None
    else:
        chart=None;route=None
        if first_planes:
            lifted,valid=first_planes[0]
            chart,route=_general_prior_chart(lifted,valid,float(prior),original_chart,closed=closed,tag=tag)
        anchor=float(prior) if chart is not None else None
    return dict(out,raw_chart_route=raw_route,direct_lips_mm=direct,
        chart_route=route,chart_anchor_mm=anchor,chart=chart,valid_rows=valid_rows)


def is_wake(obj):
    return type(obj) is dict and set(obj)=={'wake'} and obj['wake'] is True


class OpticalWorker(v3_4.OpticalWorker):
    def _warm(self):
        warmups=super()._warm()
        if not hasattr(self,'_wake_zero'):
            self._wake_zero=self.torch.zeros(1,dtype=self.torch.float32,device='cuda')
        return warmups
    def wake(self):
        self._wake_zero.zero_()
        self.torch.cuda.synchronize()
        return {'awake':True}
    def observe_work(self,obj,rgb,z,start):
        np = self.np
        try:
            x,rc,zc,k = self.packet(rgb,z,obj['K'])
        except ValueError:
            return self.stale(obj,'missing',start,raw='missing')
        if obj['reference'] and not self.reference_allowed('WORK',obj['tick']):
            return self.stale(obj,'reference_locked',start)
        if not obj['reference'] and self.refs['WORK'] is None:
            return self.stale(obj,'stale',start)
        try:
            ref_token = None if obj['reference'] else self.slit_token('WORK')
            det_out,p,cur,det_ms,slit_ms = self._joint_work(x,k,ref_token)
            slit_token = cur
            det_obs = self.optics.detector_mod.observations(det_out)
            decoded = next(self.optics.slit_reader.decode(p))
        except Exception:
            return self.fail(obj,'work_forward_error',start)
        origin_tensor = det_out[4][0]
        origin = tuple(int(v) for v in origin_tensor.cpu().tolist())
        tile = int(self.detector.size)
        R = np.asarray(obj['R'],dtype=float);t = np.asarray(obj['t'],dtype=float)
        prior = obj.get('prior_mm')
        stats = self.pose_v3.kernel_stats()
        try:
            with self.pose_v3.kernel_scope(stats):
                tool = self.reader.estimate_roi(det_obs,k,float(obj['K'][3]),origin,tile,rgbd=(rgb,z,obj['K']))
            chart_read = work_geometry(self.optics.slit_reader,decoded,zc,k,prior,closed=obj['closed'],tag=obj['tag'])
        except Exception:
            return self.fail(obj,'work_postprocess_error',start)
        try:
            tool_out,tool_uv = self.tool_result(tool,R,t,obj['K'])
        except Exception:
            return self.fail(obj,'tool_transform_error',start)
        chart = self.chart_result(chart_read.get('chart'),R,t)
        off = np.asarray(decoded[4],dtype=int)
        full_origin = off+np.array([v2.CROP_X,v2.CROP_Y])
        detector_mask = (det_obs[0][0],np.array([v2.CROP_X,v2.CROP_Y]))
        view_reason = None
        try:
            import s2c_markerless_view_v2 as view_mod
            view = view_mod.extract(z,decoded[5],full_origin,tool_uv,detector=detector_mask)
        except Exception as exc:
            view = None
            view_reason = str(exc)
        reason = chart_read.get('reason')
        if tool is not None and not tool.get('accepted'):
            reason = tool.get('reason') if reason is None else reason
        pose_reason = None if tool is None else tool.get('reason')
        pose_accepted = bool(tool is not None and tool.get('accepted'))
        pose_tcp = None
        if tool is not None and tool.get('tcp_m') is not None:
            pose_tcp = frozen.vec(tool['tcp_m'])
        ans = self.finish(obj,'work',reason,start,det_ms+slit_ms,raw_action='work',
                          chart=chart,tool=tool_out,view=view,mm=frozen.scalar(chart_read.get('mm')),
                          uncut=bool(chart_read.get('uncut')),chart_route=chart_read.get('chart_route'),
                          chart_anchor_mm=frozen.scalar(chart_read.get('chart_anchor_mm')),
                          direct_lips_mm=frozen.scalar(chart_read.get('direct_lips_mm')),
                          raw_chart_route=chart_read.get('raw_chart_route'),
                          valid_rows=[int(v) for v in chart_read.get('valid_rows',[])],
                          pose_reason=pose_reason,pose_accepted=pose_accepted,
                          pose_tcp_m=pose_tcp,roi_fallback=bool(tool is not None and tool.get('roi_fallback')),
                          view_reason=view_reason,cuda_detail_ms=dict(detector=float(det_ms),slit=float(slit_ms)),
                          kernel_ms=dict(stats))
        if obj['reference']:
            eligible = (ans['wall_ms']<=v2.DEADLINE_MS and ans['action']=='work' and
                        chart is not None and tool_out is not None and view is not None)
            self.pending = dict(state='WORK',tick=obj['tick'],eligible=eligible,value=dict(token=slit_token))
        return ans


def serve(worker,name):
    shm=shared_memory.SharedMemory(name=name)
    try:
        rgb=z=None
        print(json.dumps({'ready':True,'warmups':5},separators=(',',':')),flush=True)
        import sys
        for line in sys.stdin:
            try:obj=json.loads(line)
            except Exception:
                print(json.dumps(v2.schema_failure(),separators=(',',':')),flush=True);continue
            if is_wake(obj):
                print(json.dumps(worker.wake(),separators=(',',':')),flush=True);continue
            if not validate_request(obj):
                print(json.dumps(v2.schema_failure(),separators=(',',':')),flush=True);continue
            if rgb is None:
                rgb=np.ndarray((v2.NATIVE_H,v2.NATIVE_W,3),dtype=np.uint8,buffer=shm.buf)
                z=np.ndarray((v2.NATIVE_H,v2.NATIVE_W),dtype=np.float32,buffer=shm.buf,offset=rgb.nbytes)
            ans=worker.decide(obj,rgb,z)
            print(json.dumps(ans,separators=(',',':')),flush=True)
            if obj['reference']:
                control=sys.stdin.readline();commit=worker.commit(control)
                print(json.dumps(commit,separators=(',',':')),flush=True)
    finally:
        shm.close();worker.close()


def main(argv):
    if len(argv)!=2:
        return 2
    import s2c_optical_assets_v1 as assets_mod
    assets_mod.load_deployment()
    if assets_mod.sha256(assets_mod.BUNDLE)!=BUNDLE_SHA256:
        raise RuntimeError('deployment bundle hash mismatch')
    install_boundary()
    worker = OpticalWorker()
    serve(worker,argv[1])
    return 0


if __name__=='__main__':
    import sys
    raise SystemExit(main(sys.argv))
