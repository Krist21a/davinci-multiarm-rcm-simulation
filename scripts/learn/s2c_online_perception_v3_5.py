"""V3.5 isolated optical-only S2-C perception worker."""
import json
import math
from multiprocessing import shared_memory
from types import FunctionType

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


def _valid_prior(prior):
    return type(prior) is float and math.isfinite(prior) and 0<=prior<=10.5


def work_geometry(reader,decoded,zc,k,prior):
    if prior is None:
        return reader.read_geometry(decoded,zc,k,work=True,prior=None)
    if not _valid_prior(prior):
        raise ValueError('invalid certified prior')
    first_chart=[];first_direct=[]
    original_chart=reader.make_chart;original_project=reader.project
    def chart_closure(lifted,valid,mm):
        if not first_chart:first_chart.append((lifted.copy(),valid.copy()))
        return original_chart(lifted,valid,mm)
    def project_closure(target,ids,uv,centres,supported,scale,apex=None):
        got=original_project(target,ids,uv,centres,supported,scale,apex)
        if apex is None and not first_direct:first_direct.append(None if got is None else float(got[1]))
        return got
    fn=reader.read_geometry
    globs=dict(fn.__globals__);globs['make_chart']=chart_closure;globs['project']=project_closure
    clone=FunctionType(fn.__code__,globs,fn.__name__,fn.__defaults__,fn.__closure__)
    clone.__kwdefaults__=fn.__kwdefaults__
    out=clone(decoded,zc,k,work=True,prior=prior)
    raw_route=out.get('chart_route')
    direct=first_direct[0] if first_direct else None
    chart=None
    if first_chart:
        lifted,valid=first_chart[0]
        if len(np.flatnonzero(valid))>=3 and bool(valid[-1]):
            chart=original_chart(lifted,valid,prior)
    out=dict(out,raw_chart_route=raw_route,direct_lips_mm=direct,
        chart_route='certified_prior_state' if chart is not None else None,
        chart_anchor_mm=float(prior) if chart is not None else None,
        chart=chart)
    return out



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
            chart_read = work_geometry(self.optics.slit_reader,decoded,zc,k,prior)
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
            if not v2.validate_request(obj):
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
