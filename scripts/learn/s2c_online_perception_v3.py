"""Third-generation isolated optical-only S2-C perception worker."""
import math
from pathlib import Path

import numpy as np

import s2c_online_perception_v1 as frozen
import s2c_online_perception_v2 as v2

POSE_DLL = Path('F:/davinci_m5_learn/s2c_pose_kernels_v3.dll')
POSE_DLL_SHA256 = 'd68a0b140de1c1aa3e59dfbdf84ab1c27dd8166956c7838eee7027f30c84ed33'
BUNDLE_SHA256 = v2.BUNDLE_SHA256


def checked_pose_kernel():
    import s2c_optical_assets_v1 as assets_mod
    if not POSE_DLL.is_absolute() or assets_mod.sha256(POSE_DLL)!=POSE_DLL_SHA256:
        raise RuntimeError('pose kernel DLL SHA-256 mismatch')
    return POSE_DLL


def install_boundary():
    import s2c_optical_assets_v1 as assets_mod
    deployment = assets_mod.load_deployment()
    if assets_mod.sha256(assets_mod.BUNDLE)!=BUNDLE_SHA256:
        raise RuntimeError('deployment bundle hash mismatch')
    assets = dict(deployment['assets'])
    assets['pose_kernel'] = checked_pose_kernel()
    frozen.install_audit(assets_mod.BUNDLE,assets)
    return deployment


class OpticalWorker(v2.OpticalWorker):
    def _joint_work(self,x,k,ref_token):
        torch = self.torch
        with torch.inference_mode():
            cur = torch.from_numpy(x)[None].cuda().contiguous(memory_format=torch.channels_last)
            kk = torch.from_numpy(k)[None].cuda()
            stream = torch.cuda.current_stream()
            e0,e1,e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            e0.record(stream)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                det_out = self.detector(cur)
            e1.record(stream)
            ref = cur if ref_token is None else ref_token
            with torch.autocast('cuda',enabled=False):
                slit_out = self.slit(ref,cur,kk)
            e2.record(stream)
            e2.synchronize()
            return det_out,slit_out,cur,e0.elapsed_time(e1),e1.elapsed_time(e2)

    def _warm(self):
        checked_pose_kernel()
        import s2c_fast_pose_reader_v3 as pose_v3
        if pose_v3.DLL!=POSE_DLL or pose_v3.DLL_SHA256!=POSE_DLL_SHA256:
            raise RuntimeError('pose kernel module pin mismatch')
        self.pose_v3 = pose_v3
        np = self.np
        torch = self.torch
        reader_type = pose_v3.bind_reader()
        self.reader = reader_type(self.cad,self.features,512)
        x = np.zeros((4,512,512),dtype=np.float32)
        f = v2.NATIVE_W/2/math.tan(math.radians(35))
        k = np.array([f,f,255.5,255.5],dtype=np.float32)
        A = np.eye(3);jaw = .4;b = np.array([0.,-.0065,.10])
        local = self.optics.fast.articulated(self.reader.points,self.reader.sides,self.cad['hinge_Y'],jaw)
        xyz = local@A.T+b
        uv = self.optics.fast.project(xyz,k)
        for _ in range(5):
            det_out,slit_out,_,_,_ = self._joint_work(x,k,None)
            self.optics.detector_mod.observations(det_out)
            next(self.optics.slit_reader.decode(slit_out))
            self.hold_infer(x,k,None)
            rz = self.optics.fast.render_roi(self.reader.mesh,A,b,jaw,k,(0,0,512,512),512)
            support = pose_v3.hits(self.reader.mesh,A,b,jaw,k,rz,rz.astype(float),np.isfinite(rz))
            refined = pose_v3.refine_seed(local,uv,k,A,b)
            if support is None or refined is None:
                raise RuntimeError('synthetic pose kernel warmup failed')
        torch.cuda.synchronize()
        assert self.refs['WORK'] is None and not self.refs['HOLD'] and self.refs['READ'] is None and self.pending is None
        return 5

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
            chart_read = self.optics.slit_reader.read_geometry(decoded,zc,k,work=True,prior=prior)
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
                          uncut=bool(chart_read.get('uncut')),pose_reason=pose_reason,pose_accepted=pose_accepted,
                          pose_tcp_m=pose_tcp,roi_fallback=bool(tool is not None and tool.get('roi_fallback')),
                          view_reason=view_reason,cuda_detail_ms=dict(detector=float(det_ms),slit=float(slit_ms)),
                          kernel_ms=dict(stats))
        if obj['reference']:
            eligible = (ans['wall_ms']<=v2.DEADLINE_MS and ans['action']=='work' and
                        chart is not None and tool_out is not None and view is not None)
            self.pending = dict(state='WORK',tick=obj['tick'],eligible=eligible,value=dict(token=slit_token))
        return ans


def main(argv):
    if len(argv)!=2:
        return 2
    import s2c_optical_assets_v1 as assets_mod
    assets_mod.load_deployment()
    if assets_mod.sha256(assets_mod.BUNDLE)!=BUNDLE_SHA256:
        raise RuntimeError('deployment bundle hash mismatch')
    install_boundary()
    worker = OpticalWorker()
    v2.serve(worker,argv[1])
    return 0


if __name__=='__main__':
    import sys
    raise SystemExit(main(sys.argv))
