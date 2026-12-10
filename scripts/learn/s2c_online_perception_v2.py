"""Second-generation isolated optical-only S2-C perception worker."""
import json
import math
import sys

import numpy as np

import s2c_online_perception_v1 as frozen

NATIVE_W,NATIVE_H = frozen.NATIVE_W,frozen.NATIVE_H
CROP_X,CROP_Y,CROP_SIZE = frozen.CROP_X,frozen.CROP_Y,frozen.CROP_SIZE
DEADLINE_MS = frozen.DEADLINE_MS
STATES = frozen.STATES
REQUEST_KEYS = frozen.REQUEST_KEYS
COMMIT_KEYS = frozen.COMMIT_KEYS
BUNDLE_SHA256 = 'd29fc259917afd3376565f631a110f292dc032f8bbeb495e5f77e0b6a5a87690'


def unit(v):
    v = np.asarray(v,dtype=float)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n<=1e-9:
        return None
    return v/n


def staging_from_xyz(xyz,R,t):
    xyz = np.asarray(xyz,dtype=float)
    R = np.asarray(R,dtype=float);t = np.asarray(t,dtype=float)
    if xyz.shape!=(4,4,3) or R.shape!=(3,3) or t.shape!=(3,):
        return None
    rows=[];mids=[];chords=[]
    for i in range(4):
        chosen = None
        for a,b in ((1,2),(0,3)):
            pa,pb = xyz[i,a],xyz[i,b]
            if np.isfinite(pa).all() and np.isfinite(pb).all() and pa[2]>0 and pb[2]>0:
                chosen = (pa,pb)
                break
        if chosen is None:
            continue
        pa,pb = chosen
        chord = pb-pa
        n = float(np.linalg.norm(chord))
        if not np.isfinite(n) or n<=1e-9:
            return None
        rows.append(float(4+i))
        mids.append((pa+pb)/2)
        chords.append(chord/n)
    if len(rows)<3:
        return None
    rows = np.asarray(rows,dtype=float)
    mids = np.asarray(mids,dtype=float)
    try:
        coeff = np.linalg.lstsq(np.column_stack((np.ones(len(rows)),rows)),mids,rcond=None)[0]
    except Exception:
        return None
    d = unit(coeff[1])
    if d is None:
        return None
    opening = np.mean(chords,axis=0)
    mean_chord = unit(opening)
    if mean_chord is None or any(float(chord@mean_chord)<=0 for chord in chords):
        return None
    opening = opening-(opening@d)*d
    opening = unit(opening)
    if opening is None or not np.isfinite(coeff).all():
        return None
    entrance = R@(coeff[0]-.005*d)+t
    direction = R@d
    opening_world = R@opening
    if not (np.isfinite(entrance).all() and np.isfinite(direction).all() and np.isfinite(opening_world).all()):
        return None
    return dict(entrance=[float(v) for v in entrance],direction=[float(v) for v in direction],
                opening=[float(v) for v in opening_world])


def validate_request(obj):
    if type(obj) is not dict:
        return False
    keys = set(obj)
    if keys!=REQUEST_KEYS and keys!=REQUEST_KEYS|{'prior_mm'}:
        return False
    base = {k:v for k,v in obj.items() if k!='prior_mm'}
    if not frozen.validate_request(base):
        return False
    if 'prior_mm' in obj:
        if obj['state']!='WORK':
            return False
        prior = obj['prior_mm']
        if prior is not None and (type(prior) is not float or
                                  not math.isfinite(prior) or not 0<=prior<=10.5):
            return False
    return True


def schema_failure():
    return frozen.schema_failure()


class OpticalWorker(frozen.OpticalWorker):
    def _warm(self):
        import s2c_fast_pose_reader_v2 as fast_v2
        np = self.np
        torch = self.torch
        self.reader = fast_v2.Reader(self.cad,self.features,512)
        x = np.zeros((4,512,512),dtype=np.float32)
        f = NATIVE_W/2/math.tan(math.radians(35))
        k = np.array([f,f,255.5,255.5],dtype=np.float32)
        rgb = np.zeros((512,512,3),dtype=np.uint8)
        z = np.zeros((512,512),dtype=np.float32)
        for _ in range(5):
            det_out,_ = self._detector_forward(x,k)
            self.optics.detector_mod.observations(det_out)
            _,p,_,_ = self._slit_forward_only(rgb,z,k,{'reference':True},'WORK')
            next(self.optics.slit_reader.decode(p))
            self.hold_infer(x,k,None)
            fast_v2.render_roi(self.reader.mesh,np.eye(3),np.array([0.,0.,.10]),0.,k,(0,0,512,512),512)
        torch.cuda.synchronize()
        assert self.refs['WORK'] is None and not self.refs['HOLD'] and self.refs['READ'] is None and self.pending is None
        return 5

    def observe_hold(self,obj,rgb,z,start):
        try:
            x,zc,k = self.hold_frozen.native_packet(rgb,z,obj['K'])
        except ValueError:
            return self.stale(obj,'missing',start,raw='missing')
        except Exception:
            return self.fail(obj,'native_packet_error',start)
        ref_flag = obj['reference']
        committed = self.hold_ref()
        first_ref = ref_flag and not self.refs['HOLD']
        if ref_flag and not self.reference_allowed('HOLD',obj['tick']):
            return self.stale(obj,'reference_locked',start)
        if not ref_flag and committed is None:
            return self.stale(obj,'stale',start)
        try:
            token = None if ref_flag else committed['token']
            out,cuda_ms,token = self.hold_infer(x,k,token)
            if ref_flag:
                optical = self.reference_fn(out,zc,k)
                result = self.decide_fn(optical[2],optical[2])
            else:
                optical = committed['optical']
                result = self.measure_fn(optical,out,zc,k)
        except Exception:
            return self.fail(obj,'hold_inference_error',start)
        staging = staging_from_xyz(optical[2],obj['R'],obj['t']) if first_ref else None
        ans = self.finish(obj,result['action'],None if result['action']=='in_band' else result['action'],start,cuda_ms,
                          raw_action=result['action'],e_out_mm=frozen.scalar(result.get('e_out_mm')),
                          MAD_out_mm=frozen.scalar(result.get('MAD_out_mm')),pair=result.get('pair'),
                          rows=[int(v) for v in result.get('rows',[])])
        eligible = ans['wall_ms']<=DEADLINE_MS and result['action']=='in_band'
        if first_ref and eligible and staging is not None:
            ans['staging'] = staging
        if ref_flag:
            if first_ref and staging is None:
                eligible = False
            self.pending = dict(state='HOLD',tick=obj['tick'],eligible=eligible,
                                value=dict(token=token,optical=optical))
        return ans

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
            det_out,det_ms = self._detector_forward(x,k)
            sx,p,slit_ms,slit_token = self._slit_forward_only(rc,zc,k,obj,'WORK')
            det_obs = self.optics.detector_mod.observations(det_out)
            decoded = next(self.optics.slit_reader.decode(p))
        except Exception:
            return self.fail(obj,'work_forward_error',start)
        origin_tensor = det_out[4][0]
        origin = tuple(int(v) for v in origin_tensor.cpu().tolist())
        tile = int(self.detector.size)
        R = np.asarray(obj['R'],dtype=float);t = np.asarray(obj['t'],dtype=float)
        prior = obj.get('prior_mm')
        try:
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
        full_origin = off+np.array([CROP_X,CROP_Y])
        detector_mask = (det_obs[0][0],np.array([CROP_X,CROP_Y]))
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
                          view_reason=view_reason,cuda_detail_ms=dict(detector=float(det_ms),slit=float(slit_ms)))
        if obj['reference']:
            eligible = (ans['wall_ms']<=DEADLINE_MS and ans['action']=='work' and
                        chart is not None and tool_out is not None and view is not None)
            self.pending = dict(state='WORK',tick=obj['tick'],eligible=eligible,value=dict(token=slit_token))
        return ans


def serve(worker,name):
    import numpy as np
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    try:
        rgb = np.ndarray((NATIVE_H,NATIVE_W,3),dtype=np.uint8,buffer=shm.buf)
        z = np.ndarray((NATIVE_H,NATIVE_W),dtype=np.float32,buffer=shm.buf,offset=rgb.nbytes)
        print(json.dumps({'ready':True,'warmups':5},separators=(',',':')),flush=True)
        for line in sys.stdin:
            try:
                obj = json.loads(line)
            except Exception:
                print(json.dumps(schema_failure(),separators=(',',':')),flush=True)
                continue
            if not validate_request(obj):
                print(json.dumps(schema_failure(),separators=(',',':')),flush=True)
                continue
            ans = worker.decide(obj,rgb,z)
            print(json.dumps(ans,separators=(',',':')),flush=True)
            if obj['reference']:
                control = sys.stdin.readline()
                commit = worker.commit(control)
                print(json.dumps(commit,separators=(',',':')),flush=True)
    finally:
        shm.close()
        worker.close()


def main(argv):
    if len(argv)!=2:
        return 2
    import s2c_optical_assets_v1 as assets_mod
    deployment = assets_mod.load_deployment()
    if assets_mod.sha256(assets_mod.BUNDLE)!=BUNDLE_SHA256:
        raise RuntimeError('deployment bundle hash mismatch')
    frozen.install_audit(assets_mod.BUNDLE,deployment['assets'])
    worker = OpticalWorker()
    serve(worker,argv[1])
    return 0


if __name__=='__main__':
    raise SystemExit(main(sys.argv))
