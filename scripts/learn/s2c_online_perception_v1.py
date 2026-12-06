"""Isolated optical-only S2-C perception worker. No simulator, truth, scorer, or actuator interface."""
import json
import math
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

NATIVE_W,NATIVE_H = 1280,960
CROP_X,CROP_Y,CROP_SIZE = 384,224,512
DEADLINE_MS = 200.
STATES = ('WORK','HOLD','READ')
REQUEST_KEYS = {'state','reference','epoch','tick','K','R','t'}
COMMIT_KEYS = {'commit','tick','state'}


def install_audit(bundle,assets):
    repo = os.path.normcase(os.path.abspath(str(Path(__file__).resolve().parents[2])))
    bundle = os.path.normcase(os.path.abspath(str(bundle)))
    allowed = {os.path.normcase(os.path.abspath(str(assets[k]))) for k in assets}
    read_only = set(allowed)|{bundle}
    external_roots = [os.path.normcase(os.path.abspath(os.path.splitdrive(p)[0]+os.sep)) for p in allowed]
    tokens = ('h1_holdout','h2_confirm','holdout','confirm')
    def path_denied(obj):
        if not isinstance(obj,(str,bytes,os.PathLike)):
            return False
        try:
            text = os.path.normcase(os.path.abspath(os.fsdecode(obj)))
        except (TypeError,ValueError,OSError):
            return True
        parts = [x.casefold() for x in Path(text).parts]
        if any(any(tok in part for tok in tokens) for part in parts):
            return True
        if text in allowed or text==bundle:
            return False
        if os.path.splitdrive(text)[0].lower()=='f:' or text.startswith('f'+os.sep):
            return True
        if under(text,repo) and {'validation','config'}&set(parts):
            return True
        return False
    def under(path,root):
        try:
            return os.path.commonpath((path,root))==root
        except ValueError:
            return False
    def hook(event,args):
        if event=='import':
            name = str(args[0]).casefold() if args else ''
            if any(token in name for token in ('sim_world','simulator','truth','score','scoring','eval_stage','markerless_stage1_data','stage1_amendment_io','markerless_stage1_supervision','s2c_protocol','s2b_protocol')):
                raise PermissionError('prohibited transitive optical import')
        if event.startswith(('socket.connect','socket.bind','socket.listen','socket.getaddrinfo','urllib','http.client','xmlrpc','ftplib')):
            raise PermissionError('network/RPC denied')
        if event in ('open','os.listdir','os.scandir','os.stat','os.mkdir','os.rename','os.remove','os.rmdir','os.truncate','os.link','os.symlink'):
            count = 2 if event in ('os.rename','os.link','os.symlink') else 1
            write_flags = os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND
            for obj in args[:count]:
                try:
                    text = os.path.normcase(os.path.abspath(os.fsdecode(obj))) if isinstance(obj,(str,bytes,os.PathLike)) else ''
                except (TypeError,ValueError,OSError):
                    text = ''
                if text in read_only and (event=='open' and len(args)>2 and args[2]&write_flags or event in ('os.rename','os.remove','os.truncate','os.link','os.symlink')):
                    raise PermissionError('pinned optical asset is read-only')
                if path_denied(obj):
                    raise PermissionError('optical worker filesystem boundary')
    sys.addaudithook(hook)


def scalar(x):
    return None if x is None else float(x)


def vec(x):
    return [float(v) for v in np.asarray(x,dtype=float)]


def validate_request(obj):
    if type(obj) is not dict or set(obj)!=REQUEST_KEYS:
        return False
    if obj['state'] not in STATES or type(obj['reference']) is not bool:
        return False
    if type(obj['epoch']) is not int or obj['epoch']<0 or type(obj['tick']) is not int or obj['tick']<0:
        return False
    try:
        import numpy as np
        K = obj['K'];R = np.asarray(obj['R'],dtype=float);t = np.asarray(obj['t'],dtype=float)
        expected = NATIVE_W/2/math.tan(math.radians(35))
        return (type(K) is list and len(K)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in K) and
                float(K[0])==NATIVE_W and float(K[1])==NATIVE_H and abs(float(K[2])-expected)<=1e-6 and float(K[3])>0 and
                R.shape==(3,3) and np.isfinite(R).all() and abs(np.linalg.det(R)-1)<1e-5 and
                np.allclose(R.T@R,np.eye(3),atol=1e-5) and t.shape==(3,) and np.isfinite(t).all())
    except Exception:
        return False


def schema_failure():
    return dict(state=None,epoch=None,tick=None,action='stale',reason='schema',wall_ms=0.,cuda_ms=None,raw_action='stale')


def parallel_work(pool,tool_fn,chart_fn):
    """Run the independent frozen tool and chart postprocessors in the persistent pair pool."""
    tool_future = pool.submit(tool_fn)
    chart_future = pool.submit(chart_fn)
    return tool_future.result(),chart_future.result()



class OpticalWorker:
    def __init__(self,clock=time.perf_counter_ns):
        import numpy as np
        import torch
        import s2c_optical_assets_v1 as assets_mod
        import s2b_m6a_worker_v2 as hold_loader
        import s2b_m6a_online_observer as hold_frozen
        self.np = np
        self.torch = torch
        self.clock = clock
        self.deployment = assets_mod.load_deployment()
        self.optics = assets_mod.import_optics(self.deployment)
        self.hold_frozen = hold_frozen
        self.hold_observer,self.hold_torch = hold_loader.load_worker(0)
        self.hold_infer = self.hold_observer.infer
        self.reference_fn,self.measure_fn,self.decide_fn = hold_frozen.optical_bindings()
        torch.set_num_threads(2)
        self.optics.slit_reader.strict_slit_math()
        self.cad = self.deployment['cad']
        self.features = self.deployment['features']
        self.reader = self.optics.fast.Reader(self.cad,self.features,512)
        self.detector = self._load_detector()
        self.slit = self._load_slit()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.last_tick = -1
        self.last_epoch = -1
        self.refs = {'WORK':None,'HOLD':[],'READ':None}
        self.pending = None
        self._warm()

    def _load_detector(self):
        torch = self.torch
        payload = torch.load(self.deployment['assets']['detector'],map_location='cpu',weights_only=True)
        if payload.get('view')!='hd' or payload.get('kind')!='detector':
            raise RuntimeError('pinned detector metadata mismatch')
        net = self.optics.detector_mod.DetectorWorldB('hd')
        net.load_state_dict(payload['model'],strict=True)
        return net.cuda().to(memory_format=torch.channels_last).eval()

    def _load_slit(self):
        torch = self.torch
        payload = torch.load(self.deployment['assets']['slit'],map_location='cpu',weights_only=True)
        if payload.get('view')!='hd':
            raise RuntimeError('pinned slit metadata mismatch')
        net = self.optics.slit_net_mod.SlitLipTrackNetV5('hd')
        net.load_state_dict(payload['model'],strict=True)
        return net.cuda().to(memory_format=torch.channels_last).eval()

    def _detector_forward(self,x,k):
        torch = self.torch
        with torch.inference_mode():
            cur = torch.from_numpy(x)[None].cuda().contiguous(memory_format=torch.channels_last)
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out = self.detector(cur)
            end.record();end.synchronize()
            return out,start.elapsed_time(end)

    def _slit_forward(self,rgb,z,k,token):
        torch = self.torch
        events = []
        with torch.inference_mode():
            x,p = self.optics.slit_reader.forward(self.slit,[(token,rgb,z,k)],events)
            for a,b in events:
                b.synchronize()
            ms = sum(a.elapsed_time(b) for a,b in events)
            return x,p,ms

    def _warm(self):
        np = self.np
        torch = self.torch
        x = np.zeros((4,512,512),dtype=np.float32)
        f = NATIVE_W/2/math.tan(math.radians(35))
        k = np.array([f,f,255.5,255.5],dtype=np.float32)
        rgb = np.zeros((512,512,3),dtype=np.uint8)
        z = np.zeros((512,512),dtype=np.float32)
        for _ in range(5):
            self._detector_forward(x,k)
            self._slit_forward(rgb,z,k,None)
            self.hold_infer(x,k,None)
        torch.cuda.synchronize()
        assert self.refs['WORK'] is None and not self.refs['HOLD'] and self.refs['READ'] is None and self.pending is None
        return 5

    def packet(self,rgb,z,K):
        np = self.np
        if (getattr(rgb,'shape',None)!=(NATIVE_H,NATIVE_W,3) or getattr(rgb,'dtype',None)!=np.uint8 or
            getattr(z,'shape',None)!=(NATIVE_H,NATIVE_W) or getattr(z,'dtype',None)!=np.float32):
            raise ValueError('native RGB-D packet required')
        rc = np.array(rgb[CROP_Y:CROP_Y+CROP_SIZE,CROP_X:CROP_X+CROP_SIZE],dtype=np.uint8,copy=True,order='C')
        zc = np.array(z[CROP_Y:CROP_Y+CROP_SIZE,CROP_X:CROP_X+CROP_SIZE],dtype=np.float32,copy=True,order='C')
        x = np.ascontiguousarray(np.concatenate((rc.transpose(2,0,1).astype(np.float32)/255,zc[None]*4),axis=0))
        k = np.array([K[2],K[2],255.5,255.5],dtype=np.float32)
        return x,rc,zc,k

    def finish(self,obj,action,reason,start,cuda_ms,raw_action=None,**extra):
        wall = (self.clock()-start)/1e6
        raw = action if raw_action is None else raw_action
        if wall>DEADLINE_MS:
            action = 'timeout'
        out = dict(state=obj.get('state'),epoch=obj.get('epoch'),tick=obj.get('tick'),action=action,reason=reason,
                   wall_ms=wall,cuda_ms=None if cuda_ms is None else float(cuda_ms),raw_action=raw)
        out.update(extra)
        return out

    def fail(self,obj,reason,start,raw='inference_error'):
        return self.finish(obj,raw,reason,start,None,raw_action=raw)

    def stale(self,obj,reason,start,raw='stale'):
        self.pending = None
        return self.finish(obj,'stale',reason,start,None,raw_action=raw)

    def reference_allowed(self,state,tick):
        committed = self.refs[state]
        if state=='HOLD':
            return len(committed)<2 and all(tick>r['tick'] for r in committed)
        return committed is None

    def propose(self,state,tick,value):
        self.pending = dict(state=state,tick=tick,value=value)
        return True

    def commit(self,line):
        try:
            obj = json.loads(line)
        except Exception:
            return {'committed':False}
        if type(obj) is not dict or set(obj)!=COMMIT_KEYS or type(obj['commit']) is not bool:
            return {'committed':False}
        p = self.pending
        ok = bool(p is not None and obj['commit'] and obj['state']==p['state'] and obj['tick']==p['tick'] and p['eligible'])
        if ok:
            if p['state']=='HOLD':
                if len(self.refs['HOLD'])<2 and all(p['tick']>r['tick'] for r in self.refs['HOLD']):
                    self.refs['HOLD'].append(dict(tick=p['tick'],value=p['value']))
                else:
                    ok = False
            elif self.refs[p['state']] is None:
                self.refs[p['state']] = dict(tick=p['tick'],value=p['value'])
            else:
                ok = False
        self.pending = None
        return {'committed':bool(ok)}

    def hold_ref(self):
        return self.refs['HOLD'][-1]['value'] if self.refs['HOLD'] else None

    def observe_hold(self,obj,rgb,z,start):
        try:
            x,zc,k = self.hold_frozen.native_packet(rgb,z,obj['K'])
        except ValueError:
            return self.stale(obj,'missing',start,raw='missing')
        except Exception:
            return self.fail(obj,'native_packet_error',start)
        ref_flag = obj['reference']
        committed = self.hold_ref()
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
        ans = self.finish(obj,result['action'],None if result['action']=='in_band' else result['action'],start,cuda_ms,
                          raw_action=result['action'],e_out_mm=scalar(result.get('e_out_mm')),MAD_out_mm=scalar(result.get('MAD_out_mm')),
                          pair=result.get('pair'),rows=[int(v) for v in result.get('rows',[])])
        if ref_flag:
            eligible = ans['wall_ms']<=DEADLINE_MS and result['action']=='in_band'
            self.pending = dict(state='HOLD',tick=obj['tick'],eligible=eligible,
                                value=dict(token=token,optical=optical))
        return ans

    def slit_token(self,state):
        r = self.refs[state]
        return None if r is None else r['value']['token']

    def slit_pair(self,obj,rc,zc,k,state):
        ref_flag = obj['reference']
        if ref_flag and not self.reference_allowed(state,obj['tick']):
            raise RuntimeError('reference_locked')
        token = None if ref_flag else self.slit_token(state)
        x,p,cuda_ms = self._slit_forward(rc,zc,k,token)
        decoded = next(self.optics.slit_reader.decode(p))
        return x,p,decoded,cuda_ms,token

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
        worker = self
        def tool_fn():
            return worker.reader.estimate_roi(det_obs,k,float(obj['K'][3]),origin,tile,rgbd=(rgb,z,obj['K']))
        def chart_fn():
            return worker.optics.slit_reader.read_geometry(decoded,zc,k,work=True,prior=None)
        try:
            tool,chart_read = parallel_work(self.pool,tool_fn,chart_fn)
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
        try:
            import s2c_markerless_view_v1 as view_mod
            view = view_mod.extract(z,decoded[5],full_origin,tool_uv,detector=detector_mask)
        except Exception:
            view = None
        reason = chart_read.get('reason')
        if tool is not None and not tool.get('accepted'):
            reason = tool.get('reason') if reason is None else reason
        ans = self.finish(obj,'work',reason,start,det_ms+slit_ms,raw_action='work',
                          chart=chart,tool=tool_out,view=view,mm=scalar(chart_read.get('mm')),uncut=bool(chart_read.get('uncut')),
                          cuda_detail_ms=dict(detector=float(det_ms),slit=float(slit_ms)))
        if obj['reference']:
            self.pending = dict(state='WORK',tick=obj['tick'],eligible=ans['wall_ms']<=DEADLINE_MS,
                                value=dict(token=slit_token))
        return ans

    def _slit_forward_only(self,rc,zc,k,obj,state):
        token = None if obj['reference'] else self.slit_token(state)
        x,p,ms = self._slit_forward(rc,zc,k,token)
        return x,p,ms,x[0:1]

    def observe_read(self,obj,rgb,z,start):
        try:
            x,rc,zc,k = self.packet(rgb,z,obj['K'])
        except ValueError:
            return self.stale(obj,'missing',start,raw='missing')
        if obj['reference'] and not self.reference_allowed('READ',obj['tick']):
            return self.stale(obj,'reference_locked',start)
        if not obj['reference'] and self.refs['READ'] is None:
            return self.stale(obj,'stale',start)
        try:
            x,p,ms,token = self._slit_forward_only(rc,zc,k,obj,'READ')
            decoded = next(self.optics.slit_reader.decode(p))
            review = self.optics.slit_reader.read_geometry(decoded,zc,k,work=False,prior=None)
            obs = self.optics.scale.observation(review,None)
            cert = self.optics.scale.issue(obs,self.deployment['head'],self.deployment['q_single'])
        except Exception:
            return self.fail(obj,'read_inference_error',start)
        ans = self.finish(obj,cert['status'],cert.get('reason'),start,ms,raw_action=cert['status'],
                          certificate=cert['status'],s_hat_mm=scalar(obs.get('mm')),
                          interval_mm=None if cert.get('interval') is None else [float(v) for v in cert['interval']],
                          u_mm=scalar(cert.get('u')))
        if obj['reference']:
            eligible = ans['wall_ms']<=DEADLINE_MS and ans['raw_action']=='UNCUT'
            self.pending = dict(state='READ',tick=obj['tick'],eligible=eligible,
                                value=dict(token=token))
        return ans

    def chart_result(self,chart,R,t):
        if chart is None:
            return None
        np = self.np
        def point(x): return vec(R@np.asarray(x)+t)
        def direction(x): return vec(R@np.asarray(x))
        return dict(prefix_mm=int(chart.prefix_mm),front=point(chart.front),direction=direction(chart.direction),
                    opening=direction(chart.opening),aim=point(chart.aim),limit=point(chart.limit))

    def tool_result(self,tool,R,t,K):
        if tool is None or not tool.get('accepted'):
            return None,None
        np = self.np
        tcp = np.asarray(tool['tcp_m'],dtype=float)
        tcp_R = np.asarray(tool['tcp_R'],dtype=float)
        A = tcp_R@self.cad['T_Y_tip'][:3,:3].T
        b = tcp-A@self.cad['tip_Y']
        sides = np.array([1,-1])
        tips = self.optics.fast.articulated(self.reader.tips,sides,self.cad['hinge_Y'],float(tool['jaw_rad']))@A.T+b
        hinge = A@self.cad['hinge_Y']+b
        points = np.vstack((tcp,tips,hinge))
        f = float(K[2]);cx = NATIVE_W/2-.5;cy = NATIVE_H/2-.5
        uv = np.column_stack((cx-f*points[:,0]/points[:,2],cy-f*points[:,1]/points[:,2]))
        out = dict(tip=vec(R@tcp+t),jaw=vec(R@tcp_R[:,2]),hinge=vec(R@tcp_R[:,0]),
                   jaw_rad=float(tool['jaw_rad']),reason='ok')
        return out,uv

    def decide(self,obj,rgb,z):
        start = self.clock()
        epoch = obj.get('epoch')
        if (type(obj.get('tick')) is not int or obj['tick']<=self.last_tick or
            type(epoch) is not int or epoch<self.last_epoch):
            self.pending = None
            return self.stale(obj,'stale',start)
        self.last_tick = obj['tick']
        self.last_epoch = max(self.last_epoch,epoch)
        try:
            if obj['state']=='HOLD':
                return self.observe_hold(obj,rgb,z,start)
            if obj['state']=='WORK':
                return self.observe_work(obj,rgb,z,start)
            return self.observe_read(obj,rgb,z,start)
        except Exception:
            return self.fail(obj,'unexpected_inference_error',start)

    def close(self):
        self.pool.shutdown(wait=True)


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
    install_audit(assets_mod.BUNDLE,deployment['assets'])
    worker = OpticalWorker()
    serve(worker,argv[1])
    return 0


if __name__=='__main__':
    raise SystemExit(main(sys.argv))
