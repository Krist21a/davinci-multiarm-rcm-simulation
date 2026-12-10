"""Isolated optical observer process for the simulation-only S2-B/M6a controller."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import FunctionType

CHECKPOINT=Path(r'F:/davinci_m5_learn/markerless_stage2_models_v1/u3a_1/outboard_v2_1_hd.pt')
CHECKPOINT_SHA256='5b989d4456501b7252d5f1ff8381ee33e28989976024cd5024d106b9191e5fb2'
NATIVE_W,NATIVE_H=1280,960
CROP_Y,CROP_X,CROP_SIZE=224,384,512
DEADLINE_MS=200.
REPO=Path(__file__).resolve().parents[2]
EXT=Path(r'F:/davinci_m5_learn')
HOLDOUT_TOKENS=('h1_holdout','h2_confirm','holdout_h1','confirm_h2')


def install_audit():
    checkpoint=os.path.normcase(os.path.abspath(str(CHECKPOINT)))
    ext=os.path.normcase(os.path.abspath(str(EXT)))
    repo=os.path.normcase(os.path.abspath(str(REPO)))
    def under(path,root):
        try:
            return os.path.commonpath((path,root))==root
        except ValueError:
            return False
    def path_denied(obj):
        if not isinstance(obj,(str,bytes,os.PathLike)):
            return False
        try:
            raw=os.fsdecode(obj)
            text=os.path.normcase(os.path.abspath(raw))
        except (TypeError,ValueError,OSError):
            return True
        parts=[s.casefold() for s in Path(text).parts]
        if any(any(token in part for token in HOLDOUT_TOKENS) for part in parts):
            return True
        if under(text,ext):
            return text!=checkpoint
        if under(text,repo) and {'validation','config'}&set(parts):
            return True
        return False
    def hook(event,args):
        if event.startswith(('socket.connect','socket.bind','socket.listen','socket.getaddrinfo','urllib','http.client','xmlrpc','ftplib')):
            raise PermissionError('network/RPC denied')
        if event in ('open','os.listdir','os.scandir','os.stat','os.mkdir','os.rename','os.remove','os.rmdir','os.truncate','os.link','os.symlink'):
            count=2 if event in ('os.rename','os.link','os.symlink') else 1
            write_flags=os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND
            for obj in args[:count]:
                try:
                    text=os.path.normcase(os.path.abspath(os.fsdecode(obj))) if isinstance(obj,(str,bytes,os.PathLike)) else ''
                except (TypeError,ValueError,OSError):
                    text=''
                if text==checkpoint and (event=='open' and len(args)>2 and args[2]&write_flags or event in ('os.rename','os.remove','os.truncate','os.link','os.symlink')):
                    raise PermissionError('pinned checkpoint is read-only')
                if path_denied(obj):
                    raise PermissionError('optical worker filesystem boundary')
    sys.addaudithook(hook)


def native_packet(rgb,z,K):
    import numpy as np
    if (getattr(rgb,'shape',None)!=(NATIVE_H,NATIVE_W,3) or getattr(rgb,'dtype',None)!=np.uint8 or
        getattr(z,'shape',None)!=(NATIVE_H,NATIVE_W) or getattr(z,'dtype',None)!=np.float32):
        raise ValueError('native RGB-D packet required')
    if not isinstance(K,(list,tuple)) or len(K)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in K):
        raise ValueError('native intrinsics required')
    w,h,f,far=map(float,K)
    expected=NATIVE_W/2/math.tan(math.radians(35))
    if (w,h)!=(float(NATIVE_W),float(NATIVE_H)) or abs(f-expected)>1e-6 or far<=0:
        raise ValueError('calibrated 70 degree native intrinsics required')
    rc=np.array(rgb[CROP_Y:CROP_Y+CROP_SIZE,CROP_X:CROP_X+CROP_SIZE],dtype=np.uint8,copy=True,order='C')
    zc=np.array(z[CROP_Y:CROP_Y+CROP_SIZE,CROP_X:CROP_X+CROP_SIZE],dtype=np.float32,copy=True,order='C')
    x=np.concatenate((rc.transpose(2,0,1).astype(np.float32)/255,zc[None]*4),axis=0)
    k=np.array([f,f,255.5,255.5],dtype=np.float32)
    return np.ascontiguousarray(x),zc,k


def optical_bindings():
    import s2u3a_outboard_reader_v2 as base
    decide=FunctionType(base.decide.__code__,dict(base.decide.__globals__,ROWS=(4,5,6,7)),base.decide.__name__,base.decide.__defaults__,base.decide.__closure__)
    decide.__kwdefaults__=base.decide.__kwdefaults__
    measure=FunctionType(base.measure.__code__,dict(base.measure.__globals__,decide=decide),base.measure.__name__,base.measure.__defaults__,base.measure.__closure__)
    measure.__kwdefaults__=base.measure.__kwdefaults__
    return base.reference,measure,decide


def response(epoch,tick,action,e,mad,pair,rows,wall_ms,cuda_ms,raw_action):
    return dict(epoch=epoch,tick=tick,action=action,e_out_mm=e,MAD_out_mm=mad,pair=pair,rows=rows,
                wall_ms=wall_ms,cuda_ms=cuda_ms,raw_action=raw_action)


def scalar(value):
    if value is None:
        return None
    return float(value)


class Observer:
    def __init__(self,infer,reference,measure,decide,epoch=None,clock=time.perf_counter_ns):
        self.infer=infer
        self.reference_fn=reference
        self.measure_fn=measure
        self.decide_fn=decide
        self.active_epoch=epoch
        self.clock=clock
        self.reference=None
        self.token=None
        self.reference_attempted=False
        self.last_tick=-1

    def _finish(self,epoch,tick,result,start,cuda_ms):
        wall=(self.clock()-start)/1e6
        raw=str(result.get('action'))
        action=raw if wall<=DEADLINE_MS else 'timeout'
        return response(epoch,tick,action,scalar(result.get('e_out_mm')),scalar(result.get('MAD_out_mm')),
                        result.get('pair'),[int(v) for v in result.get('rows',[])],wall,float(cuda_ms),raw)

    def _stale(self,epoch,tick,start,reason='stale'):
        wall=(self.clock()-start)/1e6
        action='timeout' if wall>DEADLINE_MS else reason
        return response(epoch,tick,action,None,None,None,[],wall,None,reason)

    def _fresh(self,epoch,tick):
        return self.active_epoch is not None and epoch==self.active_epoch and tick>self.last_tick

    def set_reference(self,rgb,z,K,epoch,tick):
        start=self.clock()
        if self.active_epoch is None:
            self.active_epoch=epoch
        if not self._fresh(epoch,tick) or self.reference_attempted:
            return self._stale(epoch,tick,start)
        self.last_tick=tick
        self.reference_attempted=True
        try:
            x,zc,k=native_packet(rgb,z,K)
        except ValueError:
            return self._stale(epoch,tick,start,'missing')
        except Exception:
            return self._stale(epoch,tick,start,'inference_error')
        try:
            out,cuda_ms,token=self.infer(x,k,None)
            ref=self.reference_fn(out,zc,k)
            result=self.decide_fn(ref[2],ref[2])
        except Exception:
            return self._stale(epoch,tick,start,'inference_error')
        ans=self._finish(epoch,tick,result,start,cuda_ms)
        if ans['wall_ms']<=DEADLINE_MS and ans['raw_action']=='in_band':
            self.reference=ref
            self.token=token
            ans['action']='in_band'
        return ans

    def read(self,rgb,z,K,epoch,tick):
        start=self.clock()
        if not self._fresh(epoch,tick) or self.reference is None:
            return self._stale(epoch,tick,start)
        self.last_tick=tick
        try:
            x,zc,k=native_packet(rgb,z,K)
        except ValueError:
            return self._stale(epoch,tick,start,'missing')
        except Exception:
            return self._stale(epoch,tick,start,'inference_error')
        try:
            out,cuda_ms,self.token=self.infer(x,k,self.token)
            result=self.measure_fn(self.reference,out,zc,k)
        except Exception:
            return self._stale(epoch,tick,start,'inference_error')
        return self._finish(epoch,tick,result,start,cuda_ms)


def load_worker(epoch):
    import numpy as np
    import torch
    from s2u3a_outboard_net_v2 import OutboardTrackerV2
    reference,measure,decide=optical_bindings()
    digest=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if digest!=CHECKPOINT_SHA256:
        raise RuntimeError('pinned HD checkpoint sha256 mismatch')
    payload=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    if payload.get('view')!='hd' or tuple(payload.get('rows',()))!=(4,5,6,7):
        raise RuntimeError('pinned HD checkpoint metadata mismatch')
    torch.set_num_threads(2)
    net=OutboardTrackerV2('hd')
    net.load_state_dict(payload['model'],strict=True)
    net=net.cuda().to(memory_format=torch.channels_last).eval()
    def infer(x,k,token):
        with torch.inference_mode():
            cur=torch.from_numpy(x)[None].cuda().contiguous(memory_format=torch.channels_last)
            kk=torch.from_numpy(k)[None].cuda()
            ref=cur if token is None else token
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(ref,cur,kk)
            end.record()
            end.synchronize()
            return out,start.elapsed_time(end),ref
    observer=Observer(infer,reference,measure,decide,epoch=epoch)
    rgb=np.zeros((NATIVE_H,NATIVE_W,3),np.uint8)
    z=np.full((NATIVE_H,NATIVE_W),.2,np.float32)
    x,_,k=native_packet(rgb,z,[NATIVE_W,NATIVE_H,NATIVE_W/2/math.tan(math.radians(35)),10.])
    for _ in range(20):
        infer(x,k,None)
    torch.cuda.synchronize()
    return observer


def schema_failure():
    return response(-1,-1,'schema',None,None,None,[],0.,0.,'schema')


def valid_request(obj):
    if not isinstance(obj,dict) or set(obj)!={'op','epoch','tick','K'}:
        return False
    if obj['op'] not in ('ref','read') or type(obj['epoch']) is not int or type(obj['tick']) is not int:
        return False
    return isinstance(obj['K'],list) and len(obj['K'])==4 and all(type(v) in (int,float) for v in obj['K'])


def serve(observer,name):
    import numpy as np
    from multiprocessing import shared_memory
    shm=shared_memory.SharedMemory(name=name)
    try:
        rgb=np.ndarray((NATIVE_H,NATIVE_W,3),dtype=np.uint8,buffer=shm.buf)
        z=np.ndarray((NATIVE_H,NATIVE_W),dtype=np.float32,buffer=shm.buf,offset=rgb.nbytes)
        print(json.dumps({'ready':True,'sha256':CHECKPOINT_SHA256,'epoch':observer.active_epoch},separators=(',',':')),flush=True)
        for line in sys.stdin:
            try:
                obj=json.loads(line)
            except Exception:
                print(json.dumps(schema_failure(),separators=(',',':')),flush=True)
                continue
            if not valid_request(obj):
                print(json.dumps(schema_failure(),separators=(',',':')),flush=True)
                continue
            if obj['op']=='ref':
                ans=observer.set_reference(rgb,z,obj['K'],obj['epoch'],obj['tick'])
            else:
                ans=observer.read(rgb,z,obj['K'],obj['epoch'],obj['tick'])
            print(json.dumps(ans,separators=(',',':')),flush=True)
    finally:
        shm.close()


def main(argv):
    if len(argv)!=3:
        return 2
    install_audit()
    observer=load_worker(int(argv[2]))
    serve(observer,argv[1])
    return 0


if __name__=='__main__':
    raise SystemExit(main(sys.argv))
