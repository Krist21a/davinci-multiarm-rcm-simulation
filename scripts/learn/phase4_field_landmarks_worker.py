"""Image-only visibility diagnostic. No cut, commit, motion or simulator interface."""
import json
from multiprocessing import shared_memory
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
import s2c_online_perception_v3_6 as frozen
import s2c_markerless_view_v2 as vision

K = [1280,960,float(640./np.tan(np.deg2rad(35.))),.30]


def locate(w,rgb,z,reference):
    """The reference is the first full-field image of the current closed slit."""
    start = perf_counter_ns()
    x,_,_,k = w.packet(rgb,z,K)
    detector,slit,current,det_ms,slit_ms = w._joint_work(x,k,reference)
    measured = w.optics.detector_mod.observations(detector)
    decoded = next(w.optics.slit_reader.decode(slit))
    origin = tuple(int(v) for v in detector[4][0].cpu().tolist())
    with w.pose_v3.kernel_scope(w.pose_v3.kernel_stats()):
        tool = w.reader.estimate_roi(measured,k,K[3],origin,int(w.detector.size),rgbd=(rgb,z,K))
    # Tool projection uses only inferred camera-frame geometry, never the encoder or fixture.
    _,uv = w.tool_result(tool,np.eye(3),np.zeros(3),K)
    crop = np.array([frozen.v2.CROP_X,frozen.v2.CROP_Y])
    bounds = np.asarray(decoded[4],int)+crop
    reason = None
    try:
        view = vision.extract(z,decoded[5],bounds,uv,detector=(measured[0][0],crop))
    except ValueError as exc:
        view,reason = None,str(exc)
    return current,dict(view=view,error=reason,tool=uv is not None,
                        reason=tool.get('reason') if tool else 'unavailable',
                        ms=(perf_counter_ns()-start)*1.e-6,forward_ms=float(det_ms+slit_ms))


def send(value):
    print(json.dumps(value,allow_nan=False,separators=(',',':')),flush=True)


def main(name):
    frozen.install_boundary()
    w = frozen.OpticalWorker()
    mem = shared_memory.SharedMemory(name=name)
    rgb = np.ndarray((960,1280,3),np.uint8,buffer=mem.buf)
    z = np.ndarray((960,1280),np.float32,buffer=mem.buf,offset=rgb.nbytes)
    try:
        send(dict(ready=True))
        reference,serial = None,-1
        for line in sys.stdin:
            msg = json.loads(line)
            if msg=={'wake':True}:
                send(w.wake())
                continue
            if set(msg)!={'image'} or type(msg['image']) is not int or msg['image'] not in (0,1,2):
                raise ValueError('invalid optical message')
            i = msg['image']
            if i==0:
                reference = None
            elif reference is None or i!=serial+1:
                raise ValueError('out of sequence')
            token,result = locate(w,rgb,z,reference)
            if i==0:
                reference = token
            serial = i
            send(dict(result,image=i))
    finally:
        del rgb,z
        mem.close()
        w.close()


if __name__=='__main__':
    main(sys.argv[1])
