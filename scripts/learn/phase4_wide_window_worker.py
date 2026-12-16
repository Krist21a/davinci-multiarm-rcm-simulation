"""Optical-only 512-pixel REVIEW transport. Keep the original frozen adapter and its decisions."""
import json
from multiprocessing import shared_memory
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
import phase4_wide_window as window
import s2q3_read_adapter_v1_1 as frozen


def send(row):
    print(json.dumps(row,separators=(',',':'),allow_nan=False),flush=True)


def main(name):
    assert __debug__ and sys.flags.dont_write_bytecode
    abi = frozen.parent
    live = abi.live
    deployment = abi.assets.load_deployment()
    extra = dict(deployment['assets'],pose_kernel=live.v3_3.checked_pose_kernel(),q2=abi.WEIGHTS)
    abi.optical.install_audit(abi.assets.BUNDLE,extra)
    reader = frozen.Adapter()
    mem = shared_memory.SharedMemory(name=name)
    try:
        rgb,z = window.planes(mem)
        rgb.flags.writeable = z.flags.writeable = False
        rc,zc = window.Rays(rgb),window.Rays(z)
        send(dict(ready=True,warmups=5))
        for line in sys.stdin:
            obj = json.loads(line)
            if obj=={'reset':True}:
                reader.reset_episode()
                send(dict(reset=True))
                continue
            if live.is_wake(obj):
                send(reader.wake())
                continue
            assert live.validate_request(obj) and obj['state']=='READ'
            assert obj['K'][:3]==[1280,960,window.FOCAL]
            assert np.isfinite(z).all() and z.min()>=0. and z.max()<obj['K'][3] and z.max()>0.
            send(reader.decide(obj,rc,zc))
            if obj['reference']:
                send(reader.commit(sys.stdin.readline()))
    finally:
        mem.close()
        reader.close()


if __name__=='__main__':
    main(sys.argv[1])
