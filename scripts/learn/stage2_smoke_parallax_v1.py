"""Add an actual archived M6b parallax action to ep1, distinct from view-bias tracking."""
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

import run_stage2_u1_smoke as smoke
import stage2_world_b_capture as capture
import stage2_world_b_protocol_v1 as cfg

SOURCE='validation/task/m6_hinge_dev_v2/occlusion_moving/run.json'
PIN='893f5cb1ffbe39846bfce27cc02b6b4f10aa2ade60c46f849e86b4aacf41cc26'


def rebound(fn,**kw):
    return FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__,fn.__closure__)


def main():
    cfg.locks()
    assert cfg.sha(cfg.ROOT/SOURCE)==PIN
    g=cfg.read(cfg.OUT/'g0_world_b.json');assert g['passed'] and g['port_free'] and not cfg.STORE.exists()
    event,=cfg.read(cfg.ROOT/SOURCE)['camera']
    assert event['accepted'] and event['closed'] and event['mode']=='parallax'
    delta=np.r_[event['delta_deg'],0.]
    assert np.linalg.norm(delta)<=cfg.read(cfg.ROOT/'config/task/m6_hinge_dev_v1.json')['camera']['max_step_deg']+1e-12
    cfg.put(cfg.OUT/'parallax_binding.json',dict(source=SOURCE,sha256=PIN,delta_deg=event['delta_deg'],
        wrapper_sha256=cfg.sha(Path(__file__)),trigger='ep1 ONLY, after archived 013_work, 2 closed bites at entrance. One fixed accepted relative yaw/pitch step, second exposure, return to the same view and third exposure. No tracking/feedback law or goal search. Additional samples belong to view_bias; no G0 tape changes.'))
    original=capture.run
    def run_case(case,band,printed,trace,port_id,folder=None,seed=241000):
        assert not trace and not printed and folder is not None
        if case!='view_bias':
            return original(case,band,False,False,port_id,folder,seed)
        extra=[];motion=[]
        def shutter(port,folder,name,role,ecm_class,seed):
            before=capture.capture(port,folder,name,role,ecm_class,seed)
            if name=='013_work':
                assert port.stationary() and port.closures==2 and ecm_class=='view_bias'
                q=np.array(before['ecm_q']);goal=q+delta
                assert -2<=goal[0]<=5.5 and -1.5<=goal[1]<=4.5 and .078<=goal[2]<=.088
                for stem,to in [('901_parallax',goal),('902_restored',q)]:
                    port.ecm(to.tolist())
                    item=capture.capture(port,folder,stem,role,ecm_class,seed)
                    assert port.stationary() and item['closures']==2 and np.allclose(item['ecm_q'],to,rtol=0,atol=1e-6)
                    extra.append(item);motion.append(dict(name=item['name'],actual=item['ecm_q'],stamp=item['stamp']))
            return before
        episode=rebound(capture.episode,capture=shutter)
        r=rebound(original,episode=episode)(case,band,False,False,port_id,folder,seed)
        r['frames']=sorted(r.get('frames',[])+extra,key=lambda f:f['stamp'])
        r['parallax']=motion
        if r['completed']:
            assert len(motion)==2
        return r
    # The fixed smoke runner has a single imported run() seam. Only its ep1
    # invocation gets the extra shutter; the original mechanical engine stays frozen.
    with patch.object(capture,'run',run_case):
        smoke.main()


if __name__=='__main__':
    main()
