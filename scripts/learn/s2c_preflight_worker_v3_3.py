"""Sensor-only comparator. Directed seed instrumentation never enters the timing/live process."""
import sys
from types import FunctionType,MethodType

import numpy as np

import s2c_online_perception_v3_3 as optics
import s2c_preflight_worker_v3 as frozen


def bind(fn,**scope):
    new=FunctionType(fn.__code__,dict(fn.__globals__,**scope),fn.__name__,fn.__defaults__,fn.__closure__)
    new.__kwdefaults__=fn.__kwdefaults__;return new


def directed(w,old,rgb,z,obj):
    reader=w.reader;seeds=[]
    fn=reader._estimate.__func__
    actual=fn.__globals__['refine_seed']
    assert actual is w.pose_v3.refine_seed
    def check(*args):
        stats=w.pose_v3.kernel_stats()
        with w.pose_v3.kernel_scope(stats):new=actual(*args)
        ref=w.optics.fast.refine_seed(*args)
        same=(new is ref if new is None or ref is None else all(np.array_equal(x,y) for x,y in zip(new,ref,strict=True)))
        assert stats['refine_calls']==1 and stats['refine_fallback_calls'] in (0,1)
        seeds.append(dict(frozen_solution=ref is not None,new_solution=new is not None,
            fallback=bool(stats['refine_fallback_calls']),identical_to_frozen=bool(same)))
        return new
    assert '_estimate' not in vars(reader)
    reader._estimate=MethodType(bind(fn,refine_seed=check),reader)
    try:return dict(frozen.compared(w,old,rgb,z,obj),seeds=seeds)
    finally:del reader._estimate


def main(name,mode):
    assert mode in ('ready','timing','pair','directed')
    inspect_seeds=mode=='directed'
    run=bind(frozen.main,v3=optics,compared=directed if inspect_seeds else frozen.compared)
    run(name,'pair' if inspect_seeds else mode)


if __name__=='__main__':main(*sys.argv[1:])
