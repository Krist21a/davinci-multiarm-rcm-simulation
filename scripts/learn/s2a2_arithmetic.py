"""Additive evidence only: correct overflow, retain every file of the initial attempt."""
import inspect
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

import run_s2a2_closeout as close
import s2a2_io as io
import s2a2_outer as initial
import s2a2_outer_wide as wide
import s2a2_profile_entry as timing
import s2a2_screen as screen
from s2a_timing import stats

ROOT_OUT=io.OUT
OUT=ROOT_OUT/'arithmetic_v1'
AMEND='arithmetic_registration.json'


def register():
    parent=io.read(ROOT_OUT/'registration.json')
    assert io.sha(ROOT_OUT/'registration.json')=='3c67e7a36501cbc1d2b4da5808735195f4bc5be916423a39051ccb936c834408'
    for rel,h in parent['source_sha256'].items():
        io.checked(io.old.ROOT/rel,h)
    src=inspect.getsource(initial.observe)
    assert src.count('astype(np.int16)')==1 and src.replace('astype(np.int16)','astype(np.int32)')==inspect.getsource(wide.observe)
    for p in (OUT,ROOT_OUT/AMEND,ROOT_OUT/'delivery_sha256.json'):
        if p.exists():
            raise FileExistsError(p)
    past={io.key(p):io.sha(p) for p in [*sorted(ROOT_OUT.glob('*.json')),io.REG,io.COV]}
    extra={io.key(p):io.sha(p) for p in sorted(io.old.HERE.glob('*s2a2*.py'))}
    OUT.mkdir(exist_ok=False)
    io.put(ROOT_OUT/AMEND,dict(scope='Only fix signed overflow in the registered chroma formula before quantitative acceptance. No threshold, domain, fixture, geometry, safety or budget change.',
        reason='1000*110 >= 1025*94 is true but int16 gives -21072 >= 30814, false. Initial optical screens invalid as protocol evidence. Initial timing interrupted, no cell published.',
        method='Hash all initial attempt outputs. Repeat same screen/clock in a fresh append-only namespace, preserve both. Record already computed contour quantities on rejected references without changing any result. Measure standalone successful synthetic outer path separately, never substitute it for real-frame latency.',
        parent_sha256=past,sources=extra))
    io.put(OUT/'registration.json',dict(parent,source_sha256=extra,arithmetic_erratum_sha256=io.sha(ROOT_OUT/AMEND)))


def recorded_screen():
    reg=io.start('screen')
    # Extra fields here are scalar optical diagnostics only, not feedback or truth.
    def observer(rgb,z,intr,reference=None):
        if reference is not None:
            return wide.observe(rgb,z,intr,reference)
        seen={}
        def trace(f,event,arg):
            if f.f_code is wide.observe.__code__ and event=='return':
                loc=f.f_locals
                if 'hi' in loc:
                    seen['projected_width_at_median_z_mm']=float(1000*loc['span']*loc['z0']/loc['f'])
                    seen['projected_length_at_median_z_mm']=float(1000*(loc['hi']-loc['lo'])*loc['z0']/loc['f'])
                if 'x' in loc:
                    seen['component_pixels']=len(loc['x'])
        prior=sys.getprofile()
        try:
            sys.setprofile(trace);cur=wide.observe(rgb,z,intr)
        finally:
            sys.setprofile(prior)
        return dict(cur,optical_diagnostic=seen)
    class Optics:
        observe=staticmethod(observer);compare=staticmethod(wide.compare);sanitize=staticmethod(wide.sanitize)
    screen.proxy=Optics
    io.put(OUT/'m6_screen.json',screen.m6())
    io.put(OUT/'train_screen.json',screen.train(reg))


def full_outer():
    results={}
    for s in (1,2):
        intr=[640*s,480*s,500*s,1.]
        im=np.full((480*s,640*s,3),[50,60,68],'u1');z=np.full(im.shape[:2],.15,'f4')
        im[210*s:270*s,260*s:380*s]=[172,94,110];z[210*s:270*s,260*s:380*s]=.1
        ref=wide.observe(im,z,intr);assert ref['reason'] is None
        times=[]
        for j in range(220):
            t=perf_counter_ns();out=wide.compare(ref,wide.observe(im,z,intr,ref));dt=(perf_counter_ns()-t)/1e6
            assert out['action']=='in_band' and all(x is not None for x in out['paired_width_deltas_mm'])
            if j>=20:
                times.append(dt)
        results['main' if s==1 else 'hd']=dict(ms=stats(times),raw_ms=times)
    io.put(OUT/'synthetic_full_outer_latency.json',dict(scope='Pure successful five-transect reference path only; not scene evidence and not additive to cell p95.',views=results))


def seal():
    close.seal()
    corrected=io.read(OUT/'summary.json')
    direct=io.read(OUT/'delivery_sha256.json')
    root_binding=io.read(ROOT_OUT/AMEND)
    for n,h in (root_binding['parent_sha256']|root_binding['sources']|direct['sha256']).items():
        io.checked(io.old.ROOT/n,h)
    io.checked(io.old.HERE/'s2a2_profile_entry.py',io.read(OUT/'profile_entry_binding.json')['sha256'])
    io.OUT=ROOT_OUT
    io.put(ROOT_OUT/'summary.json',dict(corrected,authoritative_version='arithmetic_v1 (registered int32 colour predicate)',
        initial_attempt='Recorded but superseded: signed int16 violated the preregistered chroma inequality. No complete timing cell from original attempt.',
        successful_outer_synthetic_only={k:z['ms'] for k,z in io.read(OUT/'synthetic_full_outer_latency.json')['views'].items()},
        specific_tests_including_product_width=corrected['regressions']['specific_n']+1))
    artifacts={io.key(p):io.sha(p) for p in [*sorted(ROOT_OUT.glob('*.json')),*sorted(OUT.glob('*.json'))]}
    all_hashes=root_binding['sources']|root_binding['parent_sha256']|direct['sha256']|artifacts
    assert all(b'\r' not in (io.old.ROOT/n).read_bytes() for n in all_hashes)
    io.put(ROOT_OUT/'delivery_sha256.json',dict(baseline=direct['baseline'],parent_delivery_sha256=io.PARENT_HASH,
        inputs_reverified=direct['input_files_reverified'],sha256=all_hashes,source_of_results=io.key(OUT/'summary.json'),
        both_attempts_retained=True,stop='S2-A2 offline; no Stage 2 control authorization'))


def main(stage):
    io.OUT=OUT
    if stage=='register':
        register();return
    io.REG=io.SAFETY/'regressions_markerless_stage2_s2a2_v1_arithmetic_v1.json'
    io.COV=io.SAFETY/'fsm_unit_coverage_markerless_stage2_s2a2_v1_arithmetic_v1.json'
    if stage=='screen':
        recorded_screen()
    elif stage=='latency':
        timing.study.outer=wide
        timing.main()
        full_outer()
    elif stage=='regression':
        close.regression()
    elif stage=='learn':
        import test_s2a2_outer
        test_s2a2_outer.observe=wide.observe
        close.learn()
    elif stage=='seal':
        seal()
    else:
        raise ValueError(stage)


if __name__=='__main__':
    main(sys.argv[1])
