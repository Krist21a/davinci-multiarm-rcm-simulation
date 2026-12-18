"""Isolated native dynamics from the second closed return, for retrospective analysis only.

Reconstruct the same one-sided contacts as phase4_diagnostic_isolated_v1. No external
scripts, simulator connection, controller imports of these states or changes to the solver.
"""
import ctypes
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','vision','learn','build')]
import phase4_specimen as specimen
import bilateral_continuous_policy as policy
import simtools
from test_lua_safety import LuaRuntime
from run_phase4_relax_probe_v4 import ROOT,HOME,DATA,read,sha,emit,check

ARMS = ('psm1','psm3')
INDEX = 352
LUA = Path(__file__).with_suffix('.lua')
PHYSICS = '205add208e5d01876c619b6a636c5ba7add61cf8fbb530b4e831a57f30f6f18e'


def native():
    code = specimen.stage((specimen.TISSUE/'tissue.lua').read_text(encoding='utf8'),'ligament')
    check(sha256(code.encode()).hexdigest()==PHYSICS,'changed native dynamics')
    marker = '    function configureContact(i,top,bottom,h,mu)'
    access = ('    function snapshotGrip(i) return grips[i] end\n'
              '    function snapshotSpan(g,p) return span(g,p) end\n')
    return specimen.replace(code,marker,access+marker)


def execute(runtime,code):
    lib = runtime.lib
    check(lib is not None,'need the original Lua library')
    state = lib.luaL_newstate()
    check(bool(state),'no Lua state')
    try:
        data = code.encode()
        lib.luaL_openlibs(state)
        rc = lib.luaL_loadbufferx(state,data,len(data),b'@closed_snapshot',None)
        if not rc:
            rc = lib.lua_pcallk(state,0,1,0,0,None)
        n = ctypes.c_size_t()
        buf = lib.lua_tolstring(state,-1,ctypes.byref(n))
        check(bool(buf),'empty snapshot result')
        text = ctypes.string_at(buf,n.value).decode()
        check(rc==0,text[:200])
        return text.splitlines()
    finally:
        lib.lua_close(state)


def decode(line):
    numbers = np.fromstring(line,sep=' ')
    check(np.isfinite(numbers).all() and len(numbers)>=1012,'incomplete dynamics')
    at,contacts = 2,{}
    for arm in ARMS:
        n = int(numbers[at])
        check(0<=n<=336 and n==numbers[at],'invalid contact count')
        at += 1
        data = numbers[at:at+6*n].reshape(n,6)
        contacts[arm] = [dict(node=int(c[0]),lower=c[1],upper=c[2],local_xyz=c[3:]) for c in data]
        at += 6*n
    check(at+1008==len(numbers),'invalid coordinate count')
    return numbers[at:].reshape(14,24,3),contacts,int(numbers[0]),float(numbers[1])


class Replay:
    def __init__(self,key,runtime):
        self.runtime = runtime
        name,slot = key.split('/')
        pins = read(HOME/name/'lock.json')
        def verified(file):
            path = DATA/key/file
            check(sha(path)==pins[slot+'/'+file],'unbound snapshot')
            return path
        self.record = r = read(verified('result.json'))
        with np.load(verified('support.npz'),allow_pickle=False) as z:
            self.x,self.tcp,self.u,self.v = (z[k] for k in ('nodes','tcp','u','v'))
        cp = r['checkpoints']['visual_second_park']
        grip,sample = r['effective_grip'],r['monitor'][INDEX]
        edges = cp['edges']
        check(cp['t']==sample['time_s'] and cp['closures']==sample['closures']==2
              and edges['prefix_rows']==edges['farthest_partial_row_end']==5
              and edges['newly_dead_edges']==10 and not cp['stats']['torn']
              and len(self.x)==len(self.tcp)==len(r['monitor']) and grip['friction']==.65
              and grip['layer_m']==.000575 and all(sample['health'][a]['state']=='stable' for a in ARMS),
              'wrong initial support')
        self.start = self.tcp[INDEX]
        self.refs = {}
        self.kept = {}
        mesh = []
        for j,arm in enumerate(ARMS):
            self.refs[arm] = {c['node']:c['local_xyz'] for c in r['checkpoints']['closed']['contacts'][arm]}
            self.kept[arm] = set(sample['health'][arm]['retained'])
            with np.load(verified(arm+'_visual_second_park.npz'),allow_pickle=False) as z:
                pose = z['tcp']
                check(np.max(abs(pose-self.start[j]))<1.e-7,'changed jaw pose')
                for face in ('yaw_ref1_respondable_visual','yaw_ref2_respondable_visual'):
                    local = (z[face]-pose[:,3])@pose[:,:3]
                    mesh.append([local.ravel().tolist(),z[face+'_faces'].ravel().tolist()])
        state = dict(jaw=[grip['arms'][a]['close_rad'] for a in ARMS],mu=grip['friction'],
            layer=grip['layer_m'],mesh=mesh,start=self.start.reshape(2,12).tolist(),
            contacts=[sample['contacts'][a] for a in ARMS],sheet=r['plain']['sheet'],
            x=self.x[INDEX].reshape(-1,3).tolist(),previous=self.x[INDEX-1].reshape(-1,3).tolist())
        self.code = native()+'\nlocal S='+simtools.lua(state)+'\n'

    def simulate(self,poses):
        check(poses.shape==(len(poses),2,3,4) and np.isfinite(poses).all(),'invalid prescribed poses')
        src = self.code+'local poses='+simtools.lua(poses.reshape(-1,2,12).tolist())+'\n'
        lines = execute(self.runtime,src+LUA.read_text(encoding='utf8'))
        check(len(lines)==len(poses),'lost step')
        kept = {k:set(v) for k,v in self.kept.items()}
        for step,line in enumerate(lines):
            xyz,contacts,torn,strain = decode(line)
            sample = dict(step=step+1,torn=torn,strain=strain,alarms=['tear'] if torn else [])
            try:
                deep = policy.supports(xyz,contacts,self.u,self.v,.000575)
            except ValueError:
                deep = {a:[] for a in ARMS}
                sample['alarms'].append('invalid_support')
            for j,arm in enumerate(ARMS):
                pose,ref = poses[step,j],self.refs[arm]
                local = (xyz.reshape(-1,3)-pose[:,3])@pose[:,:3]
                ids = [c['node'] for c in contacts[arm]]
                check(all(np.linalg.norm(local[c['node']]-c['local_xyz'])<1.e-9
                          for c in contacts[arm]),'inconsistent jaw frame')
                kept[arm].intersection_update(ids)
                residual = local[list(ref)]-np.asarray(list(ref.values()))
                slip = float(np.median(np.linalg.norm(residual[:,[0,2]],axis=1))*1000.)
                sample[arm] = dict(drift_mm=slip,deep=len(deep[arm]),retained=sorted(kept[arm]),active=ids)
                if slip>=.15:
                    sample['alarms'].append(arm+':slip')
                if len(kept[arm])<3 or len(deep[arm])<2:
                    sample['alarms'].append(arm+':weak')
            yield sample,xyz
            if sample['alarms']:
                break
