"""Offline native PBD from two open, stationary exposures. No live import into the task."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','vision','learn')]
import run_phase4_open_contact as capture
import phase4_bilateral_load as loads
from phase4_bilateral_load import lab,ROOT,HOME,DATA,read,sha,check,emit,lock,ARMS
import bilateral_grip_monitor as monitor
import run_bilateral_transfer_v1 as transfer

START = 2
PRE = 32-START
BASE = (2.6,3.2125)
SLOTS = capture.SLOTS
LAYER = .000575


def adapter():
    """Keep the published solver intact. Vary the mesh on a real aperture change."""
    template = lab.LUA.read_text(encoding='utf8')
    head = template[:template.index('local count=0')]
    head = lab.specimen.replace(head,'return S.jaw[i]','return jaw[i]')
    head = lab.specimen.replace(head,'local F, tick','local jaw,mesh=S.angles[1],S.tags[1]\nlocal F, tick')
    head = lab.specimen.replace(head,'return S.mesh[i][1],S.mesh[i][2]',
                                'local m=S.shapes[mesh[i]];return m[1],m[2]')
    return head+"""
for i=1,2 do
    assert(configureContact(i,2*i-1,2*i,S.layer,S.mu))
end
local out={}
for k,pose in ipairs(poses) do
    F,tick=pose,k
    if k<=#S.angles then
        for i=1,2 do
            if math.abs(S.angles[k][i]-jaw[i])>1e-9 then invalidateAperture(i) end
        end
        jaw,mesh=S.angles[k],S.tags[k]
    end
    local i=k-30
    if i==196 or i==300 then
        local first,stop=0,3
        if i==300 then first,stop=3,5 end
        local count=0
        for _,s in ipairs(T.springs) do
            local a,b=math.min(s.a,s.b)-1,math.max(s.a,s.b)-1
            if a%24==11 and a>=24*first and a<24*stop and (b-a==1 or b-a==25) then
                assert(s.alive)
                s.alive=false
                count=count+1
            end
        end
        assert(count==2*(stop-first))
    end
    tissueStep()
"""+template[template.index('    local line='):].replace('out[i]=','out[k]=')


def validate(events,poses):
    check(len(events)==32 and poses.shape==(32,2,3,4) and np.isfinite(poses).all()
          and np.allclose([v['angles'] for v in events],capture.profile(),atol=1.e-8,rtol=0.)
          and np.allclose(np.diff([v['t'] for v in events]),.05,atol=1.e-8,rtol=0.)
          and not any(c for e in events[:10] for c in e['contacts'])
          and np.array_equal(poses[::2],poses[1::2])
          and np.all(poses[9:,1]==poses[9,1]) and np.all(poses[9:20,0]==poses[9,0])
          and np.all(poses[23:,0]==poses[23,0]),'invalid approach schedule')
    for e in events:
        check(e['tags']==[f'a{i}_q{round(q*1.e6)}' for i,q in enumerate(e['angles'])]
              and len(e['contacts'])==2,'unbound mesh tags')


def offset(poses,u,v,position):
    """An entry depth change grows with approach fraction. Longitudinal shift stays fixed."""
    depth,along = np.asarray(position)-BASE
    check(poses.shape[1:]==(2,3,4) and len(poses)>=PRE and np.isfinite([depth,along]).all()
          and np.linalg.norm([depth,along])<=.6000001,'unregistered translation')
    out = poses.copy()
    fraction = np.minimum((np.arange(len(out))//2+1)/4.,1.)
    out[:,1,:,3] += .001*(along*v-depth*fraction[:,None]*u)
    return out


def contacts_match(log,actual):
    if [c['node'] for c in log]!=[c['node'] for c in actual]:
        return False
    def points(group):
        return [[c['lower'],c['upper'],*c['local_xyz']] for c in group]
    return bool(np.allclose(points(log),points(actual),atol=1.e-9,rtol=0.))


class OpenReplay:
    def __init__(self,folder):
        self.events = read(folder/'opening.json')
        self.record = r = read(folder/'result.json')
        check(r['effective_grip']['layer_m']==LAYER and r['effective_grip']['friction']==.65
              and r['pull_m']==.0002 and not r['moves'] and r['passed'],'invalid fresh load')
        with np.load(folder/'opening.npz',allow_pickle=False) as z:
            self.u,self.v,self.poses = z['u'],z['v'],z['tcp']
            self.open = z['nodes'].reshape(32,14,24,3)
            validate(self.events,self.poses)
            labels = [[f'{tag}_{i}' for tag in e['tags'] for i in (0,1)] for e in self.events[START:]]
            shapes = {k:[z[k].ravel().tolist(),z[k+'_faces'].ravel().tolist()] for k in
                      sorted(set(tag for keys in labels for tag in keys))}
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            self.loaded,self.tcp = z['nodes'],z['tcp']
            self.rest = z['rest']
            check(len(self.tcp)==len(self.loaded)==len(r['monitor'])==128
                  and np.array_equal(z['u'],self.u) and np.array_equal(z['v'],self.v)
                  and np.all(self.tcp[7:]==self.tcp[7]),'unmatched load reference')
        with np.load(folder/'setup.npz',allow_pickle=False) as z:
            check(np.array_equal(z['nodes'],self.open[18:]) and np.array_equal(z['tcp'],self.poses[18:]),
                  'unmatched reseat')
        check(self.events[-1]['t']==r['checkpoints']['closed']['t']
              and self.events[17]['t']==r['checkpoints']['entry']['t'],'unmatched closure')
        for i,phase in [(17,'entry'),(31,'closed')]:
            for j,arm in enumerate(ARMS):
                xyz,pose,contacts = capture.baseline.audit.sample(folder,r,phase,arm)
                check(np.array_equal(xyz,self.open[i].reshape(-1,3)) and np.array_equal(pose,self.poses[i,j])
                      and self.events[i]['contacts'][j]==contacts,'wrong captured contact history')
        state = dict(start=self.poses[1].reshape(2,12).tolist(),shapes=shapes,tags=labels,
                     angles=[e['angles'] for e in self.events[START:]],layer=LAYER,mu=.65,
                     x=self.open[1].reshape(-1,3).tolist(),previous=self.open[0].reshape(-1,3).tolist(),
                     sheet=r['plain']['sheet'])
        self.code = lab.native()+'\nlocal S='+lab.simtools.lua(state)+'\n'

    def path(self,position=BASE,release=None):
        if release is None:
            held = self.tcp
        else:
            check(release in ('even','pulse'),'unknown support schedule')
            held = np.repeat(self.tcp[7][None],419,axis=0)
            held[:7] = self.tcp[:7]
            held[353:,:,:,3] -= .001*loads.prior.travel(release)[:,:,None]*np.array([-1.,1.])[None,:,None]*self.u
        return offset(np.concatenate([self.poses[START:],held]),self.u,self.v,position)

    def run(self,poses):
        check(poses.shape in ((PRE+128,2,3,4),(PRE+419,2,3,4)) and np.isfinite(poses).all(),
              'invalid history length')
        code = self.code+'local poses='+lab.simtools.lua(poses.reshape(-1,2,12).tolist())+'\n'
        lines = lab.execute(lab.LuaRuntime(),code+adapter())
        check(len(lines)==len(poses),'incomplete native response')
        for line in lines:
            yield lab.decode(line)


def observe(nodes,pose,contacts,reference,kept,j,u,v):
    arm = ARMS[j]
    return monitor.measure(nodes,pose[j],contacts[arm],reference[arm],kept[arm],
                           (-1 if j else 1)*u,v,-1 if j else 0,LAYER,3,2.5,.15)


def strain(xyz,rest,tick):
    rows = 5 if tick>=300 else 3 if tick>=196 else 0
    values = np.linalg.norm(xyz[:,12]-xyz[:,11],axis=1)/rest-1
    return float(np.median(values[rows+2:13]))


def arm_log(xyz,pose,contacts,refs,kept,u,v,before,tick):
    health = {}
    alarms = []
    for j,a in enumerate(ARMS):
        obs = observe(xyz,pose,contacts,refs,kept,j,u,v)
        kept[a] = set(obs['retained'])
        health[a] = obs
        if obs['state']!='stable':
            alarms.append(a+':'+obs['state'])
        elif tick in (1,2,128):
            obs['moved_mm'] = transfer.adaptive.transport(before,xyz,obs['retained'],u if not j else -u)
            if tick==128 and obs['moved_mm']<.16:
                alarms.append(a+':transport')
    if not alarms:
        deep = lab.policy.supports(xyz,contacts,u,v,LAYER)
        for j,a in enumerate(ARMS):
            health[a]['deep'] = [p['node'] for p in deep[a]]
            if len(deep[a])<(3 if not j and tick<=128 else 2):
                alarms.append(a+':depth')
    return health,alarms


def check_reseat(deep,xyz,pose,v):
    left = deep['psm1']
    if len(deep['psm3'])<2 or not left:
        return False
    relative = xyz.reshape(-1,3)[[p['node'] for p in left]]-pose[0,:,3]
    return (len(left)<2 or transfer.study.marginal([p['margin_mm'] for p in left],LAYER)
            or transfer.one_sided(relative@v*1000.))


def simulate(world,position,mode,compare=False):
    poses = world.path(position,mode)
    verify = dict(steps=0,contacts=0,max_node_mm=0.,max_strain_error=0.,max_slip_error_mm=0.)
    result = dict(position_mm=list(position),mode=mode,verification=verify,history=[],alarms=[])
    history = result['history']
    for k,(xyz,cs,torn,_) in enumerate(world.run(poses)):
        pose = poses[k]
        tick = k+1-PRE
        alarms = result['alarms']
        result['last_tick'] = tick
        if compare and tick<=128:
            if tick<=0:
                target = world.open[k+START]
                actual = dict(zip(ARMS,world.events[k+START]['contacts'],strict=True))
            else:
                target = world.loaded[tick-1]
                actual = world.record['monitor'][tick-1]['contacts']
            verify['max_node_mm'] = max(verify['max_node_mm'],float(
                1000.*np.linalg.norm(target-xyz,axis=2).max()))
            verify['contacts'] += sum(contacts_match(actual[a],cs[a]) for a in ARMS)
            verify['steps'] += 1
        if torn:
            alarms.append('tear')
        if tick<=-22 and any(cs.values()):
            alarms.append('early_contact')
        if tick in (-14,0):
            name = 'entry' if tick==-14 else 'closed'
            result[name] = {a:[c['node'] for c in cs[a]] for a in ARMS}
            if min(map(len,cs.values()))<3:
                alarms.append(name+':contact')
            elif not alarms:
                deep = lab.policy.supports(xyz,cs,world.u,world.v,LAYER)
                if tick==-14 and not check_reseat(deep,xyz,pose,world.v):
                    alarms.append('different_setup')
                if tick==0 and any(len(arm)<2 for arm in deep.values()):
                    alarms.append('closed:depth')
                refs = {a:monitor.reference(cs[a]) for a in ARMS}
                kept = {a:set(refs[a]) for a in ARMS}
                before = xyz
        if -14<tick<=0:
            if tick<=-8 and cs['psm1']:
                alarms.append('loaded_reseat')
            state = observe(xyz,pose,cs,entry_refs,entry_kept,1,world.u,world.v)
            entry_kept['psm3'] = set(state['retained'])
            if state['state']!='stable':
                alarms.append('lost_right_during_setup')
        if alarms:
            break
        if tick==-14:
            entry_refs,entry_kept = refs,kept
        if tick<=0:
            continue
        health,bad = arm_log(xyz,pose,cs,refs,kept,world.u,world.v,before,tick)
        tension = strain(xyz,world.rest,tick)
        if not (.04 if tick<196 else .02)<=tension<=.25:
            bad.append('strain')
        history.append(dict(tick=tick,health=health,strain=tension))
        if tick in (1,2) and not bad:
            moved = {a:health[a]['moved_mm'] for a in ARMS}
            if tick==1:
                first = moved
            elif all(v>=.04 for v in moved.values()):
                if transfer.probe_action(0,first,moved,.05,.9):
                    bad.append('different_probe')
            else:
                bad.append('failed_probe')
        if compare and tick<=128:
            r = world.record
            verify['max_strain_error'] = max(verify['max_strain_error'],
                abs(r['tracking'][tick-1]['strain']-tension))
            for a in ARMS:
                expected = r['monitor'][tick-1]['health'][a]
                check(health[a]['retained']==expected['retained'],'retained points changed')
                verify['max_slip_error_mm'] = max(verify['max_slip_error_mm'],
                    abs(health[a]['drift_mm']-expected['drift_mm']))
        if bad:
            alarms.extend(bad)
            break
    return result


def grade(item):
    log,alarms,tick = item['history'],item['alarms'],item['last_tick']
    check(-PRE<tick<=419 and len(log)==max(tick,0) and all(r['tick']==k+1 for k,r in enumerate(log))
          and (tick==419 or alarms),'missing stop or steps')
    good = max(0,tick-int(bool(alarms)))
    period = 2 if item['mode']=='pulse' else 1
    complete = max(0,min(60,good-353))//period*period
    def pair(key):
        return [log[-1]['health'][a].get(key) for a in ARMS] if log else []
    return dict(position_mm=item['position_mm'],mode=item['mode'],last_tick=tick,alarms=alarms,
                supported_mm=.025*complete,completed=good==419,verification=item['verification'],
                entry_count=[len(v) for v in item.get('entry',{}).values()],
                closed_count=[len(v) for v in item.get('closed',{}).values()],
                retained=[len(p) for p in pair('retained')],slip_mm=pair('drift_mm'),
                transfer_mm=[log[127]['health'][a].get('moved_mm') for a in ARMS] if good>=128 else [],
                minimum_deep=[min(len(r['health'][a]['deep']) for r in log[:good]) for a in ARMS] if good else [],
                max_drift_mm=[max(r['health'][a]['drift_mm'] for r in log) for a in ARMS] if log else [],
                peak_strain=max((r['strain'] for r in log),default=None))
