"""One visual first bite. No post-bite movement, release, completion decision or second command."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_first_advance_v2 as previous
from run_phase4_first_advance_v2 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,old,sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,inspect,Interlock,session,original)
import phase4_open_arrival_replay as transfer
from phase4_open_arrival_replay import bite,eye as optical
import phase4_first_bite_audit as grade

ID = 'phase4_first_bite_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'a055466e2d5b5168416d2fcfebffd4addc8a61d3eda3449fff8b726c2c35735f'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
MODE = 'visual_first_bite_only'


def registration():
    cfg = read(SPEC)
    protocol = transfer.plan()
    folder = HOME/transfer.ID
    study = read(folder/'summary.json')
    batch = read(HOME/previous.ID/'registration.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149950
          and cfg['previous']==protocol['parent']==transfer.PIN and cfg['slots']==SLOTS and cfg['n']==4
          and all(cfg[k]==batch['binding'][k] for k in ('camera','review','response','views','profile','build'))
          and cfg['arrival']==sha(folder/'summary.json') and read(folder/'start.json')==protocol
          and study['passed'] and study['verified']==study['unchanged']==4 and study['negative']==36
          and study['lock']==sha(folder/'lock.json') and study['scores']==sha(folder/'scores.json')
          and read(folder/'lock.json')==dict(start=sha(folder/'start.json'),
                                             predictions=sha(transfer.OUT/'predictions.json'))
          and not study['cut_authority'] and not study['qualification'],'unverified entry')
    files = [SPEC,Path(__file__),Path(grade.__file__),Path(grade.grip.__file__)]
    for key in ('summary','lock','scores','start'):
        f = folder/(key+'.json')
        check(sha(f)==sha(transfer.OUT/f.name),'changed transfer')
        files.append(f)
    sources = protocol['sources'].copy()
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    batch.update(stage=ID,binding=cfg,acquisition_sources=sources,
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


class World(original.World):
    """The native guard receives exactly one additional verb after a stationary arrival."""
    authorizer = None
    bitten = False

    def call(self,name,*args):
        if self.spent and name=='setGrip':
            authorize,self.authorizer = self.authorizer,None
            check(authorize is not None and self.advanced and not self.bitten and self.active is None
                  and self.armed_verb==0. and args==(self.index[self.cutter],0.)
                  and self.stroke is self.commit_pose is self.opening is None,'unexpected closure')
            self.bitten = True
            authorize()
            # Re-enter the original synchronous monitor and native guarded cutter path.
            return sync.monitor.Synchronous.call(self,name,*args)
        return super().call(name,*args)


def arrival(row,opened,station,model,review):
    return bite.evaluate(previous.arrival,row,opened,station,model,review)


class Trial(previous.Trial):
    def close_once(self):
        w,p,data = self.w,self.port,self.data
        row = data['advanced']
        permit = bite.Permit(row)
        check(not w.bitten and not p.closed() and not p.closures and w.advanced and p.safe()
              and self.open_interlock.used and self.open_interlock.veto.phase=='stopped'
              and data['stroke']['issued'] and data['stroke']['end']==row['stamp']
              and data['stroke']['after']==entry.previous.arms(w)
              and data['pair']['committed'] and data['pair']['accepted'] and w.authorizer is None,
              'incomplete optical advance')
        item = data['bite'] = dict(before=entry.previous.arms(w),issued=False)

        def verify():
            check(w.truth.strict and not w.markers and w.far==.30 and w.audit_plain()==self.r['plain']
                  and not item['issued'] and not p.closures and not p.closed() and w.bitten
                  and w.receiver.count==2 and not w.receiver.failed and w.cam==data['pair']['sensor']
                  and entry.previous.arms(w)==item['before'] and w.on_step==self.watch
                  and gate.valid(row['decision'],row['ms']) and row['consumed'],'changed pre-bite hold')
            at(w.camera(),self.batch['station'])
            ticket = permit.spend(row,w.sim.getSimulationTime(),len(self.raw),w.receiver.sequence,
                                  w.cam,p.q(),p.grip())
            item.update(ticket=ticket,issued=True,value=0.)

        w.authorizer = verify
        try:
            first.cut.Trial.scissors(self,False)
        finally:
            w.authorizer = None
            item.update(after=entry.previous.arms(w),stamp=w.sim.getSimulationTime(),steps=len(self.raw))
        check(item['issued'] and permit.used and w.bitten and p.closed() and p.closures==1
              and len(self.raw)==203 and abs(item['stamp']-row['stamp']-.40)<1.e-7
              and np.array_equal(p.q(),row['q']) and all(item['after'][k]==item['before'][k] for k in
                  ('psm1','psm3')) and w.receiver.sequence==10 and not w.receiver.failed,'nonstationary closure')
        # Existing mechanical interlocks may stop the experiment. No structural
        # observation supplies a target, a continuation or a success decision.
        self.sample('visual_bite',True)

    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        batch = read(w.args.out.parent/'registration.json')
        cfg = batch['closed_stage']
        pin = first.pairs.joint.digest(*zip(*self.raw),w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(pin==r['expected_preload'] and len(self.raw)==128 and p.ready() and p.safe()
              and not p.closures and r['plain']['skins']==[1196,144]
              and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0,
              'unverified P1 loading')
        seed = cfg['seed_base']+SLOTS.index(w.args.challenge)
        data.update(mode=MODE,authorized=False,closures=0,seed=seed,observations={},
                    confirmed=False,returned=False)
        model,limits,_ = first.reach.constants()
        check(np.allclose(limits,p.limits(),atol=1.e-7,rtol=0.),'unexpected joint limits')
        stream = old.control.Sequence(model,limits,batch['station'])
        images = {}
        camera = self.reader
        camera.reset()
        rng = np.random.default_rng(seed)
        w.on_step = self.watch
        self.batch,self.data,self.optical,self.open_images = batch,data,[],{}
        data['guard_records'] = {}
        folder = w.args.out/'sweep'
        folder.mkdir()
        self.limits = limits
        self.open_interlock = interlock = Interlock()
        bind.reset(*self.channels[:2])
        self.open_reader.reset()
        try:
            self.phase('reference')
            with patch.dict(first.host.packet.VIEWS,entry.camera.VIEWS),patch.object(bind,'checked',interlock.witness):
                for tag in gate.PREFIX:
                    if tag in old.control.stage.DWELLS:
                        w.steps(1)
                    self.sample('visual_'+tag,True,0)
                    q = entry.measured(self,stream,camera,rng,cfg,tag,data['observations'],images)
                    if tag in gate.PREFIX[2:]:
                        with w.truth.purpose('scoring'):
                            data['scoring_sidecars'][tag] = dict(stamp=w.sim.getSimulationTime(),
                                tcp=first.cut.grip.matrix(w,w.cutter+'_tcp').tolist())
                    if tag in old.control.stage.MOVES:
                        check(q is not None and p.closed() and not p.closures,'unexpected motion')
                        if tag=='stage':
                            check(p.ready(),'not ready')
                            self.entry = q.copy()
                        if tag=='settled':
                            self.open_once(stream,interlock,q,rng,model)
                        else:
                            first.cut.Trial.move(self,q)
                    else:
                        check(q is None,'unexpected closed command')
            check(not p.closed() and not p.closures and p.safe() and data['open']['consumed']
                  and w.spent and w.advanced and w.receiver.sequence==10 and data['advanced']['consumed'],
                  'incomplete visual advance')
            self.phase('first_bite')
            self.close_once()
            data.update(state='FIRST_BITE_HELD_FOR_SCORING')
            self.phase('complete')
        finally:
            if interlock.veto is not None:
                interlock.veto.phase = 'stopped'
            w.on_step = None
            data.update(closures=p.closures,closed=p.closed(),ready=p.ready(),spent=w.spent)
            data['restored'] = w.sim.callScriptFunction('releaseWorkLens',w.receiver.script)
            check(data['restored'] is True,'failed to restore lens')
            for tag,(rgb,z,valid) in images.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,rgb=rgb,depth=z,valid=valid)
                data['captures'][tag] = dict(sha256=sha(path),stamp=data['observations'][tag]['stamp'])
            for tag,pixels in self.open_images.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,**dict(zip(('rgb','depth','valid'),pixels,strict=True)))
                data[tag]['sha256'] = sha(path)
            for meta,arrays in self.optical:
                start = perf_counter_ns()
                file = folder/meta['file']
                with file.open('xb') as f:
                    np.savez(f,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
                meta.update(sha256=sha(file),store_ms=(perf_counter_ns()-start)*1.e-6)
            data['station_audit'] = entry.previous.station(w.camera())


def worker(port,jobs):
    with (patch.multiple(original,Trial=Trial,World=World,expose=previous.expose,arrival=arrival,
                         optical=optical,OUT=OUT,LUA=LUA)):
        return original.worker(port,jobs)


def seal():
    with patch.multiple(original,OUT=OUT,LUA=LUA):
        return original.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        grade.predict(exp,args.predict)
    elif args.score:
        grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
