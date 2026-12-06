"""Training-only fifth jaw cycle at the fourth closure's cutter station, before retreat."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from types import SimpleNamespace

import numpy as np

import s2q2_direct_view_v1_1 as deps
import s2q2_run_v1_1 as q2
import seam_damage_v2 as damage


v=q2.v
q=v.q
ac=q.acquisition
old=deps.old
NAME='s2q1_reclose_mechanics_v1'
OUT=q.OUT.with_name(NAME)
STORE=q.STORE.with_name(NAME)
PROTO=q.PROTO.with_name(NAME+'.json')
REG,START,CAP,DEC,MAN=[OUT/n for n in ('registration.json','started.json','capture.json','decision.json','delivery_manifest.json')]
QM=q.OUT/'delivery_manifest.json'
SELF=Path(__file__).resolve()
SRC=[SELF,Path(ac.__file__),Path(ac.lane.__file__),Path(ac.lane.drv.__file__),Path(damage.__file__),Path(old.__file__)]
EP=list(range(528,536))+list(range(736,744))
FAMILIES=(0,2)


def folder(i):
    assert i in EP
    return STORE/f'ep{i:03d}'


def setup(mode,i=None):
    if mode=='worker' or mode=='plan':
        # Bind the audited disposable-scene lifecycle; irrelevant parent outputs are
        # replaced by aliases of this experiment's already released protocol paths.
        fake=SimpleNamespace(MAN=QM,CAP=QM,PRED=QM);fake_s=SimpleNamespace(MAN=QM,BASE=QM,LAYERS=QM)
        guard=q.p1.bind(old.bind_guard,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,START=START,CAP=CAP,DEC=DEC,MAN=MAN,
            EP=EP,folder=folder,dual=fake,slat=fake_s,META=deps.META)
        caps=guard('plan' if mode=='plan' else 'capture',[i]);caps.update((v.inv.MAN,v.inv.TABLE))
    else:
        writes=[START,CAP] if mode=='run' else [DEC,MAN]
        paths=[QM,q.PROTO,v.inv.MAN,v.inv.TABLE,REG,PROTO,START,CAP,*writes,*[folder(n)/'receipt.json' for n in EP]]
        caps=v.restrict(v.ROOT,v.EXT,paths,writes,[])
    m=v.read(v.CHECK(QM,v.qb.Q1));qs=v.read(v.CHECK(q.PROTO,m['files'][v.KEY(q.PROTO)]))
    inv=v.read(v.CHECK(v.inv.MAN,v.qb.PARENT))
    pairs=[p for p in v.read(v.CHECK(v.inv.TABLE,inv['files'][v.KEY(v.inv.TABLE)]))['pairs'] if p['family'] in FAMILIES and p['row']==9]
    assert len(pairs)==8 and sorted(n for p in pairs for n in [p['partial'],p['clean']])==EP
    assert all(qs['jobs'][n]['split']=='train' and qs['jobs'][n]['contrast_row']==9 for n in EP)
    spec=dict(parent=v.qb.Q1,inventory=v.qb.PARENT,episodes=EP,pairs=pairs,sources={v.KEY(p):v.sha(p) for p in SRC},
        scope='Only Q1 row9 training pairs from two fixed complete families (0,2) crossed with four guide bands. 8 previously partial / 8 clean, no seed or exposure selection from results, no calibration/evaluation/H1/H2. Same original Q1 port and jobs. No visual decision/online policy.',
        intervention='Do NOT re-enter from a parked REVIEW. Original Q1 first four bites, same paired historical shutters 0..7, precontrast checkpoint and exact original terminal edges before intervention. Immediately after fourth guarded closure, keep cutter at exactly that station, no advance or tool command. Save complete edges/pose/tissue then open jaws with standard guard, recheck unchanged edges and measured cutter pose, fresh alignment and sweep reserve, then close exactly once with original guard. Save after-open and after-close edges, read back 6DOF and physical TCP within 1um/1e-6 matrix, retraction/ECM commands unchanged; after the experiment only restore original closed approach/entrance and take the usual first-shot terminal pairs. Test at work station, not a policy following a parked visual UNKNOWN.',
        gates='Per episode <=5 closures. No tears, new collision blocks, grasp or tension or envelope refusals, drift >0.5mm, nonidentical history, movement of held station, positive damage from opening, healed edge, or clean-control damage. Preserve failed and unstarted slots; no retry. Loss of non-row9 edges is collateral, not a rescue, and stops later waves. Publish complete edge deltas and failure receipts. Feasibility screen only if both families in each band convert partial->exact row9 using the fifth cycle and 8/8 clean unchanged; otherwise no Q5 reclose candidate. A no-effect result alone is not a prerequisite failure for stand-alone Q3 perception. No online additional closure.',
        staging='4 lanes per fixed wave in ascending original episode order. Stop new waves on any integrity, safety, or clean-damage failure. Store all receipts plus full pre/open/post edge tables; compare to hash-pinned historical terminal edges. No overwrites.')
    if mode in ('worker','plan'):
        for k,h in qs['sources'].items():caps.add(v.ROOT/k);v.CHECK(v.ROOT/k,h)
        meta={v.KEY(p):v.sha(p) for p in deps.META}
    if mode!='plan':
        pr=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert spec=={k:a for k,a in pr.items() if k!='meta'}
        if mode=='worker':assert meta==pr['meta'] and v.read(START)['protocol']==v.sha(PROTO)
    else:spec['meta']=meta
    return caps,m,qs['jobs'],spec


def plan():
    *_,spec=setup('plan')
    assert not any(p.exists() for p in (OUT,STORE,PROTO)) and q.p1.process_check()['ok']
    OUT.mkdir();STORE.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO)))


class Parked(Exception):
    pass


def worker(i):
    caps,m,js,spec=setup('worker',i);root=folder(i);root.mkdir();scratch=root/'scratch';scratch.mkdir()
    rec=dict(ep=i,frames=[],verified=[],outcome='hard_stop',phase='identity')
    try:
        src,prior=old.hist(caps,m,i);job=js[i];assert job==prior['job']
        expected=next(k for pair in spec['pairs'] for k in ('partial','clean') if pair[k]==i)
        last=prior['frames'][9];path=src/last['scorer'];caps.add(path)
        with np.load(v.CHECK(path,last['scorer_sha256']),allow_pickle=False) as f:terminal=f['edges']
        def snap(w,p,j,serial,dst,role):
            f,side=ac.host.snap(w,p,j,serial,dst,role)
            if serial<8:
                oldf=prior['frames'][serial]
                assert all(f[k]==oldf[k] for k in ('role','serial','tick','R','t','K','stamp','rgbd_seed','hidden','palette'))
                for key in ('file','scorer'):caps.add(src/oldf[key])
                with np.load(v.CHECK(src/oldf['file'],oldf['sha256']),allow_pickle=False) as a,np.load(dst/f['file'],allow_pickle=False) as b:
                    assert all(np.array_equal(a[k],b[k]) for k in a.files)
                with np.load(v.CHECK(src/oldf['scorer'],oldf['scorer_sha256']),allow_pickle=False) as a:
                    assert all(np.array_equal(a[k],side[k]) for k in ('edges','nodes'))
                rec['verified'].append(serial)
            return f,side
        collect=q.p1.bind(ac.collect,host=SimpleNamespace(snap=snap))
        with ac.world(job['guide_band_m'],scratch,rec,q.PORTS[i%4],job['preload_um']) as (w,p,ready):
            jaw,ecm=p.jaw,p.protected_ecm
            def observe(tag):
                with w.truth.purpose('dataset_label'):
                    ed=np.asarray(w.call('tissueConstraints'),dtype=np.int64).reshape(-1,3)
                    ts=w.truth.tissue_stats()
                qpos=w._tool_q(w.cutter)[0].copy()
                tcp=np.array(w.sim.getObjectMatrix(w.by[w.cutter+'_tcp'],-1)).reshape(3,4)
                stream=dict(tick=w.ticks,count=p.closures,q=qpos.tolist(),tcp=tcp.tolist(),damage=p.baseline.score(ed),
                    tissue=ts,view=list(w.target_of(w.view)),command_count=len(w.commands),commands=q.digest(w.commands))
                with (root/(tag+'.npz')).open('xb') as f:np.savez_compressed(f,edges=ed,q=qpos,tcp=tcp)
                stream['sha']=v.sha(root/(tag+'.npz'));rec[tag]=stream
                return ed,qpos,tcp
            def extra(opened):
                jaw(opened)
                if opened or p.closures!=4:return
                assert rec['verified']==list(range(8)) and rec['precontrast_checkpoint']==prior['precontrast_checkpoint']
                rec['phase']='fourth_at_station';pre,q0,t0=observe('before')
                dm=rec['before']['damage'];assert np.array_equal(pre,terminal) and v.inv.classification(9,dm['prefix_rows'],dm['farthest_partial_row_end'])==expected
                rec['phase']='extra_open';p.guard();jaw(True);op,q1,t1=observe('opened')
                assert np.array_equal(op,pre) and np.max(abs(q1-q0))<=1e-6 and np.max(abs(t1-t0))<=1e-6
                cs,d,axis=ac.geometry(w);model=w.args.model;T=model.pose(q1)
                assert abs(T[:,0]@axis)>=np.cos(np.deg2rad(5)) and abs(T[:,2]@axis)<=np.sin(np.deg2rad(5)) and T[:,2]@d>=np.cos(np.deg2rad(15))
                station,lateral=ac.tip_coordinate(cs,T[:,3]);room=ac.live.optical_fsm.sweep_room(model.blade_local(),T[:,3],T[:,2],T[:,0],d,cs[10])
                rec.update(fifth_sweep_room_mm=float(1000*room),fifth_station_mm=float(station),fifth_lateral_mm=float(lateral))
                assert room>=0 and lateral<=1.5 and p.closures==4
                rec['phase']='extra_close';jaw(False);post,q2_,t2=observe('after')
                assert np.max(abs(q2_-q0))<=1e-6 and np.max(abs(t2-t0))<=1e-6 and p.closures==5 and p.closed()
                assert all(rec[tag]['view']==rec['before']['view'] for tag in ('opened','after'))
                delta=w.commands[rec['before']['command_count']:]
                assert [item[1:] for item in delta]==[['setGrip',w.index[w.cutter],.5],['setGrip',w.index[w.cutter],0.]]
                rec['intervention_commands']=delta
                a,b=damage._alive(pre),damage._alive(post);lost=a&~b
                rec.update(expected=expected,extra_lost_edges=damage.KEYS[lost].tolist(),extra_loss_rows=damage.ROW_ENDS[lost].tolist(),
                    converted=bool(expected=='partial' and damage.exact_endpoint(rec['after']['damage'],9)))
                assert not np.any(b&~a) and not np.any(damage.ROW_ENDS[lost]!=9) and (expected!='clean' or not lost.any())
                rec['phase']='return_closed'
            def park(pose):
                ecm(pose)
                if len(rec['frames'])==10:
                    p.guard();assert p.stationary() and p.closures==5
                    for j in (8,9):
                        f=rec['frames'][j]
                        with np.load(v.CHECK(root/f['scorer'],f['scorer_sha256']),allow_pickle=False) as g,np.load(root/'after.npz',allow_pickle=False) as post:
                            assert np.array_equal(g['edges'],post['edges'])
                    raise Parked()
            p.jaw=extra;p.protected_ecm=park
            try:collect(w,p,ready,job,root,rec)
            except Parked:pass
            else:raise RuntimeError('missing verified park')
        assert rec['strict'] and rec['unauthorized']==0 and rec['sim_exited'] and rec['ports_free'] and not rec['cleanup_errors']
        assert rec['closures']==5 and rec['closed'] and not rec['mechanical_veto'] and not rec['final_tissue']['torn'] and not rec['final_tissue']['torn_events']
        assert len(rec['final_rcm'])==4 and all(s['failures']==s['collision_blocks']==0 and s['max_drift_m']<=.0005 for s in rec['final_rcm'])
        rec['outcome']='complete'
    except Exception:rec['error']=traceback.format_exc()
    v.put(root/'receipt.json',rec)
    return rec['outcome']=='complete'


def run():
    setup('run');assert q.p1.process_check()['ok'];v.put(START,dict(protocol=v.sha(PROTO)))
    rows=[];err=None
    try:
        with ThreadPoolExecutor(4) as pool:
            for k in range(0,len(EP),4):
                assert shutil.disk_usage(STORE).free>4*1024**3
                wave=EP[k:k+4]
                codes=list(pool.map(lambda i:subprocess.call([sys.executable,'-B',str(SELF),'worker',str(i)]),wave))
                for i,code in zip(wave,codes,strict=True):
                    p=folder(i)/'receipt.json'
                    rows.append(dict(ep=i,code=code,receipt=v.sha(p) if p.exists() else None))
                print('mechanics',wave,codes,flush=True)
                if any(codes):break
    except Exception:err=traceback.format_exc()
    v.put(CAP,dict(rows=rows,error=err,cleanup=q.p1.process_check(),unstarted=EP[len(rows):],protocol=v.sha(PROTO),start=v.sha(START)))


def score():
    caps,_,_,s=setup('score');cap=v.read(CAP);assert cap['protocol']==v.sha(PROTO) and cap['start']==v.sha(START)
    rows=[];files=[*SRC,PROTO,REG,START,CAP];ok=True
    for b in cap['rows']:
        i=b['ep'];path=folder(i)/'receipt.json'
        if not b['receipt']:rows.append(dict(ep=i,outcome='missing'));ok=False;continue
        rec=v.read(v.CHECK(path,b['receipt']));tr=dict(ep=i,band=next(p['band'] for p in s['pairs'] if i in (p['partial'],p['clean'])),
            outcome=rec['outcome'],closures=rec.get('closures'),phase=rec['phase'],error=rec.get('error'),receipt=b['receipt'])
        if not b['code'] and rec['outcome']=='complete':
            edges=[]
            for n in ('before','opened','after'):
                f=folder(i)/(n+'.npz');caps.add(f)
                with np.load(v.CHECK(f,rec[n]['sha']),allow_pickle=False) as a:edges.append(a['edges'])
            assert np.array_equal(edges[0],edges[1]);lost=damage._alive(edges[0])&~damage._alive(edges[2])
            assert damage.KEYS[lost].tolist()==rec['extra_lost_edges'] and np.all(damage.ROW_ENDS[lost]==9)
            tr.update(initial=rec['expected'],converted=rec['converted'],lost=int(lost.sum()),final_prefix=rec['after']['damage']['prefix_rows'])
        else:ok=False
        rows.append(tr)
    clean=q.p1.process_check()
    ok=bool(ok and len(rows)==16 and not cap['error'] and cap['cleanup']['ok'] and clean['ok'])
    eligible=ok and sum(r.get('converted',False) for r in rows)==8 and all(not r['lost'] for r in rows if r['initial']=='clean')
    status='RECLOSE_MECHANICS_HARD_STOP' if not ok else 'RECLOSE_MECHANICS_CANDIDATE' if eligible else 'RECLOSE_NOT_RELIABLE'
    v.put(DEC,dict(status=status,complete=ok,rows=rows,unstarted=cap['unstarted'],cleanup=clean,protocol=v.sha(PROTO),online_actions=0))
    v.put(MAN,dict(status=status,parent=v.qb.Q1,files={v.KEY(f):v.sha(f) for f in [*files,DEC]}))
    print(status,[(r['ep'],r.get('converted'),r.get('lost')) for r in rows],v.sha(MAN))


if __name__=='__main__':
    if sys.argv[1]=='worker':sys.exit(0 if worker(int(sys.argv[2])) else 1)
    {'plan':plan,'run':run,'score':score}[sys.argv[1]]()
