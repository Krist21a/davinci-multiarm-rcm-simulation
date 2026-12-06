"""Write-once Q1 mechanical-family development acquisition; no learned actions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np

import s2o1_boundary_v1_3 as p1
import s2o1_probe_v1_3 as probes
import s2q1_collect_v1 as acquisition
from seam_damage_v2 import DamageBaseline, within_envelope


ROOT,EXT=p1.old.ROOT,p1.old.base.EXT
NAME='s2q1_mechanical_pilot_v1'
OUT=p1.OUT.with_name(NAME)
STORE=p1.STORE.with_name(NAME)
PROTO=p1.PROTO.with_name(NAME+'.json')
PARENT='437afe04fff5b1246cbf512295ea39892a69be202eb5fe10929347e33a5b555b'
Q0=OUT.with_name('s2q0_depth_audit_v1')
HEAD='44002ee7613ca9457b58845ec1dfd42b8b15326a'
CHECK,KEY=p1.old.base.checked,p1.old.base.key
read,put,sha=p1.read,p1.put,p1.sha
SELF=Path(__file__).resolve()
PORTS=p1.PORTS
BANDS=p1.old.BANDS
ROWS=p1.old.ROWS
SPLITS=('train','evaluation','train','calibration','train','evaluation')
BASE=4110000
OWN=(SELF,Path(acquisition.__file__))
MECHANICS='mechanics.npz'


def jobs():
    result=[]
    for t in range(96):
        g=(37*t+54)%96
        i,j=divmod(g,8);role=(i+j)%6
        row=(5 if i<6 else 7) if role==4 else 9
        for side in range(2):
            for b,band in enumerate(BANDS):
                n=len(result);phases=[75]*4
                phases[ROWS.index(row)]=(50,75)[(side+b+g)%2]
                result.append(dict(index=n,family=g,split=SPLITS[role],guide_band_m=band,
                    preload_um=[165+3*i,166+4*j],contrast_row=row,phases_um=phases,targets=list(ROWS),
                    seed=BASE+n,appearance_seed=BASE+1000+g,rgbd_seed_base=512*(BASE+2000+4*g+b),sigma_m=.0005))
    return result


def assert_matrix(js):
    assert len(js)==len({j['seed'] for j in js})==768
    assert Counter((j['split'],j['contrast_row']) for j in js[::8])=={
        ('train',5):8,('train',7):8,('train',9):32,('calibration',9):16,('evaluation',9):32}
    assert len({tuple(j['preload_um']) for j in js})==len({j['family'] for j in js})==96
    assert len({j['appearance_seed'] for j in js})==96 and len({j['rgbd_seed_base'] for j in js})==384
    assert set(j['seed'] for j in js).isdisjoint(j['appearance_seed'] for j in js)
    for n in range(0,len(js),8):
        group=js[n:n+8]
        assert all(all(j[k]==group[0][k] for k in ('family','split','preload_um','contrast_row','appearance_seed')) for j in group)
        for a,b in zip(group[:4],group[4:],strict=True):
            r=ROWS.index(a['contrast_row'])
            assert a['rgbd_seed_base']==b['rgbd_seed_base'] and a['guide_band_m']==b['guide_band_m']==BANDS[a['index']%4]
            assert {a['phases_um'][r],b['phases_um'][r]}=={50,75}
            assert all(a['phases_um'][k]==b['phases_um'][k]==75 for k in range(4) if k!=r)
    assert all(v in range(165,201) for j in js for v in j['preload_um'])


def registry(js):
    # Search released protocol metadata only, never visit a holdout dataset to resolve a seed.
    nums=set();ranges=[];paths={}
    def walk(obj):
        if isinstance(obj,dict):
            if type(obj.get('seed_base')) is int and type(obj.get('n')) is int:
                ranges.append((obj['seed_base'],obj['seed_base']+obj['n']))
            for k,v in obj.items():
                if 'seed' in k.lower():
                    for x in v if isinstance(v,list) else [v]:
                        if type(x) is int or isinstance(x,str) and x.isdecimal():nums.add(int(x))
                    if k in ('rgbd_seed_base','fk_seed_base') and type(v) is int:ranges.append((v,v+512))
                walk(v)
        elif isinstance(obj,list):
            for v in obj:walk(v)
    for folder,ds,names in os.walk(ROOT/'config'):
        excluded=lambda s:any(t in s.lower() for t in ('holdout','confirm'))
        ds[:]=[v for v in ds if not excluded(v)]
        for n in sorted(names):
            path=Path(folder)/n
            if path.suffix!='.json' or path==PROTO or excluded(n):continue
            paths[KEY(path)]=sha(path);walk(json.loads(path.read_bytes()))
    for a,b in [(252000,256010),(4100000,4103100)]:ranges.append((a,b))
    for prefix,split,count in [('learned_perception_v1','dev',3000),*[
            ('markerless_stage1_v1',s,n) for s,n in (('D_train',320),('D_cal',40),('D_val',40))]]:
        for i in range(count):
            nums.add(int.from_bytes(hashlib.sha256(f'{prefix}/{split}/{i}'.encode()).digest()[:8],'big'))
    selected=set(range(BASE,BASE+10000))
    selected.update(j['rgbd_seed_base']+k for j in js for k in range(10))
    assert selected.isdisjoint(nums) and all(not any(a<=v<b for v in selected) for a,b in ranges)
    return dict(public_configs=paths,historical_numeric_values=len(nums),historical_intervals=len(ranges),
        overlaps=0,scope='Numeric seed fields and decimal strings, registered base/count and frame blocks, public development hash namespaces and prior S2-C/P1 blocks; no holdout paths, episode reads or seed resolution.')


def sources():
    # Freeze the locally available historical build inputs, not just Git-tracked paths.
    h=dict(read(p1.old.PROTO)['sources'])
    h.update(p1.inherited())
    for p in (*p1.OWN,Path(probes.__file__),*OWN):h[KEY(p)]=sha(p)
    return h


def boundary(mode,index=None):
    assert __debug__ and sys.flags.dont_write_bytecode and mode in ('plan','capture','worker','seal')
    earlier=p1.bind(p1.prior.boundary,OUT=OUT,STORE=STORE,PROTO=PROTO,jobs=jobs)
    # Seal can write only two new deliverables. Reuse the historical exclusive-write allowlist
    # for all other modes, and additionally deny manager access to private episode/edge files.
    if mode!='seal':earlier(mode,index)
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir','os.rename','os.remove','os.link','os.symlink',
                         'os.mkdir','os.rmdir','os.truncate','os.chmod'):return
        for raw in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(raw,(os.PathLike,str,bytes)):continue
            path=Path(os.path.abspath(os.fsdecode(raw)))
            if any(x in path.as_posix().lower() for x in ('h1_holdout','holdout_h1','confirm_h2','h2_confirm')):
                raise PermissionError('locked split')
            if not (path.is_relative_to(ROOT) or path.is_relative_to(EXT)):continue
            if path.is_relative_to(STORE) and path!=STORE:
                parts=path.relative_to(STORE).parts
                if mode in ('capture','seal') and (path.name=='episode.json' or 'scorer' in parts or 'scratch' in parts):
                    raise PermissionError('manager cannot read episode labels/geometry')
                if mode=='worker' and parts[0]!=f'ep{index:03d}':raise PermissionError('other episode')
            if mode=='seal':
                if event in ('os.listdir','os.scandir'):continue
                if event=='open':
                    if not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):continue
                    if args[2]&os.O_EXCL and path in (OUT/'decision.json',OUT/'delivery_manifest.json'):continue
                raise PermissionError('seal is write-once')
    sys.addaudithook(guard)


def plan():
    boundary('plan')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==HEAD
    assert not any(p.exists() for p in (OUT,STORE,PROTO)) and p1.process_check()['ok']
    assert shutil.disk_usage(EXT).free>90*1024**3 and all(b'\r' not in p.read_bytes() for p in OWN)
    m=read(CHECK(Q0/'delivery_manifest.json',PARENT))
    for k,v in m['files'].items():CHECK(ROOT/k,v)
    p1.verified();js=jobs();assert_matrix(js);h=sources()
    for k,v in h.items():CHECK(ROOT/k,v)
    seeds=registry(js)
    OUT.mkdir();STORE.mkdir()
    put(PROTO,dict(stage='Q1 old-sheet paired mechanical pilot, acquisition only',head=HEAD,parent=PARENT,
        sources=h,seed_audit=seeds,jobs=js,ports=PORTS,ws_ports=[p+20 for p in PORTS],
        matrix='12 PSM1 preloads 165:3:198 um x 8 PSM3 preloads 166:4:194 um. Both preloads inside the previous 0.20 mm per-arm bound; neither the guide nor any safety threshold changes. Permutation g=(37*t+54)%96; balanced by (i+j)%6. Task remains the non-anatomical sheet. No optional camera offset, extra closure, or coupon branch in this matrix.',
        contrast='Four successive 3/5/7/9 closures. Within each matched family+band vary exactly one phase +50/+75 um, others +75. Training has 8/8/32 families contrasting row 5/7/9; calibration 16 and evaluation 32 all contrast row 9. Same appearance and noisy stream on the two sides. 768 unique episode IDs, no retries, no resampling.',
        isolation='Each new process, scene, scratch and sensor/scorer sidecar is episode-scoped. Physical verifier is privileged; verify packet hashes and recompute edge labels inside worker. Only class-free loaded-node geometry, a precontrast history digest and camera/FK checks leave its mechanical side for Q1 integrity. Parent cannot open episode.json or scorer/ paths. Evaluation labels/pair classes withheld until fresh Q3 predictions lock. No use of protocol values, seeds, IDs or metadata as optical features.',
        mechanics='Per contrast, compare exact precontrast command and measured histories including all preceding closed shutters, node/edge digests, ticks and executed FK. Enforce K equality and <=1e-7 pose tolerance for both contrast views. Record FK difference; >0.15 mm excludes the pair, does not censor the episode. Across families in each band require max loaded-node displacement >=0.001 mm against every previous family and compare across splits. Not a claim of population independence for a deterministic grid.',
        classes='Actual partial=(r-1,r), clean=(r,r) using independent edge baseline. Never infer labels from phase. At least 2 actual matched pairs per band/contrast in each relevant split; training/calibration audited only after acquisition under separate release; Q3 all eval labels opened only after predictions. Require actual 32 terminal partials and 32 clean controls per eval band for the planned rates; missing counts -> inconclusive. No classification or certification from this acquisition.',
        dispatch='Fixed 192 waves of four. Check all four preloads, guards, closed shutter count, receipt, packet and source hashes, exact common history before contrasting bite. Stop new waves on any veto, hash/history, mechanical distinctness, cleanup/infrastructure failure, or remaining free space below 20 GiB. Preserve in-flight, aborted and unattempted slots. No mid-run label peeking or dispatch tuning. Failed/torn/unsafe is never a completed episode.',
        resources=dict(episodes=768,attempts_per_slot=1,max_closures=4,expected_exposures=7680,
            minimum_start_free_GiB=90,minimum_dispatch_free_GiB=20),holdout_access=False,no_M7=True,online_attempts=0))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),parent=PARENT,head=HEAD))


def verified():
    reg=read(OUT/'registration.json');p=read(CHECK(PROTO,reg['protocol']))
    assert p['head']==reg['head']==HEAD and p['parent']==reg['parent']==PARENT and p['jobs']==jobs()
    for k,v in p['sources'].items():CHECK(ROOT/k,v)
    return p


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')).hexdigest()


def audit_episode(folder,j,e):
    r=j['contrast_row'];serial=2*(ROWS.index(r)+1)
    assert [(v['arm'],v['step'],v['accepted']) for v in e['preload_events']]==[
        (a,n/1e6,True) for a,n in zip(('psm1','psm3'),j['preload_um'],strict=True)]
    stream=[];loaded=None
    for i,f in enumerate(e['frames']):
        assert f['serial']==i and f['file']==f'sensor_{i:03d}.npz' and f['scorer']==f'scorer/edges_{i:03d}.npz'
        assert f['role']==(['work_ref','review_ref'] if i<2 else ['work','review'])[i%2]
        CHECK(folder/f['file'],f['sha256'])
        with np.load(CHECK(folder/f['scorer'],f['scorer_sha256']),allow_pickle=False) as z:nodes,edges=z['nodes'],z['edges']
        assert nodes.shape==(14,24,3) and np.isfinite(nodes).all()
        if i==0:baseline=DamageBaseline(edges)
        dm=baseline.score(edges)
        assert within_envelope(dm,9) and (f['prefix'],f['farthest_partial'])==(dm['prefix_rows'],dm['farthest_partial_row_end'])
        assert f['target']==(0 if i<2 else ROWS[i//2-1]) and f['closures']==i//2
        if i<2:assert f['prefix']==f['farthest_partial']==0
        else:
            ex=f['executed'];assert all(np.isfinite(v) for v in ex.values())
            assert ex['planned_tip_station_mm']==f['target']-1+j['phases_um'][i//2-1]/1000.
        if i==1:loaded=nodes
        if i%2==0:work=edges
        else:assert np.array_equal(work,edges) and e['frames'][i-1]['executed']==f['executed']
        if i<serial:stream.append([probes.node_hash(nodes),probes.edge_hash(edges),f['tick'],f['executed']])
    cp=e['precontrast_checkpoint'];assert cp['commands']>0 and cp['tick']>=e['frames'][serial-1]['tick']
    views=e['frames'][serial:serial+2]
    with (folder/MECHANICS).open('xb') as fp:
        np.savez_compressed(fp,loaded=loaded,history=digest([stream,cp]),fk=views[0]['executed']['fk_tip_station_mm'],
            K=[v['K'] for v in views],R=[v['R'] for v in views],t=[v['t'] for v in views])


def inspect_wave(rows,book):
    for r in rows:
        n=r['index'];folder=STORE/f'ep{n:03d}'
        with np.load(CHECK(folder/MECHANICS,r['mechanics']),allow_pickle=False) as z:data={k:z[k] for k in z.files}
        if n%8<4:
            value=data['loaded']
            for other in book['previous'][n%4]:
                dist=float(1000*np.max(np.linalg.norm(value-other,axis=-1)))
                book['min_mm']=min(book['min_mm'],dist)
                if dist<.001:raise ValueError('loaded physical separation below registered floor at episode '+str(n))
            book['previous'][n%4].append(value);book['current'][n%4]=data
        else:
            a=book['current'][n%4]
            if not (np.array_equal(a['loaded'],data['loaded']) and str(a['history'])==str(data['history'])
                    and np.array_equal(a['K'],data['K']) and all(np.allclose(a[k],data[k],rtol=0,atol=1e-7) for k in ('R','t'))):
                raise ValueError('mismatched mechanical history or camera at episode '+str(n))
            book['pairs']+=1
            book['fk_outside']+=int(abs(float(a['fk'])-float(data['fk']))>.15)


def capture():
    boundary('capture');verified();js=jobs();ready=p1.process_check()
    assert ready['ok'] and not any(STORE.iterdir())
    put(OUT/'scan_started.json',dict(protocol=sha(PROTO),process_check=ready))
    book=dict(previous=[[] for _ in BANDS],current={},min_mm=float('inf'),pairs=0,fk_outside=0)
    rows=[];failure=None
    def launch(i):
        try:return subprocess.run([sys.executable,'-B',str(SELF),'worker',str(i)],check=False).returncode
        except OSError:return -1
    try:
        with ThreadPoolExecutor(4) as pool:
            for j in range(0,len(js),4):
                if shutil.disk_usage(EXT).free<20*1024**3:raise RuntimeError('disk headroom')
                codes=list(pool.map(launch,range(j,j+4)))
                for n,code in enumerate(codes,j):
                    path=STORE/f'ep{n:03d}'/'receipt.json'
                    rec=read(path) if path.is_file() else dict(index=n,frames=0,outcome='missing_receipt')
                    rows.append(dict(rec,returncode=code,receipt_sha=sha(path) if path.is_file() else None))
                if any(q['outcome']!='complete' or q['returncode']!=0 for q in rows[-4:]):raise RuntimeError('worker hard stop')
                inspect_wave(rows[-4:],book);print('complete',len(rows),'of',len(js),flush=True)
    except Exception:failure=traceback.format_exc()
    proc=p1.process_check()
    put(OUT/'scan_receipt.json',dict(protocol=sha(PROTO),attempts=rows,unattempted=len(js)-len(rows),
        complete=sum(r['outcome']=='complete' and r['returncode']==0 for r in rows),process_check=proc,failure=failure,
        checked_histories=book['pairs'],fk_outside=book['fk_outside'],
        min_loaded_separation_mm=book['min_mm'] if np.isfinite(book['min_mm']) else None))
    return not failure and len(rows)==768 and proc['ok']


def seal():
    boundary('seal');verified();s=read(OUT/'scan_receipt.json');proc=p1.process_check()
    assert s['protocol']==sha(PROTO) and s['unattempted']==768-len(s['attempts'])
    receipts={};exposures=0;bad=[];integrity=[]
    for i,r in enumerate(s['attempts']):
        folder=STORE/f'ep{i:03d}'
        if not r.get('receipt_sha'):
            bad.append(i);continue
        try:
            rec=read(CHECK(folder/'receipt.json',r['receipt_sha']))
            assert rec['index']==i and all(r[k]==v for k,v in rec.items())
            fs=read(CHECK(folder/'sensors.json',rec['sensors']));hs=read(CHECK(folder/'packet_hashes.json',rec['packets']))
            assert len(fs)==rec['frames']==len(hs)
            for j,(f,h) in enumerate(zip(fs,hs,strict=True)):
                assert f['serial']==h['serial']==j and f['file']==h['file']==f'sensor_{j:03d}.npz' and f['sha256']==h['sha256']
                # Scorer files already independently verified by the privileged worker.
                CHECK(folder/f['file'],h['sha256'])
            if rec['outcome']=='complete':CHECK(folder/MECHANICS,rec['mechanics'])
            receipts[str(i)]=r['receipt_sha'];exposures+=len(fs)
        except Exception:integrity.append(dict(index=i,error=traceback.format_exc()))
        if r['returncode'] or r['outcome']!='complete':bad.append(i)
    ok=s['complete']==768 and s['checked_histories']==384 and not (integrity or bad or s['failure']) and proc['ok'] and s['process_check']['ok']
    status='Q1_ACQUIRED_LABELS_UNOPENED' if ok else 'Q1_HARD_STOP'
    put(OUT/'decision.json',dict(status=status,protocol=sha(PROTO),scheduled=768,attempted=len(s['attempts']),
        complete=s['complete'],unattempted=s['unattempted'],verified_exposures=exposures,bad_slots=bad,
        failures=integrity,dispatch_error=s['failure'],verified_same_histories=s['checked_histories'],
        min_loaded_separation_mm=s['min_loaded_separation_mm'],fk_outside_015_mm=s['fk_outside'],
        check_labels_released=False,classification_gate_evaluated=False,independent_qualification=False,
        cleanup=proc,no_M7=True,holdout_access=False,formal_online_attempts=0))
    files=[*OWN,PROTO,*[OUT/n for n in ('registration.json','scan_started.json','scan_receipt.json','decision.json')]]
    put(OUT/'delivery_manifest.json',dict(status=status,parent=PARENT,files={KEY(p):sha(p) for p in files},
        endpoint='Each episode receipt binds sensor/scorer packet hashes, original episode record, sensor index and mechanics receipt.',
        episode_receipts=receipts,holdout_access=False,no_M7=True))
    print(status,sha(OUT/'delivery_manifest.json'),flush=True)
    return ok


if __name__=='__main__':
    act=sys.argv[1]
    if act=='plan':plan()
    elif act=='worker':raise SystemExit(0 if acquisition.worker(int(sys.argv[2]),sys.modules[__name__]) else 1)
    elif act=='capture':raise SystemExit(0 if capture() else 1)
    elif act=='seal':raise SystemExit(0 if seal() else 1)
    else:raise ValueError(act)
