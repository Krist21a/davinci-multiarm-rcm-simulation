"""Lock native first-shot support and work observations, then check them against independent mechanics."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_triplet_read as trial
from phase4_triplet_read import ROOT,read,sha,emit,require,host,frozen,fsm,old,archive,gauge,optics
import phase4_optical_reach_replay as reach
import phase4_entry_offset as grip
import run_phase4_native_support as pilot
import phase4_native_reference as native

RAW = pilot.OUT
OUT = RAW/'analysis'
SLOTS = pilot.SLOTS
ORDER = native.ORDER
KEYS = [f'{i:03d}_work' for i in range(6)]


def registration():
    require(read(RAW/'registration.json')==pilot.registration() and list(ORDER)==pilot.PLAN
            and read(RAW/'outcomes.json')=={s:'completed' for s in SLOTS},'changed acquisition')
    reach.constants()
    archive.constants()
    files = (Path(__file__),pilot.SPEC,Path(pilot.__file__),Path(native.__file__),Path(frozen.__file__),
             Path(host.__file__),Path(fsm.__file__),Path(grip.__file__),Path(old.legacy.__file__),
             Path(gauge.__file__),Path(gauge.work.__file__),Path(gauge.sensor.__file__),
             Path(archive.__file__),Path(archive.damage.__file__),Path(optics.__file__),Path(reach.__file__),
             Path(reach.projection.__file__),reach.CAL,reach.DESIGN,reach.ARMS/'roles.json',
             reach.ARMS/'420179.json',reach.ARMS/'rcm_config.json',
             *(ROOT/'scripts/learn'/('s2c_online_perception_'+v+'.py') for v in ('v1','v2','v3_3','v3_4','v3_6')))
    entries = {}
    for name in SLOTS:
        folder = RAW/name
        log = read(folder/'run.json')
        require(list(log['stops'])==list(ORDER) and list(log['captures'])==KEYS
                and [r['native'] for r in log['stops'].values()]==[KEYS[i] for i in (0,2,3,5)]
                and [r['detail'] for r in log['stops'].values() if 'detail' in r]==[KEYS[1],KEYS[4]],
                'unexpected shutter order')
        entries[name] = dict(run=sha(folder/'run.json'),result=sha(folder/'result.json'),
                             stops=log['stops'],frames=log['captures'])
    return dict(protocol=read(pilot.SPEC),inputs=entries,batch=sha(RAW/'registration.json'),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                interpretation='Loaded ready and entrance are references compared with themselves. '
                'Only the non-reference HOLD checks maintained support. If the chronological reader '
                'stops before WORK, inspect WORK once in a separate process. Use the original 36 degree '
                'gauge at the closed entrance only. Timing excludes rendering, startup and archived I/O. '
                'An independently inspected WORK is never credited as a continued chain.')


def arrays(folder,key,meta):
    file = folder/(key+'.npz')
    require(sha(file)==meta['sha256'],'changed pixels')
    return tuple(np.ascontiguousarray(a) for a in old.legacy.sensor(file))


@contextmanager
def worker(isolated=False):
    pipe = frozen.Pipe(0)
    try:
        pipe.start()
        yield native.Reader(pipe,work_only=isolated)
    finally:
        pipe.close()


def predict(folder,inputs,reader):
    records = {}
    def one(tag,session):
        stop = inputs['stops'][tag]
        key = stop['native']
        meta = inputs['frames'][key]
        require(stop['stamp']==meta['stamp'],'non-current shutter')
        result = session.observe(tag,round(meta['stamp']/.05),meta,arrays(folder,key,meta))
        return dict(result,key=key)
    with worker() as session:
        for tag in ORDER:
            records[tag] = one(tag,session)
            if session.stopped:
                break
    isolated = None
    if native.WORK not in records:
        with worker(True) as independent:
            isolated = one(native.WORK,independent)
    reader.reset()
    key = inputs['stops'][native.WORK]['detail']
    meta = inputs['frames'][key]
    data = host.packet.packet('work',arrays(folder,key,meta))
    start = perf_counter_ns()
    digest = optics.fingerprint(data)
    call = reader.read(data)
    try:
        result = gauge.Gauge().observe(meta['stamp'],digest,call)
        ok = result is not None and result.mm==0.
    except (ValueError,KeyError,TypeError,ArithmeticError):
        ok = False
    elapsed = (perf_counter_ns()-start)*1.e-6
    return dict(chain=records,isolated=isolated,
                gauge=dict(call=call,ms=elapsed,valid=ok and elapsed<=200.,digest=digest,key=key))


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    files = {}
    with gauge.channel(*archive.constants(),False) as camera:
        for name in SLOTS:
            path = OUT/(name+'.json')
            emit(path,predict(RAW/name,start['inputs'][name],camera))
            files[path.name] = sha(path)
            print('sealed',name,flush=True)
    require(start==registration(),'modified inputs')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(pin==sha(OUT/'lock.json') and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==registration() and list(lock['files'])==[s+'.json' for s in SLOTS]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed evidence')


def mechanics(folder):
    log = read(folder/'run.json')
    r = read(folder/'result.json')
    previous = pilot.previous.PRIOR/folder.name
    prior = read(previous/'result.json')
    require(r['outcome']=='completed' and r['passed'] and r['dedicated']['exited']
            and r['dedicated']['ports_free'] and r['run_sha256']==sha(folder/'run.json')
            and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
            and r['batch_sha256']==sha(RAW/'registration.json') and log['closures']==0 and not log['authorized']
            and log['ready'] and log['closed'] and read(folder/'uncut.json')==read(folder/'final.json')
            and r['plain']==prior['plain'] and r['plain']['axis_spheres']==0
            and r['plain']['removed']==['psm2_TipMarker'] and r['moves'][0]==prior['moves'][0]
            and r['preload_sha256']==prior['preload_sha256'] and len(r['moves'])==2
            and all(m['accepted'] and m['closed'] for m in r['moves']),'changed fixture')
    require(sha(previous/'support.npz')==prior['support_sha256'],'changed mechanical control')
    with np.load(folder/'support.npz',allow_pickle=False) as z,np.load(previous/'support.npz',allow_pickle=False) as y:
        frame = reach.projection.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
        count = log['stops']['loaded_entrance']['steps']
        require(count>128 and len(nodes)==len(tcp)
                and pilot.pairs.joint.digest(nodes,tcp,*frame[:2],128)==r['preload_sha256']
                and all(np.array_equal(z[k][:count],y[k][:count]) for k in ('nodes','tcp')),
                'changed mechanical history')
    stats = grip.verify_support(r,nodes,frame)
    sides = {}
    for tag,stop in log['stops'].items():
        require(stop['stamp']==r['checkpoints'][tag]['t'] and not r['checkpoints'][tag]['closures'],
                'missing guarded checkpoint')
        for lens in ('native','detail'):
            if lens not in stop:
                continue
            key = stop[lens]
            meta = log['captures'][key]
            jaw,_,_,side = old.legacy.labels(folder,log,key,meta['sha256'])
            archive.damage.DamageBaseline(side['edges'])
            require(jaw=='closed' and meta['stamp']==stop['stamp'] and all(meta[k]==log['captures'][KEYS[0]][k]
                    for k in ('cam_R','cam_t')),'wrong stop')
            if tag in sides:
                require(all(np.array_equal(side[k],sides[tag][k]) for k in side),'nonstationary shutters')
            sides[tag] = side
    return frame,stats,sides


def staging(row,side,frame):
    if not row.get('staging'):
        return dict(ok=False,ik=False,reason='no staging')
    decoded = fsm.valid_staging(row['staging'])
    d = decoded['direction']
    error = (decoded['row0']-side['nodes'][0,11:13].mean(0))*1.e3
    angle = float(np.rad2deg(np.arccos(np.clip(frame[1]@d,-1.,1.))))
    result = dict(ok=False,ik=False,mm=float(np.linalg.norm(error)),deg=angle,
                  lateral_mm=float(np.linalg.norm(np.cross(error,frame[1]))))
    model,limits,_ = reach.constants()
    try:
        candidate = frozen.solve_inplane(model.pose,side['q'],limits,decoded['row0'],d,
                                         decoded['opening'],staging=True)
        if not np.allclose(candidate['q'],side['q'],rtol=0,atol=1.e-6):
            result.update(ik=True,elevation_deg=candidate['elevation_deg'],reserve_deg=candidate['reserve_deg'],
                          ok=result['mm']<=.40 and angle<=5.)
    except (frozen.Stop,ValueError) as exc:
        result.update(reason=str(exc))
    return result


def verify_reply(folder,tag,item,inputs):
    key = item['key']
    meta = inputs['frames'][key]
    row = item['row']
    require(inputs['stops'][tag]['native']==key and abs(row['tick']*.05-meta['stamp'])<1.e-7
            and row['state']==('WORK' if tag==native.WORK else 'HOLD') and row['tag']==tag
            and row['reference'] is (tag!='support') and row['digest']==optics.fingerprint(arrays(folder,key,meta)),
            'changed response')
    try:
        native.admissible(tag,row)
        issue = None
    except (fsm.Stop,KeyError,TypeError,ValueError,ArithmeticError) as exc:
        issue = str(exc)
    require(issue==item['issue'] and item['accepted'] is (issue is None)
            and item['commit'] is (issue is None and tag!='support'),'wrong reference disposition')
    return dict(action=row['action'],accepted=item['accepted'],ms=row['ready_to_reply_ms'],
                error=row.get('e_out_mm'),mad=row.get('MAD_out_mm'),reason=row.get('reason'),issue=item['issue'],
                tool=bool(row.get('tool')),chart=bool(row.get('chart')),view=bool(row.get('view')),
                pose_reason=row.get('pose_reason'))


def audit(name,inputs):
    folder = RAW/name
    frame,support,sides = mechanics(folder)
    output = read(OUT/(name+'.json'))
    chain = output['chain']
    require(list(chain)==list(ORDER[:len(chain)]) and all(v['accepted'] for v in list(chain.values())[:-1])
            and (len(chain)==4 or not list(chain.values())[-1]['accepted'])
            and (native.WORK not in chain)==(output['isolated'] is not None),'unrecorded refusal')
    results = {k:verify_reply(folder,k,v,inputs) for k,v in chain.items()}
    work = results.get(native.WORK)
    if not work:
        work = verify_reply(folder,native.WORK,output['isolated'],inputs)
    g = output['gauge']
    key = inputs['stops'][native.WORK]['detail']
    meta = inputs['frames'][key]
    require(key==g['key'] and g['digest']==optics.fingerprint(arrays(folder,key,meta))
            and 0<=g['call']['ms']<=g['ms'],'wrong detail exposure')
    try:
        measurement = gauge.Gauge().observe(meta['stamp'],g['digest'],g['call'])
        valid = measurement is not None and measurement.mm==0. and g['ms']<=200.
    except (ValueError,KeyError,TypeError,ArithmeticError):
        valid = False
    require(valid==g['valid'],'altered detail status')
    solved = staging(chain[ORDER[0]]['row'],sides[ORDER[0]],frame)
    success = (len(chain)==4 and all(r['accepted'] for r in results.values()) and solved['ok'] and valid)
    return dict(support=support,staging=solved,chain=results,isolated=output['isolated'] is not None,
                work=work,detail_valid=valid,detail_ms=g['ms'],passed=success)


def summarize(grades):
    require(list(grades)==SLOTS,'wrong slot population')
    runs = list(grades.values())
    return dict(slots=len(runs),steps=sum(x['support']['steps'] for x in runs),
                accepted={k:sum(x['chain'].get(k,{}).get('accepted',False) for x in runs) for k in ORDER},
                reached={k:sum(k in x['chain'] for x in runs) for k in ORDER},
                valid_ik=sum(x['staging']['ik'] for x in runs),accurate=sum(x['staging']['ok'] for x in runs),
                work_including_isolated=sum(x['work']['accepted'] for x in runs),
                detail=sum(x['detail_valid'] for x in runs),passed=all(x['passed'] for x in runs),
                max_ms=max(max(x['detail_ms'],x['work']['ms'],*(v['ms'] for v in x['chain'].values())) for x in runs),
                new_families=0,authority=False,online=False)


def score(pin):
    verify(pin)
    start = read(OUT/'start.json')
    grades = {name:audit(name,start['inputs'][name]) for name in SLOTS}
    result = summarize(grades)
    verify(pin)
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock')
    args = p.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
