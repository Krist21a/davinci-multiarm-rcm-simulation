"""Replay all optical visits in order before comparing the measured bank against the physical prefix."""
from pathlib import Path
from time import perf_counter_ns
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_bank_review as live
import phase4_bank_frontier_replay as study
from phase4_bank_frontier_replay import exp,ROOT,HOME,DATA,read,sha,emit,check,SLOTS,audit,lock
from phase4_chain_replay import paired,aligned,chain,narrow,control

ID = 'phase4_bank_series_v1'
OUT = DATA/ID
BASE = HOME/study.ID
PIN = '728ca19df0924588860254bae4a260ffad3886c379095d952c85ca6a5cd7b53d'


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report==dict(study.summarize(read(BASE/'scores.json')),
          scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')) and report['selected']=='mouth_middle'
          and read(BASE/'start.json')==study.registration(),'different optical comparison')
    files = [Path(__file__),live.WORKER,Path(live.__file__),Path(live.channel.__file__),
             Path(study.__file__),Path(paired.__file__),Path(aligned.__file__),Path(chain.__file__)]
    return dict(id=ID,prior=PIN,slots=SLOTS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Replay all four chronological V4 histories with fresh early readers and the observed '
                       'bank on a single native wide exposure when both stationary work readings are between '
                       '6 and 8 mm. Use the same inference pass, unchanged aperture, narrow and partial guards. '
                       'Preserve the original category and retain both readings. Require exact earlier readings, '
                       'matching narrow results, verified previous reservations, agreement of the projected '
                       'wide read with the sealed independent projection, a genuine below-target reading on '
                       'each earlier pair and all four final reviews at 7. No simulated commands or qualification.')


def pixels(exp,folder,files,pipe,observer):
    data = read(folder/'run.json')
    paired.bind.reset(pipe,observer)
    views = {}
    for i,key in enumerate(chain.VISITS):
        if key not in data:
            break
        entry = data[key]
        tag,index = ('arrival',1) if not i else ('park',i)
        wide,detail = [exp.sensor.load(folder,tag,index,k,entry['frames'],files) for k in exp.KINDS]
        native = i>=2 and live.use(entry['work'])
        mapped = (wide[:2] if native else aligned.replay_pixels(*wide[:2]) if i else
                  (paired.bind.response.mapped(wide[0]),wide[1]))
        R,t = exp.sensor.validate_camera(entry)
        token = (i,5+8*i if i else 4)
        fn = aligned.POST if i and not native else paired.host.wide_read
        row = fn(pipe,mapped,token,not i,dict(R=R,t=t))
        started = perf_counter_ns()
        call = observer.read(detail)
        call['ready_ms'] = (perf_counter_ns()-started)*1.e-6
        if not i:
            commit = entry['committed']
            check(pipe.request(dict(commit=commit,tick=4,state='READ'))==dict(committed=commit),
                  'different initial commitment')
            check(commit or 'second' not in data,'continued after refused intact reference')
        views[key] = dict(wide=row,wide_hash=paired.host.optics.fingerprint(mapped),
                          narrow=call,narrow_hash=paired.host.optics.fingerprint(detail))
    return views


def verify_inputs():
    return audit.replay.verify(exp,read(study.BASE/'summary.json')['lock'])


def predict():
    plan = registration()
    verify_inputs()
    files = read(exp.OUT/'lock.json')
    models,selection = paired.host.parameters()
    with (patch.object(exp.sensor,'OUT',exp.OUT),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS),
          live.optical(),exp.parent.channel()() as pipe,narrow.channel(models,selection) as camera):
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',plan)
        rows = {n:pixels(exp,exp.OUT/n,files,pipe,camera) for n in SLOTS}
    check(plan==registration(),'changed optical inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==SLOTS and all(list(t)==list(chain.VISITS[:4]) for t in rows.values()),'lost review')
    parent = read(BASE/'scores.json')
    accepted,early,late,times = 0,0,0,[]
    for name,case in rows.items():
        for i,(tag,item) in enumerate(case.items()):
            check(item['same_narrow'] and item['prefix']==(0,3,5,7)[i] and item['reference']==(i==0),
                  'wrong review sequence')
            times.append(item['ms'])
            accepted += int(item['accepted'])
            if i<3:
                check(item['same_wide'],'changed early wide reading')
                early += 1
            else:
                prior = parent[name]
                check(item['original']==prior['raw'] and item['original'][0]=='BELOW_CERT'
                      and item['projected']==prior['modes']['mouth_middle']
                      and item['projected']['status']==item['action']=='BELOW_CERT'
                      and item['mm']==item['projected']['mm'],'different original or projected geometry')
                late += int(item['accepted'] and abs(item['mm']-7.)<=.8)
    return dict(cases=len(rows),early=early,accepted=accepted,late=late,passed=accepted==16 and late==4,
                timely_200_ms=sum(t<=200. for t in times),worst_ms=max(times),authority=False,
                qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed inputs')
    batch,_,second,_ = verify_inputs()
    model,limits,_ = exp.first.reach.constants()
    rows = {}
    for name,case in read(OUT/'predictions.json').items():
        d = read(exp.OUT/name/'run.json')
        veto = paired.host.Veto(*paired.host.parameters())
        records = rows[name] = {}
        for i,(key,fresh) in enumerate(case.items()):
            entry = d[key]
            work = entry['work']
            call = fresh['narrow']
            row = dict(fresh['wide'],post_bite_mm=work.get('post_mm'))
            def core(r):
                return {k:v for k,v in r.items() if not k.endswith('_ms') and k!='post_bite_mm'}
            item = records[key] = dict(same_narrow=call['result']==entry['narrow']['result']
                      and fresh['narrow_hash']==entry['narrow_hash'],prefix=call['result']['prefix'],
                      same_wide=core(row)==core(entry['wide']) and fresh['wide_hash']==entry['wide_hash'],
                      action=row['action'],reference=row['reference'],mm=row['s_hat_mm'],ms=row['ready_to_reply_ms'],
                      accepted=False)
            if i==3:
                info = row.get('frontier',{})
                old = info.get('original',{})
                item.update(original=[old.get('status'),old.get('mm'),old.get('interval')],
                            projected=info.get('projected'))
            try:
                detail = call
                decision = veto.reconcile(row,work,work.get('post_mm'),i,tuple(entry['token']),
                                          fresh['wide_hash'],fresh['narrow_hash'],detail)
                item.update(accepted=decision.prefix==(0,3,5,7)[i],upper=decision.upper)
            except paired.fsm.Stop as exc:
                item.update(refusal=str(exc))
                continue
            if i==0:
                with patch.object(exp.gate,'valid',audit.live.functional):
                    decision = exp.inspect(d['open'],d['observations']['settled'],d['opening']['ticket'],
                                           batch['station'],model,limits,veto)
                check(decision==d['open']['decision'] and veto.phase=='review','unverified opening')
            if i in (1,2):
                cycle = d['follow'] if i==1 else d['cycles']['2']
                keys = control.STAGED if i==1 else chain.tags(i)[2:4]
                images = second[name]['landmarks'] if i==1 else cycle['images']
                previous = d['reserve'] if i==1 else cycle['reserve']
                check(previous==chain.progress.reserve(veto,cycle['proof'],[images[k] for k in keys],
                      [d[k] for k in keys],batch['station'],model),'changed earlier reservation')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
