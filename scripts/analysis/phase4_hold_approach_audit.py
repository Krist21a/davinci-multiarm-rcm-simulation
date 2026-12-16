"""Observe native HOLD against one arrival reference, then score sealed motion and visibility."""
from unittest.mock import patch

import numpy as np

import phase4_hold_visibility_v2 as visibility
from phase4_hold_visibility import channel,color,WORKER,host,require,read,sha,emit,optics,inspect
import phase4_first_stage_audit_v2 as control
import phase4_camera_packet as sensor

LENS = color.Response(color.SETTINGS[0],.30)


def images(exp,name,plan):
    folder = exp.OUT/name
    log = read(folder/'run.json')
    records = log[exp.AUX]
    tags = [tag for tag in log['observations'] if tag in exp.ROLES]
    require(list(records)==tags==list(exp.ROLES[:len(records)]) and tags,'bad stopping order')
    frames = {}
    for tag,meta in records.items():
        row = log['observations'][tag]
        i = exp.ROLES.index(tag)
        path = folder/('hold_'+tag+'.npz')
        require(meta['stamp']==row['stamp'] and row['q']==meta['q'] and row['jaws']==meta['jaws']
                and meta['sensor']==row['shutter']['sensor'] and meta['steps']==row['steps']
                ==plan['passive_hold']['steps'][i] and meta['acquisition_ms']>=0.
                and all(meta[k]==v for k,v in plan['station'].items())
                and sha(path)==meta['sha256'],'wrong or stale exposure')
        with np.load(path,allow_pickle=False) as f:
            require(f.files==['rgb','depth','valid'],'unexpected HOLD input')
            with patch.dict(sensor.VIEWS,{exp.AUX:(1280,960,70)}):
                arrays = sensor.packet(exp.AUX,tuple(f[k] for k in f.files))
        require(optics.fingerprint(arrays)==meta['digest'],'different wide pixels')
        frames[tag] = meta,arrays[:2]
    require(len({m['digest'] for m,_ in frames.values()})==len(frames),'repeated pixels')
    return frames


def pair(frames,tag):
    return [frames[tag]] if tag in ('reference','arrival') else [frames['arrival'],frames[tag]]


def predict(exp,pin):
    plan = control.verify(exp,pin)
    out = exp.OUT/'hold'
    out.mkdir(exist_ok=False)
    emit(out/'start.json',dict(lock=pin,registration=sha(exp.OUT/'registration.json'),slots=exp.SLOTS))
    files = {}
    with patch.object(visibility.first,'packet',visibility.packet),channel(
            color.base.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in exp.SLOTS:
            frames = images(exp,name,plan)
            rows = {tag:visibility.first.observe(ask,pair(frames,tag),LENS) for tag in frames}
            negative = None
            if 'arrival' in frames:
                negative = visibility.first.observe(ask,[frames['arrival']],LENS,True)
            path = out/(name+'.json')
            emit(path,dict(rows=rows,negative=negative))
            files[path.name] = sha(path)
    control.verify(exp,pin)
    emit(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('seal',sha(out/'lock.json'),flush=True)


def one(exp,plan,name):
    frames = images(exp,name,plan)
    data = read(exp.OUT/'hold'/(name+'.json'))
    rows = data['rows']
    require(list(rows)==list(frames),'missing optical evidence')
    result = {}
    chain = True
    stopped = None
    for tag,row in rows.items():
        visibility.check(row,pair(frames,tag),LENS)
        current = row['current']
        if current is not None:
            origin = rows['arrival']
            require(row['ids'][0]==origin['ids'][0] and row['facts']==origin['facts']
                    and row['measurement']==origin['measurement'],'changed reference between views')
        item = inspect(row if current is None else current)
        meta = frames[tag][0]
        exposure = meta['acquisition_ms']
        good = item['good'] and 0.<=row['ms']<=200. and 0.<=exposure<=200.
        counted = False
        if tag!='reference':
            counted = chain and good
            if chain and not good:
                stopped = tag
            chain = counted
        result[tag] = dict(item,ms=row['ms'],acquisition_ms=exposure,sum_ms=exposure+row['ms'],
                           digest=meta['digest'],stamp=meta['stamp'],steps=meta['steps'],
                           staging_available=row.get('staging') is not None,counted=counted)
    negative = data['negative']
    require((negative is None)==('arrival' not in frames),'missing negative')
    if negative is not None:
        visibility.check(negative,[frames['arrival']],LENS,True)
        require(negative['ids']!=rows['arrival']['ids'] and negative['staging'] is None
                and negative['measurement']['action']=='missing' and not negative['facts']['lifted'],
                'invalid absent depth control')
    return dict(rows=result,first_break=stopped,complete=chain and len(result)==len(exp.ROLES),
                control_ms=None if negative is None else negative['ms'])


def summarize(exp,records,mechanics):
    require(list(records)==exp.SLOTS and len(exp.SLOTS)==4,'missing history')
    for rec in records.values():
        pairs = rec['rows']
        require(list(pairs)==list(exp.ROLES[:len(pairs)]) and pairs,'bad prefix')
        chain = True
        first_break = None
        for tag,r in pairs.items():
            require(0.<=r['ms'] and 0.<=r['acquisition_ms'] and r['sum_ms']==r['ms']+r['acquisition_ms']
                    and r['good']==(r['action']=='in_band'),'invalid receipt')
            if r['good']:
                require(abs(r['error'])<=.12 and 0.<=r['mad']<=.15 and len(r['rows'])>=3,'bad width')
            if tag!='reference':
                chain = chain and r['good'] and max(r['ms'],r['acquisition_ms'])<=200.
                if not chain and first_break is None:
                    first_break = tag
            require(r['counted']==(tag!='reference' and chain),'credited after refusal')
        require(rec['first_break']==first_break and rec['complete']==(chain and len(pairs)==len(exp.ROLES))
                and (rec['control_ms'] is not None)==('arrival' in pairs),'bad trajectory')
    shots = [r for d in records.values() for r in d['rows'].values()]
    require(len({s['digest'] for s in shots})==len(shots),'duplicate sample')
    controls = [d['control_ms'] for d in records.values() if d['control_ms'] is not None]
    by_stop = {}
    for tag in exp.ROLES:
        group = [d['rows'][tag] for d in records.values() if tag in d['rows']]
        by_stop[tag] = dict(shots=len(group),in_band=sum(r['good'] for r in group),
                            continuing=sum(r['counted'] for r in group),
                            staging=sum(r['staging_available'] for r in group))
    passed = (mechanics['passed'] and len(shots)==32 and len(controls)==4 and min(controls)>=0.
              and max(controls)<=200. and all(d['complete'] for d in records.values())
              and all(max(r['ms'],r['acquisition_ms'])<=200. for r in shots))
    return dict(passed=passed,by_stop=by_stop,shots=len(shots),controls=len(controls),
                arrival=by_stop['arrival']['continuing'],
                followups=sum(by_stop[t]['continuing'] for t in exp.ROLES[2:]),
                isolated=sum(by_stop[t]['in_band'] for t in exp.ROLES[2:]),
                complete=sum(d['complete'] for d in records.values()),motion=mechanics['passed'],
                max_acquisition_ms=max(r['acquisition_ms'] for r in shots),
                max_read_ms=max(controls+[r['ms'] for r in shots]),max_sum_ms=max(r['sum_ms'] for r in shots),
                split_under_200=sum(r['sum_ms']<=200. for r in shots),
                new_families=0,authority=False,online_hold=False,qualification=False)


def score(exp,pin):
    out = exp.OUT/'hold'
    lock = read(out/'lock.json')
    start = read(out/'start.json')
    require(sha(out/'lock.json')==pin and sha(out/'start.json')==lock['start']
            and start['slots']==exp.SLOTS and start['registration']==sha(exp.OUT/'registration.json')
            and list(lock['files'])==[n+'.json' for n in exp.SLOTS]
            and all(sha(out/k)==v for k,v in lock['files'].items()),'invalid optical seal')
    plan = control.verify(exp,start['lock'])
    with patch.object(visibility.first,'packet',visibility.packet):
        records = {n:one(exp,plan,n) for n in exp.SLOTS}
    control.score(exp,start['lock'])
    motion = exp.OUT/'audit/summary.json'
    summary = summarize(exp,records,read(motion))
    emit(out/'scores.json',records)
    emit(out/'summary.json',dict(summary,lock=pin,motion_summary=sha(motion),scores=sha(out/'scores.json')))
    print(summary,flush=True)
