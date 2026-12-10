"""Exclusive OOF -> model freeze -> trajectory calibration. No validation access."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

import s2u3b_protocol as c
from s2u3a_detector_world_b import native_crop
from s2u3a_sensors_v1 import read_stream
from s2u3b_slit_net_v5 import SlitLipTrackNetV5
from s2u3b_slit_reader_v5 import reader
from s2u3b_uncertainty_conformal_v5 import fit_scale, observation, order, scale

OPTICAL_SOURCES=('s2u3b_slit_net_v5.py','s2u3b_slit_reader_v5.py','s2u3b_work_geometry.py',
                 's2u3b_uncertainty_conformal_v5.py','s2u3b_stages.py')


def sources():return {n:c.sha(c.HERE/n) for n in OPTICAL_SOURCES}


def load_net(v,fold):
    b=c.read(c.OUT/'backbones.json')
    reg=c.read(c.checked(c.OUT/'training_registration.json',b['registration']))
    for n,h in reg['sources'].items():c.checked(c.HERE/n,h)
    rec=b['weights'][v][str(fold)]
    w=torch.load(c.checked(c.MODEL/rec['name'],rec['sha256']),map_location='cpu',weights_only=True)
    assert w['fit_indices']==rec['fit_indices'] and w['registration']==b['registration'] and w['epoch']==6 and w['fold']==fold and w['view']==v
    model=SlitLipTrackNetV5(v);model.load_state_dict(w['model'])
    return model.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False),set(w['fit_indices'])


def windows(net,roles,fetch):
    refs={};last=None;out=[]
    for j,name in enumerate(roles):
        is_read=name in ('review_closed','review_closed_ref')
        if not is_read and name not in ('loaded_ref','work_closed_entrance'):continue
        family='review' if is_read else 'work';start=name in ('review_closed_ref','loaded_ref')
        rgb,z,k=fetch(j)
        ref,r=reader(net,None if start else refs[family],rgb,z,k)
        if start:refs[family]=ref
        if is_read:
            assert last is not None and last[0]==j-1 and last[1]==('loaded_ref' if start else 'work_closed_entrance')
            out.append(dict(j=j,single=observation(r),dual=observation(r,last[2])))
        else:last=(j,name,r)
    return out


def calibration_stats(rows,head,view):
    def group(rs,mode='dual'):
        norms=[];raw=[];widths=[]
        for r in rs:
            usable=[(w[mode]['phi'],abs(w[mode]['mm']-w['truth'])) for w in r['windows'] if w[mode]['mm'] is not None]
            if usable:
                u=np.array([scale(head,p) for p,_ in usable]);d=np.array([d for _,d in usable])
                norms.append(float(np.max(d/u)));raw.append(float(d.max()));widths.extend(u.tolist())
        q=order(norms);const=order(raw);uq=q['q'];cq=const['q']
        return dict(episodes=len(rs),normalized=q,constant=const,
            median_width_mm=None if uq is None else float(2*uq*np.median(widths)),
            constant_width_mm=None if cq is None else 2*cq,
            trajectory_scores=dict(normalized=norms,constant=raw))
    by={str(b):group([r for r in rows if r['band']==b]) for b in c.BANDS};overall=group(rows)
    return dict(view=view,pooled=overall,mondrian=by,single_view_pooled=group(rows,'single'),
        passed=all(x['normalized']['n']>=19 and x['normalized']['q'] is not None for x in by.values()))


def oof():
    c.start('oof');cache=c.OUT/'train_cache.json';rows=c.read(cache)['rows']
    reg=c.read(c.OUT/'training_registration.json');c.checked(cache,reg['cache'])
    binding=dict(protocol=c.sha(c.PROTO),backbones=c.sha(c.OUT/'backbones.json'),inference=sources())
    c.put(c.OUT/'oof_started.json',binding)
    heads={};oof_hash={}
    for v in c.VIEWS:
        out=[]
        for fold in range(4):
            net,fit=load_net(v,fold);hold=[r for r in rows if r['fold']==fold]
            held={r['index'] for r in hold};assert len(held)==40 and not (fit&held) and len(fit|held)==160
            for r in hold:
                rec=r['views'][v]
                with np.load(c.checked(c.CACHE/rec['name'],rec['sha256']),allow_pickle=False) as a:
                    rgb,z,k=(a[n] for n in ('rgb','z','k'))
                ws=windows(net,r['roles'],lambda j:(rgb[j],z[j],k[j]))
                for w in ws:w['truth']=r['prefix'][w['j']]
                out.append(dict(index=r['index'],seed=r['seed'],band=r['band'],fold=fold,windows=ws))
            print('out of fold',v,fold,flush=True)
        assert len({r['index'] for r in out})==160
        path=c.OUT/f'oof_{v}.json';c.put(path,dict(binding=binding,episodes=out));oof_hash[v]=c.sha(path)
        valid=[(w['dual']['phi'],abs(w['dual']['mm']-w['truth'])) for r in out for w in r['windows'] if w['dual']['mm'] is not None]
        byfold=[sum(w['dual']['mm'] is not None for r in out if r['fold']==f for w in r['windows']) for f in range(4)]
        if min(byfold)>0:
            head=fit_scale(*zip(*valid));p=c.MODEL/f'optical_scale_{v}.json'
            c.put(p,dict(**head,oof=oof_hash[v],oof_valid_per_fold=byfold));heads[v]=dict(name=p.name,sha256=c.sha(p))
        print('OOF numeric windows',v,byfold,flush=True)
    c.put(c.OUT/'weights_freeze.json',dict(**binding,heads=heads,oof=oof_hash,passed=len(heads)==2))


def frozen():
    p=c.OUT/'weights_freeze.json';w=c.read(p)
    assert w['passed'] and w['inference']==sources() and w['protocol']==c.sha(c.PROTO)
    c.checked(c.OUT/'backbones.json',w['backbones'])
    heads={v:c.read(c.checked(c.MODEL/w['heads'][v]['name'],w['heads'][v]['sha256'])) for v in c.VIEWS}
    return {v:load_net(v,-1)[0] for v in c.VIEWS},heads,c.sha(p)


def cal():
    g=c.start('cal');nets,heads,h=frozen()
    c.put(c.OUT/'cal_started.json',dict(weights_freeze_sha256=h,protocol=c.sha(c.PROTO)))
    allrows={v:[] for v in c.VIEWS};frames=0
    for m,_ in c.io.episodes(g,'D2_cal'):
        e=m['episode'];roles=[f['role'] for f in m['frames']];both={v:{} for v in c.VIEWS};truth={}
        for j,f in enumerate(m['frames']):
            with c.io.packet(g,m,f) as a:
                truth[j]=int(a['label_prefix_mm']);assert truth[j]==f['prefix_mm']
                if roles[j] in ('loaded_ref','work_closed_entrance','review_closed','review_closed_ref'):
                    for v in c.VIEWS:
                        im,z,intr=read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                        sl,k=native_crop(intr);both[v][j]=(im[sl].copy(),z[sl].copy(),k)
            frames+=1
        for v in c.VIEWS:
            ws=windows(nets[v],roles,both[v].__getitem__)
            for w in ws:w['truth']=truth[w['j']]
            allrows[v].append(dict(index=e['index'],seed=e['seed'],band=e['guide_band_m'],windows=ws))
    assert frames==1405
    summary={v:calibration_stats(rs,heads[v],v) for v,rs in allrows.items()}
    c.put(c.OUT/'conformal_cal_d2cal.json',dict(protocol=c.sha(c.PROTO),weights_freeze_sha256=h,frames=frames,
        summary=summary,records=allrows,passed=all(x['passed'] for x in summary.values())))
    print('calibration',[(v,[(b,x['normalized']) for b,x in su['mondrian'].items()]) for v,su in summary.items()],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():{'oof':oof,'cal':cal}[sys.argv[1]]()
