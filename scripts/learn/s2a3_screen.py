"""Observation first, then score against sealed aggregates (no raw truth allowed)."""
from collections import Counter
import hashlib

import numpy as np

import markerless_stage1_data as data
from s2a2_outer import sanitize
from s2a2_screen import quant
import s2a3_inventory as io
import s2a3_outer_3d as outer


def observe_series(reg):
    result={}
    for c in ('nominal','relax_large'):
        folder=io.M6/c;run=io.read(folder/'run.json')
        ids={1,*[r['tick'] for r in run['load']]};rows=[];ref=None
        for f in sorted(run['captures'].values(),key=lambda x:x['tick']):
            if f['tick'] not in ids:
                continue
            path=folder/f['file']
            with np.load(io.checked(path,reg['input_sha256'][io.key(path)]),allow_pickle=False) as a:
                rgb,z0,focal,far=[a[k] for k in ('rgb','depth','focal','far')]
            rgb,z0,audit=sanitize(rgb,z0)
            k=np.array([z0.shape[1],z0.shape[0],float(focal),float(far)])
            _,z,_=data.make_stream_rgbd(rgb,z0,k,0.,0)
            cur=outer.observe(rgb,z,k,ref)
            if ref is None:
                assert f['tick']==1
                ref=cur
            rows.append(dict(tick=f['tick'],reference=f['tick']==1,raw_sha256=f['sha256'],palette=audit,
                sensor_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in (rgb,z)],
                contour=cur,reading=outer.compare(ref,cur)))
        assert len(rows)==(8 if c=='relax_large' else 5)
        result[c]=rows
    return result


def m6(reg):
    optical=observe_series(reg)
    p=io.OUT/'m6_optical_predictions.json';io.put(p,optical)
    rows=io.read(p)
    # Join only published scalar geometric scores, after the predictions are immutable.
    previous=io.read(io.OLD/'arithmetic_v1/m6_screen.json')['cases']
    for c,fs in rows.items():
        for f,old in zip(fs,previous[c],strict=True):
            assert f['tick']==old['tick'] and f['raw_sha256']==old['raw_sha256']
            e=f['reading']['e_out_mm']
            f['score']={p:dict(truth3_mm=old['score'][p]['median_last3_mm'],
                signed_error_mm=None if e is None else e-old['score'][p]['median_last3_mm']) for p in ('outer','inner')}
    relax={f['tick']:f['reading'] for f in rows['relax_large']}
    seq=[relax[i] for i in (11,12,13,14)]
    n=sum(x['action']=='would_pull' for x in seq[:3])
    monotone=all(x['usable'] for x in seq) and all(a['e_out_mm']>b['e_out_mm'] for a,b in zip(seq,seq[1:])) and seq[-1]['action']=='in_band'
    nominal=Counter(x['reading']['action'] for x in rows['nominal'][1:])
    io.put(io.OUT/'m6_screen.json',dict(cases=rows,optical_sha256=io.sha(p),event_ticks=[11,12,13],
        recovery_ticks=[11,12,13,14],detected=n,opportunities=3,monotone_to_band=monotone,
        nominal=nominal,nominal_n=4,passed=n==3 and monotone and nominal['in_band']==4,
        scope='Original native work exposures with palette & marker holes in both channels. No nodes, TCP, inpainting or material-coordinate labels. Optical stations are not co-labelled physical rows.'))


def prepared(reg,i,name,v,row):
    a=io.train_packet(reg,i,name,v)
    rgb,raw,audit=sanitize(a['rgb'],a['depth'])
    _,z,_=data.make_stream_rgbd(rgb,raw,a['intrinsics'],row['sigma_m'],row['rgbd_seed'])
    return rgb,z,a['intrinsics'],audit


def summary(rows):
    refs={f['ep']:f['ref'] for f in rows}
    paired=[x for f in rows for x in f['reading']['paired_width_deltas_mm']]
    reason=lambda x:Counter(r['reason'] or 'valid' for r in x)
    readings=[f['reading'] for f in rows]
    return dict(frames=len(rows),refs=len(refs),valid_refs=sum(x['reason'] is None for x in refs.values()),
        ref_reasons=reason(refs.values()),cur_reasons=reason(f['cur'] for f in rows),
        ref_sections_measured=sum(x is not None for r in refs.values() for x in r['widths_mm']),ref_sections_possible=5*len(refs),
        cur_sections_measured=sum(x is not None for f in rows for x in f['cur']['widths_mm']),cur_sections_possible=5*len(rows),
        paired_sections_measured=sum(x is not None for x in paired),paired_sections_possible=len(paired),
        complete_readings=sum(r['e_out_mm'] is not None for r in readings),usable=sum(r['usable'] for r in readings),
        actions=Counter(r['action'] for r in readings),would_pull=sum(r['action']=='would_pull' for r in readings),
        e_out_mm=quant([r['e_out_mm'] for r in readings if r['e_out_mm'] is not None]),
        MAD_out_mm=quant([r['mad_out_mm'] for r in readings if r['mad_out_mm'] is not None]))


def negref(k):
    w,h=map(int,k[:2]);f=k[2]
    yy,xx=np.ogrid[:h,:w];inside=(abs((xx+.5-w/2)*.1/f)<.012)&(abs((yy+.5-h/2)*.1/f)<.0065)
    rgb=np.full((h,w,3),[45,48,51],'u1');z=np.full((h,w),.18,'f4')
    rgb[inside]=[176,99,110];z[inside]=.1
    ref=outer.observe(rgb,z,k)
    if ref['reason'] is not None:
        raise ValueError('invalid negative-control reference')
    return ref


def train(reg):
    manifests={m['id']:io.read(io.ROOT/m['manifest']) for m in reg['cohort']}
    records={i:{f['name']:f for f in m['frames']} for i,m in manifests.items()}
    refs={};rows=[];extra=[];back=[];synthetic={};cleanref={}
    def run_one(v,m):
        i,name=m['ep'],m['frame']
        if (v,i) not in refs:
            n=manifests[i]['reference_frame']
            im,z,k,au=prepared(reg,i,n,v,records[i][n])
            refs[v,i]=outer.observe(im,z,k),au
        ref,ref_audit=refs[v,i]
        im,z,k,au=prepared(reg,i,name,v,records[i][name])
        cur=outer.observe(im,z,k,ref)
        return dict(**m,view=v,ref=ref,cur=cur,reading=outer.compare(ref,cur),palette=au,reference_palette=ref_audit)
    for v in ('main','hd'):
        primary=[run_one(v,m) for m in reg['nominal']]
        rows.extend(primary)
        if not any(f['reading']['usable'] for f in primary):
            prim={(f['ep'],f['frame']) for f in primary}
            for m in reg['supplemental']:
                assert (m['ep'],m['frame']) not in prim
                extra.append(run_one(v,m))
        for m in reg['no_sheet']:
            i,name=m['ep'],m['frame']
            im,z,k,au=prepared(reg,i,name,v,records[i][name]);kkey=tuple(k)
            if kkey not in cleanref:
                cleanref[kkey]=negref(k)
            ref=cleanref[kkey]
            standalone=outer.observe(im,z,k)
            paired=outer.observe(im,z,k,ref)
            back.append(dict(**m,view=v,standalone=standalone['reason'],current=paired['reason'],reading=outer.compare(ref,paired),palette=au))
        synthetic[v]={}
        for typ,color,d in (('blank',[0,0,0],0.),('opaque_neutral',[61,62,63],.055),('opaque_pink',[172,94,108],.055)):
            im=np.full_like(im,color);z=np.full_like(z,d)
            standalone=outer.observe(im,z,k);paired=outer.observe(im,z,k,ref)
            synthetic[v][typ]=dict(standalone=standalone['reason'],reading=outer.compare(ref,paired))
    stats={v:dict(all=summary([f for f in rows if f['view']==v]),bands={str(b):summary([f for f in rows if f['view']==v and f['band']==b])
        for b in (.0001,.0005,.0015,None)}) for v in ('main','hd')}
    assert len(rows)==166 and len(back)==62 and all(s['all']['frames']==83 for s in stats.values())
    clean=all(f['standalone'] is not None and f['reading']['e_out_mm'] is None for f in [*back,*[a for s in synthetic.values() for a in s.values()]])
    io.put(io.OUT/'train_screen.json',dict(records=rows,summary=stats,supplemental_timing_only=extra,
        negatives=dict(records=back,synthetic=synthetic,passed=clean),
        nominal_passed=all(s['all']['usable']>=.9*s['all']['frames'] and s['all']['would_pull']==0 for s in stats.values())))


if __name__=='__main__':
    reg=io.start('screen')
    m6(reg)
    train(reg)
