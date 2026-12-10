"""Same-scale pixel evidence for the row-7 contact audit; no alternative verdict."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from audit_m5_v3_row7_contact_v1 import CROSS, DATA, ID, ROOT, checked, count, digest, load, reader


PALETTE = {'bank 6':(153,96,42),'bank 8':(108,91,154),'deep':(53,99,165),
           'verified left':(39,166,116),'detached left':(239,115,68),'raw contact (deep side)':(255,229,100)}


def collect(folder,case):
    path = checked(folder/'018_review.npz',case['frame_sha256'])
    result = {}
    offset = np.array(case['roi_offset_yx'])
    original = reader.read_strip
    def tap(j,owners,bank,cap,face,z,good,sigma,edges,seen,banks,attached):
        row,witness = original(j,owners,bank,cap,face,z,good,sigma,edges,seen,banks,attached)
        if j!=7:
            return row,witness
        depths = z[banks[0][j]|banks[1][j]]
        near = good&(z>=depths.min()-.001)&(z<=depths.max()+.001)
        deep = good&(bank<0)&(cap<0)&(face<0)&(z>depths.max()+.002)
        comp = ndi.binary_propagation(deep&(owners==j),structure=CROSS,mask=deep&(owners>=6)&(owners<=8))
        raw = near&((bank==j)|np.isin(cap,(14,16)))
        shore = reader.grow_bank(banks[0][j],raw,edges)
        touch = comp&ndi.binary_dilation(raw,structure=CROSS)
        if (count(touch)!=case['left']['contacts']['in_depth_range']['window'] or
                count(comp&ndi.binary_dilation(shore,structure=CROSS))!=case['left']['contacts']['certified']['window']):
            raise ValueError('pixel overlay differs from sealed contact counts')
        labels,n = ndi.label(raw&~shore,structure=np.ones((3,3),bool))
        islands = []
        for k in range(1,n+1):
            island = labels==k
            pix = np.argwhere(island)+offset
            islands.append(dict(size=len(pix),bbox_yx_inclusive=[pix.min(0).tolist(),pix.max(0).tolist()],
                                bank7=count(island&(bank==7)),cap14=count(island&(cap==14)),
                                cap16=count(island&(cap==16)),contacts=count(comp&ndi.binary_dilation(island)),
                                depth_range_mm=[float(f(z[island]))*1000 for f in (np.min,np.max)]))
        overlay = np.zeros((*owners.shape,3),np.uint8)+25
        for name,mask in zip(PALETTE,(bank==6,bank==8,comp,shore,raw&~shore,touch),strict=True):
            overlay[mask] = PALETTE[name]
        result.update(overlay=overlay,islands=islands,focus=np.argwhere(touch|(raw&~shore))+offset)
        return row,witness
    with np.load(path,allow_pickle=False) as f, patch.object(reader,'read_strip',tap):
        rgb = f['rgb']
        verdict = reader.measure(rgb,f['depth'],sigma=0.,far=f['far'].item())
    if verdict['verdict']!=case['verdict']:
        raise ValueError('pixel replay differs')
    return dict(result,rgb=rgb,offset=offset)


def run():
    audit = DATA/(ID+'.json')
    sealed = load(audit)
    for name,pin in sealed['sources'].items():
        checked(ROOT/name,pin)
    cases = {k:collect(DATA/k,v) for k,v in sealed['cases'].items() if k.endswith('/nominal')}
    points = np.vstack([v['focus'] for v in cases.values()])
    lo,hi = points.min(0)-10,points.max(0)+11
    scale = 6
    h,w = (hi-lo)*scale
    gap,top,label = 16,54,20
    sheet = Image.new('RGB',(max(760,2*w+3*gap),top+2*(label+h+gap)+45),'#171c23')
    draw = ImageDraw.Draw(sheet)
    draw.text((gap,8),'Row 7 | left bank after the fourth closure',fill='white')
    draw.text((gap,28),f'Both exposures: same sensor pixels, y [{lo[0]}, {hi[0]})  x [{lo[1]}, {hi[1]}) | 6x nearest-neighbor',fill='#c7d3e0')
    for i,(name,v) in enumerate(cases.items()):
        y = top+i*(label+h+gap)
        draw.text((gap,y),name.split('/')[0]+'   /   raw RGB',fill='white')
        draw.text((2*gap+w,y),'Measured labels and connectivity',fill='white')
        for k,(a,origin) in enumerate(((v['rgb'],np.zeros(2,int)),(v['overlay'],v['offset']))):
            y0,x0 = lo-origin
            y1,x1 = hi-origin
            if min(x0,y0)<0 or y1>a.shape[0] or x1>a.shape[1]:
                raise ValueError('common comparison box outside image')
            im = Image.fromarray(a[y0:y1,x0:x1]).resize((w,h),Image.Resampling.NEAREST)
            sheet.paste(im,(gap+k*(gap+w),y+label))
    x,y = gap,sheet.height-32
    for key,color in PALETTE.items():
        draw.rectangle((x,y+2,x+8,y+10),fill=color)
        draw.text((x+12,y),key,fill='white')
        x += int(draw.textlength(key))+26
    path = DATA/(ID+'_pixels.png')
    with path.open('xb') as f:
        sheet.save(f,'PNG')
    report = dict(audit_sha256=digest(audit),script_sha256=digest(Path(__file__)),
                  image_sha256=digest(path),crop_yx_half_open=[lo.tolist(),hi.tolist()],
                  scale=scale,excluded_components={k:v['islands'] for k,v in cases.items()})
    with (DATA/(ID+'_pixels.json')).open('x',encoding='utf-8',newline='\n') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run()
