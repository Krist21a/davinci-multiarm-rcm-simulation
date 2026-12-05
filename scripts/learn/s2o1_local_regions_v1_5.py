"""Image-space endpoint and same-bank controls. All coordinates are crop pixels (x,y)."""
import numpy as np


DY,DX=np.mgrid[-4:5,-4:5]
DISK=np.column_stack((DX[DX*DX+DY*DY<=16],DY[DX*DX+DY*DY<=16]))


def points(center):
    return np.rint(center).astype(int)+DISK


def sample(array,uv):
    return array[uv[:,1],uv[:,0]]


def inside(uv,shape):
    return bool((uv>=0).all() and (uv<np.asarray(shape[:2][::-1])).all())


def masks_at(decoded,uv):
    off,mask=decoded[4:6]
    local=uv-off
    return sample(mask,local) if inside(local,mask.shape) else None


def patch(before,now,uv):
    a,za=before;b,zb=now
    za=sample(za,uv);zb=sample(zb,uv);valid=(za>0)&(zb>0)
    rgb=(sample(b,uv).astype(np.float32)-sample(a,uv).astype(np.float32))/255.
    depth=np.where(valid,np.clip((zb-za)*1000.,-3.,3.)/3.,0.)
    return np.column_stack((rgb,depth)).astype(np.float32),int(valid.sum())


def unknown(reason,**meta):
    return dict(valid=False,reason=reason,meta=meta)


def measure(before,now,prev,cur,k,aperture,paired_banks):
    xy,vis,_,_,off,mask,_,_=cur
    size=len(mask);ox,oy=off
    assert mask.shape==(128,128) and np.shape(xy)==(15,2) and np.shape(vis)==(15,)
    assert np.isfinite(xy).all() and (off>=0).all() and (off+size<=512).all()
    scale=float(k[0])/457.2;local_k=k.copy();local_k[2:]-=off
    apex,reason=aperture((xy,vis),np.where(mask==5,6,mask),now[1][oy:oy+size,ox:ox+size],local_k)
    if apex is None:return unknown('aperture:'+str(reason))
    tip=xy[:2].mean(0)
    if np.linalg.norm(tip-apex)>6*scale:return unknown('frontier_apex_disagreement')
    banks=xy[3:].reshape(6,2,2)
    ok=vis[3:].reshape(6,2).all(1)&paired_banks(mask,banks,max(1,round(scale)))
    ids=np.flatnonzero(ok)
    if len(ids)<2 or ids[-1]-ids[0]<2:return unknown('no_longitudinal_baseline')
    centers=banks[ids].mean(1);axis=centers[-1]-centers[0];norm=float(np.linalg.norm(axis))
    if norm<8 or np.any(np.diff(centers@axis)<=0):return unknown('degenerate_axis')
    axis/=norm;normal=np.array([-axis[1],axis[0]])
    orientation=float(np.median((banks[ids,1]-banks[ids,0])@normal))
    if abs(orientation)<1:return unknown('ambiguous_bank_sides')
    normal*=np.sign(orientation)
    tip=tip+off;tuv=points(tip)
    nowmask=masks_at(cur,tuv);oldmask=masks_at(prev,tuv)
    if nowmask is None or oldmask is None:return unknown('endpoint_outside_observed_tiles')
    if np.any(nowmask==4) or np.any(oldmask==4):return unknown('endpoint_tool_mask')
    local,ns=patch(before,now,tuv)
    if ns<5:return unknown('endpoint_depth_support',common_depth=ns)
    meta=dict(endpoint_xy=tip.tolist(),apex_xy=(apex+off).tolist(),axis=axis.tolist(),
              stations=(ids*2).tolist(),common_depth=[ns],controls_xy=[])
    controls=[]
    for side,label in ((-1,2),(1,3)):
        best=None
        # Nearest supported patch, with deterministic offset ties. No image-change ranking.
        candidates=sorted((dist*dist+s*s,dist,s) for dist in range(10,25) for s in (0,-2,2,-4,4))
        for _,dist,s in candidates:
            c=tip+side*dist*normal+s*axis;uv=points(c)
            u=masks_at(prev,uv);v=masks_at(cur,uv)
            if u is None or v is None or np.any(np.isin(u,[1,4])|np.isin(v,[1,4])):continue
            if int(((u==label)&(v==label)).sum())<30:continue
            x,count=patch(before,now,uv)
            if count>=25:
                best=x,count,c.tolist();break
        if best is None:return unknown('no_common_left_bank' if side<0 else 'no_common_right_bank',**meta)
        x,count,center=best;controls.append(x);meta['common_depth'].append(count);meta['controls_xy'].append(center)
    return dict(valid=True,reason=None,meta=meta,patches=np.stack((local,*controls)).tolist())
