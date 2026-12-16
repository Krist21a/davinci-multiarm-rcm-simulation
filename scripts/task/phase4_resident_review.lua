-- Same ECM head and optical frame. Each fixed render target is explicitly triggered once.
local fixed=nil

local function witness(cam,h,desired)
    assert(h~=cam and sim.getObjectParent(h)==cam and sim.getExplicitHandling(h)==1)
    assert(sim.getObjectInt32Param(h,sim.objintparam_visibility_layer)==0)
    local pose=sim.getObjectMatrix(h,sim.handle_world)
    local head=sim.getObjectMatrix(cam,sim.handle_world)
    for i=1,12 do assert(math.abs(pose[i]-head[i])<=1e-12,'misaligned render target') end
    local near=sim.getObjectFloatParam(h,sim.visionfloatparam_near_clipping)
    local far=sim.getObjectFloatParam(h,sim.visionfloatparam_far_clipping)
    assert(near==sim.getObjectFloatParam(cam,sim.visionfloatparam_near_clipping))
    assert(far==sim.getObjectFloatParam(cam,sim.visionfloatparam_far_clipping))
    assert(math.abs(near-.002)<1e-7 and math.abs(far-.30)<1e-7 and same(lens(h),desired))
    return {surface=h,head=cam,pose=pose,matrix=head,near=near,far=far}
end

function bindReviewTargets(cam,a,b)
    assert(not poisoned and not fixed and serial==0 and extra==0 and sim.getSimulationState()==sim.simulation_stopped)
    assert(a~=b and same(lens(cam),normal))
    witness(cam,a,wide)
    witness(cam,b,detail)
    fixed={cam=cam,wide=a,detail=b}
    return true
end

function residentCapture(cam,stamp,name,nonce,seq)
    assert(not poisoned)
    poisoned=true
    local start=sim.getSystemTime()
    assert(fixed and cam==fixed.cam and seq==extra+1 and seq<=#required and serial==required[seq])
    assert(#name==32 and #nonce==32 and name~=nonce)
    local paired=seq%2==0
    assert(stamp>=0 and stamp==last and stamp==sim.getSimulationTime())
    assert((paired and stamp==previousStamp) or (not paired and stamp>previousStamp))
    local before=lens(cam)
    assert((seq<=2 and active and active.cam==cam and same(before,working)) or
           (seq>=3 and not active and same(before,normal)))
    local h=paired and fixed.detail or fixed.wide
    local desired=paired and detail or wide
    local proof=witness(cam,h,desired)
    local during=lens(h)
    local prepared=sim.getSystemTime()
    local count=sim.handleVisionSensor(h)
    local rendered=sim.getSystemTime()
    assert(type(count)=='number' and count>=0 and sim.getSimulationTime()==stamp)
    local rgb,size=sim.getVisionSensorImg(h)
    local depth,zsize=sim.getVisionSensorDepth(h,1)
    assert(size[1]==desired.width and size[2]==desired.height)
    assert(zsize[1]==desired.width and zsize[2]==desired.height)
    local n=desired.width*desired.height
    assert(#rgb==3*n and #depth==4*n)
    local read=sim.getSystemTime()
    local afterProof=witness(cam,h,desired)
    for i=1,12 do assert(proof.pose[i]==afterProof.pose[i] and proof.matrix[i]==afterProof.matrix[i]) end
    assert(same(lens(cam),before) and sim.getSimulationTime()==stamp)
    assert(publish(name,nonce,tostring(rgb),tostring(depth)))
    local sent=sim.getSystemTime()
    local after=lens(cam)
    assert(same(before,after) and same(lens(h),desired) and stamp==sim.getSimulationTime())
    extra,previousStamp,poisoned=seq,stamp,false
    return {sensor=cam,stamp=stamp,serial=seq,work=serial,before=before,during=during,after=after,
            seconds={prepare=prepared-start,render=rendered-prepared,read=read-rendered,
                     transfer=sent-read,finish=sim.getSystemTime()-sent}},proof
end
