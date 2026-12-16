-- Isolated timing camera. No task state, physics or motion API.
local sim = require 'sim'
local key = sim.visionfloatparam_perspective_angle
local serial,failed = 0,false
local work = {1152,1088,0.38507371959055176,true}
local function lens(cam)
    local size=sim.getVisionSensorRes(cam)
    return {size[1],size[2],sim.getObjectFloatParam(cam,key),sim.getBoolProperty(cam,'omitPacket1')}
end
local function same(a,b)
    return a[1]==b[1] and a[2]==b[2] and math.abs(a[3]-b[3])<1e-6 and a[4]==b[4]
end
local function change(cam,to)
    sim.setObjectFloatParam(cam,key,to[3])
    sim.setIntArray2Property(cam,'resolution',{to[1],to[2]})
    sim.setBoolProperty(cam,'omitPacket1',to[4])
    assert(same(lens(cam),to))
end
local function restore(cam,before)
    local flag=pcall(sim.setBoolProperty,cam,'omitPacket1',before[4])
    local fov=pcall(sim.setObjectFloatParam,cam,key,before[3])
    local size=pcall(sim.setIntArray2Property,cam,'resolution',{before[1],before[2]})
    assert(flag and fov and size and same(lens(cam),before),'camera not restored')
end

function sysCall_init() end
function renderReady() return serial==0 and not failed end

function renderSample(cam,h,stamp,seq,mode,width,height,angle)
    assert(not failed and seq==serial+1 and sim.getSimulationTime()==stamp)
    failed=true
    local desired={width,height,angle,true}
    local fixed=mode=='resident'
    assert((fixed and h~=cam and sim.getObjectParent(h)==cam) or
           ((mode=='switch' or mode=='warm') and h==cam))
    local before=lens(cam)
    local function acquire()
        if not fixed then change(cam,work) end
        local pose=sim.getObjectMatrix(h,sim.handle_world)
        local main=sim.getObjectMatrix(cam,sim.handle_world)
        for i=1,12 do assert(math.abs(pose[i]-main[i])<=1e-12,'optical axis moved') end
        if mode=='warm' then
            change(cam,desired)
            assert(sim.handleVisionSensor(cam)>=0 and sim.getSimulationTime()==stamp)
        end
        local start=sim.getSystemTime()
        if mode=='switch' then change(cam,desired) end
        local during=lens(h)
        assert(same(during,desired) and sim.getSimulationTime()==stamp)
        local prepared=sim.getSystemTime()
        local n=sim.handleVisionSensor(h)
        local rendered=sim.getSystemTime()
        assert(n>=0 and same(lens(h),desired) and sim.getSimulationTime()==stamp)
        local image,res=sim.getVisionSensorImg(h)
        local depth,dres=sim.getVisionSensorDepth(h,1)
        local read=sim.getSystemTime()
        assert(res[1]==width and res[2]==height and dres[1]==width and dres[2]==height
               and #image==width*height*3 and #depth==width*height*4)
        if mode=='switch' then restore(cam,work) end
        local done=sim.getSystemTime()
        return {stamp=stamp,seq=seq,h=h,main=main,pose=pose,mode=mode,during=during,
                clock={start,prepared,rendered,read,done},rgb=image,z=depth}
    end
    local ok,result=pcall(acquire)
    if not fixed then restore(cam,before) end
    if not ok then return {error=tostring(result)} end
    assert(same(lens(cam),before) and stamp==sim.getSimulationTime())
    serial,failed=seq,false
    return result
end
