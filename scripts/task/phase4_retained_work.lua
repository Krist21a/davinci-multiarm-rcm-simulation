-- Appended to the existing local pixel transport in a disposable WORK-only scene.
local active, last, poisoned = nil, -1, false
local working = {width=1152,height=1088,angle=0.38507371959055176,omit=true}
local key = sim.visionfloatparam_perspective_angle

local function lens(cam)
    local size = sim.getVisionSensorRes(cam)
    return {width=size[1],height=size[2],angle=sim.getObjectFloatParam(cam,key),
            omit=sim.getBoolProperty(cam,'omitPacket1')}
end

local function same(a,b)
    return a.width==b.width and a.height==b.height and math.abs(a.angle-b.angle)<1e-6
        and a.omit==b.omit
end

function releaseWorkLens()
    if active then
        local cam,old = active.cam,active.old
        local flag = pcall(sim.setBoolProperty,cam,'omitPacket1',old.omit)
        local fov = pcall(sim.setObjectFloatParam,cam,key,old.angle)
        local size = pcall(sim.setIntArray2Property,cam,'resolution',{old.width,old.height})
        assert(flag and fov and size and same(lens(cam),old),'WORK lens not restored')
        active = nil
    end
    return true
end

local function expose(cam,stamp,name,nonce,seq,width,height)
    local start = sim.getSystemTime()
    assert(width==working.width and height==working.height and seq==serial+1 and seq<=9)
    assert(#name==32 and #nonce==32 and name~=nonce)
    assert(stamp>=0 and stamp>last and stamp==sim.getSimulationTime())
    local initial = lens(cam)
    if seq==1 then
        assert(not active and initial.width==640 and initial.height==480 and initial.omit==false)
        assert(math.abs(initial.angle-math.rad(70))<1e-6)
        active = {cam=cam,old=initial}
        sim.setObjectFloatParam(cam,key,working.angle)
        sim.setIntArray2Property(cam,'resolution',{width,height})
        sim.setBoolProperty(cam,'omitPacket1',true)
    end
    assert(active and active.cam==cam)
    local before = lens(cam)
    assert(same(before,working) and sim.getSimulationTime()==stamp)
    local prepared = sim.getSystemTime()
    local count = sim.handleVisionSensor(cam)
    local rendered = sim.getSystemTime()
    local during = lens(cam)
    assert(type(count)=='number' and count>=0 and same(during,working) and sim.getSimulationTime()==stamp)
    local when,number = localCameraRead(cam,name,nonce,seq,width,height)
    local transferred = sim.getSystemTime()
    local after = lens(cam)
    assert(when==stamp and number==seq and same(after,working))
    if seq==9 then releaseWorkLens() end
    local final = lens(cam)
    assert(sim.getSimulationTime()==stamp)
    last = stamp
    return {shutter={sensor=cam,stamp=stamp,serial=serial,before=before,during=during,after=after},
            session={initial=initial,final=final,seconds={prepare=prepared-start,render=rendered-prepared,
                     transfer=transferred-rendered,finish=sim.getSystemTime()-transferred}}}
end

function retainedWorkCapture(...)
    assert(not poisoned)
    poisoned = true
    local ok,out = pcall(expose,...)
    if not ok then
        releaseWorkLens()
        error('aborted WORK sequence: '..tostring(out))
    end
    poisoned = false
    return out
end
