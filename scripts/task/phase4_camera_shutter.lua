-- Appended to phase4_camera_local.lua in a stopped, disposable scene.
-- One stepped camera request, with no access to task, joint or tissue state.
local shutterFailed = false
local lastStamp = -1
local function lens(cam)
    local size = sim.getVisionSensorRes(cam)
    local angle = sim.getObjectFloatParam(cam,sim.visionfloatparam_perspective_angle)
    local omit = sim.getBoolProperty(cam,'omitPacket1')
    assert(size[1]>0 and size[2]>0 and angle>0 and angle<math.pi and type(omit)=='boolean')
    return {width=size[1],height=size[2],angle=angle,omit=omit}
end

local function matches(a,b)
    return a.width==b.width and a.height==b.height and math.abs(a.angle-b.angle)<1e-6
           and a.omit==b.omit
end

function shutterCapture(cam,stamp,name,nonce,seq,width,height)
    assert(not shutterFailed)
    shutterFailed = true
    assert(seq==serial+1 and #name==32 and #nonce==32 and name~=nonce)
    assert(stamp>=0 and stamp>lastStamp and sim.getSimulationTime()==stamp)
    local work = width==1920 and height==1440
    assert(work or (width==2560 and height==1920))
    local request = {width=width,height=height,angle=math.rad(work and 36 or 20),omit=true}
    local before = lens(cam)
    local resize = before.width~=width or before.height~=height
    local key = sim.visionfloatparam_perspective_angle
    local function acquire()
        sim.setObjectFloatParam(cam,key,request.angle)
        if resize then sim.setIntArray2Property(cam,'resolution',{width,height}) end
        sim.setBoolProperty(cam,'omitPacket1',true)
        local during = lens(cam)
        assert(matches(during,request) and sim.getSimulationTime()==stamp)
        local count = sim.handleVisionSensor(cam)
        assert(type(count)=='number' and count>=0 and sim.getSimulationTime()==stamp)
        sim.setBoolProperty(cam,'omitPacket1',before.omit)
        assert(sim.getBoolProperty(cam,'omitPacket1')==before.omit)
        local when,number = localCameraRead(cam,name,nonce,seq,width,height)
        assert(when==stamp and number==seq)
        return during
    end
    local ok,during = pcall(acquire)
    -- Attempt all independent restorations even after a partial setting failure.
    local flagOK = true
    if not ok then flagOK = pcall(sim.setBoolProperty,cam,'omitPacket1',before.omit) end
    local angleOK = pcall(sim.setObjectFloatParam,cam,key,before.angle)
    local sizeOK = true
    if resize or not ok then
        sizeOK = pcall(sim.setIntArray2Property,cam,'resolution',{before.width,before.height})
    end
    local after = lens(cam)
    assert(flagOK and angleOK and sizeOK and matches(before,after),'lens restoration failed')
    if not ok then error('shutter acquisition failed: '..tostring(during)) end
    assert(sim.getSimulationTime()==stamp,'unverified shutter')
    lastStamp = stamp
    shutterFailed = false
    return {sensor=cam,stamp=stamp,serial=serial,before=before,during=during,after=after}
end
