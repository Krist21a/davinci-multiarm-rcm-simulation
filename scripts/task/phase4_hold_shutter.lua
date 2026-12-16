-- Appended to the retained WORK camera in a disposable scene. No motion interface.
local wideSerial, wideLast = 0, -1
local hd = {width=1280,height=960,angle=math.rad(70),omit=true}
local normal = {width=640,height=480,angle=math.rad(70),omit=false}

local function wideRead(cam,stamp,name,nonce)
    sim.setObjectFloatParam(cam,key,hd.angle)
    sim.setIntArray2Property(cam,'resolution',{hd.width,hd.height})
    sim.setBoolProperty(cam,'omitPacket1',true)
    assert(same(lens(cam),hd) and sim.getSimulationTime()==stamp)
    local prepared = sim.getSystemTime()
    local count = sim.handleVisionSensor(cam)
    local rendered = sim.getSystemTime()
    local during = lens(cam)
    assert(type(count)=='number' and count>=0 and same(during,hd) and sim.getSimulationTime()==stamp)
    local rgb,size = sim.getVisionSensorImg(cam)
    local depth,zsize = sim.getVisionSensorDepth(cam,1)
    assert(size[1]==hd.width and size[2]==hd.height and zsize[1]==hd.width and zsize[2]==hd.height)
    assert(#rgb==hd.width*hd.height*3 and #depth==hd.width*hd.height*4)
    assert(publish(name,nonce,tostring(rgb),tostring(depth)))
    assert(same(lens(cam),hd) and sim.getSimulationTime()==stamp)
    return during,prepared,rendered,sim.getSystemTime()
end

function holdWideCapture(cam,stamp,name,nonce,seq)
    assert(not poisoned)
    poisoned = true
    local start = sim.getSystemTime()
    assert(seq==wideSerial+1 and seq<=8 and serial==(seq==1 and 0 or seq))
    assert(#name==32 and #nonce==32 and name~=nonce)
    assert(stamp>=0 and stamp>last and stamp>wideLast and stamp==sim.getSimulationTime())
    local before = lens(cam)
    assert((seq==1 and not active and same(before,normal)) or
           (seq>1 and active and active.cam==cam and same(before,working)))
    local ok,during,prepared,rendered,sent = pcall(wideRead,cam,stamp,name,nonce)
    local flag = pcall(sim.setBoolProperty,cam,'omitPacket1',before.omit)
    local fov = pcall(sim.setObjectFloatParam,cam,key,before.angle)
    local size = pcall(sim.setIntArray2Property,cam,'resolution',{before.width,before.height})
    local after = lens(cam)
    assert(flag and fov and size and same(before,after) and stamp==sim.getSimulationTime())
    if not ok then error('aborted HOLD shutter: '..tostring(during)) end
    wideSerial,wideLast,poisoned = seq,stamp,false
    return {sensor=cam,stamp=stamp,serial=seq,work=serial,before=before,during=during,after=after,
            seconds={prepare=prepared-start,render=rendered-prepared,transfer=sent-rendered,
                     finish=sim.getSystemTime()-sent}}
end
