-- Appended to the retained WORK lens. Only the auxiliary optical sequence is new.
local extra, previousStamp = 0, -1
local required = {0,2,2,2,3,4,5,6,7,8}
local normal = {width=640,height=480,angle=math.rad(70),omit=false}
local wide = {width=1280,height=960,angle=math.rad(70),omit=true}
local detail = {width=2560,height=1920,angle=math.rad(20),omit=true}

local function readRole(cam,stamp,name,nonce,desired)
    sim.setObjectFloatParam(cam,key,desired.angle)
    sim.setIntArray2Property(cam,'resolution',{desired.width,desired.height})
    sim.setBoolProperty(cam,'omitPacket1',true)
    local during = lens(cam)
    assert(same(during,desired) and sim.getSimulationTime()==stamp)
    local prepared = sim.getSystemTime()
    local count = sim.handleVisionSensor(cam)
    local rendered = sim.getSystemTime()
    assert(type(count)=='number' and count>=0 and same(lens(cam),desired) and sim.getSimulationTime()==stamp)
    local rgb,size = sim.getVisionSensorImg(cam)
    local depth,zsize = sim.getVisionSensorDepth(cam,1)
    assert(size[1]==desired.width and size[2]==desired.height)
    assert(zsize[1]==desired.width and zsize[2]==desired.height)
    local n = desired.width*desired.height
    assert(#rgb==3*n and #depth==4*n)
    local read = sim.getSystemTime()
    assert(publish(name,nonce,tostring(rgb),tostring(depth)))
    assert(same(lens(cam),desired) and sim.getSimulationTime()==stamp)
    return during,prepared,rendered,read,sim.getSystemTime()
end

function roleCapture(cam,stamp,name,nonce,seq)
    assert(not poisoned)
    poisoned = true
    local start = sim.getSystemTime()
    assert(seq==extra+1 and seq<=#required and serial==required[seq])
    assert(#name==32 and #nonce==32 and name~=nonce)
    local paired = seq==3 or seq==4
    assert(stamp>=0 and stamp>last and stamp==sim.getSimulationTime())
    assert((paired and stamp==previousStamp) or (not paired and stamp>previousStamp))
    local before = lens(cam)
    assert((seq==1 and not active and same(before,normal)) or
           (seq>1 and active and active.cam==cam and same(before,working)))
    local ok,during,prepared,rendered,read,sent = pcall(readRole,cam,stamp,name,nonce,seq==4 and detail or wide)
    local flag = pcall(sim.setBoolProperty,cam,'omitPacket1',before.omit)
    local angle = pcall(sim.setObjectFloatParam,cam,key,before.angle)
    local size = pcall(sim.setIntArray2Property,cam,'resolution',{before.width,before.height})
    local after = lens(cam)
    assert(flag and angle and size and same(before,after) and stamp==sim.getSimulationTime())
    if not ok then error('aborted role exposure: '..tostring(during)) end
    extra,previousStamp,poisoned = seq,stamp,false
    return {sensor=cam,stamp=stamp,serial=seq,work=serial,before=before,during=during,after=after,
            seconds={prepare=prepared-start,render=rendered-prepared,read=read-rendered,
                     transfer=sent-read,finish=sim.getSystemTime()-sent}}
end
