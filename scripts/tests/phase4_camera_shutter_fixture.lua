-- No simulator, pixel input, optical reader or native binary. Use a fresh script for each run.
local function exercise(fault,swap,originalOmit)
    local oldW,oldH = swap and 2560 or 1920,swap and 1920 or 1440
    local oldAngle = math.rad(28)
    local w,h,angle,omit = oldW,oldH,oldAngle,originalOmit
    local stamp,sensor = .25,11
    local renders,publishes,changes,dirty,triggered = 0,0,0,false,false
    local fake = {visionfloatparam_perspective_angle=17}
    local name,nonce = string.rep('a',32),string.rep('b',32)
    local function fail(where)
        if fault==where and not triggered then
            triggered = true
            error('injected '..where)
        end
    end
    function fake.getSimulationTime() return stamp end
    function fake.getVisionSensorRes(c)
        assert(c==sensor)
        return {w,h}
    end
    function fake.getObjectFloatParam(c,k)
        assert(c==sensor and k==17)
        return angle
    end
    function fake.setObjectFloatParam(c,k,v)
        assert(c==sensor and k==17)
        angle = v
        if v==oldAngle then fail('restoreAngle') else fail('angle') end
    end
    function fake.setIntArray2Property(c,k,v)
        assert(c==sensor and k=='resolution')
        changes = changes+1
        w,h = v[1],v[2]
        if changes==1 then fail('size') else fail('restoreSize') end
    end
    function fake.getBoolProperty(c,k)
        assert(c==sensor and k=='omitPacket1')
        return omit
    end
    function fake.setBoolProperty(c,k,v)
        assert(c==sensor and k=='omitPacket1')
        omit = v
        if v then fail('flag') else fail('restoreFlag') end
    end
    function fake.handleVisionSensor(c)
        assert(c==sensor and omit and not dirty)
        assert((w==1920 and h==1440 and angle==math.rad(36)) or
               (w==2560 and h==1920 and angle==math.rad(20)))
        dirty = true
        renders = renders+1
        fail('render')
        if fault=='drift' then stamp = stamp+.05 end
        return fault=='negative' and -1 or 0
    end
    local function bytes(n,token)
        return setmetatable({},{__len=function() return n end,__tostring=function() return token end})
    end
    function fake.getVisionSensorImg(c)
        assert(c==sensor and dirty and omit==originalOmit)
        fail('rgb')
        return bytes(w*h*3,'rgb'),{w,h}
    end
    function fake.getVisionSensorDepth(c,mode)
        assert(c==sensor and mode==1 and dirty and omit==originalOmit)
        fail('depth')
        return bytes(w*h*4,'depth'),{w,fault=='shape' and h-1 or h}
    end
    local env = setmetatable({require=function(s) assert(s=='sim') return fake end,package={}},
                             {__index=_G})
    env.package.loadlib = function(path,symbol)
        assert(path=='test.dll' and symbol=='phase4_camera_local')
        return function(k,n,r,d)
            assert(k==name and n==nonce and r=='rgb' and d=='depth' and dirty)
            publishes = publishes+1
            dirty = false
            fail('publish')
            return true
        end
    end
    assert(load(SHUTTER,'fixture','t',env))()
    env.sysCall_init()
    assert(env.localCameraReady())
    local ok,reply = pcall(env.shutterCapture,sensor,stamp,name,nonce,1,1920,1440)
    assert(w==oldW and h==oldH and angle==oldAngle and omit==originalOmit,'state leak')
    if fault then
        assert(not ok,'missing fault '..fault)
        local count = renders
        assert(not pcall(env.shutterCapture,sensor,stamp,name,nonce,1,1920,1440))
        assert(renders==count)
        return
    end
    assert(ok,reply)
    assert(not env.localCameraReady() and renders==1 and publishes==1)
    assert(changes==(swap and 2 or 0))
    assert(reply.sensor==sensor and reply.stamp==stamp and reply.serial==1)
    assert(reply.before.angle==oldAngle and reply.after.width==oldW and reply.after.omit==originalOmit)
    assert(reply.during.width==1920 and reply.during.omit)
    stamp = stamp+.05
    reply = env.shutterCapture(sensor,stamp,name,nonce,2,2560,1920)
    assert(reply.serial==2 and reply.during.width==2560 and reply.during.angle==math.rad(20))
    assert(w==oldW and h==oldH and angle==oldAngle and omit==originalOmit)
    assert(renders==2 and publishes==2 and changes==2)
    assert(not pcall(env.shutterCapture,sensor,stamp,name,nonce,3,1920,1440))
    assert(renders==2 and publishes==2)
end

for _,fault in ipairs({'angle','size','flag','render','negative','drift','restoreFlag','rgb','depth',
                       'shape','publish','restoreAngle','restoreSize'}) do
    exercise(fault,true,false)
end
for _,swap in ipairs({true,false}) do
    for _,omit in ipairs({true,false}) do exercise(nil,swap,omit) end
end
