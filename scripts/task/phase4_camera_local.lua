-- One temporary camera reader. No motion, rendering or access to task state.
local sim = require 'sim'
local publish = assert(package.loadlib('@MODULE@','phase4_camera_local'))
local serial = 0

function sysCall_init() end

function localCameraReady()
    return serial == 0
end

function localCameraRead(cam, name, nonce, seq, width, height)
    assert(seq == serial + 1 and #name == 32 and #nonce == 32)
    local stamp = sim.getSimulationTime()
    local rgb, size = sim.getVisionSensorImg(cam)
    local z, zsize = sim.getVisionSensorDepth(cam, 1)
    assert(size[1] == width and size[2] == height and zsize[1] == width and zsize[2] == height)
    assert(#rgb == width*height*3 and #z == width*height*4)
    assert(publish(name,nonce,tostring(rgb),tostring(z)))
    assert(sim.getSimulationTime() == stamp)
    serial = seq
    return stamp, serial
end
