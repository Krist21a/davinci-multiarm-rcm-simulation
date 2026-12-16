-- Dedicated, read-only station monitor. Not attached to the camera transport.
local sim = require 'sim'

function sysCall_init() end
function stationReady() return true end

function stationPacket(ctrl,cam,stamp,nonce,ids,grip,tips)
    assert(sim.getSimulationTime()==stamp and #nonce==32 and #ids==3 and #grip==6 and #tips==3)
    local wrist,joints,layer,properties = {},{},{},{}
    local matrix = sim.getObjectMatrix(cam,sim.handle_world)
    local stats = sim.callScriptFunction('getRCMStats',ctrl)
    for i=1,3 do
        wrist[i] = sim.callScriptFunction('getWristState',ctrl,ids[i])
        layer[i] = sim.getObjectInt32Param(tips[i],sim.objintparam_visibility_layer)
        properties[i] = sim.getObjectSpecialProperty(tips[i])
    end
    for i=1,6 do joints[i] = sim.getJointPosition(grip[i]) end
    local skins = sim.callScriptFunction('phase4SkinCounts',ctrl)
    assert(sim.getSimulationTime()==stamp)
    return {stamp=stamp,nonce=nonce,ctrl=ctrl,cam=cam,ids=ids,grip=grip,tips=tips,
            matrix=matrix,stats=stats,wrist=wrist,joints=joints,layer=layer,properties=properties,skins=skins}
end
