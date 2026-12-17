-- Independent, read-only station comparison. Never use the first reader's sample as input.
local sim=require 'sim'
local serial=0
local tokens={}
function sysCall_init() end
function mirrorReady() return serial==0 end

function stationMirror(ctrl,cam,stamp,nonce,ids,grip,tips,serialWanted)
    assert(serialWanted==serial+1 and type(nonce)=='string' and #nonce==32 and not tokens[nonce])
    assert(stamp==sim.getSimulationTime() and #grip==6 and #tips==3 and #ids==3)
    tokens[nonce]=true
    serial=serialWanted
    local skins=sim.callScriptFunction('phase4SkinCounts',ctrl)
    local properties,layer,joints,wrist={},{},{},{}
    for i=3,1,-1 do properties[i]=sim.getObjectSpecialProperty(tips[i]) end
    for i=3,1,-1 do layer[i]=sim.getObjectInt32Param(tips[i],sim.objintparam_visibility_layer) end
    for i=6,1,-1 do joints[i]=sim.getJointPosition(grip[i]) end
    for i=3,1,-1 do wrist[i]=sim.callScriptFunction('getWristState',ctrl,ids[i]) end
    local stats=sim.callScriptFunction('getRCMStats',ctrl)
    local matrix=sim.getObjectMatrix(cam,sim.handle_world)
    assert(sim.getSimulationTime()==stamp)
    return serial,{skins=skins,properties=properties,layer=layer,joints=joints,wrist=wrist,stats=stats,
                   matrix=matrix,ids=ids,grip=grip,tips=tips,nonce=nonce,stamp=stamp,ctrl=ctrl,cam=cam}
end
