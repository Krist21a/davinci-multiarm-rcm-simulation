-- Exercise the real hinge and guide order on non-coplanar sheet nodes.
-- Keep state values from each callback in every step, not just the endpoint.
sysCall_init()
auto=false
local function trial(band,fast)
    useFast=fast
    tissueCreate{nu=24,nv=14,spacing=.001,origin={0,0,0},u={0,0,1},v={1,0,0},
                 seam_mode='surface',guide_band_m=band,pretension=.08}
    for k,x in ipairs(T.x) do
        if not T.pinned[k] then x[2]=.00018*math.sin(.18*k) end
    end
    local log={}
    local tick=0
    local callback=contactProject
    contactProject=function()
        callback()
        tick=tick+1
        -- Prescribed motions of the two outer nodes are a numerical
        -- perturbation, not evidence of actual jaw contact or motion.
        T.x[145][2]=.00045*math.sin(tick*.1)
        T.x[168][2]=.00039*math.cos(tick*.13)
        log[tick]=string.pack('<ddd',table.unpack(T.x[204]))
    end
    local function trace(index)
        local row={}
        for _,x in ipairs(T.x) do row[#row+1]=string.pack('<ddd',table.unpack(x)) end
        for _,s in ipairs(T.springs) do row[#row+1]=s.alive and '1' or '0' end
        return table.concat(row)..string.pack('<iii',T.torn,T.cut,T.seamReleases)
    end
    local states={}
    for i=1,12 do
        if i==6 or i==10 then
            stub.positions.a2_j1={-.002,0,0}
            stub.positions.a2_j2={-.002,0,0}
            stub.positions.a2_tcp={i==6 and .004 or .008125,0,0}
            assert(setGrip(2,.5))
            assert(setGrip(2,0))
        end
        tissueStep()
        states[i]=trace(i)
    end
    contactProject=callback
    assert(T.cut>0 and tick==144)
    return table.concat(states),table.concat(log)
end
for _,band in ipairs({.0001,.0005,.0015,false}) do
    local a,b=trial(band or nil,false)
    local x,y=trial(band or nil,true)
    assert(a==x and b==y,'projection mismatch')
end
