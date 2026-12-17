-- Applies only to the two registered ECM transitions. Other commands remain native.
-- Bindings and box operations below come from the sealed 576-pose comparison.
do
    local native=setRCMTarget
    local parity=@PARITY@
@PREPARE@
@EXTENT@
    local last,number=nil,0

    local function rigid(m)
        local a,b,c,d,e,f,g,h,i=m[1],m[2],m[3],m[5],m[6],m[7],m[9],m[10],m[11]
        assert(#m==12 and abs(a*a+b*b+c*c-1)<=1e-8 and abs(d*d+e*e+f*f-1)<=1e-8
               and abs(g*g+h*h+i*i-1)<=1e-8 and abs(a*d+b*e+c*f)<=1e-8
               and abs(a*g+b*h+c*i)<=1e-8 and abs(d*g+e*h+f*i)<=1e-8
               and a*(e*i-f*h)+b*(f*g-d*i)+c*(d*h-e*g)>0)
    end

    local function matches(p,yaw,pitch,insertion)
        return p and abs(p[1]-yaw)<1e-10 and abs(p[2]-pitch)<1e-10 and abs(p[3]-insertion)<1e-10
    end

    local function filtered(a)
        if #active.rows==0 then
            group=group or prepare(a)
            assert(group.arm==a)
            checkBinding(group)
            for i,h in ipairs(group.handles) do
                assert(sim.getObjectAlias(h)==catalog[i].name)
            end
        end
        assert(sim.getSimulationTime()==active.stamp and #active.rows<9)
        local b,matrices={},{}
        for i,c in ipairs(catalog) do
            b[i],matrices[i]=extent(c,group.handles[i])
            rigid(matrices[i])
        end
        local kept,selection={},{}
        for _,p in ipairs(group.rows) do
            local u,v=b[p[1]],b[p[2]]
            if p[4][3]=='Patient_Skin' or p[4][4]=='Patient_Skin' or (@OVERLAP@) then
                kept[#kept+1]=p[4]
                selection[#selection+1]=p[3]
            end
        end
        assert(#kept>=10)
        -- Only collisionPairs is different. Preserve original order, diagnostics and port test.
        local proxy=setmetatable({collisionPairs=kept},{__index=a,__newindex=a})
        local ok=reference(proxy)
        assert(type(ok)=='boolean')
        active.rows[#active.rows+1]={selection=selection,matrices=matrices,accepted=ok}
        return ok
    end

    collisionFree=function(a)
        if not active or a~=active.arm then return reference(a) end
        if not active.filtered then
            local ok=reference(a)
            active.rows[#active.rows+1]={accepted=ok}
            return ok
        end
        local success,ok=pcall(filtered,a)
        if not success then
            -- A normal collision refusal triggers the original per-step and command rollbacks.
            a.lastCollision='invalid ECM geometry'
            active.fault=tostring(ok)
            return false
        end
        return ok
    end

    function setRCMTarget(index,yaw,pitch,insertion)
        local a=arms[index]
        if not a or a.arm~='ecm' or not finite(yaw) or not finite(pitch) or not finite(insertion) then
            return native(index,yaw,pitch,insertion)
        end
        local goal={yaw,pitch,insertion}
        local forward=matches(a.lastTarget,3,0,.08) and matches(goal,0,4.5,.088)
        local back=matches(a.lastTarget,0,4.5,.088) and matches(goal,3,0,.08)
        if not forward and not back then return native(index,yaw,pitch,insertion) end
        assert(not active)
        number=number+1
        local use=parity==2 or (math.floor((number-1)/2)+parity)%2==0
        active={arm=a,stamp=sim.getSimulationTime(),filtered=use,serial=number,forward=forward,rows={}}
        local accepted=native(index,yaw,pitch,insertion)
        last,active=active,nil
        last.arm=nil
        last.accepted=accepted
        return accepted
    end

    function phase4RouteEvidence()
        assert(last and not active and last.stamp==sim.getSimulationTime())
        return last
    end
end
