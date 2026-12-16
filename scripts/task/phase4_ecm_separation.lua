-- Temporary instrumentation for closed-tool comparison only. Both vetoes always apply.
do
    local reference=assert(collisionFree)
    local catalog=@BOXES@
    local expected=@PAIRS@
    local margin=@PAD@
    local group,active,ordinal=nil,nil,0
    local abs=math.abs

    local function prepare(a)
        assert(a.arm=='ecm' and a.tool_shape=='ecm_insertion_visual' and #a.collisionPairs==779)
        local names,ids,handles,seen={},{},{},{}
        for i,c in ipairs(catalog) do
            assert(not names[c.name])
            names[c.name]=i
        end
        local function bind(h,name)
            local i=assert(names[name])
            assert((not ids[h] or ids[h]==i) and (not handles[i] or handles[i]==h))
            ids[h]=i
            handles[i]=h
            return i
        end
        local rows,skin,other={},{},{}
        local left,right,tail={},{},0
        for _,p in ipairs(a.collisionPairs) do
            local h,k,x,y=p[1],p[2],p[3],p[4]
            local index=assert(expected[x..'/'..y])
            assert(not seen[index] and h~=k)
            seen[index]=true
            local first,second=bind(h,x),bind(k,y)
            local item={first,second,index,p}
            rows[#rows+1]=item
            if x=='Patient_Skin' or y=='Patient_Skin' then skin[#skin+1]=p
            else other[#other+1]=item end
            if x:sub(1,4)~='ecm_' then x,y=y,x end
            assert(x:sub(1,4)=='ecm_')
            if y:sub(1,4)=='ecm_' or y=='Patient_Skin' or y=='cart_visual' or y=='TaskBead' then
                tail=tail+1
            else
                left[x]=true
                right[y]=true
            end
        end
        local function count(t)
            local n=0
            for _ in pairs(t) do n=n+1 end
            return n
        end
        assert(#catalog==79 and count(handles)==79 and #skin==10 and #other==769)
        assert(count(left)==11 and count(right)==65 and tail==64 and count(seen)==779)
        return {arm=a,handles=handles,rows=rows,other=other,counts={count(left),count(right),tail},
                ports=setmetatable({collisionPairs=skin},{__index=a})}
    end

    local function checkBinding(g)
        assert(#g.arm.collisionPairs==779)
        for i,r in ipairs(g.rows) do
            local p=g.arm.collisionPairs[i]
            assert(p==r[4] and p[1]==g.handles[r[1]] and p[2]==g.handles[r[2]])
            assert(p[3]==catalog[r[1]].name and p[4]==catalog[r[2]].name)
        end
    end

    function phase4GroupBegin(index,stamp)
        assert(not active and stamp==sim.getSimulationTime())
        group=group or prepare(arms[index])
        assert(group.arm==arms[index])
        checkBinding(group)
        active={stamp=stamp,rows={}}
        return group.counts
    end

    function phase4GroupEnd(stamp)
        assert(active and stamp==active.stamp and stamp==sim.getSimulationTime())
        checkBinding(group)
        local samples=active.rows
        active=nil
        return samples
    end

    -- The simulator supplies new object transforms and oriented boxes at each interpolation.
    -- Each row of the object matrix projects the three half-axes onto one world axis.
    local function extent(c,h)
        local s,p=sim.getShapeBB(h)
        for i=1,3 do assert(abs(s[i]-c.size[i])<=1e-10) end
        for i=1,7 do assert(abs(p[i]-c.pose[i])<=1e-10) end
        local m=sim.getObjectMatrix(h,sim.handle_world)
        local b,d={},c.axes
        for i=1,3 do
            local j=4*i
            local x,y,z=m[j-3],m[j-2],m[j-1]
            local v=x*p[1]+y*p[2]+z*p[3]+m[j]
            local r=abs(x*d[1]+y*d[4]+z*d[7])+abs(x*d[2]+y*d[5]+z*d[8])
                    +abs(x*d[3]+y*d[6]+z*d[9])+margin
            assert(abs(v)<100 and r>=margin and r<100)
            b[i]=v-r
            b[i+3]=v+r
        end
        return b,m
    end

    local function measure(a)
        local b,matrices={},{}
        for i,c in ipairs(catalog) do
            b[i],matrices[i]=extent(c,group.handles[i])
        end
        local kept,selection={},{}
        for _,p in ipairs(group.other) do
            local u,v=b[p[1]],b[p[2]]
            if u[4]>=v[1] and v[4]>=u[1] and u[5]>=v[2] and v[5]>=u[2] and u[6]>=v[3] and v[6]>=u[3] then
                kept[#kept+1]=p[4]
                selection[#selection+1]=p[3]
            end
        end
        local split=sim.getSystemTime()
        local ordinary=reference(setmetatable({collisionPairs=kept},{__index=a}))
        local narrow=sim.getSystemTime()
        local ports=reference(group.ports)
        return {ok=ordinary and ports,ordinary=ordinary,ports=ports,split=split,narrow=narrow,
                matrices=matrices,selection=selection}
    end

    collisionFree=function(a)
        if not active or a~=group.arm then return reference(a) end
        assert(active.stamp==sim.getSimulationTime())
        ordinal=ordinal+1
        local start,mid,actual,probe=sim.getSystemTime()
        if ordinal%2==1 then
            actual=reference(a)
            mid=sim.getSystemTime()
            probe=measure(a)
        else
            probe=measure(a)
            mid=sim.getSystemTime()
            actual=reference(a)
        end
        probe.clock={start,mid,sim.getSystemTime()}
        probe.ordinal=ordinal
        probe.actual=actual
        active.rows[#active.rows+1]=probe
        return actual and probe.ok
    end
end
