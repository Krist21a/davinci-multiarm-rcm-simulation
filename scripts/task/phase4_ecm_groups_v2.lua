-- Disposable, closed-tool timing experiment only. Always execute the original veto.
do
    local full = assert(collisionFree)
    local expected = @EXPECTED@
    local group, active, serial = nil, nil, 0

    local function members(collection, handles)
        local seen = {}
        local list = sim.getCollectionObjects(collection)
        assert(#list==#handles)
        for _,h in ipairs(list) do assert(not seen[h]); seen[h]=true end
        for _,h in ipairs(handles) do assert(seen[h]) end
    end

    local function create(handles)
        local c = sim.createCollection(1)
        for _,h in ipairs(handles) do sim.addItemToCollection(c,sim.handle_single,h,0) end
        members(c,handles)
        return c
    end

    local function prepare(a)
        assert(a.arm=='ecm' and a.tool_shape=='ecm_insertion_visual' and #a.collisionPairs==779)
        local left,right,tail,all,ids,reverse = {},{},{},{},{},{}
        local function register(name,h)
            assert((not ids[name] or ids[name]==h) and (not reverse[h] or reverse[h]==name))
            ids[name]=h
            reverse[h]=name
        end
        local function add(t,name,h)
            if not t[name] then t[#t+1]=h; t[name]=true end
        end
        for _,p in ipairs(a.collisionPairs) do
            local h,k,x,y = p[1],p[2],p[3],p[4]
            register(x,h); register(y,k)
            local key = x..'/'..y
            assert(expected[key] and not all[key] and h~=k)
            all[key]=true
            if string.sub(x,1,4)~='ecm_' then x,y,h,k=y,x,k,h end
            assert(string.sub(x,1,4)=='ecm_')
            if string.sub(y,1,4)=='ecm_' or y=='Patient_Skin' or y=='cart_visual' or y=='TaskBead' then
                tail[#tail+1]=p
            else
                add(left,x,h); add(right,y,k)
            end
        end
        for key in pairs(expected) do assert(all[key]) end
        assert(#left==11 and #right==65 and #tail==64)
        for _,h in ipairs(left) do
            for _,k in ipairs(right) do
                local x,y=reverse[h],reverse[k]
                assert(all[x..'/'..y] or all[y..'/'..x])
            end
        end
        local proxy = setmetatable({collisionPairs=tail},{__index=a})
        return {left=left,right=right,l=create(left),r=create(right),proxy=proxy,arm=a}
    end

    local function beginGroup(index,stamp)
        assert(not active and stamp==sim.getSimulationTime())
        group=group or prepare(arms[index])
        assert(group.arm==arms[index])
        members(group.l,group.left); members(group.r,group.right)
        active={stamp=stamp,rows={}}
        return {#group.left,#group.right,#group.proxy.collisionPairs}
    end

    function phase4GroupBegin(index,stamp)
        local ok,result=pcall(beginGroup,index,stamp)
        if not ok then return {failure=tostring(result)} end
        return result
    end

    function phase4GroupEnd(stamp)
        assert(active and stamp==active.stamp and stamp==sim.getSimulationTime())
        members(group.l,group.left); members(group.r,group.right)
        local rows=active.rows
        active=nil
        return rows
    end

    local function test(a)
        local hit = sim.checkCollision(group.l,group.r)
        assert(hit==0 or hit==1)
        local partial = sim.getSystemTime()
        local passed = full(group.proxy)
        return hit==0 and passed, partial, hit
    end

    collisionFree = function(a)
        if not active or a~=group.arm then return full(a) end
        assert(sim.getSimulationTime()==active.stamp)
        serial=serial+1
        local native,candidate,middle,split,hit
        local start=sim.getSystemTime()
        if serial%2==1 then
            native=full(a)
            middle=sim.getSystemTime()
            candidate,split,hit=test(a)
        else
            candidate,split,hit=test(a)
            middle=sim.getSystemTime()
            native=full(a)
        end
        local finish=sim.getSystemTime()
        active.rows[#active.rows+1]={ordinal=serial,native=native,candidate=candidate,hit=hit,
                                     clock={start,middle,finish,split}}
        return native and candidate
    end
end
