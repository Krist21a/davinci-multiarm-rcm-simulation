-- Staged only in the uncut engineering fixture. All lengths in metres.
-- The working faces are the actual moving meshes, in the current TCP frame.
-- Project along jaw opening (Y), using a 1 mm spatial hash in the XZ plane.
local contactBegin,contactProject,contactEnd,contactStats
do
    local grips={}
    local function faces(handle,tcp)
        local v,indices=sim.getShapeMesh(handle)
        local m=sim.getObjectMatrix(handle,tcp)
        local points,bins={},{}
        for i=1,#v,3 do
            points[#points+1]=sim.multiplyVector(m,{v[i],v[i+1],v[i+2]})
        end
        for i=1,#indices,3 do
            local a,b,c=points[indices[i]+1],points[indices[i+1]+1],points[indices[i+2]+1]
            local u,w=vsub(b,a),vsub(c,a)
            local d=u[1]*w[3]-u[3]*w[1]
            if math.abs(d)>1e-16 then
                local t={a,u,w,1/d}
                local function bin(op,k) return math.floor(1000*op(a[k],b[k],c[k])) end
                for x=bin(math.min,1),bin(math.max,1) do
                    bins[x]=bins[x] or {}
                    for z=bin(math.min,3),bin(math.max,3) do
                        local cell=bins[x][z] or {}
                        cell[#cell+1]=t
                        bins[x][z]=cell
                    end
                end
            end
        end
        assert(next(bins),'empty contact mesh')
        return bins
    end

    local function height(bins,p,sign)
        local row=bins[math.floor(1000*p[1])]
        local cell=row and row[math.floor(1000*p[3])]
        if not cell then return nil end
        local y
        for _,t in ipairs(cell) do
            local a,u,w,inv=t[1],t[2],t[3],t[4]
            local x,z=p[1]-a[1],p[3]-a[3]
            local r=(x*w[3]-z*w[1])*inv
            local s=(z*u[1]-x*u[3])*inv
            if r>=-1e-9 and s>=-1e-9 and r+s<=1+1e-9 then
                local h=a[2]+r*u[2]+s*w[2]
                if not y or sign*h<sign*y then y=h end
            end
        end
        return y
    end

    local function span(g,p)
        local hi=height(g.top,p,1)
        local lo=height(g.bottom,p,-1)
        if hi and lo and lo<p[2] and p[2]<hi then return lo,hi end
    end

    function configureContact(i,top,bottom,h,mu)
        if not T or not arms[i] or not hasInstrumentCapability(i,'grasp_tissue')
           or not finite(h) or h<=0 or not finite(mu) or mu<0 or top==bottom
           or (T.layer and h~=T.layer) then return false end
        T.layer=h
        grips[i]={upper=top,lower=bottom,h=h,mu=mu,admitted={},active={},report={}}
        return true
    end

    resetContacts=function() grips={} end

    function tissueGrasp(i)
        if not hasInstrumentCapability(i,'grasp_tissue') then return -1 end
        return grips[i] and #grips[i].report or 0
    end

    function tissueRelease(i)
        local g=grips[i]
        grips[i]=nil
        return g and #g.report or 0
    end

    function getBilateralContacts(i)
        return grips[i] and grips[i].report or {}
    end

    function invalidateAperture(i)
        -- Never report a stale grip between a joint command and the next step.
        local g=grips[i]
        if g then g.active,g.report={},{} end
    end

    contactBegin=function()
        for i,arm in ipairs(arms) do
            local g=grips[i]
            if g then
                local q,r=sim.getJointPosition(arm.grip[1]),sim.getJointPosition(arm.grip[2])
                assert(finite(q) and finite(r),'invalid jaw angle')
                if g.q~=q or g.r~=r then
                    g.top=faces(g.upper,arm.tcp)
                    g.bottom=faces(g.lower,arm.tcp)
                    g.q,g.r=q,r
                end
                g.m=sim.getObjectMatrix(arm.tcp,sim.handle_world)
                g.inv=sim.getMatrixInverse(g.m)
                -- An edge must first enter between OPEN jaws. Never capture
                -- by approaching with closed jaws or by crossing a back face.
                local inside={}
                for k,x in ipairs(T.x) do
                    if not T.pinned[k] then
                        local p=sim.multiplyVector(g.inv,x)
                        local lo,hi=span(g,p)
                        if lo and (g.admitted[k] or (lo+g.h/2<=p[2] and p[2]<=hi-g.h/2)) then
                            inside[k]=true
                        end
                    end
                end
                g.admitted,g.sliding=inside,{}
            end
        end
    end

    local function project(g,k)
        local p=sim.multiplyVector(g.inv,T.x[k])
        local lo,hi=span(g,p)
        if not lo then g.admitted[k]=nil;return end
        local squeeze=g.h-(hi-lo)
        if squeeze<=0 then
            -- A single face can push normally but cannot exert traction.
            p[2]=math.max(lo+g.h/2,math.min(hi-g.h/2,p[2]))
        else
            local ref=g.sliding[k] or g.active[k]
            if ref then
                -- PBD Coulomb approximation. Two compressible half layers
                -- share the squeeze. Tangential correction is bounded by
                -- friction times total normal compression, even at rest.
                local dx,dz=ref[1]-p[1],ref[3]-p[3]
                local distance=math.sqrt(dx*dx+dz*dz)
                local scale=math.min(1,g.mu*squeeze/math.max(distance,1e-15))
                local trial={p[1]+scale*dx,p[2],p[3]+scale*dz}
                local l,h=span(g,trial)
                if l and h-l<g.h then
                    p,lo,hi=trial,l,h
                    -- Do not take a second step toward a slipping reference
                    -- just because the PBD solver has more iterations left.
                    if scale<1 then g.sliding[k]=trial end
                end
            end
            p[2]=(hi+lo)/2
        end
        T.x[k]=sim.multiplyVector(g.m,p)
    end

    contactProject=function()
        for i=1,#arms do
            local g=grips[i]
            if g then
                for k in pairs(g.admitted) do project(g,k) end
            end
        end
    end

    contactEnd=function()
        T.offsets={}
        for i=1,#arms do
            local g=grips[i]
            if g then
                g.active,g.report={},{}
                for k,x in ipairs(T.x) do
                    if g.admitted[k] then
                        local p=sim.multiplyVector(g.inv,x)
                        local lo,hi=span(g,p)
                        if lo and p[2]-lo<g.h/2-1e-10 and hi-p[2]<g.h/2-1e-10 then
                            assert(not T.offsets[k],'shared sheet contact')
                            T.offsets[k]=vmul({g.m[2],g.m[6],g.m[10]},(hi-lo)/2)
                            g.active[k]=p
                            g.report[#g.report+1]={node=k-1,local_xyz=p,lower=lo,upper=hi}
                        end
                    end
                end
            end
        end
    end

    contactStats=function()
        local counts={}
        for i,g in pairs(grips) do counts[arms[i].arm]=#g.report end
        for _,p in pairs(T.pinned) do assert(not p.arm,'legacy pin in contact fixture') end
        return counts
    end

    -- Extrude the uncut coupon from the model's mid-surface. At loaded
    -- nodes the two endpoints coincide with the opposing mesh hits.
    expandLayer=function(verts,indices)
        if not T.layer then return end
        local n=#T.x
        local half=vmul(guideAxis,T.layer/2)
        for k,x in ipairs(T.x) do
            local offset=T.offsets[k] or half
            for d=1,3 do
                verts[3*k-3+d]=x[d]+offset[d]
                verts[3*(n+k)-3+d]=x[d]-offset[d]
            end
        end
        local idx=indices[1]
        for j=1,#idx,3 do
            idx[#idx+1]=idx[j+2]+n
            idx[#idx+1]=idx[j+1]+n
            idx[#idx+1]=idx[j]+n
        end
        local rim={}
        local function side(a,b)
            for _,v in ipairs({a,a+n,b,b,a+n,b+n}) do rim[#rim+1]=v end
        end
        for i=0,T.nu-2 do side(i,i+1);side(n-1-i,n-2-i) end
        for j=0,T.nv-2 do
            side((j+1)*T.nu,j*T.nu)
            side((j+1)*T.nu-1,(j+2)*T.nu-1)
        end
        indices[2]=rim
        T.colors[2]={0.62,0.24,0.29}
    end
end
