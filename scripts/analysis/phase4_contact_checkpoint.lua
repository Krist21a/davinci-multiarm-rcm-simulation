-- Offline force-free adapter for a sealed second-return snapshot. No scene or actuation.
-- S holds the original jaw geometry, contact state, sheet and prescribed TCP matrices.
local F, tick = S.start, 0
local function transform(m,p)
    local x,y,z=p[1],p[2],p[3]
    return {m[1]*x+m[2]*y+m[3]*z+m[4], m[5]*x+m[6]*y+m[7]*z+m[8],
            m[9]*x+m[10]*y+m[11]*z+m[12]}
end
local function inverse(m)
    local v={m[1],m[5],m[9],0,m[2],m[6],m[10],0,m[3],m[7],m[11],0}
    local p=transform(v,{-m[4],-m[8],-m[12]})
    v[4],v[8],v[12]=p[1],p[2],p[3]
    return v
end
arms={{arm='psm1',tcp=1,grip={1,1}},{arm='psm3',tcp=2,grip={2,2}}}
hasInstrumentCapability=function() return true end
sim={handle_world=-1, getSimulationTime=function() return tick end,
     getJointPosition=function(i) return S.jaw[i] end,
     getObjectMatrix=function(i,t)
         if t==-1 then return F[i] end
         return {1,0,0,0,0,1,0,0,0,0,1,0}
     end,
     getShapeMesh=function(i) return S.mesh[i][1],S.mesh[i][2] end,
     getMatrixInverse=inverse, multiplyVector=transform}
render=function() end
tissueCreate(S.sheet)
assert(T.p.iterations==12 and #T.x==336 and #T.springs==1219)
T.x,T.prev=S.x,S.previous
local count=0
for _,s in ipairs(T.springs) do
    local a,b=math.min(s.a,s.b)-1,math.max(s.a,s.b)-1
    if a%24==11 and a<24*5 and (b-a==1 or b-a==25) then
        s.alive=false
        count=count+1
    end
end
assert(count==10)
for i=1,2 do
    assert(configureContact(i,2*i-1,2*i,S.layer,S.mu))
    local g=snapshotGrip(i)
    for _,c in ipairs(S.contacts[i]) do
        g.active[c.node+1],g.admitted[c.node+1]=c.local_xyz,true
    end
end
contactBegin()
-- Reconstruct single-face admission only within the original half-layer limits.
for i=1,2 do
    local g=snapshotGrip(i)
    for k,x in ipairs(T.x) do
        local p=transform(g.inv,x)
        local lo,hi=snapshotSpan(g,p)
        if not T.pinned[k] and lo and lo+g.h/2-1e-12<=p[2] and p[2]<=hi-g.h/2+1e-12 then
            g.admitted[k]=true
        end
    end
end
local out={}
for i,pose in ipairs(poses) do
    F,tick=pose,i
    tissueStep()
    local line={T.torn,T.maxStrain}
    local function push(value) line[#line+1]=string.format('%.17g',value) end
    for arm=1,2 do
        local cs=getBilateralContacts(arm)
        push(#cs)
        for _,c in ipairs(cs) do
            push(c.node)
            push(c.lower)
            push(c.upper)
            for j=1,3 do push(c.local_xyz[j]) end
        end
    end
    for _,p in ipairs(T.x) do
        for j=1,3 do push(p[j]) end
    end
    out[i]=table.concat(line,' ')
end
return table.concat(out,'\n')
