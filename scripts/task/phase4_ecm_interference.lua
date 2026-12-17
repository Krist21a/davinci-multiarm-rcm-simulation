-- Operate on detached shape copies in a stopped, disposable scene only.
local catalog=@BOXES@
local margin=@PAD@
local abs=math.abs
local shapes={}
local used={}
@EXTENT@

function bindDetached(i,original,h)
    assert(shapeReaderReady() and not shapes[i] and h~=original and not used[h])
    assert(sim.getObjectAlias(original)==catalog[i].name and sim.getObjectType(h)==sim.object_shape_type)
    assert(sim.getObjectParent(h)==-1 and sim.getObjectChild(h,0)==-1)
    extent(catalog[i],h)
    shapes[i]=h
    used[h]=true
    return readMesh(h,sim.getObjectAlias(h))
end

local function place(i,desired)
    local h=assert(shapes[i])
    assert(used[h] and sim.getObjectParent(h)==-1 and sim.getObjectChild(h,0)==-1)
    sim.setObjectMatrix(h,sim.handle_world,desired)
    local b,m=extent(catalog[i],h)
    for j=1,12 do assert(abs(m[j]-desired[j])<1e-9) end
    return b,m
end

function compareDetached(i,j,poses)
    assert(shapeReaderReady() and i~=j and #poses==4 and #shapes==79)
    local keep=catalog[i].name=='Patient_Skin' or catalog[j].name=='Patient_Skin'
    local rows={}
    for k,t in ipairs(poses) do
        local u,a=place(i,t[1])
        local v,b=place(j,t[2])
        local overlap=@OVERLAP@
        local direct=sim.checkCollision(shapes[i],shapes[j])
        assert(direct==0 or direct==1)
        local test=0
        if keep or overlap then test=sim.checkCollision(shapes[i],shapes[j]) end
        rows[k]={left=a,right=b,overlap=overlap,kept=keep or overlap,actual=direct,candidate=test}
    end
    assert(shapeReaderReady())
    return rows
end
