-- Appended to the staged controller, in the lexical scope of arms, wrists and T.
local initBase = sysCall_init
function sysCall_init()
    initBase()
    hold()
end

local function copy(value)
    if type(value) ~= 'table' then return value end
    local result = {}
    for k,v in pairs(value) do result[k] = copy(v) end
    return result
end

local saved
function v1Begin(i, jaw)
    if saved or not arms[i] or not T then return false end
    local a = arms[i]
    local s = {i=i, pose=snapshotPoseState(a), q={}, grip=a.gripAngle}
    local function remember(h)
        local q = sim.getJointPosition(h)
        assert(finite(q))
        s.q[h] = q
    end
    for _,h in ipairs(a.handles) do remember(h) end
    remember(a.insertion)
    if a.arm ~= 'ecm' then
        assert(wrists[i].available)
        for _,h in ipairs(wrists[i].handles) do remember(h) end
        for _,h in ipairs(a.grip) do remember(h) end
        local entry = INSTRUMENTS[a.arm]
        if entry.hinge_slide then remember(sim.getObject('/'..entry.hinge_slide)) end
    end
    if jaw then
        s.sheet, s.armed, s.contacts = copy(T), copy(cutArmed), copy(contactState())
    end
    saved = s
    return true
end

function v1Commit()
    if not saved then return false end
    saved = nil
    return true
end

function v1Rollback()
    if not saved then return false end
    local s, a = saved, arms[saved.i]
    hold()
    for h,q in pairs(s.q) do sim.setJointPosition(h,q) end
    restorePoseState(a,s.pose,true)
    a.gripAngle = s.grip
    if s.sheet then
        s.sheet.shapes = T.shapes
        T, cutArmed = s.sheet, s.armed
        contactState(s.contacts)
        render()
    end
    for h,q in pairs(s.q) do
        local value = sim.getJointPosition(h)
        if not finite(value) or math.abs(value-q)>1e-8 then return false end
    end
    saved = nil
    return true
end

function v1Encoders()
    local q = {}
    local function sample(h)
        local value = sim.getJointPosition(h)
        assert(finite(value))
        q[#q+1] = value
    end
    for i,a in ipairs(arms) do
        for _,h in ipairs(a.handles) do sample(h) end
        sample(a.insertion)
        if a.arm ~= 'ecm' then
            assert(wrists[i].available)
            for _,h in ipairs(wrists[i].handles) do sample(h) end
            for _,h in ipairs(a.grip) do sample(h) end
        end
    end
    return q
end

function v1Checks()
    local rows = getRCMStats()
    for i,a in ipairs(arms) do
        assert(#a.collisionPairs > 0, "missing arm collision coverage")
        rows[i].clear = checkArmCollision(i)
        rows[i].shaft = sim.getObjectMatrix(a.shaft,sim.handle_world)
        if a.arm ~= 'ecm' then rows[i].wrist=getWristState(i) end
    end
    return rows
end

-- Static instrument calibration at reset, before the coupon exists.
function v1WristSigns(i)
    return wrists[i].signs
end
