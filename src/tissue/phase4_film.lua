-- The grip tabs are at full thickness for six columns on each side.
-- Smooth symmetric transition to a homogeneous central working film.
local function edgeColumn(k)
    local x=(k-1)%24
    return math.min(x,23-x)
end
local function filmThickness(k,h)
    local j=edgeColumn(k)
    if j<=5 then return h end
    if j>=9 then return .000100 end
    local t=(j-5)/4
    return h+(.000100-h)*t*t*(3-2*t)
end
