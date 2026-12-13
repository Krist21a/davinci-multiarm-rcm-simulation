local function triangle(ax,ay,az,ux,uy,uz,wx,wy,wz)
    local d=ux*wz-uz*wx
    assert(math.abs(d)>1e-16)
    return {{ax,ay,az},{ux,uy,uz},{wx,wy,wz},1/d}
end
local cell={}
local bins={[0]={[0]=cell}}
local n,hits=0,0
local function sample(x,z)
    for _,sign in ipairs({1,-1}) do
        local h=height(bins,{x,0,z},sign)
        hits=hits+(h and 1 or 0)
        n=n+1
    end
end
cell[1]=triangle(0,.001,0,.001,-.0002,0,0,.0001,.001)
sample(0,0)
sample(.0005,.0005)
sample(.0005000000009,.0005)
sample(.000500000002,.0005)
assert(hits==6)
local seed=937
local function rnd()
    seed=seed*16807%2147483647
    return .001*seed/2147483647
end
for _,count in ipairs({1,5,64,250,2500}) do
    cell={}
    bins[0][0]=cell
    for i=1,count do
        local ax,ay,az=rnd(),rnd(),rnd()
        cell[i]=triangle(ax,ay,az,rnd()-ax,rnd()-ay,rnd()-az,rnd()-ax,rnd()-ay,rnd()-az)
    end
    for _=1,1000 do sample(rnd(),rnd()) end
end
assert(n==10008 and hits>1000 and hits<n)
assert(not pcall(phase4Height,'bad',0,0,1))
assert(not pcall(phase4Height,cell.packed,0,0,0))
assert(not pcall(phase4Height,cell.packed,0/0,0,1))
