        -- Open a through-hole in each live centre facet, retaining a strip
        -- along each of its three edges. The same indexed boundary loop
        -- feeds the positive skin, reversed negative skin and closed walls.
        -- The physical constraints, incident faces and release rule stay in
        -- the original solver. No point samples, colour codes or overlays.
        local material={}
        local function face(a,b,c)
            material[#material+1]=a
            material[#material+1]=b
            material[#material+1]=c
        end
        for j=1,#idx,3 do
            local a,b,c=idx[j],idx[j+1],idx[j+2]
            if a%T.nu==11 then
                assert(T.nu==24 and T.nv==14 and T.seamMode and b%24==12)
                local outer={a,b,c}
                local inner={}
                for k,v in ipairs(outer) do
                    local x=T.x[v+1]
                    local y=T.x[outer[k%3+1]+1]
                    local z=T.x[outer[(k+1)%3+1]+1]
                    inner[k]=n
                    n=n+1
                    for d=1,3 do
                        local mid=0.80*x[d]+0.10*(y[d]+z[d])
                        verts[#verts+1]=mid+half[d]
                        back[#back+1]=mid-half[d]
                    end
                end
                for k=1,3 do
                    local nextKey=k%3+1
                    face(outer[k],outer[nextKey],inner[nextKey])
                    face(outer[k],inner[nextKey],inner[k])
                end
            else
                face(a,b,c)
            end
        end
        idx=material
        indices[1]=idx
