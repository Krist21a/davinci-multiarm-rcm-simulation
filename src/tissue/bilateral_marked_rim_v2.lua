-- The unmarked renderer owns slots 1 and 2 (skin and rim). The certificate
-- uses slot 2 for the first left bank. Extrude the original live topology
-- once, preserving all top inks and keeping the underside unprinted.
do
    local drawMarks=drawTemporalMaterial
    function drawTemporalMaterial()
        assert(T and T.layer and not T.p.visualGap)
        local surface={}
        for _,tr in ipairs(T.tri) do
            if T.springs[tr[4]].alive and T.springs[tr[5]].alive and T.springs[tr[6]].alive then
                for k=1,3 do surface[#surface+1]=tr[k]-1 end
            end
        end
        local plain=expandLayer
        expandLayer=function(verts,indices)
            local skin={surface}
            local ink,top=T.colors[2],#surface
            assert(#indices>2 and #indices[2]>0 and top>0)
            plain(verts,skin)
            local rimColor=T.colors[2]
            T.colors[2]=ink
            assert(#surface==2*top and #skin[2]>0)
            for i=top+1,#surface do
                indices[1][#indices[1]+1]=surface[i]
            end
            local rim=#indices+1
            indices[rim],T.colors[rim]=skin[2],rimColor
        end
        local ok,result=pcall(drawMarks)
        expandLayer=plain
        if not ok then error(result) end
        return result
    end
end
