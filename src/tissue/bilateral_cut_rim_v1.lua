        -- Only the first half of idx describes the top surface. Create
        -- side walls on all remaining boundary edges, including the slit.
        local count,edges={},{}
        local function visit(a,b)
            local key=math.min(a,b)*n+math.max(a,b)
            if not count[key] then edges[#edges+1]={a,b,key} end
            count[key]=(count[key] or 0)+1
        end
        for j=1,#idx/2,3 do
            visit(idx[j],idx[j+1])
            visit(idx[j+1],idx[j+2])
            visit(idx[j+2],idx[j])
        end
        for _,edge in ipairs(edges) do
            if count[edge[3]]==1 then side(edge[1],edge[2]) end
        end
