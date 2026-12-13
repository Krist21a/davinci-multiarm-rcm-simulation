local function height(bins,p,sign)
    local row=bins[math.floor(1000*p[1])]
    local cell=row and row[math.floor(1000*p[3])]
    if not cell then return nil end
    if not cell.packed then
        local packed={}
        for j,t in ipairs(cell) do
            local a,u,w=t[1],t[2],t[3]
            packed[j]=string.pack('dddddddddd',a[1],a[2],a[3],u[1],u[2],u[3],w[1],w[2],w[3],t[4])
        end
        cell.packed=table.concat(packed)
    end
    local result=phase4Height(cell.packed,p[1],p[3],sign)
    if compareHeight then
        local ref=originalHeight(bins,p,sign)
        assert(ref==result and (ref==nil or string.pack('d',ref)==string.pack('d',result)))
    end
    return result
end
