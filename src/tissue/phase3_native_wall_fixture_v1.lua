-- Isolated optical control only. Set the initial defect once, without
-- touching the cutter, counters, severity limits, or the solver.
do
    local prepared=false
    function prepareWallControl(mask)
        assert(not prepared and T and T.seamMode and T.nu==24 and T.nv==14)
        assert(T.layer and not T.p.visualGap and T.cut==0 and T.torn==0)
        assert(mask==0 or mask==31 or mask==63 or mask==127)
        for _,s in ipairs(T.springs) do assert(s.alive) end
        local bonds={}
        for j=0,3 do
            local tr=T.tri[2*(23*j+11)+1]
            assert(tr[1]==24*j+12 and tr[2]==tr[1]+1 and tr[3]==tr[1]+25)
            bonds[#bonds+1]=tr[4]
            if j<3 then bonds[#bonds+1]=tr[6] end
        end
        prepared=true
        local count=0
        for i,k in ipairs(bonds) do
            if math.floor(mask/2^(i-1))%2==1 then
                T.springs[k].alive=false
                count=count+1
            end
        end
        return count
    end
end
