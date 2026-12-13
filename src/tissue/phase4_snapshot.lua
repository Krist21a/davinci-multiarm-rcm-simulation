-- One read transaction per safety-monitor callback. The step loop, contact
-- solver, drawing, tool commands and checks are unchanged.
function phase4Snapshot(left,right)
    assert(T and #T.x==336 and #T.springs==1219 and left~=right)
    local function arm(i)
        return {contacts=getBilateralContacts(i),matrix=sim.getObjectMatrix(arms[i].tcp,sim.handle_world)}
    end
    return {stamp=sim.getSimulationTime(),nodes=sim.packDoubleTable(tissueNodes()),
            edges=sim.packUInt16Table(tissueConstraints()),stats=tissueStats(),
            left=arm(left),right=arm(right)}
end
