            -- The registered ECM looks at the negative-normal side. Reverse
            -- triangle winding and use the existing extruded vertices there.
            local n=#T.x
            for _,band in ipairs(indices) do
                for j=1,#band,3 do
                    band[j],band[j+1],band[j+2]=band[j+2]+n,band[j+1]+n,band[j]+n
                end
            end
            for i=1,top do
                indices[1][#indices[1]+1]=surface[i]
            end
