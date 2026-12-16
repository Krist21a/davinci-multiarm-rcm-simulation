"""Keep more distance from the observed entrance without increasing the first travel budget."""
from unittest.mock import patch

import numpy as np

import phase4_first_stage as stage
from phase4_first_stage import check,geo,segment,ADJUSTED,ORDER,STEPS


def reserve(front,v,goal,cap):
    check(cap==.003,'first step only')
    start,end,loss = segment(front,v,goal,cap)
    ideal = geo.array(front,(3,))-.001*geo.array(v,(3,))
    ray = end-start
    ray /= np.linalg.norm(ray)
    amount = min(.0001,max(0.,float((start-ideal)@ray)),max(0.,.00015-.001*loss))
    a,b = start-amount*ray,end-amount*ray
    shortened = float(np.linalg.norm(b-goal))
    check((a-ideal)@v>=-1.e-12 and shortened<=.00015 and np.linalg.norm(a-ideal)<=.00035
          and np.linalg.norm(b-a)<=cap and (b-goal)@v<=1.e-12,'insufficient reserve')
    return a,b,1000.*shortened


class Sequence(stage.Sequence):
    def local(self,tag,stamp,q,digest,call):
        if tag in ('near','verify'):
            with patch.object(stage,'segment',reserve):
                return super().local(tag,stamp,q,digest,call)
        return super().local(tag,stamp,q,digest,call)
