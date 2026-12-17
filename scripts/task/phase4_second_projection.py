"""Diagnostic projection from two closed, near camera exposures. No motion interface."""
import numpy as np

from phase4_second_approach import stage,check,confirm,reading,geo,distance


def project(proposal,frames,rows,station,model,limits):
    proof = confirm(proposal,frames,rows,station,model)
    projections = []
    for frame,row in zip(frames,rows,strict=True):
        sample = reading(frame,row,geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,)),model)
        a,b,q = sample['u'],sample['v'],sample['q']
        sx,sz = stage.orientation(model,a,b)
        # Preserve the measured position of the fifth-row diagonal and the original 0.10 mm setback.
        line = -np.column_stack((sx,np.cross(sz,sx),sz))@model.blade_local()[0][0]
        check(line@b>.009,'unsuitable bisector')
        offset = .5*(.0015*sample['pitch']-.0001)*float(line@a)/float(line@b)
        goal = sample['target']+offset*a
        check(geo.in_limits(q,limits,3.) and (goal-sample['tip'])@b>.0002,'invalid closed start')
        record = stage.project(model,limits,q,goal,sx,sz,sample['front'],a,b,True)
        check(record['closed_mm']==0. and record['loss_mm']==0. and record['start_q']==row['q']
              and geo.in_limits(np.asarray(record['hypothetical_q']),limits,3.),'invalid projected pose')
        projections.append(dict(record,offset_mm=1000.*offset))
    difference = distance(np.asarray(projections[0]['target_m']),np.asarray(projections[1]['target_m']))
    check(difference<=.05,'inconsistent second projection')
    return dict(repeat_mm=difference,proof=proof,projections=projections)
