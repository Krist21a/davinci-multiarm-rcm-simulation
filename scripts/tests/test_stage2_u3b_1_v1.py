from pathlib import Path
import math
import os
import sys
import unittest

import numpy as np
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
from s1b_planes_v4 import planes
import s2u3b_protocol as parent_protocol
import s2u3b1_protocol as protocol
from s2u3b1_planes import bank_neighborhoods, planes_with_quality


def offsets(mask,p,r):
    x,y=p
    x0,y0=np.maximum(0,np.floor(p-r).astype(int))
    x1,y1=np.ceil(p+r).astype(int)+1
    yy,xx=np.where(mask[y0:y1,x0:x1])
    xy=np.column_stack((xx+x0,yy+y0))
    return xy[np.sum((xy-p)**2,axis=1)<=r*r]


def scene():
    yy,xx=np.mgrid[0:70,0:80]
    z=1/(10.+.012*xx-.008*yy)
    mask=np.zeros((70,80),np.uint8)
    mask[:,:40]=2;mask[:,40:]=3
    z=z.copy();z[22,21]+=.02;z[35,59]=np.nan;z[48,62]=0;z[10,3]+=.02
    xy=np.array([[[20.,20.],[60.,20.]],[[20.,35.],[60.,35.]],[[20.,50.],[60.,50.]],[[2.,8.],[60.,8.]]])
    k=np.array([457.2,457.2,40.,35.])
    valid=np.ones(4,bool)
    return mask,z,xy,k,valid


def reference_quality(mask,z,xy,k,valid,out):
    residual=[];fractions=[];rad=max(1,round(6*float(k[0])/457.2))
    for b in range(2):
        bank=ndimage.binary_erosion(mask==b+2)
        for j in np.flatnonzero(valid):
            if not np.isfinite(out[j]).all():continue
            p=xy[j,b];pix=offsets(bank,p,rad)
            ds=z[pix[:,1],pix[:,0]];sel=np.isfinite(ds)&(ds>0);ds=ds[sel];pix=pix[sel]
            if len(ds)<5:continue
            near=abs(ds-np.median(ds))<=.003
            if near.sum()<5:continue
            A=np.column_stack((pix-p,np.ones(len(ds))));coef=np.linalg.lstsq(A[near],1/ds[near],rcond=None)[0]
            inv=A@coef
            if (inv<=0).any():continue
            e=ds-1/inv;centre=np.median(e[near]);mad=np.median(abs(e[near]-centre))
            keep=near&(abs(e-centre)<=max(.0001,min(.003,3*1.4826*mad)))
            if keep.sum()>=5:
                residual.append(float(np.median(abs(e[keep])))*1000);fractions.append(keep.mean())
    return (float(np.median(residual)),float(np.mean(fractions))) if residual else None


class PlaneQualityTests(unittest.TestCase):
    def assertSamePoints(self,actual,expected):
        self.assertTrue(np.array_equal(np.isfinite(actual),np.isfinite(expected)))
        finite=np.isfinite(actual)
        self.assertTrue(np.array_equal(actual[finite],expected[finite]))

    def test_bitwise_points_and_nan_mask_against_frozen_planes(self):
        mask,z,xy,k,valid=scene()
        actual,quality=planes_with_quality(mask,z,xy,k,valid)
        expected=planes(mask,z,xy,k,valid)
        self.assertSamePoints(actual,expected)
        self.assertGreater(np.isfinite(actual).sum(),0)
        self.assertIsNotNone(quality)

    def test_quality_matches_historical_first_fit_formula_on_bilateral_pairs(self):
        mask,z,xy,k,valid=scene()
        actual,quality=planes_with_quality(mask,z,xy,k,valid)
        expected=reference_quality(mask,z,xy,k,valid,actual)
        self.assertIsNotNone(expected)
        self.assertAlmostEqual(quality[0],expected[0],places=12)
        self.assertAlmostEqual(quality[1],expected[1],places=15)

    def test_rank_deficient_support_is_rejected(self):
        mask=np.zeros((40,40),np.uint8);mask[10:30,10:13]=2;mask[10:30,20:23]=3
        z=np.full((40,40),.1)
        xy=np.array([[[11.,20.],[21.,20.]]])
        out,quality=planes_with_quality(mask,z,xy,np.array([457.2,457.2,20.,20.]),np.ones(1,bool))
        self.assertFalse(np.isfinite(out).any())
        self.assertIsNone(quality)


class BankNeighborhoodTests(unittest.TestCase):
    def test_all_pixels_match_edt_for_nonempty_banks_including_borders(self):
        mask=np.zeros((9,11),np.uint8);mask[0,0]=2;mask[8,10]=3;mask[4,0]=2;mask[0,10]=3
        for r in (1,2,3):
            expected=np.stack([ndimage.distance_transform_edt(mask!=b)<=math.sqrt(2)*r for b in (2,3)])
            np.testing.assert_array_equal(bank_neighborhoods(mask,r),expected)

    def test_ceil_rounded_disk_is_demonstrably_wrong(self):
        mask=np.zeros((5,5),np.uint8);mask[2,2]=2
        correct=bank_neighborhoods(mask,1)[0]
        rad=math.ceil(math.sqrt(2));y,x=np.ogrid[-rad:rad+1,-rad:rad+1]
        wrong=ndimage.binary_dilation(mask==2,structure=(x*x+y*y<=rad*rad))
        self.assertFalse(correct[2,4])
        self.assertTrue(wrong[2,4])
        self.assertNotEqual(bool(correct[2,4]),bool(wrong[2,4]))

    def test_absent_banks_are_explicitly_false(self):
        mask=np.zeros((7,7),np.uint8)
        self.assertFalse(bank_neighborhoods(mask,2).any())
        mask[3,3]=2
        out=bank_neighborhoods(mask,2)
        self.assertTrue(out[0].any())
        self.assertFalse(out[1].any())


class ProtocolGuardTests(unittest.TestCase):
    def test_oof_cal_val_locked_splits_and_model_write_flags(self):
        for mode in ('oof','cal','val'):
            g=protocol.Boundary(mode)
            for heldout in ('H1_holdout','H2_confirm'):
                path=str(protocol.io.DATA/heldout/'mock')
                with self.assertRaises(PermissionError):g('open',(path,'rb',0))
                with self.assertRaises(PermissionError):g('os.listdir',(path,))
            allowed=protocol.PHASES[mode]
            for split in set(protocol.io.NS)-{allowed}:
                with self.assertRaises(PermissionError):
                    g('open',(str(protocol.io.DATA/split/'mock'),'rb',0))
            checkpoint=str(parent_protocol.MODEL/'mock_checkpoint.pt')
            flags=os.O_WRONLY|os.O_CREAT
            with self.assertRaises(PermissionError):g('open',(checkpoint,'wb',flags))


if __name__=='__main__':
    unittest.main()
