import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import torch

from data import DATA, Corpus, read, sha
from model import Block, LM
from polynomial import CUBIC, JORDAN, PE, ROLES, Amo, iterate, scalar
from training import C, Optim, active_errors, norm_jump, permit, probe_bank, ratio, static_calendar


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(11)

    def test_svd_polynomial_oracle(self):
        for shape in [(7,7),(3,13),(13,3)]:
            x = torch.randn(*shape, dtype=torch.float64)
            u,s,vh = torch.linalg.svd(x, full_matrices=False)
            for coef, safe in [(JORDAN,1.),(PE,1.01),(CUBIC,1.)]:
                values = s/(x.norm()*safe+1e-7)
                for c in coef:
                    values = scalar(values,c)
                got,_ = iterate(x, float(x.norm()), coef, safe_scale=safe)
                torch.testing.assert_close(got,(u*values)@vh,atol=2e-10,rtol=2e-10)
        self.assertAlmostEqual(PE[0][0], 8.2373124905, places=8)

    def test_effective_rank_and_zero(self):
        x = torch.diag(torch.tensor([4.,2.,0.,0.]))
        x5,x4=iterate(x,float(x.norm()),JORDAN,True)
        report=active_errors(x,x4,x5)
        self.assertEqual(report["rank"],2)
        self.assertTrue(torch.equal(x5[2:],torch.zeros_like(x5[2:])))
        z=torch.zeros(4,7)
        after,prev=iterate(z,0,JORDAN,True)
        self.assertIsNone(ratio(after,prev,torch.ones(7,2)))

    def test_blind_probe_counterexample(self):
        v=torch.tensor([[1.],[1.]])
        before=torch.eye(2)
        after=before+torch.tensor([[1.,-1.],[0.,0.]])
        self.assertEqual(ratio(after,before,v),0.)
        self.assertGreater(float((after-before).norm()/after.norm()),0.5)

    def test_guards(self):
        self.assertFalse(permit(0.1,0.4,0.2))
        self.assertFalse(permit(0.2,0.18,0.2))
        for r in [None,math.inf,math.nan]:
            self.assertFalse(permit(r,None,0.2))
        self.assertTrue(permit(0.1,None,0.2))
        self.assertTrue(norm_jump(2.01,1.))
        self.assertTrue(norm_jump(0.4,1.))
        self.assertFalse(norm_jump(1.5,1.))
        self.assertTrue(norm_jump(0.,1.))

    def test_static_exact_for_every_quota(self):
        for q in range(19):
            s = static_calendar({"a":["x","y","z"]},{"a":q},6)
            self.assertEqual(sum(sum(x) for x in s.values()),q)

    def test_per_head_clip(self):
        b=Block(C)
        b.peaks=torch.tensor([400.,5.,100.,200.])
        old=[m.weight.detach().clone() for m in (b.q,b.k,b.v)]
        self.assertEqual(b.clip_heads(100),2)
        for m,o in zip((b.q,b.k),old):
            factors=(100/b.peaks.clamp_min(100)).sqrt()
            torch.testing.assert_close(m.weight.reshape(4,64,256),o.reshape(4,64,256)*factors[:,None,None])
        torch.testing.assert_close(b.v.weight,old[-1])

    def test_causality_and_parameters(self):
        m=LM(C)
        d=torch.randint(100,(1,10))
        other=d.clone()
        other[:,6:]+=100
        with torch.no_grad():
            torch.testing.assert_close(m(d)[:,:6],m(other)[:,:6])
        self.assertTrue(10_000_000<=sum(p.numel() for p in m.parameters())<=50_000_000)
        self.assertEqual(len(m.matrices()),24)
        a=probe_bank(m.matrices()); b=probe_bank(m.matrices())
        for k in a:
            self.assertTrue(torch.equal(a[k],b[k]))

    def test_split_identity_batches(self):
        manifest=read(DATA/"manifest.json")
        digests=[]
        for k,p in manifest["splits"].items():
            self.assertEqual(sha((DATA/(k+".bin")).read_bytes()),p["sha256"])
            digests.extend(f["sha256"] for f in p["files"])
        self.assertEqual(len(digests),len(set(digests)))
        data=Corpus("docs","train")
        self.assertTrue(np.array_equal(data.batches(10,2,4,64),data.batches(10,2,4,64)))

    def test_zero_invalid_and_window_timing(self):
        small={**C,"width":8,"ff":16,"heads":2,"blocks":1}
        m=LM(small)
        opt=Optim(m,"adaptive",0.001,2.,None,None)
        for p in m.parameters():
            p.grad=torch.zeros_like(p)
        self.assertEqual(len(opt.step(1)["zero"]),6)
        for p in m.matrices().values():
            p.grad.fill_(0.1)
        self.assertFalse(opt.step(5)["short"])
        second=opt.step(6)
        self.assertEqual(len(second["short"]),6)
        self.assertFalse(opt.step(9)["short"])
        next(iter(m.matrices().values())).grad.fill_(torch.nan)
        with self.assertRaises(FloatingPointError):
            opt.step(10)

    def test_amo_transfer_budget(self):
        a=Amo()
        for i,r in enumerate(ROLES):
            a.records[r]=[.0001+(i*.0008)]*2
        for s in [5,6]:
            a.prepare(s)
            self.assertEqual(sum(len(c) for c in a.schedules.values()),30)
            self.assertTrue(all(3<=len(c)<=7 for c in a.schedules.values()))


if __name__=="__main__":
    unittest.main(verbosity=2)
