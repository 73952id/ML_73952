"""QAT graph compatibility, full gradient flow, frozen BN, real conversion."""
import unittest
import torch
from project.src.data import ROOT
from project.src.mn10_student import MN10Student
from project.src.mn10_qat import prepare, convert, freeze_statistics, SOURCE_SHA, sha256


class TestQAT(unittest.TestCase):
    def test_real_conversion_and_first_layer_gradient(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.quantized.engine='fbgemm'
        pretrained=ROOT/'data/mn10_as_mels64.pt'
        if not pretrained.exists():pretrained=ROOT/'data/mn10_qat/pretrained.pt'
        source=MN10Student(pretrained)
        weights=ROOT/'.runtime/qat_source/weights.pt'
        if not weights.exists():weights=ROOT/'results/student_mn10_distillation/weights.pt'
        self.assertEqual(sha256(weights),SOURCE_SHA)
        source.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        model=prepare(source)
        model.train();freeze_statistics(model)
        means={n:b.clone() for n,b in model.named_buffers() if 'running_mean' in n or 'running_var' in n}
        x=torch.randn(1,3,1,64,500)
        model(x).square().mean().backward()
        first=next(p for n,p in model.backbone.named_parameters() if 'weight' in n and p.ndim==4)
        self.assertIsNotNone(first.grad)
        self.assertTrue(torch.isfinite(first.grad).all())
        self.assertGreater(float(first.grad.abs().sum()),0.)
        for n,b in model.named_buffers():
            if n in means:torch.testing.assert_close(b,means[n],rtol=0,atol=0)
        real=convert(model)
        with torch.inference_mode():
            out=real(x)
            self.assertEqual(tuple(out.shape),(1,8))
            self.assertTrue(torch.isfinite(out).all())
            script=torch.jit.freeze(torch.jit.trace(real,x))
            torch.testing.assert_close(script(x),out)


if __name__=='__main__':unittest.main()
