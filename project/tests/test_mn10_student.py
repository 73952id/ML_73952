import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from project.src.data import ROOT
from project.src.mn10_student import MN10Student
from project.src.feature_distillation import feature_loss


class MN10StudentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        self.weights = ROOT / 'data/mn10_as_mels64.pt'
        if not self.weights.exists():
            self.weights = ROOT / 'data/student_mn10_distillation/pretrained.pt'
        self.assertTrue(self.weights.is_file(), 'Pinned pretrained weights required')

    def test_prefix_cache_parity_freezing_and_gradient_flow(self):
        torch.manual_seed(42)
        model = MN10Student(self.weights).eval()
        x = torch.randn(1, 3, 1, 64, 500)
        with torch.no_grad():
            maps = model.prefix(x.flatten(0, 1)).reshape(1, 3, 160, 2, 16)
            torch.testing.assert_close(model(x), model.from_maps(maps)[0])
        prefix_state = {k: v.clone() for k, v in model.prefix.state_dict().items()}
        bn_state = {k: v.clone() for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
        model.train()
        self.assertFalse(model.prefix.training)
        self.assertTrue(all(not m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        projector = torch.nn.Linear(960, 768)
        logits, features = model.from_maps(maps)
        target = torch.randn(1, 3, 768, requires_grad=True)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([2])) + feature_loss(projector(features), target)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(all(p.grad is None for p in model.prefix.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.tail.parameters() if p.grad is not None), 0)
        self.assertGreater(float(projector.weight.grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        optimizer.step()
        for key, value in prefix_state.items():
            torch.testing.assert_close(model.prefix.state_dict()[key], value, atol=0, rtol=0)
        for key, value in bn_state.items():
            torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
        model.eval()
        with torch.inference_mode():
            export = torch.jit.trace(model, x)
            torch.testing.assert_close(export(x.repeat(2, 1, 1, 1, 1)), model(x.repeat(2, 1, 1, 1, 1)), atol=1e-5, rtol=1e-4)
        self.assertFalse(any('projector' in k for k in export.state_dict()))

    def test_completed_fit_guard_prevents_data_access(self):
        from project.src import distill_mn10
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / 'results/student_mn10_distillation'
            out.mkdir(parents=True)
            (out / 'fit_started.json').write_text('{}')
            with patch.object(distill_mn10, 'ROOT', root), patch.object(distill_mn10, 'manifest', side_effect=AssertionError('No data access allowed')):
                with self.assertRaises(RuntimeError):
                    distill_mn10.run()


if __name__ == '__main__':
    unittest.main()
