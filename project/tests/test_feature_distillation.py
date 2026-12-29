import unittest
import torch
from project.src.student_candidate import StudentCNNV2
from project.src.feature_distillation import forward_with_features, teacher_clip_features, feature_loss


class FeatureDistillationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_feature_training_preserves_deployed_forward(self):
        student = StudentCNNV2(2., 3.).eval()
        x = torch.randn(2, 3, 1, 64, 216)
        logits, clips = forward_with_features(student, x)
        torch.testing.assert_close(logits, student(x))
        self.assertEqual(clips.shape, (2, 3, 2048))
        projector = torch.nn.Linear(2048, 768)
        target = torch.randn(2, 3, 768, requires_grad=True)
        loss = feature_loss(projector(clips), target)
        loss.backward()
        self.assertGreater(float(student.features[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(projector.weight.grad.abs().sum()), 0)
        self.assertIsNone(target.grad)
        self.assertFalse(any('projector' in k for k in student.state_dict()))

    def test_teacher_target_is_exact_frozen_layer_mixture(self):
        layers = torch.randn(2, 3, 13, 768, requires_grad=True)
        weights = torch.randn(13, requires_grad=True)
        target = teacher_clip_features(layers, weights)
        expected = (torch.nn.functional.layer_norm(layers, (768,)) * weights.softmax(0)[None, None, :, None]).sum(2)
        torch.testing.assert_close(target, expected)
        self.assertFalse(target.requires_grad)
        self.assertLess(float(feature_loss(target, 10 * target)), 1e-6)
        with self.assertRaises(ValueError):
            feature_loss(target, target[:, :1])


if __name__ == '__main__':
    unittest.main()
