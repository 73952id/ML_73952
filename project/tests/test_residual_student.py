import unittest
import torch
from project.src.student_candidate import StudentCNNV2
from project.src.distill_residual import kd_loss


class ResidualStudentTests(unittest.TestCase):
    def test_distillation_gradients_and_normalization_state(self):
        torch.set_num_threads(4)
        model=StudentCNNV2(2.,3.)
        x=torch.randn(2,3,1,64,216)
        teacher=torch.randn(2,8,requires_grad=True)
        output=model(x)
        self.assertEqual(tuple(output.shape),(2,8))
        loss=kd_loss(output,teacher,torch.tensor([0,1]));loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.features[0].weight.grad.abs().sum()),0)
        self.assertIsNone(teacher.grad)
        model.eval();replica=StudentCNNV2();replica.load_state_dict(model.state_dict());replica.eval()
        with torch.inference_mode():torch.testing.assert_close(model(x),replica(x))


if __name__=='__main__':unittest.main()
