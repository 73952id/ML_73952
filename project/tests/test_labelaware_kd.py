import unittest
import torch
from project.src.distillation_loss_candidate import teacher_correct_only_kd
from project.src.distill import kd_loss


class LabelAwareKDTests(unittest.TestCase):
    def test_correct_teacher_preserves_original_loss(self):
        x=torch.randn(8,8,requires_grad=True);teacher=torch.randn(8,8)
        labels=teacher.argmax(1)
        torch.testing.assert_close(teacher_correct_only_kd(x,teacher,labels),kd_loss(x,teacher,labels))

    def test_wrong_teacher_uses_hard_loss(self):
        x=torch.randn(8,8,requires_grad=True);teacher=torch.randn(8,8,requires_grad=True)
        labels=(teacher.detach().argmax(1)+1)%8
        loss=teacher_correct_only_kd(x,teacher,labels)
        torch.testing.assert_close(loss,torch.nn.functional.cross_entropy(x,labels,label_smoothing=.05))
        loss.backward();self.assertIsNone(teacher.grad);self.assertGreater(float(x.grad.abs().sum()),0)

    def test_mixed_batch_keeps_each_row_weight(self):
        x=torch.randn(2,8,requires_grad=True);teacher=torch.randn(2,8)
        labels=teacher.argmax(1);labels[1]=(labels[1]+1)%8
        expected=(kd_loss(x[:1],teacher[:1],labels[:1])+torch.nn.functional.cross_entropy(x[1:],labels[1:],label_smoothing=.05))/2
        torch.testing.assert_close(teacher_correct_only_kd(x,teacher,labels),expected)


if __name__=='__main__':unittest.main()
