import unittest
import torch
import numpy as np
from project.src.distill import kd_loss,threshold_for_goal


class DistillationTests(unittest.TestCase):
    def test_loss_updates_student_not_teacher(self):
        student=torch.randn(6,8,requires_grad=True)
        teacher=torch.randn(6,8,requires_grad=True)
        original=teacher.detach().clone()
        loss=kd_loss(student,teacher,torch.arange(6))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(student.grad.abs().sum()),0)
        self.assertIsNone(teacher.grad)
        torch.testing.assert_close(original,teacher.detach())

    def test_original_goal_and_ties(self):
        p=np.full((400,8),.1/7);p[:,0]=.9
        labels=np.r_[np.zeros(320,int),np.ones(80,int)]
        self.assertEqual(threshold_for_goal(p,labels),.9)
        labels=np.r_[np.zeros(319,int),np.ones(81,int)]
        self.assertEqual(threshold_for_goal(p,labels),1.01)


if __name__=='__main__':unittest.main()
