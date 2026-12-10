import unittest
import torch
from models.physics import SHForward, PhysicsConsistencyLoss, normalize_intensity


class CompactContractTests(unittest.TestCase):
    def test_intensity_affine_scale_and_batch_independence(self):
        torch.manual_seed(12)
        image=torch.rand(2,1,19,17,dtype=torch.float64)
        normalized=normalize_intensity(image)
        torch.testing.assert_close(normalize_intensity(image*255+17),normalized)
        torch.testing.assert_close(normalized[0],normalize_intensity(image[:1])[0])
        self.assertTrue(torch.equal(normalize_intensity(torch.ones_like(image)),torch.zeros_like(image)))

    def test_stored_target_has_one_propagation_and_no_target_gradient(self):
        cfg=dict(shape=[17,19],target_shape=[16,16],fft_shape=[33,37],num_lenses=4,
            wavelength_m=920e-9,pixel_size_m=8.58e-6,focal_length_m=.0443,
            phase_to_radians=25,phase_sampling='full_extent_bilinear',
            lens_edge_policy='source_zero_phase',propagation_backend='compact',
            target_mode='stored_intensity',intensity_mode='source_minmax',
            intensity_sampling='full_extent_bilinear',simulation_gain=1,
            amplitude=dict(kind='ones',justification='synthetic'),pupil=dict(kind='ones',justification='synthetic'))
        optical=SHForward(cfg)
        loss=PhysicsConsistencyLoss(optical,mode='pixel_l1')
        phase=(torch.randn(2,1,8,8)*.1).requires_grad_()
        gt=torch.randn_like(phase).requires_grad_()
        target=torch.rand(2,1,16,16,requires_grad=True)
        calls=[]
        optical.register_forward_hook(lambda *args:calls.append(1))
        value=loss(phase,gt,target_intensity=target)
        self.assertEqual(len(calls),1)
        value.backward()
        self.assertIsNone(gt.grad)
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(phase.grad).all())
        self.assertGreater(phase.grad.abs().sum().item(),0)
        torch.testing.assert_close(value,loss(phase,gt+100,target_intensity=target))
        with self.assertRaises(ValueError): loss(phase,gt)


if __name__=='__main__': unittest.main()
