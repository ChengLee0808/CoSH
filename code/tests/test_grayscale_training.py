"""Regression checks for physical phase scale and grayscale data."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import tifffile
from scipy.io import savemat
import torch
from data.SH_dataset import SHDataset
from util.util import vgg_preprocess

class GrayscaleTrainingTests(unittest.TestCase):
    def test_phase_amplitudes_survive_and_constant_intensity_is_finite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ['images', 'targets', 'ref', 'label_ref']:
                (root/name).mkdir()
            for sample, amplitude in [(1, 5.), (2, 10.)]:
                tifffile.imwrite(root/'images'/f'{sample}.tiff', np.zeros((16,16),np.uint8))
                savemat(root/'targets'/f'{sample}.mat', {'phase_all': np.full((16,16),amplitude)})
            for name in ['ref','label_ref']:
                tifffile.imwrite(root/name/'reference.tiff', np.zeros((16,16),np.uint8))
            opt = SimpleNamespace(phase_scale_rad=25.,phase_mat_key='phase_all',lambda_phys=0.)
            ds = SHDataset(opt,str(root),transform=None,split=1)
            a,b = ds[0],ds[1]
            self.assertTrue(torch.allclose(a['image'],torch.full((1,16,16),.2)))
            self.assertTrue(torch.allclose(b['image'],2*a['image']))
            for sample in [a,b]:
                for name in ['label','image','ref','label_ref']:
                    self.assertEqual(sample[name].shape,(1,16,16))
                    self.assertTrue(torch.isfinite(sample[name]).all())
            savemat(root/'targets'/'2.mat', {'phase_all': np.full((16,16),26.)})
            with self.assertRaisesRegex(ValueError,'exceeds fixed'):
                ds[1]

    def test_vgg_preprocess_remains_one_channel_and_differentiable(self):
        phase = torch.tensor([[[[-.5,.5]]]],requires_grad=True)
        normalized = vgg_preprocess(phase,vgg_normal_correct=True)
        self.assertEqual(normalized.shape,phase.shape)
        normalized.sum().backward()
        self.assertTrue(torch.allclose(phase.grad,torch.full_like(phase,127.5)))

if __name__ == '__main__':
    unittest.main()
