"""Run: python -m unittest discover -s tests -v.

Optical numbers below come from the supplied source's system-configuration comment.
Test grid size is synthetic; it is NOT a calibration of images_sys.
"""
import ast
import argparse
import os
import json
import contextlib
import shutil
import uuid
import types
import unittest
from pathlib import Path

import numpy as np
import torch

from models.physics import SHForward, PhysicsConsistencyLoss


@contextlib.contextmanager
def workspace_fixture():
    # Avoid Windows sandbox ACLs on tempfile's owner-only directories.
    parent = Path(__file__).resolve().parents[1] / '.physics-validation'
    parent.mkdir(exist_ok=True)
    root = parent / ('fixture-' + uuid.uuid4().hex)
    root.mkdir()
    try:
        yield str(root)
    finally:
        if root.resolve().parent != parent.resolve():
            raise RuntimeError('Fixture cleanup escaped its workspace directory')
        shutil.rmtree(root)


def config(size=32):
    return dict(shape=[size, size], wavelength_m=920e-9, pixel_size_m=7.8e-6,
                focal_length_m=44.3e-3, num_lenses=16, phase_to_radians=50.,
                phase_sampling='native', amplitude={'kind': 'source_gaussian', 'w0_m': 3e-3},
                pupil={'kind': 'ones', 'justification': 'Synthetic source equivalence test'},
                intensity_mode='source_peak', target_mode='propagated_gt',
                simulation_gain=1., calibration_note='Synthetic regression only')


def encoder():
    from models.networks.correspondence import AdaptiveFeatureGenerator
    opt = argparse.Namespace(featEnc_kernel=3, nef=2, norm_E='instance',
                             norm_G='spadeinstance3x3', spade_ic=1, PONO=False)
    return AdaptiveFeatureGenerator(opt)


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)

    def test_phase_feature_gradient_and_batch_independence(self):
        optical = SHForward(config())
        loss = PhysicsConsistencyLoss(optical, encoder())
        loss.train()
        self.assertFalse(loss.extractor.training)
        phase = (torch.randn(2, 1, 32, 32) * .01).requires_grad_()
        target = torch.zeros_like(phase).requires_grad_()
        actual = loss(phase, target)
        actual.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(actual))
        self.assertTrue(torch.isfinite(phase.grad).all())
        self.assertGreater(phase.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in loss.extractor.parameters()))
        torch.testing.assert_close(optical(phase)[0:1], optical(phase[0:1]))
        self.assertEqual(loss(torch.zeros_like(phase), target).item(), 0.)
        with torch.no_grad():
            decreased = loss(phase - 1e-7 * phase.grad, target)
        self.assertLess(decreased.item(), actual.item())

    def test_model_loss_accounting_and_disabled_branch(self):
        from models.pix2pix_model import Pix2PixModel
        model = Pix2PixModel.__new__(Pix2PixModel)
        torch.nn.Module.__init__(model)
        model.opt = argparse.Namespace(gpu_ids=[], lambda_phys=.2, physics_only=False)
        phase = torch.nn.Parameter(torch.randn(1, 1, 32, 32) * .01)
        model.register_parameter('test_phase', phase)
        def existing(this, *args):
            return {'base': this.test_phase.square().mean()}, {'fake_image': this.test_phase}
        model.compute_generator_loss = types.MethodType(existing, model)
        model.physics_loss = PhysicsConsistencyLoss(SHForward(config()), mode='pixel_l1')
        model.physics_active = True
        data = {k: torch.zeros_like(phase) for k in ('label', 'label_ref', 'image', 'ref')}
        data['self_ref'] = torch.ones(1)
        losses, out = model(data, mode='generator')
        metrics = out['physics_metrics']
        # The stub holds prediction fixed; camera pixels cannot act as target.
        changed_camera = dict(data, label=torch.rand_like(phase) * 255)
        _, changed_out = model(changed_camera, mode='generator')
        torch.testing.assert_close(metrics['L_phys'], changed_out['physics_metrics']['L_phys'])
        torch.testing.assert_close(sum(losses.values()), metrics['G_total_new'])
        torch.testing.assert_close(metrics['G_total_new'], metrics['G_total_existing'] + .2 * metrics['L_phys'])
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(phase.grad).all())
        model.physics_active = False
        delayed, out = model(data, mode='generator')
        self.assertEqual(set(delayed), {'base'})
        self.assertEqual(out['physics_metrics']['L_phys'].item(), 0.)
        model.physics_loss = None
        disabled, out = model(data, mode='generator')
        self.assertEqual(set(disabled), {'base'})
        self.assertNotIn('physics_metrics', out)
        # Exercise the exclusive physics-only branch: existing losses must not run.
        model.physics_loss = PhysicsConsistencyLoss(SHForward(config()), mode='pixel_l1')
        model.physics_active = True
        model.opt.physics_only, model.opt.amp = True, False
        class Corr(torch.nn.Module):
            def forward(self, ref, real, sh, ref_sh):
                return {'warp_out': (sh,)}
        class Generator(torch.nn.Module):
            def forward(self, sh, warp_out):
                return phase + sh * 0
        model.net = torch.nn.ModuleDict({'netCorr': Corr(), 'netG': Generator()})
        losses, out = model(data, mode='generator')
        self.assertEqual(set(losses), {'physics'})
        self.assertEqual(out['physics_metrics']['G_total_existing'].item(), 0.)
        from trainers.pix2pix_trainer import Pix2PixTrainer
        trainer = Pix2PixTrainer.__new__(Pix2PixTrainer)
        trainer.opt = model.opt
        # No optimizer_D is present: reaching it would fail this test.
        trainer.run_discriminator_one_step(data)

    def test_two_propagation_branches_and_shared_amplitude(self):
        optical = SHForward(config())
        loss = PhysicsConsistencyLoss(optical, mode='pixel_l1')
        phase = (torch.randn(2, 1, 32, 32) * .01).requires_grad_()
        gt = (torch.randn_like(phase) * .01).requires_grad_()
        amplitude = torch.rand_like(phase)
        calls = []
        hook = optical.register_forward_pre_hook(
            lambda module, args: calls.append((torch.is_grad_enabled(), args[1])))
        actual = loss(phase, gt, amplitude)
        hook.remove()
        self.assertEqual([x[0] for x in calls], [True, False])
        self.assertTrue(all(x[1] is amplitude for x in calls))
        expected = torch.nn.functional.l1_loss(optical(phase, amplitude), optical(gt, amplitude))
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNone(gt.grad)
        self.assertTrue(torch.isfinite(phase.grad).all())
        self.assertGreater(phase.grad.abs().sum().item(), 0.)
        self.assertEqual(loss(gt.detach(), gt, amplitude).item(), 0.)

    def test_dataset_uses_gt_phase_and_pairs_subset(self):
        import tifffile
        from scipy.io import savemat
        from data.SH_dataset import SHDataset
        with workspace_fixture() as directory:
            root = Path(directory)
            for name in ('images_sys', 'targets', 'ref', 'label_ref'):
                (root / name).mkdir()
            raw = np.arange(1024, dtype=np.float32).reshape(32, 32)
            tifffile.imwrite(root / 'images_sys/2.tiff', raw)
            tifffile.imwrite(root / 'ref/0.tiff', raw)
            tifffile.imwrite(root / 'label_ref/0.tiff', raw)
            for n in (1, 2):
                savemat(root / ('targets/%d.mat' % n), {'phase': np.ones((32, 32)) * n})
            cfg = config()
            path = root / 'physics.json'
            path.write_text(json.dumps(cfg), encoding='utf-8')
            opt = argparse.Namespace(lambda_phys=1., physics_config=str(path), sh_image_dir='images_sys')
            dataset = SHDataset(opt, str(root), split=1.)
            item = dataset[0]
            self.assertNotIn('physics_intensity', item)
            self.assertEqual(tuple(item['label'].shape), (1, 256, 256))
            self.assertEqual(Path(item['path']).stem, '2')
            torch.testing.assert_close(item['image'], torch.full((1, 256, 256), 2/50))

    def test_actual_cosh_generator_gradient(self):
        from models.networks.generator import SPADEGenerator
        opt = argparse.Namespace(ngf=2, crop_size=256, aspect_ratio=1., label_nc=1,
                                 norm_G='spadeinstance3x3', PONO=False)
        net = SPADEGenerator(opt)
        sh = torch.rand(1, 1, 256, 256)
        warps = tuple(torch.rand(1, 1, s, s, requires_grad=True) for s in (32, 64, 128, 256))
        phase = net(sh, warp_out=warps)
        phase.retain_grad()
        optical = SHForward(config(256))
        # Actual SH multiscale encoder and actual phase generator, no surrogate net.
        loss = PhysicsConsistencyLoss(optical, encoder())
        target = torch.zeros_like(phase).requires_grad_()
        value = loss(phase, target)
        value.backward()
        for grad in (phase.grad, net.conv_img.weight.grad, net.fc.weight.grad, warps[0].grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_cuda_full_cosh_gradient(self):
        if not torch.cuda.is_available():
            self.skipTest('Full original PatchMatch requires CUDA; CPU generator test still runs')
        from models.networks.generator import SPADEGenerator
        from models.networks.correspondence import NoVGGHPMCorrespondence
        opt = argparse.Namespace(ngf=2, nef=2, crop_size=256, aspect_ratio=1., label_nc=1,
                                 semantic_nc=1, norm_G='spadeinstance3x3', norm_E='instance',
                                 PONO=False, PONO_C=False, featEnc_kernel=3, batchSize=1,
                                 temperature=1., iteration_count=1, match_kernel=1,
                                 phase='train', weight_warp_cycle=0., isTrain=False)
        corr, net = NoVGGHPMCorrespondence(opt).cuda(), SPADEGenerator(opt).cuda()
        sh, ref_sh, ref_phase = (torch.rand(1, 1, 256, 256, device='cuda') for _ in range(3))
        matched = corr(ref_phase, None, sh, ref_sh)
        phase = net(sh, warp_out=matched['warp_out'])
        phase.retain_grad()
        loss = PhysicsConsistencyLoss(SHForward(config(256)), encoder()).cuda()
        target = torch.zeros_like(phase).requires_grad_()
        loss(phase, target).backward()
        for grad in (phase.grad, net.conv_img.weight.grad, corr.theta_0.weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_double_precision_gradcheck_and_descent(self):
        optical = SHForward(config(16))
        phase = (torch.randn(1, 1, 16, 16, dtype=torch.float64) * .001).requires_grad_()
        target = torch.zeros_like(phase).requires_grad_()
        loss = PhysicsConsistencyLoss(optical, mode='pixel_l1')
        self.assertTrue(torch.autograd.gradcheck(lambda p: loss(p, target), (phase,), fast_mode=True))
        initial = loss(phase, target)
        grad, = torch.autograd.grad(initial, phase)
        with torch.no_grad():
            after = loss(phase - 1e-6 * grad, target)
        self.assertLess(after.item(), initial.item())

    def test_invalid_shapes_and_amplitude(self):
        optical = SHForward(config())
        phase = torch.zeros(2, 1, 32, 32)
        for amp in (torch.ones(2, 32, 32), torch.ones(3, 1, 32, 32), torch.zeros_like(phase)):
            with self.assertRaises(ValueError):
                optical(phase, amp)
        with self.assertRaises(ValueError):
            optical(torch.zeros(1, 1, 16, 16))
        with self.assertRaises(ValueError):
            PhysicsConsistencyLoss(optical, mode='pixel_l1')(phase, torch.zeros(1, 1, 32, 32))
        cfg = config()
        cfg['amplitude'] = {'kind': 'per_sample'}
        with self.assertRaises(ValueError):
            SHForward(cfg)(phase)
        amplitude = torch.rand_like(phase)
        self.assertTrue(torch.isfinite(SHForward(cfg)(phase, amplitude)).all())

    def test_explicit_feature_padding_and_phase_sampling(self):
        cfg = config(34)
        cfg.update(lens_edge_policy='source_zero_phase', phase_sampling='full_extent_bilinear')
        optical = SHForward(cfg)
        with self.assertRaises(ValueError):
            PhysicsConsistencyLoss(optical, encoder())
        loss = PhysicsConsistencyLoss(optical, encoder(), feature_padding='replicate')
        phase = (torch.randn(1, 1, 16, 16) * .01).requires_grad_()
        target = torch.zeros_like(phase).requires_grad_()
        self.assertEqual(tuple(optical(target).shape), (1, 1, 34, 34))
        loss(phase, target).backward()
        self.assertTrue(torch.isfinite(phase.grad).all())
        self.assertGreater(phase.grad.abs().sum().item(), 0.)

    def test_half_input_and_nonfinite_rejection(self):
        optical = SHForward(config())
        phase = (torch.randn(1, 1, 32, 32) * .01).to(torch.float16).requires_grad_()
        predicted = optical(phase)
        self.assertEqual(predicted.dtype, torch.float32)
        predicted.square().mean().backward()
        self.assertTrue(torch.isfinite(phase.grad).all())
        self.assertGreater(phase.grad.abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            optical(torch.full((1, 1, 32, 32), float('nan')))

    def test_supplied_numpy_source_equivalence(self):
        path = Path(os.environ.get('COSH_ASM_SOURCE',
                    'E:/Code/Fig_visualization/SH_resolution_角谱传输聚焦.py'))
        if not path.exists():
            self.skipTest('Set COSH_ASM_SOURCE to the supplied original script')
        names = {'generate_gaussian_intensity', 'generate_microlens_phase',
                 'generate_microlens_phase_fixed_size', 'angular_spectrum_propagation',
                 'simulate_sh_sensor_focusing'}
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        functions = ast.Module(body=[node for node in tree.body
                                    if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
        from scipy.ndimage import zoom
        cfg = config(64)
        wl, dx, f = cfg['wavelength_m'], cfg['pixel_size_m'], cfg['focal_length_m']
        scope = dict(np=np, zoom=zoom, dxl=dx, k=2*np.pi/wl, N=round(500e-6/dx))
        # Execute only selected pure function definitions, not file IO or plotting.
        exec(compile(functions, str(path), 'exec'), scope)
        phase = np.random.default_rng(42).normal(size=(64, 64)) * .1
        reference = scope['simulate_sh_sensor_focusing'](phase, 16, dx, f, wl, 3e-3)
        actual = SHForward(cfg)(torch.from_numpy(phase)[None, None] / 50)[0, 0].numpy()
        # The source explicitly casts its padded field to complex64.
        np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-7)
        print('Source comparison max abs error:', np.max(np.abs(actual-reference)))
        # Also cover the source's active 28-lens/factor=1.8 parameters and its
        # nondivisible-grid unmodulated edge, rather than only the 16-lens comment.
        cfg.update(num_lenses=28, pixel_size_m=7.8e-6*1.8, lens_edge_policy='source_zero_phase')
        cfg['amplitude']['w0_m'] = 3e-3*1.8
        dx = cfg['pixel_size_m']
        scope.update(dxl=dx, N=round(500e-6/dx))
        reference = scope['simulate_sh_sensor_focusing'](phase, 28, dx, f, wl, 3e-3*1.8)
        actual = SHForward(cfg)(torch.from_numpy(phase)[None, None] / 50)[0, 0].numpy()
        np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-7)
        print('28-lens source comparison max abs error:', np.max(np.abs(actual-reference)))


if __name__ == '__main__':
    unittest.main()
