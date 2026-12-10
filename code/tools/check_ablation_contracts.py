"""Synthetic-only checks; no dataset samples or trained checkpoint involved."""
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from argparse import Namespace
from models.networks.correspondence import SHDirectCorrespondence
from models.physics import load_config, validate_phase_scale, SHForward

torch.set_num_threads(2)
cfg = load_config('configs/physics_phase_pair.json')
validate_phase_scale(cfg, 25)
bad = copy.deepcopy(cfg)
bad['phase_to_radians'] = 50
try:
    validate_phase_scale(bad, 25)
except ValueError:
    pass
else:
    raise AssertionError('Scale mismatch accepted')
# Equivalent physical phase must propagate identically, including gradients.
cfg.update(shape=[16, 16], num_lenses=4, phase_sampling='native')
rad_cfg = copy.deepcopy(cfg)
rad_cfg['phase_to_radians'] = 1
phase = torch.linspace(-2, 2, 256, dtype=torch.float64).reshape(1, 1, 16, 16)
normalized = (phase / 25).requires_grad_()
actual = SHForward(cfg)(normalized)
expected = SHForward(rad_cfg)(phase)
torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
actual.square().mean().backward()
assert torch.isfinite(normalized.grad).all() and normalized.grad.abs().sum() > 0
report = dict(status='passed', timestamp=datetime.now(timezone.utc).isoformat(),
              source='synthetic linspace phase; no dataset or checkpoint',
              phase_scale_rad=25, max_intensity_error=float((actual-expected).abs().max()),
              mismatch_rejected=True, finite_nonzero_gradient=True)
opt = Namespace(semantic_nc=1, nef=32, featEnc_kernel=3,
                      norm_E='spectralinstance', norm_G='spectralspadesyncbatch3x3',
                      PONO=False, CBN_intype='warp_mask', lambda_phys=0,
                      weight_novgg_featpair=0, weight_warp_self=0, weight_warp_cycle=0)
torch.manual_seed(1234)
encoder = SHDirectCorrespondence(opt).eval()
sh = torch.rand(1, 1, 32, 32)
first = encoder(None, None, sh, None)['warp_out']
second = encoder(torch.randn_like(sh), torch.randn_like(sh), sh, torch.randn_like(sh))['warp_out']
for a, b in zip(first, second):
    torch.testing.assert_close(a, b, rtol=0, atol=0)
sum(x.square().mean() for x in first).backward()
for module in [encoder.adaptive_model_seg, *encoder.adapters]:
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
assert not hasattr(encoder, 'adaptive_model_img') and not hasattr(encoder, 'patch_match')
report.update(A0_reference_independent=True, A0_encoder_and_adapters_gradients=True,
              A0_no_phase_encoder_or_matching=True)
Path('../phase_scale_check.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
