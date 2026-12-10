"""Synthetic feature/gradient equivalence; no evaluation dataset samples."""
import hashlib, json, pickle, sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from models.networks.correspondence import AdaptiveFeatureGenerator
from models.physics import checkpoint_sh_features
torch.set_num_threads(2)
torch.manual_seed(1234)
path=Path('../Full_100epochs/frozen_epoch7_Corr.pth')
with open('checkpoints/severe_simu_Full_phase25_seed1234_100epochs/opt.pkl','rb') as f:
    opt=pickle.load(f)
opt.semantic_nc=opt.label_nc
opt.spade_ic=opt.semantic_nc
encoder=AdaptiveFeatureGenerator(opt).eval().requires_grad_(False)
state=torch.load(path,map_location='cpu',weights_only=True)
prefix='adaptive_model_seg.'
encoder.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
x=torch.randn(1,1,32,32,requires_grad=True)
original=encoder(x,x)
g1=torch.autograd.grad(sum(t.square().mean() for t in original),x)[0]
y=x.detach().clone().requires_grad_()
recomputed=checkpoint_sh_features(encoder,y)
g2=torch.autograd.grad(sum(t.square().mean() for t in recomputed),y)[0]
for a,b in zip(original,recomputed):
    torch.testing.assert_close(a,b,rtol=0,atol=0)
torch.testing.assert_close(g1,g2,rtol=1e-5,atol=1e-6)
report=dict(status='passed', timestamp=datetime.now(timezone.utc).isoformat(),
            sample_source='synthetic seeded Gaussian 32x32; no dataset samples',
            checkpoint=str(path.resolve()), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            phase_scale_rad=25, max_gradient_error=float((g1-g2).abs().max()),
            exact_forward_equivalence=True, finite_nonzero_gradient=bool(torch.isfinite(g2).all() and g2.abs().sum()>0))
Path('../feature_recompute_check.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
