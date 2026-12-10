"""Audited optical equivalence and held-out full-loss backward check; no weight updates."""
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
import sys, json, hashlib, time, pickle, copy, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from scipy.io import savemat
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.physics import SHForward, PhysicsConsistencyLoss, normalize_intensity, load_config
from data.SH_dataset import SHDataset
from torch.utils.data import default_collate

root = Path('/home/welab/eukdb8t/eukdb/cosh-training-20261201')
code = Path(__file__).resolve().parents[1]
ckpt = root/'ablations_20261201/Full_100epochs/paused_for_optimization_20261202T070002Z'
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out = root/'tests'/('compact_validation_'+stamp)
out.mkdir(parents=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()
manifest = dict(run_id=out.name, timestamp=stamp, phase_scale_rad=25, physical_gpu=2,
                kind='optical equivalence and full-loss backward, no optimizer update',
                checkpoint_identity=str(ckpt), checkpoint_sha256={p.name:sha(p) for p in ckpt.glob('*.pth')},
                output_directory=str(out), samples=[], metrics={},
                metric_version='optical_relative_l2_v1; phase metric piston_removed_v1',
                source_sha256={str(p.relative_to(code)):sha(p) for p in code.rglob('*.py')})
def save(status):
    manifest['status'] = status
    manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    import fcntl
    with open(root/'tests/test_history.jsonl','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX); f.write(json.dumps(manifest)+'\n'); f.flush(); os.fsync(f.fileno())
save('started')
try:
    torch.set_num_threads(2); torch.manual_seed(1234)
    cfg = load_config(code/'configs/physics_stored_compact.json')
    with open(ckpt/'opt.pkl','rb') as f: opt = pickle.load(f)
    opt.physics_config = str(code/'configs/physics_stored_compact.json')
    opt.gpu_ids = [0]
    opt.semantic_nc = opt.label_nc + (1 if opt.contain_dontcare_label else 0)
    train = SHDataset(opt,str(root/'severe_simu'), train=True)
    held = SHDataset(opt,str(root/'severe_simu'), train=False)
    train_ids = {Path(p[0]).stem for p in train.data}
    assert train_ids == {str(i) for i in range(1,9001)}
    index = next(i for i,p in enumerate(held.data) if Path(p[0]).stem == '9001')
    assert '9001' not in train_ids
    import tifffile
    paths = [Path(p) for p in held.data[index]] + [root/'severe_simu/images/9001.tiff']
    paths[-1] = next(p for p in (root/'severe_simu/images').glob('9001.*'))
    manifest['samples'] = [dict(sample_id='9001', split='heldout', actual_training_membership=False,
        files=[dict(path=str(p),sha256=sha(p)) for p in paths])]
    manifest['training_membership_sha256'] = hashlib.sha256('\n'.join(sorted(train_ids,key=int)).encode()).hexdigest()
    batch = default_collate([held[index]])
    target = batch['physics_target_intensity'].cuda()
    assert target.shape == (1,1,1024,1024)
    manifest['tiff'] = dict(shape=list(target.shape), minimum=target.min().item(), maximum=target.max().item(), normalization='(I-min)/(max-min), full detector, epsilon 1e-8')
    # Synthetic tests include odd, rectangular, minimal and non-minimal FFT sizes.
    checks = []
    for shape in ([16,16],[17,19],[32,32]):
        base = dict(cfg,shape=shape,num_lenses=4,phase_sampling='native',intensity_mode='calibrated')
        full = SHForward(dict(base,propagation_backend='full')).cuda()
        for extra in (0,3):
            compact = SHForward(dict(base,fft_shape=[2*n-1+extra for n in shape])).cuda()
            p = (torch.randn(2,1,*shape,device='cuda',dtype=torch.float64)*.1).requires_grad_()
            a,b = full(p),compact(p)
            weight = torch.randn_like(a)
            ga, = torch.autograd.grad((a*weight).sum(),p,retain_graph=True)
            gb, = torch.autograd.grad((b*weight).sum(),p)
            torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-9)
            torch.testing.assert_close(ga,gb,rtol=1e-9,atol=1e-9)
            checks.append(dict(shape=shape,fft_shape=compact.fft_shape,max_intensity_error=(a-b).abs().max().item(),max_gradient_error=(ga-gb).abs().max().item()))
    manifest['metrics']['synthetic_equivalence'] = checks
    del full, compact, p, a, b, ga, gb
    torch.cuda.empty_cache()
    full = SHForward(dict(cfg,propagation_backend='full')).cuda()
    compact = SHForward(cfg).cuda()
    phase = batch['image'].cuda().requires_grad_()
    results = []
    for model in (full,compact):
        image = model(phase)
        grad, = torch.autograd.grad(image.square().mean(),phase)
        results.append((image.detach(),grad.detach()))
    rel = lambda a,b: ((a-b).norm()/a.norm().clamp_min(1e-20)).item()
    errors = dict(intensity_relative_l2=rel(results[0][0],results[1][0]),gradient_relative_l2=rel(results[0][1],results[1][1]))
    assert max(errors.values()) < 2e-4, errors
    normalized = normalize_intensity(target)
    # A hook proves the stored-target loss calls propagation exactly once.
    calls=[]
    hook=compact.register_forward_hook(lambda *args: calls.append(1))
    loss=PhysicsConsistencyLoss(compact,mode='pixel_l1')
    value=loss(phase,torch.zeros_like(phase),target_intensity=target)
    assert len(calls)==1
    sampled = normalize_intensity(torch.nn.functional.interpolate(results[1][0],size=(1024,1024),mode='bilinear',align_corners=False,antialias=True))
    torch.testing.assert_close(value,torch.nn.functional.l1_loss(sampled,normalized))
    hook.remove()
    timings={}
    for name,model in [('full_4840',full),('compact_2420',compact)]:
        for _ in range(3):
            with torch.no_grad(): model(phase)
        times=[]
        for _ in range(15):
            torch.cuda.synchronize(); start=time.perf_counter()
            with torch.no_grad(): model(phase)
            torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000)
        timings[name+'_forward_ms']=float(np.median(times))
    timings['forward_speedup']=timings['full_4840_forward_ms']/timings['compact_2420_forward_ms']
    manifest['metrics'].update(errors,**timings)
    manifest['metrics']['stored_vs_resampled_gt_intensity_relative_l2'] = rel(normalized,sampled)
    savemat(out/'optical_comparison.mat',dict(target_tiff_normalized=normalized[0,0].cpu().numpy(),
        full_intensity=results[0][0][0,0].cpu().numpy(),compact_intensity=results[1][0][0,0].cpu().numpy(),
        target_phase_rad=batch['image'][0,0].numpy()*25,phase_scale_rad=25))
    print(json.dumps(manifest['metrics']),flush=True)
    del full,compact,results,phase,image,grad,loss,value,target,normalized
    torch.cuda.empty_cache()
    # Real full generator backward, frozen pretrained features, no updates or saving weights.
    from models.pix2pix_model import Pix2PixModel
    opt.isTrain=True; opt.continue_train=False
    opt.physics_feature_checkpoint=str(root/'ablations_20261201/Full_100epochs/frozen_epoch7_Corr.pth')
    opt.physics_cpu_offload=True; opt.physics_checkpoint_features=True
    model=Pix2PixModel(opt).cuda()
    for key,filename in [('netG','latest_net_G.pth'),('netCorr','latest_net_Corr.pth'),('netD','latest_net_D.pth')]:
        model.net[key].load_state_dict(torch.load(ckpt/filename,map_location='cpu',weights_only=True),strict=True)
    model.physics_active=True
    times=[]
    for i in range(3):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); start=time.perf_counter()
        losses,generated=model(batch,mode='generator')
        total=sum(losses.values()).mean(); total.backward()
        torch.cuda.synchronize(); times.append(time.perf_counter()-start)
        assert torch.isfinite(total)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        print('BACKWARD',i,times[-1],{k:float(v.mean()) for k,v in losses.items()},flush=True)
        del losses,generated,total
    manifest['metrics']['full_generator_backward_seconds']=times
    manifest['metrics']['peak_allocated_GiB']=torch.cuda.max_memory_allocated()/2**30
    manifest['output_sha256']={p.name:sha(p) for p in out.iterdir() if p.name!='manifest.json'}
    save('completed'); print('VALIDATION_COMPLETED',out,flush=True)
except Exception as e:
    manifest['error']=repr(e); save('failed'); traceback.print_exc(); raise
