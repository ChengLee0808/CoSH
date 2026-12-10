"""Audit actual launch flags, finite checkpoints, and active physics loss."""
import hashlib, json, os, re, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
import torch
torch.set_num_threads(2)
root = Path(__file__).resolve().parents[2]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()
deadline=time.monotonic()+900
while True:
    ready=True
    for variant in ('A0_100epochs','Full_100epochs'):
        run=root/variant
        m=json.loads((run/'manifest.json').read_text())
        log=(run/'train.log').read_text()
        if 'Traceback (most recent call last)' in log or m['status']=='failed':
            raise RuntimeError(variant+' failed: '+log[-2000:])
        progress=[s for s in log.splitlines() if s.startswith('(epoch:')]
        ready &= bool(progress)
        ready &= (Path(m['checkpoint_directory'])/'iter.txt').exists()
    if ready:
        break
    if time.monotonic()>deadline:
        raise RuntimeError('Startup verification timeout; inspect running processes')
    time.sleep(3)
report={'timestamp':datetime.now(timezone.utc).isoformat(), 'runs':{},
        'gpu0_unchanged':True,'gpu0_pid':3461719,
        'gpu_state':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv'],text=True)}
assert Path('/proc/3461719').exists()
for variant in ('A0_100epochs','Full_100epochs'):
    run=root/variant
    m=json.loads((run/'manifest.json').read_text())
    cmd=Path(f"/proc/{m['pid']}/cmdline").read_bytes().decode().split('\0')
    assert cmd[cmd.index('--niter')+1]=='100'
    assert cmd[cmd.index('--niter_decay')+1]=='0'
    assert cmd[cmd.index('--phase_scale_rad')+1]=='25'
    log=(run/'train.log').read_text()
    lines=[s for s in log.splitlines() if s.startswith('(epoch:')]
    assert all(not re.search(r'\b(nan|inf)\b',s,re.I) for s in lines)
    if variant=='Full_100epochs':
        assert cmd[cmd.index('--lambda_phys')+1]=='0.1'
        value=float(re.search(r'L_phys: ([-\d.]+)',lines[-1]).group(1))
        assert value>0
        assert 'G_total_new:' in lines[-1] and 'no_vgg_feat:' in lines[-1]
    ckpt=Path(m['checkpoint_directory'])
    snapshot=run/'verified_start_checkpoint'
    snapshot.mkdir(exist_ok=True)
    names=['latest_net_G.pth','latest_net_Corr.pth','latest_net_D.pth','optimizer.pth','opt.pkl','iter.txt']
    for _ in range(10):
        stats=[(ckpt/n).stat().st_mtime_ns for n in names]
        for name in names:
            shutil.copy2(ckpt/name,snapshot/name)
        if stats==[(ckpt/n).stat().st_mtime_ns for n in names]:
            break
    else:
        raise RuntimeError('Could not snapshot stable checkpoint')
    def check(value):
        if isinstance(value,torch.Tensor):
            assert torch.isfinite(value).all()
        elif isinstance(value,dict):
            for v in value.values(): check(v)
        elif isinstance(value,(list,tuple)):
            for v in value: check(v)
    for name in names:
        if name.endswith('.pth'):
            value=torch.load(snapshot/name,map_location='cpu',weights_only=True)
            check(value)
            del value
    report['runs'][variant]={'manifest':m,'latest_progress':lines[-1],
        'checkpoint_iteration':(snapshot/'iter.txt').read_text().strip(),
        'snapshot':str(snapshot),'checkpoint_sha256':{n:sha(snapshot/n) for n in names},
        'finite_checkpoint_and_optimizer':True}
for old,new in [('A0','A0_100epochs'),('A2','Full_100epochs')]:
    path=root/old/'manifest.json'
    m=json.loads(path.read_text())
    m.update(status='stopped_after_checkpoint',superseded_by=new,
             stop_record=str(root/'transition_100epochs'/old/'transition.json'))
    path.write_text(json.dumps(m,indent=2))
(root/'status_100epochs.json').write_text(json.dumps(report,indent=2))
# Make the ordinary status pointer reflect the current experiments too.
(root/'status.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:{'progress':v['latest_progress'],'checkpoint':v['checkpoint_iteration']} for k,v in report['runs'].items()},indent=2),flush=True)
