"""Resume the preserved Full checkpoint into a separate audited experiment."""
import os, sys, json, shutil, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
code=Path(__file__).resolve().parents[1]
base=code.parent
run=base/'Full_optimized_20261202'
source=base/'Full_100epochs/paused_for_optimization_20261202T070002Z'
name='severe_simu_Full_optimized_20261202'
dest=code/'checkpoints'/name
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
mem=int(subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
pids=subprocess.check_output(['nvidia-smi','-i','2','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
assert mem<500 and not pids,(mem,pids)
run.mkdir(exist_ok=False)
dest.mkdir(parents=True,exist_ok=False)
hashes={}
for p in source.iterdir():
    if p.is_file():
        shutil.copy2(p,dest/p.name)
        hashes[p.name]=sha(p)
        assert sha(dest/p.name)==hashes[p.name]
old=json.loads((base/'Full_100epochs/manifest.json').read_text())
cmd=old['command'].copy()
cmd[cmd.index('--name')+1]=name
cmd[cmd.index('--physics_config')+1]='configs/physics_stored_compact.json'
if '--continue_train' not in cmd: cmd.append('--continue_train')
m=dict(status='starting',created_at=now(),command=cmd,cwd=str(code),physical_gpu=2,
       checkpoint_source=str(source),checkpoint_source_sha256=hashes,
       checkpoint_directory=str(dest),resume_iteration=(source/'iter.txt').read_text(),
       resume_note='Resume model and optimizer; legacy checkpoint lacks RNG state. Not bitwise-exact.',
       phase_scale_rad=25,train_ids='1..9000',heldout_ids='9001..10000',
       target_source='severe_simu/images/<sample ID>.tiff, original 1024x1024 uint8',
       normalization='Shared per-sample min-max after predicted intensity 1210->1024 antialiased bilinear same-FOV sampling; epsilon 1e-8',
       propagation='Original 4840 Fresnel transfer, separable spatial kernel, lags -1209..1209, embedded in 2420 circular grid',
       lambda_phys=.1,objective_change='Stored normalized target replaces unnormalized GT propagation; loss scale changes, coefficient retained.',
       source_sha256={str(p.relative_to(code)):sha(p) for p in code.rglob('*.py') if 'checkpoints' not in p.parts},
       physics_config_sha256=sha(code/'configs/physics_stored_compact.json'),
       frozen_feature_sha256=sha(Path(cmd[cmd.index('--physics_feature_checkpoint')+1])),log=str(run/'train.log'))
def save(): (run/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
save()
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
with (run/'train.log').open('w') as f:
    proc=subprocess.Popen(['nice','-n','10','ionice','-c','2','-n','7']+cmd,cwd=code,env=env,stdout=f,stderr=subprocess.STDOUT)
    m.update(status='running',pid=proc.pid,started_at=now());save()
    result=proc.wait()
m.update(status='completed' if result==0 else 'failed',returncode=result,ended_at=now());save()
