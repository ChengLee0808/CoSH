"""Resume A0 or start Full with frozen pretrained SH physics features."""
import hashlib, json, os, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
code = Path(__file__).resolve().parents[1]
root = code.parents[1]
variant = sys.argv[1]
assert variant in ('A0_100epochs', 'Full_100epochs')
gpu = '1' if variant.startswith('A0') else '2'
run = code.parent/variant
run.mkdir(exist_ok=False)
def stamp():
    return datetime.now(timezone.utc).isoformat()
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()
mem = int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
pids = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
assert mem < 500 and not pids, (mem,pids)
old = json.loads((code.parent/('A0' if gpu=='1' else 'A2')/'manifest.json').read_text())
cmd = old['command'].copy()
cmd[cmd.index('--niter')+1] = '100'
manifest = {**old, 'variant':variant, 'status':'starting', 'created_at':stamp(),
            'epochs':100, 'physical_gpu':gpu, 'log':str(run/'train.log')}
for key in ('pid','started_at','ended_at','returncode','superseded_by','stop_record'):
    manifest.pop(key,None)
if gpu == '1':
    cmd += ['--continue_train']
    manifest['initialization'] = 'resume saved A0 at epoch 1 step 2600, including optimizer'
    manifest['resume_checkpoint'] = json.loads((code.parent/'transition_100epochs/A0/transition.json').read_text())
    manifest['resume_note'] = 'Legacy checkpoint does not contain RNG state; epoch resume skips completed batches, not claimed bitwise-exact.'
else:
    name = 'severe_simu_Full_phase25_seed1234_100epochs'
    cmd[cmd.index('--name')+1] = name
    cmd[cmd.index('--lambda_phys')+1] = '0.1'
    feature = run/'frozen_epoch7_Corr.pth'
    source = root/'code/checkpoints/severe_simu_phase25/7_net_Corr.pth'
    shutil.copy2(source, feature)
    assert sha(source) == sha(feature)
    cmd += ['--physics_config','configs/physics_phase_pair.json',
            '--physics_feature_checkpoint',str(feature),'--physics_feature_padding','replicate',
            '--physics_loss_mode','features','--physics_start_epoch','1',
            '--physics_cpu_offload','--physics_checkpoint_features','--gpu_memory_fraction','0.90']
    manifest.update(lambda_phys=0.1, initialization='from scratch; physical loss enabled from first update',
                    checkpoint_directory=str(code/'checkpoints'/name),
                    frozen_feature_checkpoint=str(feature), frozen_feature_source=str(source),
                    frozen_feature_sha256=sha(feature), physics_cpu_offload=True,
                    physics_grid=[1210,1210], physics_feature_padding='replicate to 1216',
                    phase_to_radians=25, gpu_memory_fraction=0.90, physics_checkpoint_features=True)
manifest['command'] = cmd
manifest['source_sha256'] = {str(p.relative_to(code)):sha(p) for p in code.rglob('*.py') if 'checkpoints' not in p.parts}
manifest['physics_config_sha256'] = sha(code/'configs/physics_phase_pair.json')
manifest.pop('pid',None)
def save():
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2))
save()
env = dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
with open(run/'train.log','w') as log:
    proc = subprocess.Popen(['nice','-n','10','ionice','-c','2','-n','7']+cmd,cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT)
    manifest.update(status='running',pid=proc.pid,started_at=stamp())
    save()
    result = proc.wait()
manifest.update(status='completed' if result==0 else 'failed',returncode=result,ended_at=stamp())
save()
