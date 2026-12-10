"""Dedicated-GPU ablation supervisor with immutable source/run metadata."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

code = Path(__file__).resolve().parents[1]
root = code.parents[1]
variant = sys.argv[1]
assert variant in ('A0', 'A2')
gpu = {'A0': '1', 'A2': '2'}[variant]
name = 'severe_simu_' + variant + '_phase25_seed1234'
run = code.parent / variant
run.mkdir(exist_ok=False)
def stamp():
    return datetime.now(timezone.utc).isoformat()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
memory = int(subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
processes = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
if memory > 500 or processes:
    raise RuntimeError(f'GPU {gpu} is no longer idle: {memory} MiB, processes={processes}')
cmd = [str(root / 'venv/bin/python'), '-u', 'train.py', '--name', name,
       '--dataroot', str(root / 'severe_simu'), '--dataset_mode', 'SH',
       '--label_nc', '1', '--output_nc', '1', '--phase_mat_key', 'phase_all',
       '--phase_scale_rad', '25', '--warp_mask_losstype', 'none', '--lambda_phys', '0',
       '--batchSize', '1', '--gpu_ids', gpu, '--nThreads', '2', '--print_freq', '10',
       '--display_freq', '500', '--save_latest_freq', '100', '--save_epoch_freq', '1',
       '--niter', '150', '--niter_decay', '0']
if variant == 'A0':
    cmd += ['--netCorr', 'SHDirect', '--weight_novgg_featpair', '0',
            '--weight_warp_self', '0', '--weight_warp_cycle', '0']
dataset = root / 'severe_simu'
images = sorted((dataset / 'images').iterdir(), key=lambda p: int(p.stem))
ids = [int(p.stem) for p in images]
assert ids == list(range(1, 10001))
assert all((dataset / 'targets' / (p.stem + '.mat')).exists() for p in images)
membership = [{'id': int(p.stem), 'image': str(p), 'target': str(dataset/'targets'/(p.stem+'.mat')),
               'split': 'train' if i < 9000 else 'heldout'} for i,p in enumerate(images)]
(run / 'membership.json').write_text(json.dumps(membership))
manifest = dict(variant=variant, status='starting', created_at=stamp(), physical_gpu=gpu,
                command=cmd, cwd=str(code), seed=1234, phase_scale_rad=25, lambda_phys=0,
                train_ids='1..9000', heldout_ids='9001..10000',
                membership_sha256=sha(run/'membership.json'),
                initialization='from scratch', epochs=150, amp=False,
                checkpoint_directory=str(code/'checkpoints'/name),
                log=str(run/'train.log'),
                data_archive_sha256='40a11832c14ef3c26f182ab5ea587976b4f23d6dd644acd72bdd26a26b2cf936',
                source_sha256={str(p.relative_to(code)):sha(p) for p in code.rglob('*.py') if 'checkpoints' not in p.parts},
                physics_config_sha256=sha(code/'configs/physics_phase_pair.json'))
def save():
    (run/'manifest.json').write_text(json.dumps(manifest, indent=2))
save()
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
with open(run/'train.log', 'w') as log:
    child = subprocess.Popen(['nice', '-n', '10', 'ionice', '-c', '2', '-n', '7'] + cmd,
                             cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT)
    manifest.update(status='running', pid=child.pid, started_at=stamp())
    save()
    result = child.wait()
manifest.update(status='completed' if result == 0 else 'failed', returncode=result, ended_at=stamp())
save()
