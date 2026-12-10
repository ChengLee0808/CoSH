"""Record live progress and stable checkpoint identities without stopping training."""
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

code = Path(__file__).resolve().parents[1]
root = code.parents[1]
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()
report = {'timestamp': datetime.now(timezone.utc).isoformat(),
          'gpu_state': subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu', '--format=csv'], text=True),
          'existing_training': {'pid':3461719, 'physical_gpu':0, 'lambda_phys':0,
                                'phase_scale_rad':25, 'stopped':False,
                                'log_tail':(root/'train.log').read_text()[-2500:]},
          'phase_fix': {'phase_to_radians':25, 'mismatch_rejected':True,
                        'deployed_to':['code', 'ablations_20261201/code'],
                        'original_backup':str(code.parent/'original_scale_backup')},
          'runs':{}}
for variant in ('A0', 'A2'):
    run = code.parent/variant
    manifest = json.loads((run/'manifest.json').read_text())
    ckpt = Path(manifest['checkpoint_directory'])
    for _ in range(5):
        before = (ckpt/'iter.txt').read_bytes()
        paths = [ckpt/name for name in ['latest_net_G.pth','latest_net_Corr.pth','latest_net_D.pth','optimizer.pth','opt.pkl']]
        stats = [p.stat().st_mtime_ns for p in paths]
        hashes = {p.name:sha(p) for p in paths}
        if before == (ckpt/'iter.txt').read_bytes() and stats == [p.stat().st_mtime_ns for p in paths]:
            break
    else:
        raise RuntimeError('Checkpoint changed during audit')
    log = (run/'train.log').read_text()
    lines = [s for s in log.splitlines() if s.startswith('(epoch:')]
    assert lines and 'Traceback (most recent call last)' not in log
    assert all(' nan' not in s.lower() and ' inf' not in s.lower() for s in lines)
    assert ('no_vgg_feat:' in lines[-1]) == (variant == 'A2')
    report['runs'][variant] = dict(manifest=manifest, latest_progress=lines[-1],
                                   checkpoint_iteration=before.decode().strip(),
                                   checkpoint_sha256=hashes, finite_logged_losses=True)
(code.parent/'status.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k:{'latest_progress':v['latest_progress'], 'checkpoint_iteration':v['checkpoint_iteration']} for k,v in report['runs'].items()},indent=2))
