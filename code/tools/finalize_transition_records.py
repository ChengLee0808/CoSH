"""Remove obsolete parent-run exit fields from active launch metadata."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
report=json.loads((root/'status_100epochs.json').read_text())
for variant in ('A0_100epochs','Full_100epochs'):
    path=root/variant/'manifest.json'
    m=json.loads(path.read_text())
    assert m['status']=='running' and Path(f"/proc/{m['pid']}").exists()
    for key in ('ended_at','returncode','superseded_by','stop_record'):
        m.pop(key,None)
    path.write_text(json.dumps(m,indent=2))
    report['runs'][variant]['manifest']=m
report['feature_recompute_validation']=json.loads((root/'feature_recompute_check.json').read_text())
report['full_loss_verification']={'raw_physics':2525.949,'lambda_phys':0.1,
                                'existing_total':664.901,'new_total':917.496,
                                'observed_step':10,'observed_seconds_per_step':6.792}
for name in ('status_100epochs.json','status.json'):
    (root/name).write_text(json.dumps(report,indent=2))
print('Transition records finalized')
