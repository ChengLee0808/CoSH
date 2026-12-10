"""Stop only an explicitly selected training PID, just after a complete save."""
import hashlib, json, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
root = Path(__file__).resolve().parents[2]
variant = sys.argv[1]
run = root / variant
manifest = json.loads((run/'manifest.json').read_text())
pid = manifest['pid']
command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
assert manifest['checkpoint_directory'].split('/')[-1] in command
assert '--gpu_ids 0 ' not in command
checkpoint = Path(manifest['checkpoint_directory'])
log = run/'train.log'
previous = log.stat().st_size
deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    if '--existing-checkpoint' in sys.argv:
        current = log.read_text()
        if current.rfind('Saved current iteration count at ') > current.rfind('saving the latest model'):
            break
    with log.open() as f:
        f.seek(previous)
        text = f.read()
        previous = f.tell()
    if 'Saved current iteration count at ' in text:
        break
    time.sleep(0.02)
else:
    raise RuntimeError('No completed save observed; training left running')
os.kill(pid, signal.SIGSTOP)
try:
    # Validate readable, complete model and optimizer files before terminating.
    import torch
    backup = root/'transition_100epochs'/variant
    backup.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ['latest_net_G.pth','latest_net_Corr.pth','latest_net_D.pth','optimizer.pth','opt.pkl','opt.txt','iter.txt']:
        src = checkpoint/name
        shutil.copy2(src, backup/name)
        hashes[name] = hashlib.sha256((backup/name).read_bytes()).hexdigest()
        if name.endswith('.pth'):
            state = torch.load(backup/name, map_location='cpu', weights_only=True)
            assert state
            del state
    children = subprocess.check_output(['ps','--ppid',str(pid),'-o','pid='], text=True).split()
    report = dict(timestamp=datetime.now(timezone.utc).isoformat(), variant=variant,
                  pid=pid, checkpoint_iteration=(backup/'iter.txt').read_text(),
                  backup=str(backup), sha256=hashes, status='stopped_after_complete_checkpoint')
    (backup/'transition.json').write_text(json.dumps(report, indent=2))
    os.kill(pid, signal.SIGTERM)
    os.kill(pid, signal.SIGCONT)
    for child in children:
        try:
            os.kill(int(child), signal.SIGTERM)
        except ProcessLookupError:
            pass
    print(json.dumps(report), flush=True)
except BaseException:
    try:
        os.kill(pid, signal.SIGCONT)
    except ProcessLookupError:
        pass
    raise
