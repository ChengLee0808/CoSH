"""Evaluate held-out SH samples and append an immutable per-run audit trail."""
import os
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import argparse
import csv
import hashlib
import json
import pickle
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


METRICS_DEFINITION = ('Per-sample full-grid piston removal: pred0=pred-mean(pred), '
                      'gt0=gt-mean(gt), residual=pred0-gt0; '
                      'RMSE_lambda=sqrt(mean(residual**2))/(2*pi). No pupil mask.')


def phase_metrics(pred, gt):
    import numpy as np
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 2 or not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError('Prediction and target must be finite 2D arrays with matching shapes')
    pred_piston, gt_piston = float(pred.mean()), float(gt.mean())
    pred0, gt0 = pred-pred_piston, gt-gt_piston
    error0 = pred0-gt0
    rmse = float(np.sqrt(np.mean(error0**2)))
    metrics = {'rmse_lambda':rmse/(2*np.pi), 'rmse_rad':rmse,
               'mae_rad':float(np.mean(np.abs(error0))),
               'removed_prediction_piston_rad':pred_piston,
               'removed_target_piston_rad':gt_piston,
               'raw_bias_rad':float(np.mean(pred-gt)),
               'raw_rmse_rad':float(np.sqrt(np.mean((pred-gt)**2)))}
    return metrics, pred0, gt0, error0


def render_overview(source, destination, samples, checkpoint_record, scale=25.0):
    """Save one sample per row, with shared physical color scales by column."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import loadmat
    import numpy as np
    fig, axes = plt.subplots(len(samples), 4, squeeze=False,
                             figsize=(12, 3*len(samples)), layout='constrained')
    for row, sample in enumerate(samples):
        sid = sample['sample_id']
        data = loadmat(Path(source)/('sample_'+sid+'.mat'))
        metrics, pred0, gt0, error0 = phase_metrics(data['prediction_rad'], data['target_rad'])
        columns = [(data['input_intensity'], 'Input', 'gray', 0, 1),
                   (gt0, 'Target, piston removed (rad)', 'RdBu_r', -scale, scale),
                   (pred0, 'Prediction, piston removed (rad)', 'RdBu_r', -scale, scale),
                   (error0, 'Error, piston removed (rad)', 'RdBu_r', -scale/5, scale/5)]
        for col, (array, title, cmap, low, high) in enumerate(columns):
            ax = axes[row, col]
            im = ax.imshow(array, cmap=cmap, vmin=low, vmax=high)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=10)
            if col == 0:
                ax.set_ylabel(sid+'\nRMSE %.5f lambda'%metrics['rmse_lambda'])
            if row == len(samples)-1:
                fig.colorbar(im, ax=axes[:,col].tolist(), orientation='horizontal', shrink=.8, pad=.015)
    record = checkpoint_record.split()
    location = ('epoch '+record[0]+', iteration '+record[1]) if len(record)==2 else checkpoint_record
    fig.suptitle('Held-out test | '+location+' | piston-removed RMSE (lambda)')
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/home/welab/eukdb8t/eukdb/cosh-training-20261201', help='Deployment root containing code/, severe_simu/, and tests/')
    parser.add_argument('--checkpoint-dir', type=Path, help='Source directory containing latest_net_G.pth, latest_net_Corr.pth, opt.pkl, iter.txt; use a previous test snapshot to reproduce it')
    parser.add_argument('--original-data-root', default='F:/20240415/severe_simu', help='Original dataset location recorded for traceability')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--gpu', default='1')
    parser.add_argument('--ids', nargs='+', default=['9001','9002','9003','9004','9005'])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from scipy.io import savemat
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.SH_dataset import SHDataset
    from models.pix2pix_model import Pix2PixModel
    from torch.utils.data import DataLoader, Subset
    root = Path(args.root)
    source_ckpt = args.checkpoint_dir or root/'code/checkpoints/severe_simu_phase25'
    source_ckpt = source_ckpt.resolve()
    if not args.gpu.isdigit():
        parser.error('--gpu must identify one physical GPU, for example 1')
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S%f')
    run_id = 'test_' + stamp
    out = root/'tests'/run_id
    ckpt = out/'checkpoint_snapshot'/'severe_simu_phase25'
    ckpt.mkdir(parents=True, exist_ok=False)
    # Snapshot only between saves, verifying that the source did not change.
    for attempt in range(5):
        before = (source_ckpt/'iter.txt').read_bytes()
        initial_hashes = {name:sha(source_ckpt/name) for name in ['latest_net_G.pth','latest_net_Corr.pth','opt.pkl']}
        hashes = {}
        valid = True
        for name in ['latest_net_G.pth','latest_net_Corr.pth','opt.pkl']:
            h = sha(source_ckpt/name)
            shutil.copyfile(source_ckpt/name, ckpt/name)
            if sha(ckpt/name) != h or sha(source_ckpt/name) != h:
                valid = False
            hashes[name] = h
        if valid and initial_hashes == {name:sha(source_ckpt/name) for name in initial_hashes} and all(hashes[name] == initial_hashes[name] for name in initial_hashes) and before == (source_ckpt/'iter.txt').read_bytes():
            break
    else:
        raise RuntimeError('Could not obtain a stable checkpoint snapshot')
    (ckpt/'iter.txt').write_bytes(before)
    with open(ckpt/'opt.pkl','rb') as f:
        opt = pickle.load(f)
    opt.name = ckpt.name
    opt.isTrain = False
    opt.phase = 'test'
    opt.gpu_ids = [0]
    opt.batchSize = 1
    opt.continue_train = False
    opt.which_epoch = 'latest'
    opt.checkpoints_dir = str(out/'checkpoint_snapshot')
    opt.dataroot = str(root/'severe_simu')
    opt.semantic_nc = opt.label_nc
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)
    dataset = SHDataset(opt, opt.dataroot, train=False, split=.9)
    training = SHDataset(opt, opt.dataroot, train=True, split=.9)
    train_ids = {Path(p[0]).stem for p in training.data}
    heldout = {Path(p[0]).stem:i for i,p in enumerate(dataset.data)}
    if len(set(args.ids)) != len(args.ids) or any(s in train_ids or s not in heldout for s in args.ids):
        raise ValueError('All requested IDs must be unique held-out samples')
    selected = [heldout[s] for s in args.ids]
    samples = []
    for s,i in zip(args.ids,selected):
        image, target = map(Path,dataset.data[i])
        samples.append({'sample_id':s,'full_dataset_index_zero_based':int(s)-1,
            'heldout_index_zero_based':i,'image_path':str(image),'target_path':str(target),
            'original_image_path':args.original_data_root.rstrip('/')+'/images/'+image.name,
            'original_target_path':args.original_data_root.rstrip('/')+'/targets/'+target.name,
            'image_sha256':sha(image),'target_sha256':sha(target)})
    for folder in ['ref','label_ref']:
        path = next((root/'severe_simu'/folder).iterdir())
        hashes[folder+'/'+path.name] = sha(path)
    manifest = {'run_id':run_id,'status':'started','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'physical_gpu':args.gpu,'seed':args.seed,'command':sys.argv,'checkpoint_source':str(source_ckpt),'checkpoint_iteration_record':before.decode().strip(),
        'checkpoint_hashes':hashes,'phase_scale_rad':opt.phase_scale_rad,
        'split':'numeric filename order: train IDs 1..9000, heldout IDs 9001..10000',
        'train_overlap':[],'samples':samples,'output_directory':str(out),
        'script_sha256':sha(Path(__file__)),'metric_version':'piston_removed_v1','primary_metric':'rmse_lambda','metrics_definition':METRICS_DEFINITION}
    registry = root/'tests/test_history.jsonl'
    def save(status):
        manifest['status'] = status
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        import fcntl
        with open(registry,'a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.write(json.dumps(manifest)+'\n')
            f.flush()
            os.fsync(f.fileno())
    save('started')
    try:
        model = Pix2PixModel(opt).cuda().eval()
        # Enforce exact weight compatibility, since the legacy loader permits fallback.
        for key, name in [('netG','latest_net_G.pth'),('netCorr','latest_net_Corr.pth')]:
            state = torch.load(ckpt/name, map_location='cpu', weights_only=True)
            model.net[key].load_state_dict(state, strict=True)
        rows = []
        scale = opt.phase_scale_rad
        assert scale == 25.0, 'Fixed phase scale must be 25 rad'
        loader = DataLoader(Subset(dataset,selected),batch_size=1,shuffle=False,num_workers=0)
        for sample,batch in zip(samples,loader):
            with torch.inference_mode():
                pred = model(batch,mode='inference')['fake_image'][0,0].cpu().numpy()*scale
            gt = batch['image'][0,0].cpu().numpy()*scale
            intensity = batch['label'][0,0].cpu().numpy()
            error = pred-gt
            if not np.isfinite(pred).all():
                raise RuntimeError('Nonfinite prediction')
            metrics, pred0, gt0, error0 = phase_metrics(pred, gt)
            row = {'sample_id':sample['sample_id'], **metrics}
            rows.append(row)
            prefix = out/('sample_'+sample['sample_id'])
            savemat(str(prefix)+'.mat',{'prediction_rad':pred,'target_rad':gt,'error_rad':error,'prediction_piston_removed_rad':pred0,'target_piston_removed_rad':gt0,'error_piston_removed_rad':error0,'rmse_lambda':metrics['rmse_lambda'],'input_intensity':intensity,'phase_scale_rad':scale,'sample_id':sample['sample_id']})
            print(json.dumps(row),flush=True)
        with open(out/'metrics.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        render_overview(out, out/'overview.png', samples, before.decode().strip(), scale)
        manifest['visualization']={'overview':'overview.png','phase_units':'rad','rmse_units':'lambda','piston_removed':True,'tiff_saved':False}
        manifest['output_sha256']={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'manifest.json'}
        manifest['metrics']=rows
        manifest['mean_rmse_lambda']=float(np.mean([r['rmse_lambda'] for r in rows]))
        manifest['mean_rmse_rad']=float(np.mean([r['rmse_rad'] for r in rows]))
        manifest['finished_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        manifest['peak_allocated_GiB']=torch.cuda.max_memory_allocated()/2**30
        save('completed')
        print('TEST_COMPLETED',str(out),flush=True)
    except Exception as exc:
        manifest['error']=repr(exc);save('failed');raise

if __name__ == '__main__':
    main()
