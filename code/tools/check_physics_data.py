"""Compare propagated predicted/GT phase MAT files, never camera images.

MAT inputs are radians. Without --predictions, run a GT identity check.
Pixel L1 here is a diagnostic, not the default feature training loss.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.io import loadmat

from models.physics import SHForward, load_config, read_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--predictions', help='Same-stem predicted phase MAT files, in radians')
    parser.add_argument('--targets', required=True)
    parser.add_argument('--amplitudes', default='')
    parser.add_argument('--count', type=int, default=3)
    args = parser.parse_args()
    cfg = load_config(args.config)
    optical = SHForward(cfg)
    paths = sorted(Path(args.targets).glob('*.mat'), key=lambda p: int(p.stem))[:args.count]
    if not paths:
        raise ValueError('No GT phase MAT files found')
    def read_phase(path):
        arrays = [v for k, v in loadmat(path).items() if not k.startswith('__')]
        if len(arrays) != 1 or arrays[0].ndim != 2:
            raise ValueError('Expected a single 2D phase MAT: ' + str(path))
        return torch.as_tensor(np.asarray(arrays[0]).copy(), dtype=torch.float32)[None, None] / 50
    for target_path in paths:
        gt_phase = read_phase(target_path)
        phase = read_phase(Path(args.predictions) / target_path.name) if args.predictions else gt_phase.clone()
        if phase.shape != gt_phase.shape:
            raise ValueError('Predicted and GT phase grids must match')
        amplitude = None
        if cfg['amplitude']['kind'] == 'per_sample':
            if not args.amplitudes:
                raise ValueError('--amplitudes is required')
            amplitude = read_map(Path(args.amplitudes) / (target_path.stem + '.npy')).float()
        with torch.no_grad():  # Evaluation only; prediction training keeps autograd.
            predicted = optical(phase, amplitude)
            target = optical(gt_phase, amplitude)
        print(json.dumps(dict(id=target_path.stem, identity_check=not bool(args.predictions),
                              phase_shape=list(phase.shape), simulation_shape=list(target.shape),
                              simulated_pixel_l1=(predicted-target).abs().mean().item(),
                              predicted_sum=predicted.sum().item(), target_sum=target.sum().item())))


if __name__ == '__main__':
    main()
