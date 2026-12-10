"""Run three real optimizer updates before launching a long GPU training job."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import itertools
import time
import torch
from options.train_options import TrainOptions
from data.SH_dataset import SHDataset
from torch.utils.data import DataLoader
from trainers.pix2pix_trainer import Pix2PixTrainer

if __name__ == '__main__':
    opt = TrainOptions().parse()
    dataset = SHDataset(opt, opt.dataroot, train=True)
    loader = DataLoader(dataset, batch_size=opt.batchSize, num_workers=0)
    trainer = Pix2PixTrainer(opt)
    for step, batch in enumerate(itertools.cycle(loader)):
        started = time.monotonic()
        trainer.run_generator_one_step(batch)
        trainer.run_discriminator_one_step(batch)
        losses = {k: float(v.detach().mean()) for k,v in trainer.get_latest_losses().items()}
        if not all(torch.isfinite(torch.tensor(v)) for v in losses.values()):
            raise RuntimeError('Nonfinite losses: ' + repr(losses))
        output = trainer.get_latest_generated().detach()
        assert output.shape[1:] == (1,256,256)
        assert torch.isfinite(output).all() and output.abs().max() <= 1
        print(json.dumps({'step':step+1,'seconds':time.monotonic()-started,'losses':losses,'peak_GiB': [torch.cuda.max_memory_allocated(i)/2**30 for i in opt.gpu_ids]}),flush=True)
        if step == 2:
            break
    trainer.save('smoke')
    print('COSH_SMOKE_OK',flush=True)
