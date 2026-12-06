"""BasicTS 1.1.0 starts DDP for gpus="0,1", then skips the gradient average
and lets only GPU 0 decide to stop. The launched processes are new
interpreters, so the original training function is grabbed at import.
"""
import contextlib

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import basicts.launcher as launcher
from basicts.runners.basicts_runner import BasicTSRunner

_stock_training = launcher.training_func
_patched = False


def _patch():
    global _patched
    DDP.no_sync = lambda self: contextlib.nullcontext()
    if _patched:
        return
    _patched = True
    orig_on_epoch_end = BasicTSRunner.on_epoch_end

    def on_epoch_end(self, epoch, step):
        orig_on_epoch_end(self, epoch, step)
        if dist.is_initialized():
            flag = torch.tensor(
                [int(self.should_training_stop)],
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            dist.broadcast(flag, src=0)
            self.should_training_stop = bool(flag.item())
            if epoch == 1:
                total = torch.zeros(1, device=flag.device)
                with torch.no_grad():
                    for p in self.model.parameters():
                        total += p.detach().float().sum()
                both = [torch.zeros_like(total) for _ in range(dist.get_world_size())]
                dist.all_gather(both, total)
                if dist.get_rank() == 0:
                    sums = [round(t.item(), 4) for t in both]
                    self.logger.info(f"DDP check param sums {sums}")

    BasicTSRunner.on_epoch_end = on_epoch_end


def training_func(cfg):
    _patch()
    _stock_training(cfg)


def install():
    launcher.training_func = training_func
