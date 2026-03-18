import os
import torch
import torch.distributed as dist

def setup_ddp(rank, world_size):

    import os
    import torch.distributed as dist

    dist.init_process_group(
        backend='nccl',
        init_method='env://',  # required by torchrun
        world_size=world_size,
        rank=rank
    )

    # os.environ['MASTER_ADDR'] = 'localhost'
    # os.environ['MASTER_PORT'] = '12355'
    # dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    dist.destroy_process_group()
