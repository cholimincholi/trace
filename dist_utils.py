import os
import logging
import functools

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def init_distributed_mode(config):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        config.rank = int(os.environ["RANK"])
        config.world_size = int(os.environ["WORLD_SIZE"])
        config.gpu = int(os.environ.get("LOCAL_RANK", 0))
    else:
        logging.info("Not using distributed mode")
        config.use_distributed = False
        return

    config.use_distributed = True
    torch.cuda.set_device(config.gpu)
    config.dist_backend = "nccl"
    logging.info(
        "| distributed init (rank {}, gpu {}): {}".format(
            config.rank, config.gpu, config.dist_url
        )
    )
    dist.init_process_group(
        backend=config.dist_backend,
        init_method=config.dist_url,
        world_size=config.world_size,
        rank=config.rank,
    )
    dist.barrier()


def main_process(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if is_main_process():
            return func(*args, **kwargs)
        return None
    return wrapper
