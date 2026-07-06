import logging
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from dist_utils import is_main_process, get_world_size, get_rank


def now():
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d%H%M")


def setup_logger():
    logging.basicConfig(
        level=logging.INFO if is_main_process() else logging.WARN,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )


class TaskBalancedSampler(Sampler):
    """Distributed sampler that yields indices in task-balanced order.

    Each effective batch (batch_size * world_size) contains equal numbers
    of samples from each task. Samples are shuffled within each task.
    """

    def __init__(self, dataset, batch_size, num_replicas=None, rank=None,
                 seed=42, drop_last=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas or get_world_size()
        self.rank = rank or get_rank()
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        # Group indices by task
        self.task_indices = defaultdict(list)
        for i, ann in enumerate(dataset.annotation):
            task = ann.get("task", "grounding")
            self.task_indices[task].append(i)

        self.tasks = sorted(self.task_indices.keys())
        self.num_tasks = len(self.tasks)

        if is_main_process():
            logging.info(f"[TaskBalancedSampler] {self.num_tasks} tasks: "
                         + ", ".join(f"{t}={len(self.task_indices[t])}" for t in self.tasks))

    def _build_indices(self):
        rng = np.random.RandomState(self.seed + self.epoch)

        # Shuffle within each task
        shuffled = {}
        for task in self.tasks:
            indices = self.task_indices[task].copy()
            rng.shuffle(indices)
            shuffled[task] = indices

        # Shard each task's indices across ranks first, then interleave
        min_len = min(len(v) for v in shuffled.values())
        per_rank_per_task = min_len // self.num_replicas

        task_shards = {}
        for task in self.tasks:
            start = self.rank * per_rank_per_task
            end = start + per_rank_per_task
            task_shards[task] = shuffled[task][start:end]

        # Interleave: alternate tasks within this rank
        indices = []
        for step in range(per_rank_per_task):
            for task in self.tasks:
                indices.append(task_shards[task][step])

        return indices

    def __iter__(self):
        return iter(self._build_indices())

    def __len__(self):
        min_task = min(len(v) for v in self.task_indices.values())
        per_task_bs = max(1, (self.batch_size * self.num_replicas) // self.num_tasks)
        total_batches = min_task // per_task_bs
        return total_batches * self.batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch


def get_dataloader(dataset, config, is_train=True, use_distributed=True,
                   task_balanced=False):
    if task_balanced and is_train:
        sampler = TaskBalancedSampler(
            dataset,
            batch_size=config.batch_size_train,
            num_replicas=get_world_size() if use_distributed else 1,
            rank=get_rank() if use_distributed else 0,
            seed=42,
        )
    elif use_distributed:
        sampler = DistributedSampler(
            dataset,
            shuffle=is_train,
            num_replicas=get_world_size(),
            rank=get_rank(),
            drop_last=True,
        )
    else:
        sampler = None

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size_train if is_train else config.batch_size_eval,
        num_workers=config.num_workers,
        pin_memory=True,
        sampler=sampler,
        shuffle=sampler is None and is_train,
        collate_fn=dataset.collater,
        drop_last=is_train,
    )

    if is_train:
        loader = IterLoader(loader, use_distributed=use_distributed)

    return loader


def prepare_sample(samples, cuda_enabled=True):
    if not cuda_enabled:
        return samples

    def _move(x):
        if torch.is_tensor(x):
            return x.cuda()
        elif isinstance(x, dict):
            return {k: _move(v) for k, v in x.items()}
        elif isinstance(x, list):
            return [_move(v) for v in x]
        return x

    return _move(samples)


class IterLoader:
    def __init__(self, dataloader: DataLoader, use_distributed: bool = False):
        self._dataloader = dataloader
        self.iter_loader = iter(self._dataloader)
        self._use_distributed = use_distributed
        self._epoch = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def __next__(self):
        try:
            data = next(self.iter_loader)
        except StopIteration:
            self._epoch += 1
            if hasattr(self._dataloader.sampler, "set_epoch") and self._use_distributed:
                self._dataloader.sampler.set_epoch(self._epoch)
            time.sleep(2)
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)
        return data

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._dataloader)
