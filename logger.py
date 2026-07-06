import logging
import time
from collections import defaultdict, deque

import torch
import torch.distributed as dist

from dist_utils import is_dist_avail_and_initialized


class SmoothedValue:
    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    @property
    def median(self):
        if not self.deque:
            return 0.0
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        if not self.deque:
            return 0.0
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / max(self.count, 1)

    @property
    def max(self):
        if not self.deque:
            return 0.0
        return max(self.deque)

    @property
    def value(self):
        if not self.deque:
            return 0.0
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median, avg=self.avg, global_avg=self.global_avg, max=self.max, value=self.value
        )


class MetricLogger:
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            self.meters[k].update(v)

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, log_freq, header=None):
        i = 0
        if not header:
            header = ""
        start_time = time.time()
        for obj in iterable:
            yield obj
            i += 1
            if i % log_freq == 0:
                elapsed = time.time() - start_time
                logging.info(
                    header + self.delimiter.join(
                        [f"[{i}/{len(iterable) if hasattr(iterable, '__len__') else '?'}]"]
                        + [f"{name}: {str(meter)}" for name, meter in self.meters.items()]
                        + [f"time: {elapsed:.1f}s"]
                    )
                )

    def synchronize_between_processes(self):
        if not is_dist_avail_and_initialized():
            return
        for meter in self.meters.values():
            t = torch.tensor([meter.count, meter.total], dtype=torch.float64, device="cuda")
            dist.all_reduce(t)
            t = t.tolist()
            meter.count = int(t[0])
            meter.total = t[1]

    def global_avg(self):
        return {name: meter.global_avg for name, meter in self.meters.items()}
