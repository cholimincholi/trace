import torch


def get_optimizer(model, config):
    num_parameters = 0
    p_wd, p_non_wd = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n:
            p_non_wd.append(p)
        else:
            p_wd.append(p)
        num_parameters += p.data.nelement()
    print(f"Trainable parameters: {num_parameters / 1e6:.2f}M")

    optim_params = [
        {"params": p_wd, "weight_decay": float(config.weight_decay)},
        {"params": p_non_wd, "weight_decay": 0},
    ]
    optimizer = torch.optim.AdamW(
        optim_params,
        lr=float(config.init_lr),
        betas=(0.9, float(config.beta2)),
        weight_decay=float(config.weight_decay),
    )
    return optimizer


class LinearWarmupLinearLRScheduler:
    """Linear warmup followed by linear decay (Time-R1 paper)."""
    def __init__(
        self, optimizer, max_epoch, iters_per_epoch, min_lr, init_lr, warmup_steps=0, warmup_start_lr=-1,
    ):
        self.optimizer = optimizer
        self.max_epoch = max_epoch
        self.iters_per_epoch = iters_per_epoch
        self.min_lr = min_lr
        self.init_lr = init_lr
        self.warmup_steps = warmup_steps
        self.warmup_start_lr = warmup_start_lr if warmup_start_lr >= 0 else init_lr

    def step(self, cur_epoch, cur_step):
        total_cur_step = cur_epoch * self.iters_per_epoch + cur_step
        if total_cur_step < self.warmup_steps:
            lr = self.warmup_start_lr + (self.init_lr - self.warmup_start_lr) * total_cur_step / max(1, self.warmup_steps)
        else:
            total_steps = self.max_epoch * self.iters_per_epoch
            progress = (total_cur_step - self.warmup_steps) / max(1, total_steps - self.warmup_steps)
            lr = self.init_lr + (self.min_lr - self.init_lr) * progress
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
