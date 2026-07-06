import json
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import hydra
from omegaconf import DictConfig, OmegaConf

from utils import now, setup_logger
from config import Config
from dist_utils import get_rank, init_distributed_mode
from models import load_model, _resolve_arch
from dataset import Qwen2AudioDataset
from dataset_qwen3omni import Qwen3OmniDataset
from dataset_af2 import AF2Dataset
from runner import Runner


def _make_dataset(ann_path, processor, format_instruction, arch):
    if arch == "qwen3omni":
        return Qwen3OmniDataset(ann_path, processor, format_instruction=format_instruction)
    if arch == "af2":
        return AF2Dataset(ann_path, processor, format_instruction=format_instruction)
    return Qwen2AudioDataset(ann_path, processor, format_instruction=format_instruction)


def setup_seeds(config):
    seed = config.seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


@hydra.main(version_base=None, config_path="configs")
def main(hydra_cfg: DictConfig):
    job_id = now()
    OmegaConf.set_struct(hydra_cfg, False)
    cfg = Config.__new__(Config)
    cfg.config = hydra_cfg
    cfg.args = None

    run_config = cfg.config.run
    model_config = cfg.config.model
    data_config = cfg.config.datasets

    # initialize distributed training
    init_distributed_mode(run_config)
    setup_seeds(run_config)
    setup_logger()

    cfg.pretty_print()

    # build model & processor
    model, processor = load_model(model_config)

    # build datasets — pick dataset class to match the model architecture
    format_instruction = run_config.get("format_instruction", True)
    arch = _resolve_arch(model_config)
    datasets = {
        "train": _make_dataset(data_config.train_ann_path, processor, format_instruction, arch),
    }
    if data_config.get("valid_ann_path", None):
        datasets["valid"] = _make_dataset(data_config.valid_ann_path, processor, format_instruction, arch)
    if data_config.get("test_ann_path", None):
        datasets["test"] = _make_dataset(data_config.test_ann_path, processor, format_instruction, arch)

    # build runner & train
    runner = Runner(cfg, model, processor, datasets, job_id)
    runner.train()


if __name__ == "__main__":
    main()
