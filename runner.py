import os
import json
import time
import datetime
import logging
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

from dist_utils import main_process, is_dist_avail_and_initialized, is_main_process, get_rank, get_world_size
from logger import MetricLogger, SmoothedValue
from utils import get_dataloader, prepare_sample
from optims import get_optimizer, LinearWarmupLinearLRScheduler


class Runner:
    def __init__(self, cfg, model, processor, datasets, job_id):
        self.config = cfg
        self.processor = processor

        # log
        self.output_dir = Path(self.config.config.run.output_dir) / job_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # settings
        self.device = torch.device(self.config.config.run.device)
        self.use_distributed = self.config.config.run.use_distributed
        self.start_epoch = 0
        self.evaluate_only = self.config.config.run.evaluate
        self.max_epoch = self.config.config.run.get("optims", {}).get("max_epoch", 0) if not self.evaluate_only else 0
        self.cuda_enabled = (self.device.type == "cuda")

        # model
        self._model = model

        if self.use_distributed:
            self._model.to(self.device)
            self.model = DDP(
                self._model,
                device_ids=[self.config.config.run.gpu],
                find_unused_parameters=False,
            )
        else:
            self._model.to(self.device)
            self.model = self._model

        # dataloaders
        task_balanced = self.config.config.run.get("task_balanced", False)
        self.train_loader = get_dataloader(datasets["train"], self.config.config.run, is_train=True, use_distributed=self.use_distributed, task_balanced=task_balanced)
        self.valid_loader = get_dataloader(datasets["valid"], self.config.config.run, is_train=False, use_distributed=self.use_distributed) if "valid" in datasets else None
        self.test_loader = get_dataloader(datasets["test"], self.config.config.run, is_train=False, use_distributed=self.use_distributed) if "test" in datasets else None

        # BFloat16 autocast (no GradScaler needed — bf16 has same dynamic range as fp32)
        self.use_amp = self.config.config.run.get("amp", False)
        self.scaler = None

        # optimizer & scheduler (skip for eval-only)
        if not self.evaluate_only:
            self.iters_per_epoch = len(self.train_loader) if self.config.config.run.epoch_based else self.config.config.run.iters_per_epoch
            self.optimizer = get_optimizer(self.model, self.config.config.run.optims)
            self.scheduler = LinearWarmupLinearLRScheduler(
                self.optimizer,
                max_epoch=self.max_epoch,
                iters_per_epoch=self.iters_per_epoch,
                min_lr=self.config.config.run.optims.min_lr,
                init_lr=self.config.config.run.optims.init_lr,
                warmup_steps=self.config.config.run.optims.warmup_steps,
                warmup_start_lr=self.config.config.run.optims.get("warmup_start_lr", -1),
            )
        else:
            self.iters_per_epoch = 0
            self.optimizer = None
            self.scheduler = None

        # wandb
        self.use_wandb = False
        wandb_cfg = self.config.config.run.get("wandb", None)
        if _WANDB_AVAILABLE and wandb_cfg and is_main_process() and not self.evaluate_only:
            wandb_kwargs = dict(
                project=wandb_cfg.get("project", "Qwen2Audio"),
                name=wandb_cfg.get("name", job_id),
                config=self.config.to_dict(),
                dir=str(self.output_dir),
            )
            if wandb_cfg.get("entity"):
                wandb_kwargs["entity"] = wandb_cfg["entity"]
            wandb.init(**wandb_kwargs)
            self.use_wandb = True
            logging.info("Wandb initialized")

        # Resume from checkpoint if specified
        resume_ckpt = self.config.config.run.get("resume_ckpt", None)
        if resume_ckpt and os.path.exists(resume_ckpt):
            logging.info(f"Resuming from checkpoint: {resume_ckpt}")
            ckpt = torch.load(resume_ckpt, map_location="cpu")
            if "epoch" in ckpt:
                self.start_epoch = ckpt["epoch"] + 1
                logging.info(f"Resuming from epoch {self.start_epoch}")
            del ckpt

        self.log_config()

    def unwrap_dist_model(self, model):
        return model.module if self.use_distributed else model

    def train_epoch(self, epoch):
        self.model.train()
        # Keep audio encoder in eval mode
        self._model.audio_tower.eval()

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))

        logging.info(f"Start training epoch {epoch}, {self.iters_per_epoch} iters per inner epoch.")
        header = f"Train: data epoch: [{epoch}]"

        for i in metric_logger.log_every(range(self.iters_per_epoch), self.config.config.run.log_freq, header=header):
            if i >= self.iters_per_epoch:
                break

            samples = next(self.train_loader)

            # Move tensor fields to GPU, keep string fields as-is
            gpu_samples = {}
            for k, v in samples.items():
                if torch.is_tensor(v):
                    gpu_samples[k] = v.cuda()
                else:
                    gpu_samples[k] = v

            self.scheduler.step(cur_epoch=epoch, cur_step=i)

            try:
                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.bfloat16):
                    outputs = self.model(
                        input_ids=gpu_samples["input_ids"],
                        attention_mask=gpu_samples["attention_mask"],
                        input_features=gpu_samples["input_features"],
                        feature_attention_mask=gpu_samples["feature_attention_mask"],
                        labels=gpu_samples["labels"],
                        n_chunks=gpu_samples.get("n_chunks", None),
                    )
                    loss = outputs.loss

                loss.backward()

                if (i + 1) % self.config.config.run.accum_grad_iters == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                metric_logger.update(loss=loss.item())
                metric_logger.update(lr=self.optimizer.param_groups[0]["lr"])

                if self.use_wandb:
                    global_step = epoch * self.iters_per_epoch + i
                    wandb.log({
                        "train/loss": loss.item(),
                        "train/lr": self.optimizer.param_groups[0]["lr"],
                        "train/epoch": epoch,
                        "train/global_step": global_step,
                    }, step=global_step)

            except torch.cuda.OutOfMemoryError:
                logging.warning(f"[Train] OOM at epoch {epoch}, iter {i}. Skipping.")
                torch.cuda.empty_cache()
                self.optimizer.zero_grad(set_to_none=True)
                continue

        metric_logger.synchronize_between_processes()
        logging.info("Averaged stats: " + str(metric_logger.global_avg()))
        return {k: f"{meter.global_avg:.3f}" for k, meter in metric_logger.meters.items()}

    @torch.no_grad()
    def valid_epoch(self, epoch, split, decode=False, save_json=False, single_gpu=False):
        model = self.unwrap_dist_model(self.model)
        model.eval()

        # Disable gradient checkpointing for generation (enables KV cache)
        if decode:
            base_model = model.model if hasattr(model, 'model') else model
            if hasattr(base_model.language_model, 'gradient_checkpointing_disable'):
                base_model.language_model.gradient_checkpointing_disable()
                logging.info("Disabled gradient checkpointing for eval generation")
            base_model.config.use_cache = True

        dataloader = getattr(self, split + "_loader", None)
        assert dataloader is not None

        # Set eval mode on dataset for decode (prompt-only, no answer in input)
        dataset = dataloader.dataset
        if decode:
            dataset.eval_mode = True

        metric_logger = MetricLogger(delimiter="  ")
        header = f"Eval: data epoch: [{epoch}]"

        results = []
        for samples in metric_logger.log_every(dataloader, self.config.config.run.log_freq, header=header):
            gpu_samples = {}
            for k, v in samples.items():
                if torch.is_tensor(v):
                    gpu_samples[k] = v.cuda()
                else:
                    gpu_samples[k] = v

            try:
                if decode:
                    # Generation mode: inputs have no answer, just generate
                    gen_texts = self._generate(model, gpu_samples)
                    res = {
                        "id": gpu_samples["id"],
                        "ground_truth": gpu_samples["text_answers"],
                        "text": gen_texts,
                        "task": gpu_samples["task"],
                        "loss": 0.0,
                        "acc": 0.0,
                        "total": 0,
                    }
                else:
                    with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.bfloat16):
                        outputs = model(
                            input_ids=gpu_samples["input_ids"],
                            attention_mask=gpu_samples["attention_mask"],
                            input_features=gpu_samples["input_features"],
                            feature_attention_mask=gpu_samples["feature_attention_mask"],
                            labels=gpu_samples["labels"],
                            n_chunks=gpu_samples.get("n_chunks", None),
                        )

                    loss = outputs.loss
                    logits = outputs.logits
                    labels = gpu_samples["labels"]
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    preds = shift_logits.argmax(dim=-1)
                    mask = (shift_labels != -100)
                    correct = (preds[mask] == shift_labels[mask]).float().sum()
                    total = mask.sum()

                    res = {
                        "id": gpu_samples["id"],
                        "ground_truth": gpu_samples["text_answers"],
                        "loss": loss.item(),
                        "acc": (correct / total).item() if total > 0 else 0,
                        "total": total.item(),
                    }

                results.append(res)

            except torch.cuda.OutOfMemoryError:
                logging.warning(f"[Eval] OOM during {split}. Skipping batch.")
                torch.cuda.empty_cache()
                continue

        # Restore dataset mode
        if decode:
            dataset.eval_mode = False

        if not single_gpu and is_dist_avail_and_initialized():
            torch.cuda.synchronize()
            dist.barrier()

        if save_json:
            if single_gpu:
                result_file = os.path.join(self.output_dir, f"eval_{split}_epoch_{epoch}.json")
                json.dump(results, open(result_file, "w"), ensure_ascii=False)
                logging.info(f"result file saved to {result_file}")
            else:
                self.save_result(results, self.output_dir, f"eval_{split}_epoch_{epoch}")

        agg = {"loss": 0.0, "n_sample": 0, "correct": 0.0, "n_token": 0}
        for item in results:
            n = len(item["id"])
            agg["loss"] += item.get("loss", 0) * n
            agg["n_sample"] += n
            agg["correct"] += item.get("acc", 0) * item.get("total", 0)
            agg["n_token"] += item.get("total", 0)

        if not single_gpu and is_dist_avail_and_initialized():
            for key in agg:
                t = torch.tensor(agg[key], dtype=torch.float64, device="cuda")
                dist.all_reduce(t)
                agg[key] = t.item()

        ret = {"loss": 0, "agg_metrics": 0}
        if agg["n_sample"] > 0:
            ret["loss"] = agg["loss"] / agg["n_sample"]
        if agg["n_token"] > 0:
            ret["agg_metrics"] = agg["correct"] / agg["n_token"]
        return ret

    def _generate(self, model, samples):
        """Generate text from the model for evaluation."""
        if hasattr(model, 'module'):
            gen_model = model.module
        else:
            gen_model = model
        gen_cfg = self.config.config.run
        generated_ids = gen_model.generate(
            input_ids=samples["input_ids"],
            attention_mask=samples["attention_mask"],
            input_features=samples["input_features"],
            feature_attention_mask=samples["feature_attention_mask"],
            n_chunks=samples.get("n_chunks", None),
            max_new_tokens=gen_cfg.get("max_new_tokens", 200),
            num_beams=gen_cfg.get("num_beams", 1),
            do_sample=gen_cfg.get("do_sample", False),
            min_length=gen_cfg.get("min_length", 1),
            temperature=gen_cfg.get("temperature", 1.0),
            top_p=gen_cfg.get("top_p", 0.9),
            repetition_penalty=gen_cfg.get("repetition_penalty", 1.0),
            length_penalty=gen_cfg.get("length_penalty", 1.0),
        )
        # Decode only the newly generated tokens
        input_len = samples["input_ids"].shape[1]
        generated_ids = generated_ids[:, input_len:]
        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return texts

    def save_result(self, result, result_dir, filename):
        result_file = os.path.join(result_dir, f"{filename}_rank{get_rank()}.json")
        final_result_file = os.path.join(result_dir, f"{filename}.json")
        json.dump(result, open(result_file, "w"), ensure_ascii=False)

        if is_dist_avail_and_initialized():
            dist.barrier()

        if is_main_process():
            merged = []
            for rank in range(get_world_size()):
                rf = os.path.join(result_dir, f"{filename}_rank{rank}.json")
                merged += json.load(open(rf, "r"))
            json.dump(merged, open(final_result_file, "w"), ensure_ascii=False)
            logging.info(f"result file saved to {final_result_file}")

    def train(self):
        start_time = time.time()
        best_agg_metric = 0
        best_epoch = 0

        for cur_epoch in range(self.start_epoch, self.max_epoch):
            if self.evaluate_only:
                break

            logging.info("Training Phase")
            train_stats = self.train_epoch(cur_epoch)
            self.log_stats(train_stats, split_name="train")

            skip_validation = self.config.config.run.get("skip_validation", False)
            if not skip_validation:
                if self.use_distributed:
                    dist.barrier()

                is_best = False
                if is_main_process():
                    logging.info("Validating Phase")
                    valid_log = self.valid_epoch(cur_epoch, "valid", decode=False, save_json=False, single_gpu=True)
                    if valid_log is not None:
                        agg_metrics = valid_log["agg_metrics"]
                        if agg_metrics > best_agg_metric:
                            best_agg_metric = agg_metrics
                            best_epoch = cur_epoch
                            is_best = True
                        valid_log["best_epoch"] = best_epoch
                        self.log_stats(valid_log, split_name="valid")

                        if self.use_wandb:
                            wandb.log({
                                "valid/loss": valid_log["loss"],
                                "valid/acc": valid_log["agg_metrics"],
                                "valid/best_acc": best_agg_metric,
                                "valid/best_epoch": best_epoch,
                                "epoch": cur_epoch,
                            }, step=(cur_epoch + 1) * self.iters_per_epoch)
            else:
                is_best = False

            if is_best:
                self.save_checkpoint(cur_epoch, is_best=True)
            self.save_checkpoint(cur_epoch, is_best=False)

            if self.use_distributed:
                dist.barrier()

        if self.evaluate_only:
            self.valid_epoch("best", "test", decode=True, save_json=True)

        total_time = time.time() - start_time
        logging.info(f"Training time {str(datetime.timedelta(seconds=int(total_time)))}")

        if self.use_wandb:
            wandb.finish()

    @main_process
    def log_config(self):
        with open(os.path.join(self.output_dir, "log.txt"), "a") as f:
            f.write(json.dumps(self.config.to_dict(), indent=4) + "\n")

    @main_process
    def log_stats(self, stats, split_name):
        if isinstance(stats, dict):
            log_stats = {f"{split_name}_{k}": v for k, v in stats.items()}
            with open(os.path.join(self.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps(log_stats) + "\n")

    @main_process
    def save_checkpoint(self, cur_epoch, is_best=False):
        model_no_ddp = self.unwrap_dist_model(self.model)
        # Save only trainable parameters (LoRA + projector)
        param_grad_dic = {k: v.requires_grad for k, v in model_no_ddp.named_parameters()}
        state_dict = model_no_ddp.state_dict()
        for k in list(state_dict.keys()):
            if k in param_grad_dic and not param_grad_dic[k]:
                del state_dict[k]

        save_obj = {
            "model": state_dict,
            "optimizer": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "epoch": cur_epoch,
        }
        tag = "best" if is_best else cur_epoch
        save_to = os.path.join(self.output_dir, f"checkpoint_{tag}.pth")
        logging.info(f"Saving checkpoint at epoch {cur_epoch} to {save_to}.")
        torch.save(save_obj, save_to)
