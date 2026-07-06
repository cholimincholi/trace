"""
GRPORunner: extends the Qwen2Audio Runner to use GRPO training instead of SFT.

Aligned with Time-R1 (DAPO token-level loss) + TRL numerical stability:
  - Generates G completions per prompt (instead of teacher-forcing)
  - Computes per-token log probs for model & reference (LoRA disabled)
  - Calculates IoU/format rewards
  - Computes group-relative advantages
  - DAPO token-level loss with KL penalty (Time-R1 Appendix B)
  - TRL standard: lm_head fp32, selective_log_softmax, temperature scaling
  - Manual gradient allreduce (forward bypasses DDP wrapper)
"""

import logging
from collections import defaultdict

import torch

from runner import Runner
from logger import MetricLogger, SmoothedValue



class GRPORunner(Runner):
    """Runner with GRPO training loop, inheriting all infra from Runner."""

    def __init__(self, cfg, model, processor, datasets, job_id, reward_funcs=None, ref_model=None):
        super().__init__(cfg, model, processor, datasets, job_id)

        grpo_cfg = self.config.config.get("grpo", {})
        self.num_generations = grpo_cfg.get("num_generations", 4)
        self.beta = grpo_cfg.get("beta", 0.04)
        self.max_completion_length = grpo_cfg.get("max_completion_length", 256)
        self.grpo_temperature = grpo_cfg.get("temperature", 1.0)
        self.top_p = grpo_cfg.get("top_p", 0.9)
        self.top_k = grpo_cfg.get("top_k", None)
        self.reward_funcs = reward_funcs or []
        reward_weights = grpo_cfg.get("reward_weights", None)
        if reward_weights:
            self.reward_weights = torch.tensor(reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(self.reward_funcs), dtype=torch.float32)

        # Extra kwargs passed to reward functions (e.g., center_sigma_ratio)
        self.reward_kwargs = grpo_cfg.get("reward_kwargs", {})

        self.tokenizer = processor.tokenizer
        self.use_lora = self.config.config.model.get("lora", True)

        # Reference model for KL divergence (full finetune only)
        if not self.use_lora and ref_model is None:
            raise ValueError("ref_model must be provided when lora=False (full finetune mode)")
        if ref_model is not None:
            ref_model.to(self.device)
            logging.info(f"[GRPO] Reference model moved to {self.device}")
        self.ref_model = ref_model

        logging.info(f"GRPO config: G={self.num_generations}, beta={self.beta}, "
                     f"max_completion={self.max_completion_length}, temp={self.grpo_temperature}, "
                     f"reward_weights={self.reward_weights.tolist()}, "
                     f"mode={'lora' if self.use_lora else 'full_finetune'}")

    def _cast_lm_head_to_fp32(self, model_raw):
        """Cast lm_head to fp32 for numerical stability (TRL standard)."""
        lm_head = model_raw.language_model.lm_head
        original_dtype = lm_head.weight.dtype
        model_raw.language_model.lm_head = lm_head.float()

        def cast_inputs_to_fp32(module, inputs):
            if not inputs:
                return inputs
            return (inputs[0].to(torch.float32),) + inputs[1:]

        model_raw.language_model.lm_head.register_forward_pre_hook(cast_inputs_to_fp32)

        if getattr(model_raw.language_model.config, "tie_word_embeddings", False):
            embed_module = model_raw.language_model.get_input_embeddings()
            def cast_outputs_to_original_dtype(module, args, output):
                return output.to(original_dtype)
            embed_module.register_forward_hook(cast_outputs_to_original_dtype)

        logging.info(f"[GRPO] Cast lm_head to fp32 (was {original_dtype})")

    def _build_prompt_embeds(self, model_raw, samples):
        """Encode audio and build prompt embeddings."""
        input_ids = samples["input_ids"]
        attention_mask = samples["attention_mask"]
        input_features = samples["input_features"]
        feature_attention_mask = samples["feature_attention_mask"]
        n_chunks = samples["n_chunks"]

        embed_tokens = model_raw.get_input_embeddings()
        inputs_embeds = embed_tokens(input_ids)

        if input_features is not None and max(n_chunks) > 0:
            audio_features_flat = model_raw._encode_audio_windowed(
                input_features, feature_attention_mask, n_chunks, inputs_embeds
            )
            special_audio_mask = (input_ids == model_raw.config.audio_token_id).to(inputs_embeds.device)
            special_audio_mask = special_audio_mask.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(special_audio_mask, audio_features_flat)

        return inputs_embeds, attention_mask

    @torch.no_grad()
    def _generate_completions(self, model_raw, prompt_embeds, prompt_atts):
        """Generate G completions per prompt using sampling."""
        target_dtype = prompt_embeds.dtype
        prompt_embeds = prompt_embeds.to(target_dtype)

        model_raw.language_model.eval()
        if hasattr(model_raw.language_model, 'gradient_checkpointing_disable'):
            model_raw.language_model.gradient_checkpointing_disable()

        G = self.num_generations
        try:
            gen_kwargs = dict(
                inputs_embeds=prompt_embeds,
                attention_mask=prompt_atts,
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=self.grpo_temperature,
                top_p=self.top_p,
                use_cache=True,
                remove_invalid_values=True,
                num_return_sequences=G,
            )
            if self.top_k is not None:
                gen_kwargs["top_k"] = self.top_k
            # outputs: (B*G, new_len) — all G completions in one batched call
            completion_ids = model_raw.language_model.generate(**gen_kwargs)
        finally:
            model_raw.language_model.train()
            if hasattr(model_raw.language_model, 'gradient_checkpointing_enable'):
                model_raw.language_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        return completion_ids

    def _get_per_token_logps(self, language_model, prompt_embeds, prompt_atts, completion_ids, embed_tokens):
        """Compute per-token log probabilities for all completions in one batched forward pass."""
        B_times_G, C = completion_ids.shape
        B = prompt_embeds.shape[0]
        G = B_times_G // B
        P = prompt_embeds.shape[1]
        target_dtype = prompt_embeds.dtype

        # Expand prompt to match B*G
        p_emb = prompt_embeds.repeat_interleave(G, dim=0)   # (B*G, P, D)
        p_att = prompt_atts.repeat_interleave(G, dim=0)     # (B*G, P)

        c_emb = embed_tokens(completion_ids)                 # (B*G, C, D)
        full_emb = torch.cat([p_emb, c_emb], dim=1).to(target_dtype)  # (B*G, P+C, D)
        full_att = torch.cat([p_att, torch.ones(B_times_G, C, device=p_att.device, dtype=p_att.dtype)], dim=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = language_model(
                inputs_embeds=full_emb,
                attention_mask=full_att,
                return_dict=True,
                use_cache=False,
            ).logits  # (B*G, P+C, vocab)

        comp_logits = logits[:, P - 1: P + C - 1, :].float() / self.grpo_temperature  # (B*G, C, vocab)
        selected = torch.gather(comp_logits, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
        token_logps = selected - torch.logsumexp(comp_logits, dim=-1)  # (B*G, C)

        return token_logps

    def _compute_completion_mask(self, completion_ids, eos_token_id):
        """Create mask: 1 for tokens up to and including first EOS, 0 after."""
        is_eos = (completion_ids == eos_token_id)
        device = completion_ids.device
        B, C = completion_ids.shape

        eos_idx = torch.full((B,), C, dtype=torch.long, device=device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]

        seq_indices = torch.arange(C, device=device).expand(B, -1)
        completion_mask = (seq_indices <= eos_idx.unsqueeze(1)).int()

        return completion_mask

    def _sync_gradients(self):
        """Manual gradient allreduce (forward bypasses DDP wrapper)."""
        if self.use_distributed:
            for param in self.model.parameters():
                if param.grad is not None:
                    torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.AVG)

    def train_epoch(self, epoch):
        """GRPO training epoch."""
        self.model.train()
        self._model.audio_tower.eval()

        # Dynamic sampling stats (for logging)
        ds_stats = defaultdict(lambda: {"total": 0, "zero_grad": 0})

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))
        metric_logger.add_meter("reward", SmoothedValue(window_size=1, fmt="{value:.4f}"))
        metric_logger.add_meter("reward_std", SmoothedValue(window_size=1, fmt="{value:.4f}"))
        metric_logger.add_meter("kl", SmoothedValue(window_size=1, fmt="{value:.4f}"))
        metric_logger.add_meter("comp_len", SmoothedValue(window_size=1, fmt="{value:.1f}"))

        logging.info(f"Start GRPO training epoch {epoch}, {self.iters_per_epoch} iters per epoch.")
        header = f"GRPO Train: epoch [{epoch}]"

        model_raw = self.unwrap_dist_model(self.model)
        embed_tokens = model_raw.get_input_embeddings()
        eos_token_id = self.tokenizer.eos_token_id or 151643

        if not hasattr(self, '_lm_head_casted'):
            self._cast_lm_head_to_fp32(model_raw)
            self._lm_head_casted = True

        self.optimizer.zero_grad()

        accum_grad_iters = self.config.config.run.accum_grad_iters
        G = self.num_generations
        accum_count = 0

        for i in metric_logger.log_every(range(self.iters_per_epoch), self.config.config.run.log_freq, header=header):
            if i >= self.iters_per_epoch:
                break

            samples = next(self.train_loader)

            # Move tensor fields to GPU
            gpu_samples = {}
            for k, v in samples.items():
                if torch.is_tensor(v):
                    gpu_samples[k] = v.cuda()
                else:
                    gpu_samples[k] = v

            # Stash for subclasses (e.g. AF2 GRPO) whose generate/logps hooks
            # need the raw samples (audio chunks etc) rather than inputs_embeds.
            self._cur_samples = gpu_samples

            self.scheduler.step(cur_epoch=epoch, cur_step=i)

            loss = None
            local_error = torch.zeros(1, device="cuda")

            try:
                # ======== Step 1: Build prompt embeddings ========
                with torch.no_grad():
                    prompt_embeds, prompt_atts = self._build_prompt_embeds(model_raw, gpu_samples)

                # ======== Step 2: Generate G completions ========
                with torch.no_grad():
                    completion_ids = self._generate_completions(model_raw, prompt_embeds, prompt_atts)

                completion_mask = self._compute_completion_mask(completion_ids, eos_token_id)

                # ======== Step 3: Compute per-token logps (model, with grad) ========
                per_token_logps = self._get_per_token_logps(
                    model_raw.language_model, prompt_embeds, prompt_atts,
                    completion_ids, embed_tokens
                )

                # ======== Step 4: Compute per-token logps (reference) ========
                with torch.no_grad():
                    if self.use_lora:
                        with model_raw.language_model.disable_adapter():
                            ref_per_token_logps = self._get_per_token_logps(
                                model_raw.language_model, prompt_embeds, prompt_atts,
                                completion_ids, embed_tokens
                            )
                    else:
                        ref_per_token_logps = self._get_per_token_logps(
                            self.ref_model.language_model, prompt_embeds, prompt_atts,
                            completion_ids, embed_tokens
                        )

                # ======== Step 5: KL divergence ========
                if self.beta != 0.0:
                    log_ratio = ref_per_token_logps - per_token_logps
                    log_ratio = log_ratio.clamp(-20.0, 20.0)
                    per_token_kl = torch.exp(log_ratio) - log_ratio - 1

                # ======== Step 6: Decode completions & compute rewards ========
                completions_text = self.tokenizer.batch_decode(
                    completion_ids, skip_special_tokens=True
                )

                B = prompt_embeds.shape[0]

                # Log generations
                for gi, comp in enumerate(completions_text):
                    b_idx = gi // G
                    g_idx = gi % G
                    sol = gpu_samples["solution"][b_idx]
                    if g_idx == 0:
                        logging.info(f"[QUERY b={b_idx}] {gpu_samples['Q'][b_idx]}")
                    logging.info(f"[GEN b={b_idx} g={g_idx}] {comp}")
                    logging.info(f"[GT  b={b_idx}] solution={sol}, duration={gpu_samples['duration'][b_idx]}")

                # Expand GT fields to match B*G
                solutions = []
                durations_list = []
                tasks_list = []
                for idx in range(B):
                    for _ in range(G):
                        solutions.append(gpu_samples["solution"][idx])
                        durations_list.append(gpu_samples["duration"][idx])
                        tasks_list.append(gpu_samples["task"][idx] if "task" in gpu_samples else "grounding")

                # Compute rewards
                device = completion_ids.device
                rewards_per_func = torch.zeros(B * G, len(self.reward_funcs), device=device)
                reward_masks = torch.ones(B * G, len(self.reward_funcs), device=device)
                for fi, reward_func in enumerate(self.reward_funcs):
                    r = reward_func(
                        completions=completions_text,
                        solution=solutions,
                        durations=durations_list,
                        tasks=tasks_list,
                        **self.reward_kwargs,
                    )
                    for ri, rv in enumerate(r):
                        if rv is None:
                            reward_masks[ri, fi] = 0.0
                        else:
                            rewards_per_func[ri, fi] = float(rv)

                rewards = (rewards_per_func * self.reward_weights.to(device) * reward_masks).sum(dim=1)

                # NaN reward guard
                if torch.isnan(rewards).any() or torch.isinf(rewards).any():
                    logging.warning(f"[GRPO] NaN/Inf rewards at iter {i}. Skipping.")
                    local_error.fill_(1.0)
                    raise RuntimeError("NaN reward")

                # ======== Step 7: Group-relative advantages ========
                mean_grouped = rewards.view(B, G).mean(dim=1).repeat_interleave(G)
                std_grouped = rewards.view(B, G).std(dim=1).repeat_interleave(G)
                advantages = (rewards - mean_grouped) / (std_grouped + 1e-4)

                # Log zero-gradient prompts (std=0 → advantage=0 → no gradient)
                for b in range(B):
                    task = tasks_list[b * G]
                    ds_stats[task]["total"] += 1
                    if std_grouped[b * G].item() < 1e-8:
                        ds_stats[task]["zero_grad"] += 1

                # ======== Step 8: DAPO token-level loss ========
                per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
                if self.beta != 0.0:
                    per_token_loss = -(per_token_loss - self.beta * per_token_kl)
                else:
                    per_token_loss = -per_token_loss

                loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1)
                loss = loss / accum_grad_iters

            except torch.cuda.OutOfMemoryError:
                logging.error(f"[GRPO] OOM at epoch {epoch}, iter {i}. Skipping batch.")
                torch.cuda.empty_cache()
                local_error.fill_(1.0)
            except (torch.AcceleratorError, RuntimeError) as e:
                err_msg = str(e).lower()
                if "assert" in err_msg or "nan" in err_msg or "inf" in err_msg or "device-side" in err_msg:
                    logging.warning(f"[GRPO] NaN/Inf at epoch {epoch}, iter {i}. Skipping.")
                    torch.cuda.empty_cache()
                    local_error.fill_(1.0)
                else:
                    logging.error(f"[GRPO] Error at epoch {epoch}, iter {i}: {e}")
                    raise
            except Exception as e:
                import traceback as tb
                logging.error(f"[GRPO] Error at epoch {epoch}, iter {i}: {e}")
                logging.error(tb.format_exc())
                raise

            # NaN/Inf loss guard
            if loss is not None and (torch.isnan(loss) or torch.isinf(loss)):
                logging.warning(f"[GRPO] NaN/Inf loss at iter {i}. Skipping.")
                local_error.fill_(1.0)

            # Sync error flag: if ANY rank failed, ALL ranks skip backward
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(local_error, op=torch.distributed.ReduceOp.MAX)
            if local_error.item() > 0:
                logging.info(f"[GRPO] Skipping backward at iter {i} (error on one or more ranks)")
                continue

            # ======== Backward & optimize ========
            loss.backward()
            accum_count += 1

            if accum_count >= accum_grad_iters:
                self._sync_gradients()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                accum_count = 0

            # ======== Logging ========
            metric_logger.update(loss=loss.item() * accum_grad_iters)
            metric_logger.update(lr=self.optimizer.param_groups[0]["lr"])
            metric_logger.update(reward=rewards.mean().item())
            metric_logger.update(reward_std=std_grouped.mean().item())
            if self.beta != 0.0:
                mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()
                metric_logger.update(kl=mean_kl.item())
            else:
                mean_kl = torch.tensor(0.0)
                metric_logger.update(kl=0.0)
            metric_logger.update(comp_len=completion_mask.sum(1).float().mean().item())

            if self.use_wandb:
                import wandb
                global_step = epoch * self.iters_per_epoch + i
                log_dict = {
                    "train/loss": loss.item() * accum_grad_iters,
                    "train/lr": self.optimizer.param_groups[0]["lr"],
                    "train/reward": rewards.mean().item(),
                    "train/reward_std": std_grouped.mean().item(),
                    "train/kl": mean_kl.item(),
                    "train/completion_length": completion_mask.sum(1).float().mean().item(),
                }
                for fi, rf in enumerate(self.reward_funcs):
                    mask_fi = reward_masks[:, fi]
                    if mask_fi.sum() > 0:
                        log_dict[f"train/reward_{rf.__name__}"] = (rewards_per_func[:, fi] * mask_fi).sum().item() / mask_fi.sum().item()

                # Sub-components from reasoning_gated_reward (if used).
                # Read from function attribute set inside the reward fn — this is the
                # same object reachable from both __main__ and `grpo_audio` modules
                # because the reward function passed in self.reward_funcs is a single
                # function object, not a re-imported copy.
                for rf in self.reward_funcs:
                    stats = getattr(rf, "stats", None)
                    if stats is not None and stats.get("n", 0) > 0:
                        log_dict["train/reasoning/answer_correct"] = stats["answer_correct"]
                        log_dict["train/reasoning/timeline_hungarian"] = stats["timeline_score"]
                        log_dict["train/reasoning/exp_factor"] = stats["exp_factor"]
                        break

                for task_name in set(tasks_list):
                    task_idx = [j for j, t in enumerate(tasks_list) if t == task_name]
                    if task_idx:
                        for fi, rf in enumerate(self.reward_funcs):
                            mask_fi = reward_masks[task_idx, fi]
                            if mask_fi.sum() > 0:
                                log_dict[f"train/reward_task/{task_name}/{rf.__name__}"] = (rewards_per_func[task_idx, fi] * mask_fi).sum().item() / mask_fi.sum().item()

                wandb.log(log_dict, step=global_step)

        # Flush remaining accumulated gradients (sync accum_count across ranks first)
        if self.use_distributed:
            accum_sync = torch.tensor([accum_count], device="cuda")
            torch.distributed.all_reduce(accum_sync, op=torch.distributed.ReduceOp.MAX)
            should_flush = accum_sync.item() > 0
        else:
            should_flush = accum_count > 0
        if should_flush:
            self._sync_gradients()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
            logging.info(f"[GRPO] Flushed {accum_count} remaining accumulated gradients")

        # Log zero-gradient stats
        logging.info("[DS] === Zero-Gradient Stats ===")
        for task, stats in ds_stats.items():
            total = stats["total"]
            zero = stats["zero_grad"]
            rate = zero / total * 100 if total > 0 else 0
            logging.info(f"[DS] {task}: total={total}, zero_grad={zero}, zero_rate={rate:.1f}%")

        metric_logger.synchronize_between_processes()
        if metric_logger.meters["loss"].count > 0:
            logging.info("Averaged stats: " + str(metric_logger.global_avg()))
            return {
                k: "{:.3f}".format(meter.global_avg)
                for k, meter in metric_logger.meters.items()
            }
        else:
            logging.warning("No successful iterations this epoch.")
            return {}
