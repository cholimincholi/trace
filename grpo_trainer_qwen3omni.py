"""
GRPORunnerQwen3Omni: GRPO loop adapted for Qwen3-Omni-30B-A3B-Instruct.

Overrides the parent's three hooks so they use `thinker.forward / generate`
directly. The parent's `train_epoch` stashes the batch as `self._cur_samples`
before invoking hooks; we read it from there.

Hook contract:
  - `_build_prompt_embeds(model_raw, samples) -> (placeholder, attn)`
        Returns (B, 1, 1) placeholder so the parent's `prompt_embeds.shape[0]`
        gives B. Qwen3-Omni doesn't use inputs_embeds for our path.
  - `_generate_completions(model_raw, prompt_embeds, prompt_atts) -> completion_ids`
  - `_get_per_token_logps(language_model, prompt_embeds, prompt_atts,
                           completion_ids, embed_tokens) -> token_logps`
"""
import logging

import torch

from grpo_trainer_audio import GRPORunner


class GRPORunnerQwen3Omni(GRPORunner):

    # ── 1. Cast thinker.lm_head to fp32 (TRL stability) ──────────────────────
    def _cast_lm_head_to_fp32(self, model_raw):
        peft_thinker = model_raw.model.thinker
        if hasattr(peft_thinker, "base_model"):
            target = peft_thinker.base_model.model if hasattr(peft_thinker.base_model, "model") else peft_thinker.base_model
        else:
            target = peft_thinker
        if not hasattr(target, "lm_head"):
            logging.warning("[GRPO-q3omni] no lm_head; skipping fp32 cast")
            return
        lm_head = target.lm_head
        original_dtype = lm_head.weight.dtype
        target.lm_head = lm_head.float()

        def cast_inputs_to_fp32(module, inputs):
            if not inputs: return inputs
            return (inputs[0].to(torch.float32),) + inputs[1:]
        target.lm_head.register_forward_pre_hook(cast_inputs_to_fp32)

        if getattr(target.config, "tie_word_embeddings", False):
            embed_module = target.get_input_embeddings()
            def cast_outputs_to_original_dtype(module, args, output):
                return output.to(original_dtype)
            embed_module.register_forward_hook(cast_outputs_to_original_dtype)
        logging.info(f"[GRPO-q3omni] Cast thinker.lm_head to fp32 (was {original_dtype})")

    # ── 2. Build "prompt embeds" placeholder (parent reads B from shape[0]) ──
    def _build_prompt_embeds(self, model_raw, samples):
        B = samples["input_ids"].shape[0]
        device = samples["input_ids"].device
        placeholder = torch.zeros(B, 1, 1, device=device)
        attn = torch.ones(B, 1, device=device)
        return placeholder, attn

    # ── 3. Generate G completions via thinker.generate ───────────────────────
    @torch.no_grad()
    def _generate_completions(self, model_raw, prompt_embeds, prompt_atts):
        samples = self._cur_samples
        thinker = model_raw.model.thinker
        thinker.eval()

        gc_was_on = getattr(thinker, "is_gradient_checkpointing", False)
        if gc_was_on and hasattr(thinker, "gradient_checkpointing_disable"):
            try: thinker.gradient_checkpointing_disable()
            except: pass

        # Expand inputs B → B*G manually to avoid audio/text shape mismatch
        # (Qwen3-Omni's generate spawns G internally but audio_tower output is
        # B-shaped at the audio merge point — safer to expand ourselves.)
        G = self.num_generations

        def _expand(t):
            if not torch.is_tensor(t): return t
            return t.repeat_interleave(G, dim=0)

        input_ids = _expand(samples["input_ids"])
        attn = _expand(samples["attention_mask"])
        input_features = _expand(samples["input_features"]) if torch.is_tensor(samples.get("input_features")) else samples.get("input_features")
        feat_att = _expand(samples["feature_attention_mask"]) if torch.is_tensor(samples.get("feature_attention_mask")) else samples.get("feature_attention_mask")
        # Match audio_tower's bf16 weights — collater hands us fp32 features.
        if torch.is_tensor(input_features) and input_features.dtype == torch.float32:
            input_features = input_features.to(torch.bfloat16)

        try:
            gen_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attn,
                input_features=input_features,
                feature_attention_mask=feat_att,
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=self.grpo_temperature,
                top_p=self.top_p,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            if getattr(self, "top_k", None) is not None:
                gen_kwargs["top_k"] = self.top_k
            full_ids = thinker.generate(**gen_kwargs)
        finally:
            thinker.train()
            if gc_was_on and hasattr(thinker, "gradient_checkpointing_enable"):
                try:
                    thinker.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False})
                except: pass

        P = input_ids.shape[1]
        completion_ids = full_ids[:, P:].contiguous()
        self._cur_prompt_length = P
        return completion_ids

    # ── 4. Per-token logps over completion via full forward ──────────────────
    def _get_per_token_logps(self, language_model_unused, prompt_embeds_unused,
                              prompt_atts_unused, completion_ids, embed_tokens_unused):
        samples = self._cur_samples
        model_raw = self.unwrap_dist_model(self.model)

        B = samples["input_ids"].shape[0]
        G = self.num_generations
        BG = completion_ids.shape[0]
        assert BG == B * G, f"shape mismatch: B={B}, G={G}, BG={BG}"
        C = completion_ids.shape[1]
        P = self._cur_prompt_length

        def _expand(t):
            if not torch.is_tensor(t): return t
            return t.repeat_interleave(G, dim=0)

        input_ids = _expand(samples["input_ids"])
        att = _expand(samples["attention_mask"])
        input_features = _expand(samples["input_features"]) if torch.is_tensor(samples.get("input_features")) else samples.get("input_features")
        feat_att = _expand(samples["feature_attention_mask"]) if torch.is_tensor(samples.get("feature_attention_mask")) else samples.get("feature_attention_mask")

        full_ids = torch.cat([input_ids, completion_ids], dim=1)
        comp_att = torch.ones(BG, C, device=att.device, dtype=att.dtype)
        full_att = torch.cat([att, comp_att], dim=1)

        thinker = model_raw.model.thinker
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = thinker(
                input_ids=full_ids,
                attention_mask=full_att,
                input_features=input_features,
                feature_attention_mask=feat_att,
                use_cache=False,
                return_dict=True,
            )
        logits = out.logits  # (B*G, P+C, vocab)
        comp_logits = logits[:, P - 1: P + C - 1, :].float() / self.grpo_temperature
        selected = torch.gather(comp_logits, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
        token_logps = selected - torch.logsumexp(comp_logits, dim=-1)
        return token_logps  # (B*G, C)
