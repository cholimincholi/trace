"""
GRPORunnerAF2: GRPO loop adapted for Audio Flamingo 2 (3B).

Inherits from GRPORunner and overrides the three hooks (build/generate/logps)
so they bypass the parent's `inputs_embeds` path and instead call AF2's
native `forward / generate(audio_x=, audio_x_mask=, lang_x=, ...)` API.

The parent's `train_epoch` stashes the current batch as `self._cur_samples`
before invoking the hooks; the AF2 overrides read it from there.

Hook contract (matching parent):
  - `_build_prompt_embeds(model_raw, samples) -> (placeholder, attn)`
        We return a (B*G_dummy=1, 1, 1) tensor solely so the parent can read
        `prompt_embeds.shape[0]` as B; AF2 doesn't actually use inputs_embeds.
        Actually the parent expects B from `prompt_embeds.shape[0]`, so we
        return a (B, 1, 1) tensor.
  - `_generate_completions(model_raw, prompt_embeds, prompt_atts) -> completion_ids`
  - `_get_per_token_logps(language_model, prompt_embeds, prompt_atts,
                           completion_ids, embed_tokens) -> token_logps`
"""
import logging

import torch

from grpo_trainer_audio import GRPORunner


class GRPORunnerAF2(GRPORunner):
    """GRPORunner with AF2-specific overrides."""

    # ── 1. Cast lm_head to fp32 (TRL stability) ───────────────────────────────
    def _cast_lm_head_to_fp32(self, model_raw):
        peft_lang = model_raw.model.lang_encoder
        target = peft_lang.base_model.model if hasattr(peft_lang, "base_model") else peft_lang
        if not hasattr(target, "lm_head"):
            logging.warning("[GRPO-af2] no lm_head; skipping fp32 cast")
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
        logging.info(f"[GRPO-af2] Cast lang_encoder.lm_head to fp32 (was {original_dtype})")

    # ── 2. Helpers ────────────────────────────────────────────────────────────
    @staticmethod
    def _stack_audio(samples, model_raw):
        input_features = samples["input_features"]
        n_chunks = samples.get("n_chunks")
        audio_x, audio_x_mask = model_raw._stack_audio_with_mask(input_features, n_chunks)
        if audio_x is not None:
            audio_x = audio_x.float()
        return audio_x, audio_x_mask

    # ── 3. Build "prompt embeds" — we just need a placeholder so the parent's
    #      `B = prompt_embeds.shape[0]` works. AF2 never uses inputs_embeds. ──
    def _build_prompt_embeds(self, model_raw, samples):
        B = samples["input_ids"].shape[0]
        device = samples["input_ids"].device
        placeholder = torch.zeros(B, 1, 1, device=device)
        attn = torch.ones(B, 1, device=device)
        return placeholder, attn

    # ── 4. Generate G completions via AF2's native generate ──────────────────
    @torch.no_grad()
    def _generate_completions(self, model_raw, prompt_embeds, prompt_atts):
        samples = self._cur_samples
        af2 = model_raw.model            # raw Flamingo
        af2.lang_encoder.eval()
        if hasattr(af2.lang_encoder, "gradient_checkpointing_disable"):
            try: af2.lang_encoder.gradient_checkpointing_disable()
            except: pass

        audio_x, audio_x_mask = self._stack_audio(samples, model_raw)
        lang_x = samples["input_ids"]
        attn = samples["attention_mask"]
        G = self.num_generations

        # AF2 conditions audio via cross-attn BEFORE generate spawns G samples,
        # so `num_return_sequences=G` would mismatch audio (B) vs text (B*G).
        # Manually expand inputs to B*G and use num_return_sequences=1 instead.
        audio_x_g = audio_x.repeat_interleave(G, dim=0) if audio_x is not None else None
        audio_mask_g = audio_x_mask.repeat_interleave(G, dim=0) if audio_x_mask is not None else None
        lang_x_g = lang_x.repeat_interleave(G, dim=0)
        attn_g = attn.repeat_interleave(G, dim=0)

        try:
            kwargs = dict(
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=self.grpo_temperature,
                top_p=self.top_p,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            if getattr(self, "top_k", None) is not None:
                kwargs["top_k"] = self.top_k
            out_ids = af2.generate(
                audio_x=audio_x_g, audio_x_mask=audio_mask_g,
                lang_x=lang_x_g, attention_mask=attn_g,
                **kwargs,
            )
        finally:
            af2.lang_encoder.train()
            if hasattr(af2.lang_encoder, "gradient_checkpointing_enable"):
                try:
                    af2.lang_encoder.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False})
                except: pass

        P = lang_x.shape[1]
        completion_ids = out_ids[:, P:].contiguous()
        # Stash for log-prob recompute (need P alignment).
        self._cur_prompt_length = P
        return completion_ids

    # ── 5. Compute per-token log-probs over completion via full forward ──────
    def _get_per_token_logps(self, language_model_unused, prompt_embeds_unused,
                              prompt_atts_unused, completion_ids, embed_tokens_unused):
        samples = self._cur_samples
        # Get the wrapper from the trainer — `self._model` is set by parent Runner
        # and is the (unwrapped) AF2Wrapper for AF2 trainings.
        model_raw = self.unwrap_dist_model(self.model)

        B = samples["input_ids"].shape[0]
        G = self.num_generations
        BG = completion_ids.shape[0]
        assert BG == B * G, f"shape mismatch: B={B}, G={G}, BG={BG}"
        C = completion_ids.shape[1]
        P = self._cur_prompt_length

        audio_x, audio_x_mask = self._stack_audio(samples, model_raw)
        lang_x = samples["input_ids"]
        attn = samples["attention_mask"]

        def _expand(t):
            if not torch.is_tensor(t): return t
            return t.repeat_interleave(G, dim=0)

        audio_x_g = _expand(audio_x) if audio_x is not None else None
        audio_mask_g = _expand(audio_x_mask) if audio_x_mask is not None else None
        lang_x_g = _expand(lang_x)
        attn_g = _expand(attn)

        full_ids = torch.cat([lang_x_g, completion_ids], dim=1)
        comp_attn = torch.ones(BG, C, device=attn_g.device, dtype=attn_g.dtype)
        full_attn = torch.cat([attn_g, comp_attn], dim=1)

        af2 = model_raw.model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = af2(
                audio_x=audio_x_g, audio_x_mask=audio_mask_g,
                lang_x=full_ids, attention_mask=full_attn,
                labels=None, clear_conditioned_layers=True, use_cache=False,
            )
        logits = out.logits  # (B*G, P+C, vocab)
        comp_logits = logits[:, P - 1: P + C - 1, :].float() / self.grpo_temperature
        selected = torch.gather(comp_logits, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
        token_logps = selected - torch.logsumexp(comp_logits, dim=-1)
        return token_logps  # (B*G, C)
