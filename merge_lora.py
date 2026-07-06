"""Merge SFT LoRA weights into base model and save as full checkpoint."""
import sys
import os
import argparse
import torch
import logging
from peft import LoraConfig, get_peft_model, TaskType

logging.basicConfig(level=logging.INFO)
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO")
from models.model import Qwen2AudioForConditionalGeneration

MODEL_PATH = "/home/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"

def merge(sft_ckpt, output_path, lora_rank=32, lora_alpha=64, save_hf=False):
    os.makedirs(output_path if save_hf else os.path.dirname(output_path), exist_ok=True)

    logging.info(f"Loading base model...")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, inference_mode=False,
        r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model.language_model = get_peft_model(model.language_model, peft_config)

    logging.info(f"Loading SFT checkpoint from {sft_ckpt}")
    ckpt = torch.load(sft_ckpt, map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)

    logging.info("Merging LoRA weights...")
    model.language_model = model.language_model.merge_and_unload()

    if save_hf:
        logging.info(f"Saving HF-format model to {output_path}")
        model.save_pretrained(output_path)
        # Copy processor files from base model
        import shutil
        for fname in ["preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                      "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
                      "chat_template.json"]:
            src = os.path.join(MODEL_PATH, fname)
            if os.path.exists(src):
                shutil.copy(src, output_path)
    else:
        logging.info(f"Saving merged model to {output_path}")
        torch.save({"model": model.state_dict()}, output_path)
        size_gb = os.path.getsize(output_path) / 1e9
        logging.info(f"Done. File size: {size_gb:.1f} GB")

    logging.info("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-ckpt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--save-hf", action="store_true",
                        help="Save in HuggingFace format (for GRPO training)")
    args = parser.parse_args()
    merge(args.sft_ckpt, args.output, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
          save_hf=args.save_hf)
