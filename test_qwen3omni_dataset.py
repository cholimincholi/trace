"""Smoke test for Qwen3OmniDataset: load a sample, run collater, forward+backward."""
import sys, json, os, logging, torch
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO")

from models.model_qwen3omni import load_model
from dataset_qwen3omni import Qwen3OmniDataset

# Find a small annotation file that has Q + audio
ann_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_paper_final_38k.json"
assert os.path.exists(ann_path), f"Annotation file not found: {ann_path}"
print(f"Using ann_path: {ann_path}")

cfg = {
    "model_path": "/home1/irteam/.cache/huggingface/qwen3_omni_30b",
    "lora": True, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
    "freeze_audio_tower": True,
}
model, processor = load_model(cfg)
model = model.to("cuda")
print(f"GPU mem after load: {torch.cuda.memory_allocated()/1e9:.2f}GB")

ds = Qwen3OmniDataset(ann_path, processor, format_instruction="by_task")
print(f"Dataset size: {len(ds)}")
print(f"Sample 0 Q: {ds[0]['Q'][:80]}")
print(f"Sample 0 text: {ds[0]['text'][:150]}")
print(f"Sample 0 user_prompt: {ds[0]['user_prompt'][:200]}")
print()

# Take 1 sample, collate, forward+backward
batch = ds.collater([ds[0]])
print("Batch keys:", list(batch.keys()))
for k, v in batch.items():
    if hasattr(v, "shape"):
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")

# Move to GPU
moved = {}
for k, v in batch.items():
    if hasattr(v, "to"):
        vv = v.to("cuda")
        if vv.is_floating_point():
            vv = vv.to(torch.bfloat16)
        moved[k] = vv
    else:
        moved[k] = v
batch = moved

# Check label coverage
labels = batch["labels"]
n_label = (labels != -100).sum().item()
print(f"Label positions (non -100): {n_label}")

model.train()
out = model(
    input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"],
    input_features=batch["input_features"],
    feature_attention_mask=batch["feature_attention_mask"],
    labels=batch["labels"],
)
print(f"Forward OK. Loss={out.loss.item():.4f}")
out.loss.backward()
print(f"Backward OK.  GPU mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")
print("DONE")
