"""Smoke test: load AF2 with LoRA, run a single SFT forward+backward."""
import sys, os, logging, torch
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO")

from models.model_af2 import load_model
from dataset_af2 import AF2Dataset

cfg = {
    "model_path": "/home1/irteam/.cache/huggingface/audio-flamingo-2",
    "lora": True, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
}
model, processor = load_model(cfg)
model = model.to("cuda")
print(f"Loaded. GPU mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")

ann_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_paper_final_38k_rat_v4.json"
ds = AF2Dataset(ann_path, processor, format_instruction="by_task")
print(f"Dataset size: {len(ds)}")
print(f"Sample 0 Q: {ds[0]['Q'][:80]}")
print(f"Sample 0 text: {ds[0]['text'][:150]}")
print(f"Sample 0 chunks: {ds[0]['audio_chunks'].shape}")

batch = ds.collater([ds[0]])
print("Batch keys:", list(batch.keys()))
for k, v in batch.items():
    if hasattr(v, "shape"):
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")
print(f"  n_chunks={batch['n_chunks']}")

moved = {}
for k, v in batch.items():
    if torch.is_tensor(v):
        moved[k] = v.to("cuda")
    else:
        moved[k] = v
batch = moved

labels = batch["labels"]
n_label = (labels != -100).sum().item()
print(f"Label positions: {n_label}")

model.train()
out = model(
    input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"],
    input_features=batch["input_features"],
    feature_attention_mask=batch["feature_attention_mask"],
    n_chunks=batch["n_chunks"],
    labels=batch["labels"],
)
print(f"Forward OK. Loss={out.loss.item():.4f}")
print(f"GPU mem after fwd: {torch.cuda.memory_allocated()/1e9:.2f}GB")

out.loss.backward()
print(f"Backward OK.  GPU mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")

n_grad = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
print(f"Params with grad: {n_grad} / trainable: {n_trainable}")
print("DONE")
