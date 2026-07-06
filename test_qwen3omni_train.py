"""Smoke test: load Qwen3-Omni with LoRA, run a single SFT forward+backward step."""
import sys, logging, torch, librosa
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO")

from models.model_qwen3omni import load_model

cfg = {
    "model_path": "/home1/irteam/.cache/huggingface/qwen3_omni_30b",
    "lora": True, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
    "freeze_audio_tower": True,
}
model, processor = load_model(cfg)
model = model.to("cuda")
print(f"Loaded. GPU mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")

# Build a single sample: load a real TREA audio and construct SFT example
import json, csv
with open("/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset/order/order.csv") as f:
    reader = csv.DictReader(f)
    row = next(reader)
audio_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/" + row["audio_path"]
print(f"Audio: {audio_path}")
audio, _ = librosa.load(audio_path, sr=16000)

# Build the SFT example using Qwen3-Omni chat template
question = row["question"]
choices = [row["optionA"], row["optionB"], row["optionC"], row["optionD"]]
correct_letter = row["correct"].strip().upper()
correct_text = choices[ord(correct_letter) - ord("A")]
choices_str = "\n".join(f"- {c}" for c in choices)
user_prompt = (f"{question}\nOptions:\n{choices_str}\n"
               "Output the thinking process in <think> </think> and final answer in <answer> </answer>.")
# Pretend a cold-start label
gt_response = f"<think>\n0.00-3.00s: dog barks. 3.00-6.00s: car horn.\n</think>\n<answer>{correct_text}</answer>"

messages = [
    {"role": "system", "content": "You are an audio analysis expert."},
    {"role": "user", "content": [
        {"type": "audio", "audio": audio_path},
        {"type": "text", "text": user_prompt},
    ]},
    {"role": "assistant", "content": gt_response},
]
text = processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
print("=== Chat text ===")
print(text[:500] + ("..." if len(text) > 500 else ""))
print()

inputs = processor(text=[text], audio=[audio], return_tensors="pt", padding=True)
moved = {}
for k, v in inputs.items():
    if hasattr(v, "to"):
        v = v.to(model.thinker.device)
        if v.is_floating_point():
            v = v.to(torch.bfloat16)
        moved[k] = v
    else:
        moved[k] = v
inputs = moved
print("Input keys:", list(inputs.keys()))
for k, v in inputs.items():
    if hasattr(v, "shape"):
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")

# Build labels: mask out everything except the assistant response.
# Simple heuristic: find the last "<|im_start|>assistant\n" and label only what follows
tok = processor.tokenizer
labels = inputs["input_ids"].clone()
# find assistant prefix tokens in the input_ids
prefix = "<|im_start|>assistant\n"
prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
# locate last occurrence in batch sample 0
ids_list = inputs["input_ids"][0].tolist()
start_idx = None
for i in range(len(ids_list) - len(prefix_ids), -1, -1):
    if ids_list[i:i + len(prefix_ids)] == prefix_ids:
        start_idx = i + len(prefix_ids)
        break
assert start_idx is not None, "Could not locate assistant prefix"
labels[:, :start_idx] = -100
# also mask any padding
labels[inputs["attention_mask"] == 0] = -100
print(f"Labels: assistant tokens from index {start_idx} / {labels.shape[1]}")

# Forward + backward
model.train()
out = model(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    input_features=inputs["input_features"],
    feature_attention_mask=inputs["feature_attention_mask"],
    labels=labels,
)
loss = out.loss
print(f"Forward OK. Loss: {loss.item():.4f}")
print(f"GPU mem after fwd: {torch.cuda.memory_allocated()/1e9:.2f}GB")

loss.backward()
print(f"Backward OK.")
print(f"GPU mem after bwd: {torch.cuda.memory_allocated()/1e9:.2f}GB")

# Check that grads only exist on LoRA params
n_grad = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
print(f"Params with grad: {n_grad} / trainable: {n_trainable}")
print("DONE")
