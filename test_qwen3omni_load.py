"""Sanity check: load Qwen3-Omni and run 1 inference."""
import os, sys, time, json, torch, librosa, subprocess
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')

from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

MODEL_PATH = "/home1/irteam/.cache/huggingface/qwen3_omni_30b"

print(f"[{time.strftime('%H:%M:%S')}] Loading model...", flush=True)
t0 = time.time()
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="auto",
)
print(f"[{time.strftime('%H:%M:%S')}] Model loaded in {time.time()-t0:.1f}s", flush=True)

processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
print(f"[{time.strftime('%H:%M:%S')}] Processor loaded", flush=True)

# Device map
if hasattr(model, 'hf_device_map'):
    devs = set(model.hf_device_map.values())
    print(f"[Devices used] {devs}", flush=True)

# GPU memory
out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader']).decode()
print(f"GPU mem:\n{out}", flush=True)

# Sanity
d = json.load(open('/home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json'))
s = d[0]
print(f"Audio: {s['path']}", flush=True)
print(f"Q: {s['Q']}", flush=True)

messages = [{"role": "user", "content": [{"type": "audio", "audio": s['path']},
                                          {"type": "text", "text": s['Q']}]}]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
audio, _ = librosa.load(s['path'], sr=24000)
inputs = processor(text=[text], audio=[audio], return_tensors="pt", padding=True)
inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}

print(f"[{time.strftime('%H:%M:%S')}] Generating...", flush=True)
t0 = time.time()
with torch.no_grad():
    out_ids = model.generate(**inputs, max_new_tokens=150, do_sample=False, return_audio=False)
print(f"Gen time: {time.time()-t0:.1f}s", flush=True)
input_len = inputs['input_ids'].shape[1]
out_text = processor.batch_decode(out_ids[:, input_len:], skip_special_tokens=True)
print(f"Output: {out_text[0]}", flush=True)
