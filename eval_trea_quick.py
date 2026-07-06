"""Run a 5-sample sanity check on TREA per subtask. Single GPU."""
import sys, os, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    load_trea, make_prompt_r1aqa, chunk_audio, prepare_batch_inputs,
    parse_answer, load_audio, MODEL_PATH, TREA_DIR,
)
import torch
from models.model import load_model

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default=None)
parser.add_argument("--no_lora", action="store_true")
parser.add_argument("--n_per_subtask", type=int, default=3)
args = parser.parse_args()

device = torch.device("cuda")
config = {
    "model_path": MODEL_PATH,
    "lora": not args.no_lora,
    "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
    "freeze_audio_tower": True, "freeze_projector": False,
    "ckpt": args.ckpt,
}
print(f"Loading: ckpt={args.ckpt} no_lora={args.no_lora}")
model, processor = load_model(config)
model = model.to(device).eval()

for subtask in ["order", "count", "duration"]:
    samples = load_trea(subtask)[:args.n_per_subtask]
    print(f"\n=== {subtask} ({len(samples)} samples) ===")
    for s in samples:
        wav = load_audio(s["audio_path"])
        prompt = make_prompt_r1aqa(s["question"], s["choices"])
        inputs = prepare_batch_inputs(processor, [chunk_audio(wav)], [prompt], device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"], feature_attention_mask=inputs["feature_attention_mask"],
                n_chunks=inputs["n_chunks"], max_new_tokens=200, do_sample=False, num_beams=1,
            )
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resp = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
        pred_idx = parse_answer(resp, s["choices"])
        correct = pred_idx == s["correct_idx"]
        print(f"\n  Q: {s['question']}")
        print(f"  options: {s['choices']}")
        print(f"  GT: ({chr(65+s['correct_idx'])}) {s['correct_text']}")
        print(f"  pred_idx={pred_idx} ({chr(65+pred_idx) if pred_idx>=0 else '?'})  correct={correct}")
        print(f"  response: {resp[:300]}")
