"""Run raw Qwen2-Audio on same TREA samples for comparison."""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    load_trea, make_prompt_r1aqa, chunk_audio, prepare_batch_inputs,
    parse_answer, load_audio, tokenize, MODEL_PATH,
)
import torch
from models.model import load_model

N_PER_SUBTASK = 30
OUTPUT = "/home1/irteam/Qwen2Audio-GRPO/eval_results/trea_raw_analysis.json"

device = torch.device("cuda")
config = {
    "model_path": MODEL_PATH,
    "lora": False, "freeze_audio_tower": True, "freeze_projector": False,
    "ckpt": None,
}
print(f"Loading raw Qwen2-Audio...")
model, processor = load_model(config)
model = model.to(device).eval()

all_records = []
for subtask in ["order", "count", "duration"]:
    samples = load_trea(subtask)[:N_PER_SUBTASK]
    print(f"\n=== {subtask} ({len(samples)}) ===")
    for s in samples:
        wav = load_audio(s["audio_path"])
        prompt = make_prompt_r1aqa(s["question"], s["choices"])
        inputs = prepare_batch_inputs(processor, [chunk_audio(wav)], [prompt], device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"], feature_attention_mask=inputs["feature_attention_mask"],
                n_chunks=inputs["n_chunks"], max_new_tokens=300, do_sample=False, num_beams=1,
            )
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resp = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
        pred_idx = parse_answer(resp, s["choices"])

        m = re.search(r"<think>(.*?)</think>", resp, re.DOTALL)
        think_body = m.group(1) if m else ""
        # For raw model, content might not be in <think> tags. Use whole resp as "reasoning"
        reasoning_body = think_body if think_body.strip() else resp

        gt_tokens = tokenize(s["correct_text"])
        rea_tokens = tokenize(reasoning_body)
        if gt_tokens:
            think_has_gt_loose = (
                gt_tokens.issubset(rea_tokens) or
                any(t in rea_tokens for t in gt_tokens
                    if len(t) >= 3 and t not in {'the', 'and', 'with', 'this', 'that'})
            )
        else:
            think_has_gt_loose = False

        all_records.append({
            "subtask": subtask, "id": s["id"], "question": s["question"],
            "choices": s["choices"], "gt_idx": s["correct_idx"], "gt_text": s["correct_text"],
            "pred_idx": pred_idx, "pred_text": s["choices"][pred_idx] if 0 <= pred_idx < 4 else "<no_match>",
            "correct": pred_idx == s["correct_idx"],
            "response": resp[:400],
            "think_has_gt_loose": think_has_gt_loose,
        })

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
json.dump(all_records, open(OUTPUT, 'w'), indent=2, ensure_ascii=False)
print(f"\nSaved {len(all_records)} records to {OUTPUT}")
