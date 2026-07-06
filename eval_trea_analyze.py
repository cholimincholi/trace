"""Run think SFT on TREA 30 samples per subtask, save raw output, then analyze failure modes."""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    load_trea, make_prompt_r1aqa, chunk_audio, prepare_batch_inputs,
    parse_answer, load_audio, tokenize, MODEL_PATH,
)
import torch
from models.model import load_model

CKPT = "/home1/irteam/Qwen2Audio-GRPO/Tuned/sft_reasoning_5k_think/202605131325/checkpoint_0.pth"
N_PER_SUBTASK = 30
OUTPUT = "/home1/irteam/Qwen2Audio-GRPO/eval_results/trea_think_analysis.json"

device = torch.device("cuda")
config = {
    "model_path": MODEL_PATH,
    "lora": True, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
    "freeze_audio_tower": True, "freeze_projector": False, "ckpt": CKPT,
}
print(f"Loading think SFT ckpt...")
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

        # Parse
        pred_idx = parse_answer(resp, s["choices"])

        # Extract think content
        m = re.search(r"<think>(.*?)</think>", resp, re.DOTALL)
        think_body = m.group(1) if m else ""
        # Extract answer tag content
        m2 = re.search(r"<answer>(.*?)</answer>", resp, re.DOTALL)
        answer_body = m2.group(1).strip() if m2 else ""

        # Check think contains correct choice text (token-based)
        gt_tokens = tokenize(s["correct_text"])
        think_tokens = tokenize(think_body)
        think_has_gt = bool(gt_tokens & think_tokens) and gt_tokens.issubset(think_tokens) if gt_tokens else False
        # Looser: any meaningful overlap (significant tokens)
        if not gt_tokens.issubset(think_tokens):
            # Try if main word in choice appears in think
            think_has_gt_loose = any(
                t in think_tokens
                for t in gt_tokens
                if len(t) >= 3 and t not in {'the', 'and', 'with', 'this', 'that'}
            )
        else:
            think_has_gt_loose = True

        # Check if any choice OTHER than GT appears in think
        wrong_choices_in_think = []
        for i, ch in enumerate(s["choices"]):
            if i == s["correct_idx"]: continue
            ch_tokens = tokenize(ch)
            if ch_tokens and ch_tokens.issubset(think_tokens):
                wrong_choices_in_think.append(ch)

        all_records.append({
            "subtask": subtask,
            "id": s["id"],
            "question": s["question"],
            "choices": s["choices"],
            "gt_idx": s["correct_idx"],
            "gt_text": s["correct_text"],
            "pred_idx": pred_idx,
            "pred_text": s["choices"][pred_idx] if 0 <= pred_idx < 4 else "<no_match>",
            "correct": pred_idx == s["correct_idx"],
            "think": think_body.strip()[:400],
            "answer_tag": answer_body[:100],
            "think_has_gt_strict": bool(gt_tokens.issubset(think_tokens) if gt_tokens else False),
            "think_has_gt_loose": think_has_gt_loose,
            "wrong_choices_in_think": wrong_choices_in_think,
        })

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
json.dump(all_records, open(OUTPUT, 'w'), indent=2, ensure_ascii=False)
print(f"\nSaved {len(all_records)} records to {OUTPUT}")
