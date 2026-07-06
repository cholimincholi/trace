"""Audio Flamingo 2 (3B) baseline eval on TREA.

Output: eval_results/baseline_af2/trea/
"""
import os, sys, time, json, yaml, argparse
from collections import defaultdict
import torch
import numpy as np
import librosa
import soundfile as sf
from safetensors.torch import load_file
from tqdm import tqdm

AF2_REPO = "/home1/irteam/baselines/audio-flamingo-2/inference_HF_pretrained"
AF2_CKPT_DIR = "/home1/irteam/.cache/huggingface/audio-flamingo-2"

sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
from eval_qwen3omni_all import parse_mcq_choice  # noqa: E402
from eval_trea import load_trea  # noqa: E402
from eval_tsqa import load_tsqa, DEFAULT_JSONL, DEFAULT_AUDIO_ROOT  # noqa: E402

# Now switch context for AF2 imports
sys.path.remove('/home1/irteam/Qwen2Audio-GRPO')
for _m in list(sys.modules):
    if _m == 'models' or _m.startswith('models.') or _m == 'src' or _m.startswith('src.'):
        del sys.modules[_m]
sys.path.insert(0, AF2_REPO)
os.chdir(AF2_REPO)

from src.factory import create_model_and_transforms  # noqa: E402
from utils import Dict2Class, get_autocast, get_cast_dtype  # noqa: E402

OUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_af2/trea"


def int16_to_float32(x):
    return (x / 32767.0).astype(np.float32)


def float32_to_int16(x):
    x = np.clip(x, a_min=-1., a_max=1.)
    return (x * 32767.).astype(np.int16)


def get_num_windows(T, sr, clap_config):
    window_length  = int(float(clap_config["window_length"]) * sr)
    window_overlap = int(float(clap_config["window_overlap"]) * sr)
    max_num_window = int(clap_config["max_num_window"])
    if T <= window_length:
        return 1, window_length
    if T >= (max_num_window * window_length - (max_num_window - 1) * window_overlap):
        full_length = (max_num_window * window_length - (max_num_window - 1) * window_overlap)
        return max_num_window, full_length
    num_windows = 1 + int(np.ceil((T - window_length) / float(window_length - window_overlap)))
    full_length = num_windows * window_length - (num_windows - 1) * window_overlap
    return num_windows, full_length


def load_audio_af(audio_path, clap_config):
    sr = 16000
    window_length  = int(float(clap_config["window_length"]) * sr)
    window_overlap = int(float(clap_config["window_overlap"]) * sr)
    max_num_window = int(clap_config["max_num_window"])
    duration = max_num_window * (clap_config["window_length"] - clap_config["window_overlap"]) + clap_config["window_overlap"]

    data, original_sr = sf.read(audio_path)
    if data.ndim == 2:
        data = data[:, 0]
    if original_sr != sr:
        data = librosa.resample(data.astype(np.float32), orig_sr=original_sr, target_sr=sr)
    max_frames = int(duration * sr)
    if len(data) > max_frames:
        data = data[:max_frames]
    if data.max() > 1 or data.min() < -1:
        data = data / max(abs(data.max()), abs(data.min()))
    if data.min() >= 0:
        data = 2 * data / abs(data.max()) - 1.0
    else:
        data = data / max(abs(data.max()), abs(data.min()))

    T = len(data)
    num_windows, full_length = get_num_windows(T, sr, clap_config)
    if full_length > T:
        data = np.append(data, np.zeros(full_length - T))
    data = data.reshape(1, -1)
    audio_tensor = torch.from_numpy(int16_to_float32(float32_to_int16(data))).float()

    audio_clips = []
    audio_embed_mask = torch.ones(num_windows)
    for i in range(num_windows):
        start = i * (window_length - window_overlap)
        audio_clips.append(audio_tensor[:, start:start + window_length])
    if len(audio_clips) > max_num_window:
        audio_clips = audio_clips[:max_num_window]
        audio_embed_mask = audio_embed_mask[:max_num_window]
    return torch.cat(audio_clips), audio_embed_mask


def af2_answer(model, tokenizer, clap_config, cast_dtype, device_id, ap, text_prompt, choices):
    audio_clips, audio_embed_mask = load_audio_af(ap, clap_config)
    audio_clips = audio_clips.to(device_id, dtype=cast_dtype, non_blocking=True)
    audio_embed_mask = audio_embed_mask.to(device_id, dtype=cast_dtype, non_blocking=True)
    sample = f"<audio>{str(text_prompt).lower().strip()}{tokenizer.sep_token}"
    text = tokenizer(sample, max_length=512, padding="longest",
                     truncation="only_first", return_tensors="pt")
    prompt_ids = text["input_ids"].to(device_id, non_blocking=True)
    with torch.no_grad():
        output = model.generate(
            audio_x=audio_clips.unsqueeze(0),
            audio_x_mask=audio_embed_mask.unsqueeze(0),
            lang_x=prompt_ids,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=256, do_sample=False, num_beams=1,
        )[0]
    out_text = tokenizer.decode(output).split(tokenizer.sep_token)[-1]
    out_text = out_text.replace(tokenizer.eos_token, '').replace(tokenizer.pad_token, '').replace('<|endofchunk|>', '')
    return out_text, parse_mcq_choice(out_text, choices)


def run_tsqa(model, tokenizer, clap_config, cast_dtype, device_id, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TSQA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    samples = load_tsqa(DEFAULT_JSONL, DEFAULT_AUDIO_ROOT)
    print(f"  {len(samples)} samples", flush=True)
    correct = n = no_match = 0
    by_type = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    results = []
    for s in tqdm(samples, desc="TSQA"):
        ap = s.get('audio_path')
        if not ap or not os.path.exists(ap):
            continue
        choices = s['choices']; gt = s['correct_idx']; qt = s.get('subtask', '?')
        cstr = "\n".join([f"- {c}" for c in choices])
        prompt = (f"{s['question']}\nOptions:\n{cstr}\n"
                  f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
        try:
            out_text, pred = af2_answer(model, tokenizer, clap_config, cast_dtype, device_id, ap, prompt, choices)
            if pred == -1:
                no_match += 1; by_type[qt]['no_match'] += 1
            elif pred == gt:
                correct += 1; by_type[qt]['correct'] += 1
            by_type[qt]['n'] += 1; n += 1
            results.append({"question": s['question'], "gt_idx": gt, "pred_idx": pred,
                            "raw_output": out_text, "correct": pred == gt, "question_type": qt})
        except Exception as e:
            print(f"  ERR: {e}", flush=True)
    overall = correct / n if n > 0 else 0.0
    by = {qt: {"n": v['n'], "acc": v['correct'] / max(v['n'], 1), "no_match": v['no_match']}
          for qt, v in sorted(by_type.items())}
    summary = {"overall_acc": overall, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(out_dir, "tsqa_results.json"), 'w'), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "tsqa_summary.json"), 'w'), indent=2)
    print(f"  === AF2 TSQA overall: {overall*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsqa", action="store_true",
                        help="Run TSQA instead of TREA (output -> OUT_DIR/../tsqa).")
    cli = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] Loading AF2-3B...", flush=True)
    t0 = time.time()
    config = yaml.load(open(os.path.join(AF2_REPO, "configs/inference.yaml")), Loader=yaml.FullLoader)
    model_config = config['model_config']
    clap_config = config['clap_config']
    # Make clap_ckpt path absolute
    clap_config['checkpoint'] = os.path.join(AF2_CKPT_DIR, clap_config['checkpoint'])
    args = Dict2Class(config['train_config'])

    model, tokenizer = create_model_and_transforms(
        **model_config, clap_config=clap_config,
        use_local_files=args.offline,
        gradient_checkpointing=args.gradient_checkpointing,
        freeze_lm_embeddings=args.freeze_lm_embeddings,
    )
    device_id = 0
    model = model.to(device_id)
    model.eval()

    # Load AF2 state_dict from sharded safetensors
    with open(os.path.join(AF2_CKPT_DIR, "safe_ckpt/metadata.json")) as f:
        metadata = json.load(f)
    state_dict = {}
    for chunk_name in metadata:
        chunk_path = os.path.join(AF2_CKPT_DIR, f"safe_ckpt/{chunk_name}.safetensors")
        state_dict.update(load_file(chunk_path))
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"  loaded in {time.time()-t0:.1f}s, missing={len(missing_keys)}, unexpected={len(unexpected_keys)}", flush=True)

    cast_dtype = get_cast_dtype(args.precision)

    if cli.tsqa:
        tsqa_out = os.path.join(os.path.dirname(OUT_DIR), "tsqa")
        run_tsqa(model, tokenizer, clap_config, cast_dtype, device_id, tsqa_out)
        return

    subtasks = ["order", "count", "duration"]
    all_results, per_summary = [], {}
    for sub in subtasks:
        ann = load_trea(sub)
        correct, n, no_match = 0, 0, 0
        sub_results = []
        for s in tqdm(ann, desc=f"TREA {sub}"):
            ap = s.get('audio_path')
            if not ap or not os.path.exists(ap):
                continue
            choices = s['choices']
            choices_str = "\n".join([f"- {c}" for c in choices])
            text_prompt = (f"{s['question']}\nOptions:\n{choices_str}\n"
                           f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
            try:
                audio_clips, audio_embed_mask = load_audio_af(ap, clap_config)
                audio_clips = audio_clips.to(device_id, dtype=cast_dtype, non_blocking=True)
                audio_embed_mask = audio_embed_mask.to(device_id, dtype=cast_dtype, non_blocking=True)
                sample = f"<audio>{str(text_prompt).lower().strip()}{tokenizer.sep_token}"
                text = tokenizer(sample, max_length=512, padding="longest",
                                 truncation="only_first", return_tensors="pt")
                prompt_ids = text["input_ids"].to(device_id, non_blocking=True)
                with torch.no_grad():
                    output = model.generate(
                        audio_x=audio_clips.unsqueeze(0),
                        audio_x_mask=audio_embed_mask.unsqueeze(0),
                        lang_x=prompt_ids,
                        eos_token_id=tokenizer.eos_token_id,
                        max_new_tokens=256,
                        do_sample=False, num_beams=1,
                    )[0]
                out_text = tokenizer.decode(output).split(tokenizer.sep_token)[-1]
                out_text = out_text.replace(tokenizer.eos_token, '').replace(tokenizer.pad_token, '').replace('<|endofchunk|>', '')
                pred_idx = parse_mcq_choice(out_text, choices)
                if pred_idx == -1:
                    no_match += 1
                elif pred_idx == s['correct_idx']:
                    correct += 1
                n += 1
                sub_results.append({
                    "subtask": sub, "Q": s['question'],
                    "gt_idx": s['correct_idx'], "pred_idx": pred_idx,
                    "raw_output": out_text, "correct": pred_idx == s['correct_idx'],
                })
            except Exception as e:
                print(f"  ERR: {e}", flush=True)
        acc = correct / n if n > 0 else 0.0
        per_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(OUT_DIR, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)

    total_n = sum(s['n'] for s in per_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_summary.values())
    overall = total_correct / total_n if total_n > 0 else 0.0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(OUT_DIR, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(OUT_DIR, "all_results.json"), 'w'), indent=2)
    print(f"  === AF2 TREA overall: {overall*100:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
