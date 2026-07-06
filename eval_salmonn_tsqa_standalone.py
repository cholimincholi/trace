"""Self-contained SALMONN-7B TSQA eval — for the dedicated `salmonn_eval` env
(transformers==4.28.0 + peft==0.3.0). NO heavy cross-imports (no eval_qwen3omni_all,
no eval_tsqa) so it imports cleanly under old transformers.

Run:
  CUDA_VISIBLE_DEVICES=6 /opt/conda/envs/salmonn_eval/bin/python eval_salmonn_tsqa_standalone.py
Output: eval_results/baseline_salmonn/tsqa/tsqa_summary.json (standard format)
"""
import os, re, sys, json
from collections import defaultdict
import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm

SALMONN_REPO = "/home1/irteam/avqa2/SALMONN"
DCASE_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/DCASE_AQA"
DEFAULT_JSONL = os.path.join(DCASE_DIR, "TSQA_dev.jsonl")
DEFAULT_AUDIO_ROOT = os.path.join(DCASE_DIR, "local_audio_path")
OUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_salmonn/tsqa"
SR_TARGET = 16000
_PREFIX = re.compile(r"^\s*([A-D])\s*[\.\)]\s*")

PROMPT_TEMPLATE = "USER: <Speech><SpeechHere></Speech> {}\nASSISTANT:"
GEN_CFG = {"max_new_tokens": 200, "num_beams": 1, "do_sample": False, "min_length": 1,
           "temperature": 1.0, "top_p": 0.9, "repetition_penalty": 1.0, "length_penalty": 1.0}


def _normalize(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def parse_mcq_choice(text, choices):
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if m:
        text = m.group(1)
    t = _normalize(text)
    if not t:
        return -1
    for i, c in enumerate(choices):
        if _normalize(c) == t:
            return i
    matches = []
    for i, c in enumerate(choices):
        nc = _normalize(c)
        if nc and (nc in t or t in nc):
            matches.append((i, len(nc)))
    if matches:
        matches.sort(key=lambda x: -x[1])
        return matches[0][0]
    return -1


def load_tsqa(jsonl_path, audio_root):
    samples = []
    for line in open(jsonl_path):
        r = json.loads(line)
        choices = [_PREFIX.sub("", c).strip() for c in r["choice"]]
        m = _PREFIX.match(r["answer"].strip())
        if m:
            correct_idx = ord(m.group(1).upper()) - ord("A")
        else:
            ans = _PREFIX.sub("", r["answer"]).strip().lower()
            correct_idx = next((i for i, c in enumerate(choices) if c.lower() == ans), -1)
        aid = r["id"]
        samples.append({
            "id": aid, "subtask": r.get("question_type", "?"), "question": r["question"],
            "choices": choices, "correct_idx": correct_idx,
            "audio_path": os.path.join(audio_root, "dev", f"{aid}.wav"),
        })
    return samples


def load_salmonn():
    # SALMONN has its own local `models/` package — remove Qwen dir + cached models first.
    sys.path = [p for p in sys.path if p not in ('/home1/irteam/Qwen2Audio-GRPO', '', '.')]
    for m in list(sys.modules):
        if m == 'models' or m.startswith('models.'):
            del sys.modules[m]
    sys.path.insert(0, SALMONN_REPO)
    os.chdir(SALMONN_REPO)
    from models.salmonn import SALMONN
    from transformers import WhisperFeatureExtractor
    cfg = dict(
        llama_path="/dev/shm/audioground_models/salmonn-7b-llama-merged",
        whisper_path="/dev/shm/audioground_models/whisper-large-v3",
        beats_path="/dev/shm/audioground_models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
        ckpt="/home1/irteam/avqa2/SALMONN/ckpts/salmonn_7b_v0.pth",
        lora_rank=8, lora_alpha=32,
        freeze_whisper=True, freeze_beats=True,
        use_speech_Qformer=True, freeze_speech_QFormer=False,
        window_level_Qformer=True, num_speech_query_token=1,
        second_per_window=0.333333, second_stride=0.333333,
        speech_llama_proj_model="", freeze_speech_llama_proj=False,
        lora=True, lora_dropout=0.1,
        multi_prompt=True, prompt_path="prompts/train_prompt.json",
        prompt_template="USER: {}\nASSISTANT:",
        max_txt_len=300, end_sym="</s>", low_resource=False, device_8bit=0,
    )
    model = SALMONN.from_config(cfg)
    model.to("cuda").eval()
    wav_proc = WhisperFeatureExtractor.from_pretrained(cfg["whisper_path"])
    return model, wav_proc


def prepare_sample(wav_path, wav_processor, device):
    audio, sr = sf.read(wav_path)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if sr != SR_TARGET:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR_TARGET)
        sr = SR_TARGET
    if len(audio) < sr:
        audio = np.concatenate((audio, np.zeros(sr - len(audio), dtype=float)), axis=0)
    audio = audio[: sr * 30]
    spectrogram = wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"]
    return {
        "spectrogram": spectrogram.to(device),
        "raw_wav": torch.from_numpy(audio).unsqueeze(0).to(device),
        "padding_mask": torch.zeros(len(audio), dtype=torch.bool).unsqueeze(0).to(device),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    samples = load_tsqa(DEFAULT_JSONL, DEFAULT_AUDIO_ROOT)   # load before chdir
    print(f"[load] {len(samples)} TSQA samples", flush=True)
    print("[load] SALMONN...", flush=True)
    model, wav_proc = load_salmonn()
    device = "cuda"
    correct = n = no_match = 0
    by_type = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    results = []
    for s in tqdm(samples, desc="TSQA"):
        ap = s["audio_path"]
        if not os.path.exists(ap):
            continue
        choices = s["choices"]; gt = s["correct_idx"]; qt = s["subtask"]
        cstr = "\n".join(f"- {c}" for c in choices)
        question = (f"{s['question']}\nOptions:\n{cstr}\n"
                    f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
        try:
            prompt = [PROMPT_TEMPLATE.format(question)]
            samp = prepare_sample(ap, wav_proc, device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                out = model.generate(samp, GEN_CFG, prompts=prompt)
            out_text = out[0] if out else ""
            pred = parse_mcq_choice(out_text, choices)
            if pred == -1:
                no_match += 1; by_type[qt]["no_match"] += 1
            elif pred == gt:
                correct += 1; by_type[qt]["correct"] += 1
            by_type[qt]["n"] += 1; n += 1
            results.append({"question": s["question"], "gt_idx": gt, "pred_idx": pred,
                            "raw_output": out_text, "correct": pred == gt, "question_type": qt})
        except Exception as e:
            print("  ERR:", e, flush=True)
    overall = correct / n if n > 0 else 0.0
    by = {qt: {"n": v["n"], "acc": v["correct"] / max(v["n"], 1), "no_match": v["no_match"]}
          for qt, v in sorted(by_type.items())}
    summary = {"overall_acc": overall, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(OUT_DIR, "tsqa_results.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(OUT_DIR, "tsqa_summary.json"), "w"), indent=2)
    print(f"=== SALMONN TSQA overall: {overall*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


if __name__ == "__main__":
    main()
