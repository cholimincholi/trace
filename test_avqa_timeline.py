import json, torch, re, random, numpy as np, soundfile as sf, librosa, sys
sys.path.insert(0, '.')

# Load base model first, then apply checkpoint weights only
print('Loading base model...')
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
processor = AutoProcessor.from_pretrained('/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')
model = Qwen2AudioForConditionalGeneration.from_pretrained(
    '/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a',
    dtype=torch.float16, device_map='cuda:0')
model.eval()

print('Loading checkpoint weights (model only)...')
ckpt = torch.load('/home1/irteam/Qwen2Audio-GRPO/Tuned/grpo_joint_42k/202604101449/checkpoint_4.pth', map_location='cpu')
state = ckpt['model']
del ckpt  # free optimizer etc
model.load_state_dict(state, strict=False)
del state
torch.cuda.empty_cache()

device = next(model.parameters()).device
print(f'Ready on {device}')

data = json.load(open('_DATASETS/joint_sft/joint_grounding_reasoning_42k.json'))
avqa = [a for a in data['annotation'] if a.get('task') == 'avqa']
random.seed(777)
samples = random.sample(avqa, 10)

ORIGINAL_FMT = 'Think step by step within <think> </think> tags. Finally, give your answer in <answer> </answer> tags.'
TIMELINE_FMT = 'First, identify the key sounds in the audio and when they occur (e.g., "0.0 to 3.5: dog barking; 4.0 to 8.2: car engine"). Then reason about which answer choice best matches what you hear.\nThink step by step within <think> </think> tags. Finally, give your answer in <answer> </answer> tags. Choose one of A, B, C, or D.'

def load_audio(path, sr=16000):
    audio, orig_sr = sf.read(path)
    if orig_sr != sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    return audio.astype(np.float32)

def run_inference(audio_path, question, fmt):
    audio = load_audio(audio_path)
    prompt = f'{question}\n{fmt}'
    conversation = [{'role': 'user', 'content': [
        {'type': 'audio', 'audio_url': audio_path},
        {'type': 'text', 'text': prompt},
    ]}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    fe_sr = processor.feature_extractor.sampling_rate
    audio_rs = librosa.resample(audio, orig_sr=16000, target_sr=fe_sr) if fe_sr != 16000 else audio
    inputs = processor(text=text, audio=[audio_rs], sampling_rate=fe_sr, return_tensors='pt', padding=True)
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=250, do_sample=False)
    output = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return output.split('assistant\n')[-1].strip()

for i, s in enumerate(samples):
    q = s['Q']
    gt = s.get('gt_answer', '?')
    path = s['path']
    q_first = q.split('\n')[0]

    print(f'\n===== [{i+1}/10] {q_first} =====')
    print(f'GT: {gt}')

    out1 = run_inference(path, q, ORIGINAL_FMT)
    print(f'\n[Original]')
    print(f'  {out1[:400]}')

    out2 = run_inference(path, q, TIMELINE_FMT)
    print(f'\n[Timeline]')
    print(f'  {out2[:400]}')
