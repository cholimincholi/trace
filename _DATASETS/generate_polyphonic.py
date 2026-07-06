"""Polyphonic AudioCapsConcat — OUR sounds overlapping each other (no foreign ambient layer).
Targets the two biggest MMAU regressions (both = concurrent-sound failures):
  A) continuous_overlap : one continuous sound spans the whole clip + transients overlap it
                          -> 'longest duration' must pick the spanning continuous sound.
  B) multisource/speaker_overlap : 2-4 distinct sources (incl. distinct speakers) co-occur
                          -> 'how many sources/speakers' counts concurrent distinct sounds.
EVENT-CENTRIC timeline labels (spans may overlap). SFT-ready (joint-dataset fields).
"""
import argparse, json, os, re, random
import numpy as np
import soundfile as sf
import librosa

SR = 16000
ANN = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/caption_type/single_pure.json"
CONT = re.compile(r'\b(rain|wind|water|stream|engine|motor|mechan|hum|buzz|dron|traffic|machine|fire|crackl|ocean|wave|flow|idl|fan|static|whir|sizzl|boil|shower)\b', re.I)
SPEECH = re.compile(r'\b(speak|speech|talk|voice|man|woman|men|women|person|people|child|girl|boy|conversation|chatter|narrat|whisper|sing)\b', re.I)
NUM2WORD = {1:"one",2:"two",3:"three",4:"four",5:"five",6:"six"}

def load(path, dur=None, start=0.0):
    y, _ = librosa.load(path, sr=SR, offset=start, duration=dur)
    return y
def norm(y, peak=0.95):
    m = np.max(np.abs(y)) + 1e-8
    return y * (peak/m) if m > peak else y
def clean(c): return c.strip().rstrip('.').strip()
def tile_to(y, n):
    if len(y) >= n: return y[:n]
    return np.tile(y, int(np.ceil(n/len(y))))[:n]

def overlay(total, placements):
    buf = np.zeros(int(round(total*SR)), dtype=np.float32)
    for y, s in placements:
        i = int(round(s*SR)); j = min(i+len(y), len(buf))
        buf[i:j] += y[:j-i]
    return norm(buf, 0.97)

def opts_str(opts): return "[" + ", ".join(f"'{o}'" for o in opts) + "]"

def build_continuous(rng, cont_pool, other_pool):
    """Type A: continuous sound spans whole clip; transients overlap on top."""
    total = round(rng.uniform(10.0, 14.0), 2)
    c = rng.choice(cont_pool)
    cy = norm(tile_to(load(c["audio_path"]), int(total*SR)), 0.62)  # background-ish gain
    events = [(clean(c["caption"]), 0.0, total, cy)]
    nfg = rng.choice([1,2,3])
    for _ in range(nfg):
        f = rng.choice(other_pool)
        dur = min(rng.uniform(1.5, 4.5), f["audio_len"])
        st = round(rng.uniform(0, max(0.1, total-dur)), 2)
        fy = norm(load(f["audio_path"], dur=dur, start=rng.uniform(0, max(0, f["audio_len"]-dur))), 0.95)
        events.append((clean(f["caption"]), st, round(st+dur,2), fy))
    wav = overlay(total, [(y,s) for _,s,_,y in events])
    ev = [(c_,s,e) for c_,s,e,_ in events]
    return wav, ev, total, "continuous"

def build_multisource(rng, pool, total_rng=(10.0,14.0), force_speech_pool=None):
    """Type B: 2-4 distinct sources co-occur (overlapping spans)."""
    n = rng.choice([2,3,4])
    src_pool = force_speech_pool if force_speech_pool else pool
    picks = rng.sample(src_pool, n)
    total = round(rng.uniform(*total_rng), 2)
    events = []
    for k, s in enumerate(picks):
        dur = min(rng.uniform(4.0, total*0.85), s["audio_len"]) if k==0 else min(rng.uniform(3.0, 7.0), s["audio_len"])
        st = 0.0 if k==0 else round(rng.uniform(0, max(0.1, total-dur)), 2)
        y = norm(load(s["audio_path"], dur=dur, start=rng.uniform(0, max(0, s["audio_len"]-dur))), rng.uniform(0.7,0.95))
        events.append((clean(s["caption"]), st, round(st+dur,2), y))
    total = round(max(e[2] for e in events), 2)
    wav = overlay(total, [(y,s) for _,s,_,y in events])
    ev = [(c,s,e) for c,s,e,_ in events]
    return wav, ev, total, ("speaker" if force_speech_pool else "multisource")

def timeline(ev):
    lines = [f"{c}: {s:.2f}-{e:.2f}s" for c,s,e in sorted(ev, key=lambda x:x[1])]
    return "<think>\n" + "\n".join(lines) + "\n</think>"

def task_longest(rng, ev):
    caps = [c for c,_,_ in ev]
    if len(set(caps)) < 2: return None
    longest = max(ev, key=lambda x: x[2]-x[1])[0]
    opts = list(dict.fromkeys(caps))
    rng.shuffle(opts); opts = opts[:4]
    if longest not in opts: opts[-1] = longest
    rng.shuffle(opts)
    q = f"Based on the given audio, identify which sound can be heard for the longest duration. Please choose the answer from the following options: {opts_str(opts)}."
    return dict(Q=q, options=opts_str(opts), correct=longest, subtask="duration", task="reasoning_duration")

def task_count(rng, ev, speaker=False):
    n = len(set(c for c,_,_ in ev))
    if speaker:
        word = NUM2WORD[n]; cand = sorted({n, max(1,n-1), n+1, n+2})
        opts = [NUM2WORD[c] for c in cand if c in NUM2WORD][:4]
        if word not in opts: opts[-1]=word
        rng.shuffle(opts)
        q = f"How many people are speaking in this audio? Please choose the answer from the following options: {opts_str(opts)}."
        return dict(Q=q, options=opts_str(opts), correct=word, subtask="counting", task="reasoning_counting")
    else:
        cand = sorted({n, max(1,n-1), n+1, n+2})[:4]
        opts = [str(c) for c in cand]
        if str(n) not in opts: opts[-1]=str(n)
        rng.shuffle(opts)
        q = f"What is the number of distinct sound sources in the audio? Please choose the answer from the following options: {opts_str(opts)}."
        return dict(Q=q, options=opts_str(opts), correct=str(n), subtask="counting", task="reasoning_counting")

def _onset_seq(ev):
    """Distinct captions in order of ONSET (start time). Well-defined even when
    events overlap — order = who STARTS first."""
    seq = []
    for c, s, e in sorted(ev, key=lambda x: x[1]):
        if c not in seq:
            seq.append(c)
    return seq

def _mcq(rng, seq, correct):
    opts = list(seq); rng.shuffle(opts); opts = opts[:4]
    if correct not in opts: opts[-1] = correct
    rng.shuffle(opts)
    return opts

def task_order(rng, ev):
    """Onset order: first/last + immediately before/after a reference."""
    seq = _onset_seq(ev)
    if len(seq) < 2: return None
    mode = rng.choice(["first", "last", "before", "after"])
    if mode == "first":
        correct = seq[0]
        q = f"Based on the given audio, which sound is heard FIRST?"
    elif mode == "last":
        correct = seq[-1]
        q = f"Based on the given audio, which sound is heard LAST?"
    elif mode == "before":
        i = rng.randint(1, len(seq) - 1); ref = seq[i]; correct = seq[i - 1]
        q = f"Based on the given audio, which sound is heard immediately BEFORE '{ref}'?"
    else:
        i = rng.randint(0, len(seq) - 2); ref = seq[i]; correct = seq[i + 1]
        q = f"Based on the given audio, which sound is heard immediately AFTER '{ref}'?"
    opts = _mcq(rng, seq, correct)
    q = f"{q} Please choose the answer from the following options: {opts_str(opts)}."
    return dict(Q=q, options=opts_str(opts), correct=correct, subtask="ordering", task="reasoning_ordering")

def task_position(rng, ev):
    """Which sound is the Nth to begin (onset position)."""
    seq = _onset_seq(ev)
    n = len(seq)
    if n < 2: return None
    ords = ["FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH"]
    k = rng.randint(0, min(n, 5) - 1)
    correct = seq[k]
    opts = _mcq(rng, seq, correct)
    q = (f"Based on the given audio, which sound is the {ords[k]} to begin? "
         f"Please choose the answer from the following options: {opts_str(opts)}.")
    return dict(Q=q, options=opts_str(opts), correct=correct, subtask="position", task="reasoning_position")

def task_presence(rng, ev, neg_pool):
    """Is sound X present? 50% yes (in audio) / 50% no (drawn from pool, not present).
    The 'No' case teaches the model to NOT hallucinate absent events."""
    caps = _onset_seq(ev)
    if not caps: return None
    if rng.random() < 0.5:
        x = rng.choice(caps); correct = "Yes"
    else:
        x = None
        for _ in range(15):
            cand = clean(rng.choice(neg_pool)["caption"])
            if cand not in caps:
                x = cand; break
        if x is None: return None
        correct = "No"
    opts = ["Yes", "No"]; rng.shuffle(opts)
    q = (f"Based on the given audio, is the sound of '{x}' present? "
         f"Please choose the answer from the following options: {opts_str(opts)}.")
    return dict(Q=q, options=opts_str(opts), correct=correct, subtask="presence", task="reasoning_presence")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", default="continuous:0.4,multisource:0.3,speaker:0.3")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
    rng = random.Random(args.seed)
    pool = [s for s in json.load(open(ANN)) if os.path.exists(s["audio_path"]) and s.get("audio_len",0) >= 2.5]
    cont = [s for s in pool if CONT.search(s["caption"])]
    speech = [s for s in pool if SPEECH.search(s["caption"]) and not CONT.search(s["caption"])]
    other = [s for s in pool if not CONT.search(s["caption"])]
    print(f"pool={len(pool)} cont={len(cont)} speech={len(speech)} other={len(other)}")
    r = {k:float(v) for k,v in (x.split(":") for x in args.ratio.split(","))}
    recs = []
    for i in range(args.n):
        u = rng.random()
        if u < r["continuous"]:
            wav, ev, total, typ = build_continuous(rng, cont, other)
            tasks = [t for t in [task_longest(rng, ev), task_count(rng, ev),
                                 task_order(rng, ev), task_position(rng, ev),
                                 task_presence(rng, ev, other)] if t]
        elif u < r["continuous"]+r["multisource"]:
            wav, ev, total, typ = build_multisource(rng, pool)
            tasks = [t for t in [task_longest(rng, ev), task_count(rng, ev),
                                 task_order(rng, ev), task_position(rng, ev),
                                 task_presence(rng, ev, pool)] if t]
        else:
            wav, ev, total, typ = build_multisource(rng, pool, force_speech_pool=speech)
            tasks = [t for t in [task_count(rng, ev, speaker=True),
                                 task_order(rng, ev), task_position(rng, ev)] if t]
        fn = f"poly_{i:06d}.wav"; path = os.path.join(args.out, "audio", fn)
        sf.write(path, wav, SR)
        tl = timeline(ev)
        for j, t in enumerate(tasks):
            text = f"{tl}\n<answer>{t['correct']}</answer>"   # think + answer (per-task)
            recs.append({**t, "path": path, "recipe_id": f"poly_{i:06d}_{j}",
                         "type": typ, "text": text, "total_duration": str(total)})
    json.dump({"annotation": recs}, open(os.path.join(args.out, "annotation.json"), "w"), indent=2, ensure_ascii=False)
    from collections import Counter
    print(f"wrote {len(recs)} task records from {args.n} audios -> {args.out}")
    print("type dist:", Counter(r["type"] for r in recs))
    print("task dist:", Counter(r["task"] for r in recs))

if __name__ == "__main__":
    main()
