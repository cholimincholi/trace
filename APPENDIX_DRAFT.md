# TRACE — Appendix Draft (experimental details)

This file collects the experimental details needed to fill the four appendices
referenced (but left empty) in the paper:

| `\label` | Referenced from | Status |
|---|---|---|
| `app:composition_details` | §3.1 "Further details of the composition procedure…" | **to write** |
| `app:tec_examples` | §3.1 "Example annotations are provided in…" | **to write** |
| `app:dataset_statistics` | §3.1 "Additional statistics on TAG target positions and composition types…" | **to write** |
| `app:implementation` | §4.2 "Full hyperparameters, sampling details, reward implementation, and decoding settings…" | **partially exists** (currently placed *after* `\end{document}` — must be moved before it and expanded) |

> ⚠️ **Discrepancy to reconcile.** The main text states the TEC training set is
> **40K (30K TAG + 10K TAR)**. The file actually used for the main result
> (`_DATASETS/joint_paper_final_38k_rat_v4.json`, confirmed as the SFT
> `train_ann_path` in `configs/sft_paper_final_rat_v4.yaml`) contains
> **38,497 examples = 28,497 TAG + 10,000 TAR**, with **mean 27.04 s / median
> 25.75 s** — the exact numbers quoted in the Figure 3 caption and §3.1. So the
> figure/statistics are from the 38.5K file; the "30K/40K" wording is a rounding
> that is ~1.5K high on the TAG split. Either round the appendix to match the main
> text, or correct the main text to 28.5K/38.5K. Numbers below are the **actual**
> values.

Source files verified:
- Composition: `_DATASETS/build_audiocaps_concat.py`, `_DATASETS/build_reasoning_concat.py`
- Training data: `_DATASETS/joint_paper_final_38k_rat_v4.json` (TAG audio from `AudioCapsConcat_v6`, TAR audio from `Reasoning_v1`)
- TCRR subset: `_DATASETS/grpo_reasoning_5k_balanced_v4.json`
- Reward: `grpo_audio.py` (`reasoning_gated_lex_reward`, `_compute_tiou`, `_lex_sim`, `_hungarian_mean_tiou_lex`)
- Configs: `configs/sft_paper_final_rat_v4.yaml`, `configs/grpo_paper_final_rat_v4_jaccard.yaml`
- Prompt dispatch: `dataset.py` (`TASK_PREFIX`, `TASK_FORMAT_INSTRUCTION`)

---

## Appendix A — TEC Audio Composition Details  `\label{app:composition_details}`

**Sound source.** Foreground events are cropped from AudioCaps training clips,
using the original human-written caption as the event label / TAG query. Each
clip is paired with a CLAP audio embedding and a CLAP text (caption) embedding,
used for distractor and background selection. Clips are tagged as *speech* or
*ambient* for special handling (ambient clips form the background pool; speech
clips never receive a same-class background).

**Segment cropping.** A precomputed segment cache gives candidate sub-spans of
each AudioCaps clip; only segments ≥ **1.0 s** (`MIN_CROP_SEC`) are kept. A crop
is sampled inside a chosen segment. Default (legacy) mode draws a crop duration
uniformly in `[40 %, 100 %]` of the segment; the CASTELLA-aligned
*fine-granularity* mode biases toward short events (75 % of crops in 1–5 s,
25 % in 5–10 s).

**Composition modes** (per-sample, sampled from `--mode_ratio`):
- **single** — one crop of the target event.
- **repeat** — the same source appears 2–3 times as different short crops
  (yields multi-window TAG targets and supports instance counting).
- **long** — 2–3 acoustically similar clips (audio cosine ∈ [0.40, 0.92]) are
  cropped (≥ 4 s each) and hard-concatenated into one long target span (12–30 s).
- **repeat_long** — repeat mode with long crops (10–20 s each).

**Inter-event timing.** Adjacent foreground events are separated by a randomly
sampled gap: **50 %** silence gap of 0.3–2 s, **20 %** hard cut (0 s), **30 %**
overlap of −2–0 s. Overlaps are implemented as a true additive mix in a write
buffer (both clips play simultaneously and their amplitudes sum), not a
crossfade.

**Distractor selection (difficulty control).** For each sample a difficulty tier
sets the admissible distractor *audio* cosine-similarity band — easy `[0.00,
0.30)`, medium `[0.30, 0.60)`, hard `[0.60, 0.95)`. A hard constraint of
**caption similarity < 0.50** is always enforced so the TAG query stays unique
(the query can disambiguate the target from distractors by description, while the
acoustics are made confusable). The number of distractors scales with audio
length (≈ 1 event / 10 s, or 1 / 4 s in fine mode).

**Background.** With probability 0.6 a low-volume ambient bed is mixed in:
*unrelated* (ambient-pool clip with audio cosine < 0.20 to the target) or
*same-class* (cosine ≥ 0.50, disabled for speech targets). Background clips are
crossfaded (500 ms), RMS-normalized to **−35 dB** (15 dB below the −20 dB
foreground), tiled to cover the clip, and modulated by a slow amplitude envelope
(period 8–15 s, ±10 %) to mimic realistic drift. The final mix is peak-limited
to 0.99.

**Audio format.** 16 kHz mono; 15 ms fade-in/out at every crop boundary; output
saved as 16-bit PCM WAV.

**Reasoning (TAR) compositions.** TAR audio is built by the same primitives with
two layouts: *Type A* (N distinct event classes, one instance each → ordering,
position, duration, distinct-counting) and *Type B* (a target class repeated
1–6× plus 1–2 distractor classes → instance counting). Per-event crop durations
are budgeted iteratively to hit a target total duration (short 2–6 s, long
6–15 s, or "varied" 1.5–15 s for the duration task); targets avoid speech /
ambient sources.

**Exclusion of multi/sequential-event clips.** AudioCaps clips whose caption
already describes multiple or sequential events are excluded as foreground
sources, since random cropping can make such captions inconsistent with the
extracted span.

---

## Appendix B — TEC Example Annotations  `\label{app:tec_examples}`

All examples below are verbatim from `joint_paper_final_38k_rat_v4.json`. TAG
outputs contain only the queried span(s); TAR outputs contain the full event
timeline, a one-sentence evidence statement, and the final answer.

### B.1 Temporal Audio Grounding (TAG)

```
Task : [Task: Audio Moment Retrieval]
Q    : Find ALL moments when 'Water dripping and snorting' occurs.
Output the time span in <answer>start to end</answer> in seconds.
y    : <answer>13.891 to 21.097, 24.867 to 32.662, 31.800 to 37.452</answer>
(mode = repeat, duration = 37.45 s)
```

### B.2 Temporal Audio Reasoning (TAR)

**Ordering**
```
Q : Identify the sound event that precedes 'A man snoring with labored breathing'.
    Please choose the answer from the following options:
    ['A static noise throughout as something is clicked off and on',
     'A woman speaking followed by beeping',
     'A machine is running',
     'Wind blowing and water splashing with distant thunder roaring and nearby crackling'].
y : <think>
    0.00-6.00s: Birds chirping. 7.47-13.47s: A machine runs and makes a loud noise.
    14.81-20.81s: Wind blowing and water splashing with distant thunder roaring and nearby crackling.
    21.35-23.40s: A man snoring with labored breathing.
    Looking at the timeline, the event that comes before "A man snoring with labored breathing" is at 14.81-20.81s.
    </think>
    <answer>Wind blowing and water splashing with distant thunder roaring and nearby crackling</answer>
```

**Position (N-th)**
```
Q : Identify the FIRST sound event in the recording. Please choose the answer from the following options:
    ['A person is saying something with audio frequency playing and static while numerous people are talking in the background',
     'Water crashing and wind blowing', 'Humming followed by a dog barking',
     'Birds are chirping outside, a car passes by and a woman coughs'].
y : <think>
    0.00-6.00s: Water crashing and wind blowing. 5.07-9.83s: Loud water sounds with wind noises.
    9.00-15.00s: Whistling followed by snoring. 13.11-19.11s: A series of wind and surf noise is followed by splashing, gurgling water.
    The first event on the timeline is at 0.00-6.00s.
    </think>
    <answer>Water crashing and wind blowing</answer>
```

**Duration comparison**
```
Q : What is the shortest sound in the audio? Please choose the answer from the following options:
    ['Wind passing, loud sharp revving of an engine, a crash',
     'An engine revs as tires squeal and slide on something slippery',
     'Water pouring followed by a dog barking and a human laughing and voices',
     'A frog croaks three times and then a click occurs'].
y : <think>
    0.00-4.68s: A frog croaks three times and then a click occurs.
    4.68-14.53s: A motor vehicle engine is running and is accelerated and then decelerates.
    13.52-20.31s: Barnyard sounds in the background and something is clicking a few times.
    Looking at segment lengths, the shortest event spans 0.00-4.68s.
    </think>
    <answer>A frog croaks three times and then a click occurs</answer>
```

**Counting — distinct classes**
```
Q : What is the number of unique sound classes? Please choose the answer from the following options: ['6', '3', '1', '0'].
y : <think>
    0.00-6.00s: A car accelerates and skids. 7.95-13.54s: A person fires a gun, and then fires a machine gun nearby loudly.
    13.54-18.57s: Several gunshots in rapid fire with faint music playing.
    There are 3 distinct sound events on the timeline.
    </think>
    <answer>3</answer>
```

**Counting — instances of a queried sound**
```
Q : What is the count of 'A large plane drives past and then takes flight' occurrences?
    Please choose the answer from the following options: ['4', '2', '6', '5'].
y : <think>
    0.00-6.00s: A large plane drives past and then takes flight. 7.75-13.75s: An engine gets louder and higher pitch as a vehicle takes off.
    13.75-19.75s: A frog croaks as soft tinkles sound in the distance.
    Looking at the timeline, the queried event appears 2 times.
    </think>
    <answer>2</answer>
```

---

## Appendix C — Additional Dataset Statistics  `\label{app:dataset_statistics}`

Computed over `joint_paper_final_38k_rat_v4.json` (28,497 TAG + 10,000 TAR).

**Duration.** Composed audio averages **27.04 s** (median 25.75 s); range
10.0–77.6 s; 25th–75th percentile 18.2–34.4 s. (TAG audio from
`AudioCapsConcat_v6`, TAR audio from `Reasoning_v1`.)

**TAG composition types** (28,497 grounding samples):

| Mode | Count | Share |
|---|---|---|
| single | 13,620 | 47.8 % |
| long | 9,023 | 31.7 % |
| repeat | 4,483 | 15.7 % |
| repeat_long | 1,371 | 4.8 % |

**TAG windows per query:** single-window 79.5 %, multi-window 20.5 %
(mean 1.31 windows/query).

**TAG target span length:** mean 8.53 s, median 7.40 s.

**TAG target span absolute midpoint** (this is the Fig. 3 bottom-left panel),
mean 15.2 s / median 13.2 s:

| Midpoint bin | Share |
|---|---|
| 0–10 s | 36.8 % |
| 10–20 s | 34.2 % |
| 20–30 s | 18.7 % |
| 30–40 s | 7.9 % |
| 40–50 s | 2.1 % |
| 50–60 s | 0.3 % |
| > 60 s | 0.04 % |

(The distribution is front-loaded: 71 % of targets have their midpoint in the
first 20 s. This early-position concentration is what the §6 length-generalization
analysis ties to the single-pass CASTELLA failure on late targets.)

**TAR reasoning split** (10,000 samples; Fig. 3 bottom-right):

| Subtask | Count | Share |
|---|---|---|
| ordering | 3,500 | 35.0 % |
| position | 3,000 | 30.0 % |
| duration | 1,500 | 15.0 % |
| counting (distinct) | 1,009 | 10.1 % |
| counting (instance) | 991 | 9.9 % |

**TAR events per timeline:** mean 3.43, median 3 (range 1–5).

**Composition difficulty / background mix (design parameters).** Distractor
difficulty tiers are sampled easy : medium : hard = 0.3 : 0.4 : 0.3; background
type none : unrelated : same-class = 0.4 : 0.3 : 0.3.

---

## Appendix D — Additional Implementation Details  `\label{app:implementation}`

*(Expand the existing section; move it before `\end{document}`.)*

**Audio windowing.** Audio is processed at 16 kHz and split into 30-second
windows; features from all windows are concatenated as the audio prefix, enabling
inputs beyond a single 30 s context (e.g. 60 s+ Clotho-Moment and CASTELLA).

**Prompt dispatch (by-task).** Both stages use a `by_task` prompt template:
a task prefix plus a per-task format instruction.
- TAG: prefix `[Task: Audio Moment Retrieval]`, instruction
  *"Output the time span in `<answer>start to end</answer>` in seconds."*
- TAR: prefix `[Task: Audio Reasoning]`, instruction
  *"Output the thinking process in `<think> </think>` and final answer in `<answer> </answer>`."*

**GRA (SFT).** Standard next-token cross-entropy on the 38.5K joint set (28.5K
TAG + 10K TAR), LoRA r=32 / α=64 / dropout 0.1, max text length 1024, 1 epoch,
lr 4e-5 (constant after 50 warmup steps), weight decay 0.05, Adam β₂=0.999,
per-GPU batch 8 on 4×A100 (effective batch 32).

**TCRR (GRPO) reward implementation.** TCRR refines the GRA-merged checkpoint with
GRPO on a 5K balanced TAR subset; the reward is applied only to
`temporal_reasoning` samples (TAG capability is retained from GRA).
1. Parse predicted event spans + labels from `<think>` and the answer from
   `<answer>`.
2. **Temporal score** `S_temp` — endpoint-aware tIoU (Time-R1):
   `IoU·max(0, 1−|Δstart|/d)·max(0, 1−|Δend|/d)`, `d` = audio duration.
3. **Hungarian matching** of predicted ↔ GT spans on `S_temp`
   (`scipy.optimize.linear_sum_assignment`).
4. **Event score** `S_event` — Jaccard over stemmed content tokens of the labels.
   Tokens are lower-cased, suffix-stemmed (ies→y, ing/ed/es/s stripped, tokens
   ≥3 chars), with stopwords removed (articles/prepositions + generic
   audio words: *sound, noise, audio, event, occur*). Jaccard (vs. binary
   overlap) penalizes both verbose and incomplete labels, removing a
   reward-hacking path.
5. **Timeline reward** `R_TL = (Σ_matched S_temp·S_event) / max(N̂, N)`,
   N̂ = #predicted spans, N = #GT spans (count mismatch penalized).
6. **Timeline-conditioned reasoning reward**
   `r_TCRR = 1[â = a*] · exp(−β_r (1 − R_TL))`, with **β_r = 1.0**.
   A format reward (well-formed `<think>…</think><answer>…</answer>`) is added
   with weight 0.05.

**GRPO sampling / optimization.** Group size **G = 8**, sampling temperature 1.0,
max completion length 512, DAPO token-level objective with per-token KL to the
reference (**β_KL = 0.01**), 1 epoch, lr 5e-5 → 0 (10 warmup steps), per-GPU
batch 4 on 4×A100 (effective batch 16).

**TCRR data subset (5K, stratified).** Drawn from the 10K TAR split, stratified
by subtask, audio duration, event count, and answer position:

| Subtask | Count |
|---|---|
| ordering | 1,250 |
| position | 1,250 |
| duration | 1,250 |
| counting (instance) | 629 |
| counting (distinct) | 621 |

**Decoding.** Evaluation uses greedy decoding (`do_sample=false`, `num_beams=1`,
`max_new_tokens=512`), with the same chat template and task prefix as training.

**Qwen3-Omni variant.** LoRA r=32 / α=64 / dropout 0.1 on the attention
projections only — 34.6 M trainable params (0.11 % of the 31.2 B model); the
audio tower and the 128 MoE expert MLPs stay frozen.
