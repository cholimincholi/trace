# TRACE — Appendix 초안 (실험 세부사항, 한국어)

논문에서 참조만 하고 비어 있는 4개의 appendix를 채우기 위한 실험 세부사항 정리입니다.

| `\label` | 참조 위치 | 상태 |
|---|---|---|
| `app:composition_details` | §3.1 "Further details of the composition procedure…" | **작성 필요** |
| `app:tec_examples` | §3.1 "Example annotations are provided in…" | **작성 필요** |
| `app:dataset_statistics` | §3.1 "Additional statistics on TAG target positions and composition types…" | **작성 필요** |
| `app:implementation` | §4.2 "Full hyperparameters, sampling details, reward implementation, and decoding settings…" | **일부 존재** (현재 `\end{document}` *뒤*에 위치 → 앞으로 옮기고 확장 필요) |

> ⚠️ **확인 필요한 불일치.** 본문은 TEC 학습셋을 **40K (30K TAG + 10K TAR)** 라고 기술합니다. 그러나 메인 결과에 실제로 쓰인 파일(`_DATASETS/joint_paper_final_38k_rat_v4.json`, `configs/sft_paper_final_rat_v4.yaml`의 SFT `train_ann_path`로 확인됨)은 **38,497개 = 28,497 TAG + 10,000 TAR**이며, **평균 27.04초 / 중앙값 25.75초** — Figure 3 캡션 및 §3.1에 인용된 수치와 정확히 일치합니다. 즉 figure/통계는 38.5K 파일에서 나온 것이고, "30K/40K" 표현은 TAG 분할에서 약 1.5K 높게 반올림된 것입니다. Appendix를 본문에 맞춰 반올림하든지, 본문을 28.5K/38.5K로 수정하세요. 아래 수치는 **실제** 값입니다.

**검증한 소스 파일:**
- 합성: `_DATASETS/build_audiocaps_concat.py`, `_DATASETS/build_reasoning_concat.py`
- 학습 데이터: `_DATASETS/joint_paper_final_38k_rat_v4.json` (TAG 오디오는 `AudioCapsConcat_v6`, TAR 오디오는 `Reasoning_v1`)
- TCRR 부분집합: `_DATASETS/grpo_reasoning_5k_balanced_v4.json`
- 보상: `grpo_audio.py` (`reasoning_gated_lex_reward`, `_compute_tiou`, `_lex_sim`, `_hungarian_mean_tiou_lex`)
- 설정: `configs/sft_paper_final_rat_v4.yaml`, `configs/grpo_paper_final_rat_v4_jaccard.yaml`
- 프롬프트 분기: `dataset.py` (`TASK_PREFIX`, `TASK_FORMAT_INSTRUCTION`)

---

## Appendix A — TEC 오디오 합성 세부사항 `\label{app:composition_details}`

**음원.** 전경(foreground) 이벤트는 AudioCaps 학습 클립에서 잘라내며, 원본 사람이 작성한 caption을 이벤트 라벨/TAG 쿼리로 사용합니다. 각 클립은 CLAP 오디오 임베딩과 CLAP 텍스트(caption) 임베딩을 가지며, 이는 distractor 및 배경 선택에 쓰입니다. 클립은 *speech* 또는 *ambient*로 태깅되며(ambient 클립이 배경 풀을 형성), speech 클립은 same-class 배경을 절대 받지 않습니다.

**세그먼트 크롭.** 사전 계산된 segment cache가 각 AudioCaps 클립의 후보 하위 구간을 제공하며, **1.0초 이상**(`MIN_CROP_SEC`) 세그먼트만 유지합니다. 선택된 세그먼트 내부에서 크롭을 샘플링합니다. 기본(legacy) 모드는 세그먼트의 `[40%, 100%]` 범위에서 균등하게 크롭 길이를 뽑고, CASTELLA 정렬용 *fine-granularity* 모드는 짧은 이벤트로 편향(75%는 1–5초, 25%는 5–10초)됩니다.

**합성 모드** (샘플마다 `--mode_ratio`에서 샘플링):
- **single** — 타깃 이벤트의 단일 크롭.
- **repeat** — 동일 음원이 서로 다른 짧은 크롭으로 2–3회 등장 (multi-window TAG 타깃, instance counting 지원).
- **long** — 음향적으로 유사한 클립 2–3개(오디오 코사인 ∈ [0.40, 0.92])를 각 4초 이상 크롭해 하드 연결, 하나의 긴 타깃 구간(12–30초)을 만듦.
- **repeat_long** — 긴 크롭(각 10–20초)을 사용하는 repeat 모드.

**이벤트 간 타이밍.** 인접한 전경 이벤트는 무작위 샘플링된 간격으로 분리됩니다: **50%** 무음 간격 0.3–2초, **20%** 하드 컷(0초), **30%** 오버랩 −2–0초. 오버랩은 write buffer 내에서 진짜 덧셈 믹스(두 클립이 동시에 재생되며 진폭이 합산)로 구현되며 크로스페이드가 아닙니다.

**Distractor 선택 (난이도 제어).** 각 샘플의 난이도 등급이 허용 가능한 distractor *오디오* 코사인 유사도 범위를 설정합니다 — easy `[0.00, 0.30)`, medium `[0.30, 0.60)`, hard `[0.60, 0.95)`. **caption 유사도 < 0.50** 하드 제약은 항상 적용되어 TAG 쿼리의 고유성을 유지합니다(쿼리는 설명으로 타깃을 distractor와 구분 가능하게 하되, 음향은 헷갈리게 만듦). distractor 개수는 오디오 길이에 비례(≈ 10초당 1개, fine 모드는 4초당 1개)합니다.

**배경.** 확률 0.6으로 저볼륨 ambient 배경이 믹스됩니다: *unrelated*(타깃과 오디오 코사인 < 0.20인 ambient 풀 클립) 또는 *same-class*(코사인 ≥ 0.50, speech 타깃은 비활성). 배경 클립은 크로스페이드(500ms), RMS −35dB로 정규화(전경 −20dB보다 15dB 낮음), 클립 길이만큼 타일링, 느린 진폭 엔벨로프(주기 8–15초, ±10%)로 변조됩니다. 최종 믹스는 0.99로 peak-limit 됩니다.

**오디오 포맷.** 16kHz 모노; 모든 크롭 경계에 15ms 페이드인/아웃; 16-bit PCM WAV 저장.

**Reasoning (TAR) 합성.** TAR 오디오는 동일한 기본요소로 두 가지 레이아웃으로 구성됩니다: *Type A*(N개의 서로 다른 이벤트 클래스, 각 1개 인스턴스 → ordering, position, duration, distinct-counting)와 *Type B*(타깃 클래스를 1–6회 반복 + 1–2개의 distractor 클래스 → instance counting). 이벤트별 크롭 길이는 목표 총 길이에 맞도록 반복적으로 배분(short 2–6초, long 6–15초, duration 태스크는 "varied" 1.5–15초)되며, 타깃은 speech/ambient 음원을 회피합니다.

**다중/순차 이벤트 클립 제외.** caption이 이미 다중 또는 순차 이벤트를 묘사하는 AudioCaps 클립은 전경 음원에서 제외됩니다. 무작위 크롭이 그런 caption을 추출 구간과 불일치하게 만들 수 있기 때문입니다.

---

## Appendix B — TEC 예시 어노테이션 `\label{app:tec_examples}`

아래 예시는 모두 `joint_paper_final_38k_rat_v4.json`에서 그대로 가져온 것입니다. TAG 출력은 질의된 구간만 포함하고, TAR 출력은 전체 이벤트 타임라인 + 한 문장 근거 진술 + 최종 답을 포함합니다.

### B.1 Temporal Audio Grounding (TAG)

```
Task : [Task: Audio Moment Retrieval]
Q    : Find ALL moments when 'Water dripping and snorting' occurs.
Output the time span in <answer>start to end</answer> in seconds.
y    : <answer>13.891 to 21.097, 24.867 to 32.662, 31.800 to 37.452</answer>
(mode = repeat, duration = 37.45초)
```

### B.2 Temporal Audio Reasoning (TAR)

**Ordering (순서)**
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

**Position (N번째)**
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

**Duration comparison (길이 비교)**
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

**Counting — distinct classes (고유 클래스 개수)**
```
Q : What is the number of unique sound classes? Please choose the answer from the following options: ['6', '3', '1', '0'].
y : <think>
    0.00-6.00s: A car accelerates and skids. 7.95-13.54s: A person fires a gun, and then fires a machine gun nearby loudly.
    13.54-18.57s: Several gunshots in rapid fire with faint music playing.
    There are 3 distinct sound events on the timeline.
    </think>
    <answer>3</answer>
```

**Counting — instances of a queried sound (질의된 소리의 인스턴스 개수)**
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

## Appendix C — 추가 데이터셋 통계 `\label{app:dataset_statistics}`

`joint_paper_final_38k_rat_v4.json` (28,497 TAG + 10,000 TAR) 기준으로 계산.

**길이.** 합성 오디오 평균 **27.04초** (중앙값 25.75초); 범위 10.0–77.6초; 25–75 백분위 18.2–34.4초. (TAG 오디오는 `AudioCapsConcat_v6`, TAR 오디오는 `Reasoning_v1`.)

**TAG 합성 타입** (28,497 grounding 샘플):

| 모드 | 개수 | 비율 |
|---|---|---|
| single | 13,620 | 47.8% |
| long | 9,023 | 31.7% |
| repeat | 4,483 | 15.7% |
| repeat_long | 1,371 | 4.8% |

**TAG 쿼리당 윈도우 수:** single-window 79.5%, multi-window 20.5% (평균 1.31 윈도우/쿼리).

**TAG 타깃 구간 길이:** 평균 8.53초, 중앙값 7.40초.

**TAG 타깃 구간 절대 중점** (Fig. 3 좌하단 패널), 평균 15.2초 / 중앙값 13.2초:

| 중점 구간 | 비율 |
|---|---|
| 0–10초 | 36.8% |
| 10–20초 | 34.2% |
| 20–30초 | 18.7% |
| 30–40초 | 7.9% |
| 40–50초 | 2.1% |
| 50–60초 | 0.3% |
| > 60초 | 0.04% |

(분포는 앞쪽에 집중: 71%의 타깃이 중점을 첫 20초 내에 가짐. 이 초기-위치 집중이 §6 length-generalization 분석에서 single-pass CASTELLA의 후반 타깃 실패와 연결되는 부분.)

**TAR reasoning 분할** (10,000 샘플; Fig. 3 우하단):

| 서브태스크 | 개수 | 비율 |
|---|---|---|
| ordering | 3,500 | 35.0% |
| position | 3,000 | 30.0% |
| duration | 1,500 | 15.0% |
| counting (distinct) | 1,009 | 10.1% |
| counting (instance) | 991 | 9.9% |

**TAR 타임라인당 이벤트 수:** 평균 3.43, 중앙값 3 (범위 1–5).

**합성 난이도 / 배경 믹스 (설계 파라미터).** distractor 난이도 등급 샘플링 easy:medium:hard = 0.3:0.4:0.3; 배경 타입 none:unrelated:same-class = 0.4:0.3:0.3.

---

## Appendix D — 추가 구현 세부사항 `\label{app:implementation}`

*(기존 섹션을 확장하고 `\end{document}` 앞으로 이동.)*

**Audio windowing.** 오디오는 16kHz로 처리하고 30초 윈도우로 분할; 모든 윈도우의 feature를 오디오 prefix로 연결하여 단일 30초 컨텍스트를 넘는 입력(예: 60초+ Clotho-Moment, CASTELLA)을 가능하게 함.

**Prompt dispatch (태스크별).** 두 단계 모두 `by_task` 프롬프트 템플릿 사용: 태스크 prefix + 태스크별 포맷 지시.
- TAG: prefix `[Task: Audio Moment Retrieval]`, 지시 *"Output the time span in `<answer>start to end</answer>` in seconds."*
- TAR: prefix `[Task: Audio Reasoning]`, 지시 *"Output the thinking process in `<think> </think>` and final answer in `<answer> </answer>`."*

**GRA (SFT).** 38.5K joint 셋(28.5K TAG + 10K TAR)에 대한 표준 next-token cross-entropy, LoRA r=32 / α=64 / dropout 0.1, max text length 1024, 1 epoch, lr 4e-5 (50 warmup step 이후 상수), weight decay 0.05, Adam β₂=0.999, 4×A100에서 GPU당 batch 8 (effective batch 32).

**TCRR (GRPO) 보상 구현.** TCRR은 GRA-merged 체크포인트를 5K 균형 TAR 부분집합으로 GRPO 정제; 보상은 `temporal_reasoning` 샘플에만 적용(TAG 능력은 GRA에서 유지).
1. `<think>`에서 예측 이벤트 구간 + 라벨, `<answer>`에서 답을 파싱.
2. **Temporal score** `S_temp` — endpoint-aware tIoU (Time-R1): `IoU·max(0, 1−|Δstart|/d)·max(0, 1−|Δend|/d)`, `d` = 오디오 길이.
3. **Hungarian matching** 예측 ↔ GT 구간을 `S_temp`로 매칭 (`scipy.optimize.linear_sum_assignment`).
4. **Event score** `S_event` — 라벨의 stem 처리된 content token에 대한 Jaccard. 토큰은 소문자화, suffix-stem (ies→y, ing/ed/es/s 제거, 3자 이상), 불용어 제거(관사/전치사 + 일반 오디오 단어: *sound, noise, audio, event, occur*). Jaccard(binary overlap 대신)는 장황한/불완전한 라벨 모두 페널티 → reward-hacking 경로 제거.
5. **Timeline reward** `R_TL = (Σ_matched S_temp·S_event) / max(N̂, N)`, N̂ = 예측 구간 수, N = GT 구간 수 (개수 불일치 페널티).
6. **Timeline-conditioned reasoning reward** `r_TCRR = 1[â = a*] · exp(−β_r (1 − R_TL))`, **β_r = 1.0**. format reward(올바른 형식의 `<think>…</think><answer>…</answer>`)를 weight 0.05로 추가.

**GRPO 샘플링 / 최적화.** group size **G = 8**, sampling temperature 1.0, max completion length 512, reference에 대한 per-token KL이 포함된 DAPO token-level objective (**β_KL = 0.01**), 1 epoch, lr 5e-5 → 0 (10 warmup step), 4×A100에서 GPU당 batch 4 (effective batch 16).

**TCRR 데이터 부분집합 (5K, 계층화).** 10K TAR 분할에서 추출, 서브태스크·오디오 길이·이벤트 수·답 위치로 계층화:

| 서브태스크 | 개수 |
|---|---|
| ordering | 1,250 |
| position | 1,250 |
| duration | 1,250 |
| counting (instance) | 629 |
| counting (distinct) | 621 |

**Decoding.** 평가는 greedy decoding (`do_sample=false`, `num_beams=1`, `max_new_tokens=512`), 학습과 동일한 chat template 및 task prefix 사용.

**Qwen3-Omni 변형.** attention projection에만 LoRA r=32 / α=64 / dropout 0.1 — 34.6M 학습 파라미터(31.2B 모델의 0.11%); 오디오 타워와 128개 MoE expert MLP는 frozen 유지.

---

## 부록: 그대로 붙여넣는 LaTeX 버전

아래는 `\end{document}` 앞에 붙여넣을 수 있는 LaTeX 소스입니다 (placeholder인 `\section{Example Appendix}` 블록을 대체). `booktabs` 패키지 필요.

```latex
\section{TEC Audio Composition Details}
\label{app:composition_details}

\paragraph{Sound source.}
Foreground events are cropped from AudioCaps training clips, using the original
human-written caption as the event label and TAG query. Each clip carries a CLAP
audio embedding and a CLAP caption embedding, used for distractor and background
selection, and is tagged as \emph{speech} or \emph{ambient}; ambient clips form
the background pool, and speech targets never receive a same-class background.
AudioCaps clips whose caption already describes multiple or sequential events are
excluded as foreground sources, since random cropping can make such captions
inconsistent with the extracted span.

\paragraph{Segment cropping.}
A precomputed segment cache provides candidate sub-spans of each clip; only
segments $\ge 1.0$\,s are kept. A crop is sampled inside a chosen segment. The
default mode draws a crop duration uniformly in $[40\%, 100\%]$ of the segment,
while a fine-granularity mode biases toward short events ($75\%$ of crops in
$1$--$5$\,s, $25\%$ in $5$--$10$\,s).

\paragraph{Composition modes.}
Each sample uses one of four foreground layouts:
(i) \emph{single} --- one crop of the target;
(ii) \emph{repeat} --- the same source as $2$--$3$ different short crops
(multi-window targets, instance counting);
(iii) \emph{long} --- $2$--$3$ acoustically similar clips (audio cosine
$\in[0.40,0.92]$) cropped ($\ge 4$\,s each) and hard-concatenated into one long
span ($12$--$30$\,s);
(iv) \emph{repeat\_long} --- repeat mode with long ($10$--$20$\,s) crops.

\paragraph{Inter-event timing.}
Adjacent foreground events are separated by a sampled gap: $50\%$ silence
($0.3$--$2$\,s), $20\%$ hard cut ($0$\,s), and $30\%$ overlap ($-2$--$0$\,s).
Overlaps are a true additive mix (both clips play simultaneously and amplitudes
sum), not a crossfade.

\paragraph{Distractor selection.}
A per-sample difficulty tier sets the admissible distractor \emph{audio}
cosine-similarity band: easy $[0.00,0.30)$, medium $[0.30,0.60)$, hard
$[0.60,0.95)$. A hard constraint of caption similarity $<0.50$ is always enforced
so the query remains unique: the query disambiguates the target by description
while the acoustics are made confusable. The number of distractors scales with
audio length ($\approx 1$ event per $10$\,s, or per $4$\,s in fine mode).

\paragraph{Background.}
With probability $0.6$ a low-volume ambient bed is mixed in: \emph{unrelated}
(audio cosine $<0.20$) or \emph{same-class} (cosine $\ge 0.50$, disabled for
speech). Background clips are crossfaded ($500$\,ms), RMS-normalized to
$-35$\,dB ($15$\,dB below the $-20$\,dB foreground), tiled to length, and
modulated by a slow amplitude envelope (period $8$--$15$\,s, $\pm10\%$). The mix
is peak-limited to $0.99$. Audio is $16$\,kHz mono with $15$\,ms fades at every
crop boundary, saved as $16$-bit PCM WAV.

\paragraph{Reasoning compositions.}
TAR audio reuses these primitives in two layouts: \emph{Type A} ($N$ distinct
classes, one instance each $\to$ ordering, position, duration, distinct
counting) and \emph{Type B} (a target class repeated $1$--$6\times$ plus
$1$--$2$ distractor classes $\to$ instance counting). Per-event crop durations
are budgeted iteratively to hit a target total duration (short $2$--$6$\,s, long
$6$--$15$\,s, or varied $1.5$--$15$\,s for the duration task).


\section{TEC Example Annotations}
\label{app:tec_examples}

The examples below are verbatim from the training set. TAG outputs contain only
the queried span(s); TAR outputs contain the full event timeline, a one-sentence
evidence statement, and the final answer.

\paragraph{Temporal audio grounding (TAG).}
\begin{quote}\small\ttfamily
[Task: Audio Moment Retrieval]\\
Find ALL moments when 'Water dripping and snorting' occurs.\\
Output the time span in <answer>start to end</answer> in seconds.\\[2pt]
$\rightarrow$ <answer>13.891 to 21.097, 24.867 to 32.662, 31.800 to 37.452</answer>
\end{quote}

\paragraph{TAR --- ordering.}
\begin{quote}\small\ttfamily
Identify the sound event that precedes 'A man snoring with labored breathing'.\\
Options: [..., 'A machine is running', 'Wind blowing and water splashing with distant thunder...'].\\[2pt]
$\rightarrow$ <think>\\
0.00-6.00s: Birds chirping. 7.47-13.47s: A machine runs and makes a loud noise.\\
14.81-20.81s: Wind blowing and water splashing with distant thunder roaring and nearby crackling.\\
21.35-23.40s: A man snoring with labored breathing.\\
Looking at the timeline, the event that comes before "A man snoring..." is at 14.81-20.81s.\\
</think>\\
<answer>Wind blowing and water splashing with distant thunder roaring and nearby crackling</answer>
\end{quote}

\paragraph{TAR --- position (N-th).}
\begin{quote}\small\ttfamily
Identify the FIRST sound event in the recording.\\
Options: [..., 'Water crashing and wind blowing', ...].\\[2pt]
$\rightarrow$ <think>\\
0.00-6.00s: Water crashing and wind blowing. 5.07-9.83s: Loud water sounds with wind noises.\\
9.00-15.00s: Whistling followed by snoring. 13.11-19.11s: A series of wind and surf noise...\\
The first event on the timeline is at 0.00-6.00s.\\
</think>\\
<answer>Water crashing and wind blowing</answer>
\end{quote}

\paragraph{TAR --- duration comparison.}
\begin{quote}\small\ttfamily
What is the shortest sound in the audio?\\
Options: [..., 'A frog croaks three times and then a click occurs'].\\[2pt]
$\rightarrow$ <think>\\
0.00-4.68s: A frog croaks three times and then a click occurs.\\
4.68-14.53s: A motor vehicle engine is running and is accelerated and then decelerates.\\
13.52-20.31s: Barnyard sounds in the background and something is clicking a few times.\\
Looking at segment lengths, the shortest event spans 0.00-4.68s.\\
</think>\\
<answer>A frog croaks three times and then a click occurs</answer>
\end{quote}

\paragraph{TAR --- counting (distinct classes).}
\begin{quote}\small\ttfamily
What is the number of unique sound classes? Options: ['6', '3', '1', '0'].\\[2pt]
$\rightarrow$ <think>\\
0.00-6.00s: A car accelerates and skids. 7.95-13.54s: A person fires a gun, then a machine gun.\\
13.54-18.57s: Several gunshots in rapid fire with faint music playing.\\
There are 3 distinct sound events on the timeline.\\
</think>\\
<answer>3</answer>
\end{quote}

\paragraph{TAR --- counting (instances of a queried sound).}
\begin{quote}\small\ttfamily
What is the count of 'A large plane drives past and then takes flight' occurrences?\\
Options: ['4', '2', '6', '5'].\\[2pt]
$\rightarrow$ <think>\\
0.00-6.00s: A large plane drives past and then takes flight. 7.75-13.75s: An engine gets louder...\\
13.75-19.75s: A frog croaks as soft tinkles sound in the distance.\\
Looking at the timeline, the queried event appears 2 times.\\
</think>\\
<answer>2</answer>
\end{quote}


\section{Additional Dataset Statistics}
\label{app:dataset_statistics}

The TEC training set contains $28{,}497$ TAG and $10{,}000$ TAR examples.
Composed audio averages $27.04$\,s (median $25.75$\,s); $25$th--$75$th percentile
$18.2$--$34.4$\,s; range $10.0$--$77.6$\,s.

\begin{table}[h]
\centering
\small
\begin{tabular}{lcc}
\toprule
TAG composition mode & Count & Share \\
\midrule
single       & 13{,}620 & 47.8\% \\
long         &  9{,}023 & 31.7\% \\
repeat       &  4{,}483 & 15.7\% \\
repeat\_long &  1{,}371 &  4.8\% \\
\bottomrule
\end{tabular}
\caption{TAG composition-type distribution. Single-window targets account for
$79.5\%$ of queries and multi-window for $20.5\%$ (mean $1.31$ windows/query);
target spans average $8.53$\,s (median $7.40$\,s).}
\label{tab:tag_modes}
\end{table}

\begin{table}[h]
\centering
\small
\begin{tabular}{lc}
\toprule
TAG target midpoint bin & Share \\
\midrule
0--10\,s   & 36.8\% \\
10--20\,s  & 34.2\% \\
20--30\,s  & 18.7\% \\
30--40\,s  &  7.9\% \\
40--50\,s  &  2.1\% \\
50--60\,s  &  0.3\% \\
$>$60\,s   &  0.04\% \\
\bottomrule
\end{tabular}
\caption{Absolute midpoint distribution of TAG target spans (mean $15.2$\,s,
median $13.2$\,s). $71\%$ of targets fall in the first $20$\,s; this
front-loading underlies the single-pass late-target failure in
Section~\ref{sec:length_generalization}.}
\label{tab:tag_midpoint}
\end{table}

\begin{table}[h]
\centering
\small
\begin{tabular}{lcc}
\toprule
TAR subtask & Count & Share \\
\midrule
ordering            & 3{,}500 & 35.0\% \\
position            & 3{,}000 & 30.0\% \\
duration            & 1{,}500 & 15.0\% \\
counting (distinct) & 1{,}009 & 10.1\% \\
counting (instance) &   991   &  9.9\% \\
\bottomrule
\end{tabular}
\caption{TAR reasoning-split distribution. Timelines contain a mean of $3.43$
events (median $3$, range $1$--$5$).}
\label{tab:tar_split}
\end{table}

Distractor difficulty tiers are sampled easy:medium:hard $=0.3{:}0.4{:}0.3$ and
background type none:unrelated:same-class $=0.4{:}0.3{:}0.3$.


\section{Additional Implementation Details}
\label{app:implementation}

\paragraph{Audio windowing.}
Audio is processed at $16$\,kHz and split into $30$-second windows; features from
all windows are concatenated as the audio prefix, enabling inputs beyond a single
$30$\,s context (e.g.\ $60$\,s+ Clotho-Moment and CASTELLA recordings).

\paragraph{Prompt dispatch.}
Both stages use a by-task prompt: a task prefix plus a per-task format
instruction. TAG uses \texttt{[Task: Audio Moment Retrieval]} with
``Output the time span in \texttt{<answer>start to end</answer>} in seconds.''
TAR uses \texttt{[Task: Audio Reasoning]} with ``Output the thinking process in
\texttt{<think> </think>} and final answer in \texttt{<answer> </answer>}.''

\paragraph{TCRR reward.}
The reward is applied only to reasoning samples (grounding capability is retained
from GRA). We parse predicted spans and labels from \texttt{<think>} and the
answer from \texttt{<answer>}, compute the endpoint-aware temporal score
$S^{\mathrm{temp}}$ and the stemmed-token Jaccard event score $S^{\mathrm{event}}$
(labels are lower-cased, suffix-stemmed, and stopword-filtered, removing generic
audio words such as \emph{sound}/\emph{noise}/\emph{event}), match predicted to
ground-truth spans by Hungarian assignment on $S^{\mathrm{temp}}$, and form
$R_{\mathrm{TL}}$ normalized by $\max(\hat N, N)$. The final reward is
$r_{\mathrm{TCRR}}=\mathbf{1}[\hat a=a^\star]\exp(-\beta_r(1-R_{\mathrm{TL}}))$
with $\beta_r=1.0$, plus a format reward (well-formed
\texttt{<think>}/\texttt{<answer>}) weighted $0.05$. Jaccard (rather than binary
overlap) penalizes both verbose and incomplete labels, closing a reward-hacking
path.

\paragraph{TCRR data subset.}
The $5$K GRPO subset is drawn from the $10$K TAR split, stratified by subtask,
audio duration, event count, and answer position: ordering $1{,}250$, position
$1{,}250$, duration $1{,}250$, counting-instance $629$, counting-distinct $621$.

\paragraph{Decoding.}
Evaluation uses greedy decoding (\texttt{do\_sample=false}, \texttt{num\_beams=1},
\texttt{max\_new\_tokens=512}), with the same chat template and task prefix as
training.

% --- 기존 Table \ref{tab:hyperparameters} (GRA / TCRR 하이퍼파라미터)는 여기 유지 ---
```
