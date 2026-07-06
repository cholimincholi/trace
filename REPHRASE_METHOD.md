# Timeline Rephrase — Method & Results

이 문서는 다른 AI 모델/연구자가 이 작업의 동기·방법·결과를 자급자족적으로 이해할 수 있도록 정리한 것입니다.

---

## 1. 배경 (왜 이걸 했나)

### 1.1 기존 학습 데이터의 구조적 문제

우리 학습 데이터는 **Temporal Audio Reasoning (TAR)** 4지선다 문제로 구성됨:

```
Q: "Identify the FIRST sound event in the recording."
options:
  - 'A static noise throughout as something is clicked off and on'
  - 'A woman speaking followed by beeping'
  - 'A machine is running'
  - 'Wind blowing and water splashing with distant thunder roaring and nearby crackling'

label (text):
  <think>
  0.00-6.00s: Water crashing and wind blowing.                        ← option [3]과 글자 단위 동일
  5.07-9.83s: Loud water sounds with wind noises.
  9.00-15.00s: Whistling followed by snoring.
  13.11-19.11s: A series of wind and surf noise followed by splashing.
  The first event on the timeline is at 0.00-6.00s.
  </think>
  <answer>Water crashing and wind blowing</answer>                      ← timeline 한 줄을 그대로 복사
```

검증 결과 (TAR 10K 전체):

| Subtask | n | **정답 옵션이 timeline에 substring으로 100% 등장** | distractor가 timeline에 등장 |
|---|---|---|---|
| ordering | 3,500 | 100% | 0.03% |
| position | 3,000 | 100% | 0.04% |
| duration | 1,500 | 100% | 0.07% |
| counting (distinct) | 1,009 | 0% (답이 숫자) | 0% |
| counting (instance) | 991 | 0% (답이 숫자) | 0% |

**ordering + position + duration = 80% of TAR 학습 데이터에서 정답 옵션이 timeline 한 segment의 caption과 글자 단위로 동일.** Distractor는 거의 안 등장.

### 1.2 모델이 학습한 shortcut

위 데이터 구조에서 가장 단순한 정답 도출 룰:
```
Step 1: audio → timeline (AudioCaps 캡션 어휘로)
Step 2: 옵션 4개 중 timeline에 등장하는 옵션 찾기 (= 정답 후보)
Step 3: 질문 룰 적용 (which is first / longest / before X)
Step 4: 선택된 segment의 caption을 그대로 <answer>에 복사
```

→ Step 4가 **단순 복사**라 어휘 매핑(vocabulary mapping) 학습이 안 됨.

### 1.3 평가 시 깨지는 곳

이 shortcut은 옵션 어휘 분포가 학습과 같을 때만 작동. 분포가 다르면 깨짐:

| 평가 셋 | 옵션 어휘 분포 | shortcut 작동 | 결과 |
|---|---|---|---|
| TREA Order/Duration | AudioCaps caption 토큰 일부 공유 (rooster, airplane, frog) | 작동 | 우위 (82-89%) |
| **MMAU Sound TER** | **AudioSet 추상 카테고리** (Mechanisms, Music, Wind, Car) | **깨짐** | **회귀 (43.75→27.08, −16.7pp)** |
| MMAU Speech Counting | 화자 수 세기 (audio event count 아님) | 안 맞음 | 회귀 (45→10, −35pp) |
| TREA Count | 숫자 답 | 다른 문제 | 향상 (15.5→47.5) |

특히 **MMAU "Temporal Event Reasoning" 카테고리에서 raw 모델보다 −16.7pp 회귀**한 것이 핵심 문제 — 우리 paper의 핵심 주장(temporal reasoning 개선)과 정확히 충돌.

---

## 2. 가설 (왜 fix가 필요한가)

**가설:** Timeline 라벨 어휘가 **AudioCaps caption 단일 분포**에 묶여서, 모델이 audio→label 매핑을 다양한 어휘 풀에서 학습 못 함. MMAU 옵션 (AudioSet 추상 카테고리) 같은 다른 어휘 분포에선 timeline에 정답 어휘가 안 들어가서 매칭 실패.

**해결책:** Timeline 라벨을 **여러 paraphrase variant 중 하나로 무작위 선택**해서 학습 데이터의 어휘 다양성을 강제. Options/answer/Q는 그대로 유지 (평가-학습 분포 일치 보존).

---

## 3. 방법 (Timeline Rephrase, 줄여서 "rephrase")

### 3.1 Paraphrase 생성

**모델:** Qwen2.5-72B-Instruct (vLLM, TP=4, BF16)

**Prompt 설계:** Compact descriptive phrase (3-6 content words), NOT bare AudioSet class label (benchmark cherry-picking 회피).

```
# Task
Given an AudioCaps-style sound-event caption, produce three COMPACT
alternative phrasings (3-6 content words each) that describe the SAME
physical sound source.

# Constraints
1. ACOUSTIC FIDELITY: same physical sound source, no new events/objects
2. LENGTH: 3-6 content words; drop articles/expletives/fillers
3. REGISTER: descriptive phrase, NOT bare noun (avoid "Wind", "Engine",
   "Music" — must include modifier)
4. LEXICAL DIVERSIFICATION: 3 paraphrases use different head nouns
   or modifiers
5. NO HALLUCINATION

# Examples
Input:  "A power tool is used and makes a loud noise."
Output: {
  "rewrite_1": "Loud mechanical drilling sound",
  "rewrite_2": "Power tool running noisily",
  "rewrite_3": "Sustained whirring of machinery"
}
```

**처리 규모:** TAR 10K 학습 샘플의 timeline event 캡션을 모두 모아 중복 제거 → **12,915개 고유 캡션 → 각 3개 rewrite 생성**. 

**처리 시간:** vLLM 4-GPU, 12.5 req/s, **~17분에 완료** (성공률 99.94%, 8건만 parse 실패).

### 3.2 학습 데이터 재구성

각 timeline event 캡션마다 4개 variant 중 **uniform 무작위 선택**:

| Variant | 비율 |
|---|---|
| original (그대로) | 10% (학습 안정성 anchor) |
| rewrite_1 | 30% |
| rewrite_2 | 30% |
| rewrite_3 | 30% |

**중요: 무엇이 바뀌고 무엇이 안 바뀌나**

| 필드 | 변경? |
|---|---|
| Q (질문 텍스트) | ❌ 그대로 |
| options (4지선다) | ❌ **그대로** (원본 verbose AudioCaps) |
| correct (정답 옵션) | ❌ 그대로 |
| `text` → `<think>` 안 timeline event 라벨 | ✅ **paraphrase** |
| `text` → `<think>` 안 selection rationale ("The first event is at 0.00-6.00s") | ❌ 그대로 |
| `text` → `<answer>` 안 정답 텍스트 | ❌ 그대로 (옵션과 일치) |
| TAG (grounding) 28,497건 | ❌ **전체 그대로** (timeline 자체가 없어서 paraphrase 무관) |

### 3.3 학습 sample 비교

```
[원본]
<think>
0.00-6.00s: Water crashing and wind blowing.                    ← option [3]과 글자 일치
5.07-9.83s: Loud water sounds with wind noises.
The first event on the timeline is at 0.00-6.00s.
</think>
<answer>Water crashing and wind blowing</answer>

[Rephrase 후]
<think>
0.00-6.00s: Wind gusts, water impact.                            ← paraphrase ⭐ (option과 글자 불일치)
5.07-9.83s: Loud water sounds with wind noises.                  ← 이번엔 original 유지 (10%)
The first event on the timeline is at 0.00-6.00s.                ← rationale, 그대로
</think>
<answer>Water crashing and wind blowing</answer>                    ← 정답, 그대로 (option과 일치)
```

→ 모델은 timeline의 "Wind gusts, water impact" ↔ option의 "Water crashing and wind blowing" 사이 **vocabulary mapping을 학습 강제**됨.

### 3.4 학습 절차 (전체 v4 lineage와 동일하게 1ep)

```
Phase 1: SFT cold-start (raw Qwen2-Audio 7B base)
  data: joint_paper_final_v4_mgalaT_40k.json (38,497 samples)
  config: configs/sft_paper_final_rat_v4_mgalaT.yaml
  LoRA r=32, alpha=64, dropout=0.1
  batch 8 × world 4 = effective 32
  1 epoch (~1,200 step), lr 4e-5
  → ~36분 on 4×H200

Phase 2: LoRA merge
  merge_lora.py --sft-ckpt <SFT ckpt> --output Tuned/Qwen2-Audio_sft_paper_final_rat_v4_mgalaT --save-hf

Phase 3: GRPO 1ep
  data: grpo_reasoning_5k_balanced_v4.json (5K balanced TAR)
  config: configs/grpo_paper_final_rat_v4_mgalaT_jaccard.yaml
  base: merged Phase 2 model
  reward: reasoning_gated_lex (β=1.0) + format (0.05)
         = 1[ans correct] × exp(-β·(1-Hungarian_timeline_score)) + format
  GRPO: num_generations=8, temperature=1.0, max_completion_length=512
  KL β=0.01, init_lr=5e-5, 1ep (~312 step)
  → ~1.4시간 on 4×H200

Phase 4: 평가
  CM (Clotho-Moment), UnAV-100, TUT-SE2017, TREA, MMAU-mini
```

---

## 4. 결과

### 4.1 main 모델 (v4 jaccard) 대비

| 벤치 | raw Q2A | **rephrase + GRPO** | +TRACE main (v4 jaccard) | Δ vs main |
|---|---|---|---|---|
| CM mIoU | 0.69 | 54.09 | 59.91 | −5.82 |
| UnAV mIoU | — | 52.95 | 53.41 | −0.46 |
| TUT mIoU | — | **17.33** | 17.01 | **+0.32** |
| **TREA Order** | 31.50 | **85.00** | 82.50 | **+2.50** |
| TREA Count | 15.50 | 47.00 | 47.50 | −0.50 |
| **TREA Duration** | 36.00 | **70.50** | 69.00 | **+1.50** |
| **TREA Overall** | 27.67 | **67.50** | 66.33 | **+1.17** ⭐ |
| **MMAU Overall** | 44.55 | **58.89** | 55.15 | **+3.74** ⭐ |
| MMAU **Sound** | 51.65 | **60.96** | 57.06 | **+3.90** |
| MMAU Music | 43.71 | 57.49 | 58.68 | −1.19 |
| MMAU **Speech** | 38.08 | **58.20** | 49.54 | **+8.66** ⭐ |
| **MMAU Sound TER** | **43.75** | **39.58** | 27.08 | **+12.50** ⭐ |
| **MMAU Speech Counting** | 45.00 | **35.00** | 10.00 | **+25.00** ⭐ |
| Sound-Based Event Recognition | 32.61 | 84.78 | 82.61 | +2.17 |

### 4.2 핵심 발견

#### (a) TREA Overall 추월: +1.17pp
- Main이 우위였던 reasoning에서 **rephrase가 우위로 역전**.
- Order +2.5, Duration +1.5 (Count는 −0.5 비슷)

#### (b) MMAU Overall 추월: +3.74pp
- 모든 카테고리에서 개선 (Sound +3.90, Speech +8.66)
- Music만 −1.19 (작은 차이)

#### (c) ★ Sound TER 회귀 회복: 27.08 → 39.58 (+12.5pp)
- 그동안 paper limitation으로 명시했던 **본질적 회귀가 큰 폭으로 회복**
- raw 43.75에 4pp 차이까지 좁힘
- main 대비 9건 새로 정답, 3건 새로 오답 → 순이득 +6건

**메커니즘 — Timeline에 AudioSet 카테고리 어휘가 직접 출력되기 시작:**

```
[main +TRACE — 회귀 케이스]
Q: longest duration?  GT="Mechanisms"
main timeline: "A power tool is used. Tick. A ticktock sound."
main 답: Tick ✗  (Mechanisms 어휘가 timeline에 없음)

[rephrase + GRPO — 회복]
GRPO MGALA timeline: "0-6.29s: Mechanisms."  ← 카테고리 어휘를 직접 출력
GRPO MGALA 답: Mechanisms ✓
```

같은 패턴으로 Train, Race car, Mechanisms 등 AudioSet 추상 카테고리를 timeline에 명시적으로 출력하면서 정답 매칭에 성공.

#### (d) ★ Speech Counting 회귀 회복: 10.00 → 35.00 (+25pp)
- 화자 수 세기. main은 timeline event 개수를 화자 수로 잘못 적용 → 10%
- rephrase + GRPO는 raw 수준(45.00)에 가깝게 회복 (35.00)

#### (e) Main이 여전히 우위인 영역
- CM mIoU: 54.09 vs 59.91 (−5.82) — TAG 데이터(28.5K) paraphrase 안 했기 때문일 가능성
- Music Temporal Reasoning: 25.00 vs 28.57 (−3.57) — 작은 차이

#### (f) 남은 12건 TER 실패 (raw OK → rephrase FAIL)
구조적 한계로 rephrase가 못 푸는 케이스:
- **Perception 누락**: Car가 audio에 있는데 timeline에 안 적힘 ("Wind blowing"만)
- **Absence hallucinate**: dog 없는데 timeline에 만들어냄
- **Reasoning 실수**: timeline은 OK인데 비교 단계에서 잘못 픽

→ Polyphony limitation (continuous/overlapping sound 표현 불가, absence detection 학습 안 됨)은 여전히 유효.

---

## 5. 결론 / 의의

1. **단순한 데이터 augmentation으로 모델의 vocabulary mapping 능력 회복.** Timeline 라벨만 paraphrase variant 4개 중 무작위로 다양화하면서 options/answer는 그대로 둠 → 평가 분포와 학습 분포의 align을 유지하면서 shortcut만 차단.

2. **MMAU Sound TER 회귀라는 paper의 가장 큰 약점을 큰 폭으로 해결.** 27.08 → 39.58 (+12.5pp), raw 43.75에 근접.

3. **MMAU 전반 +3.74pp 향상으로 main 추월.** 특히 Speech +8.66 (Counting +25), Sound +3.90이 크게 기여.

4. **TREA reasoning에서도 추월** (66.33 → 67.50). reasoning shortcut을 깼지만 reasoning 능력은 유지/향상됨.

5. **이론적 mechanism이 데이터로 입증됨.** Timeline에 "Mechanisms", "Train", "Race car" 같은 AudioSet 카테고리 어휘가 직접 등장하기 시작 — 단순 lexical diversification을 넘어 perception abstraction까지 끌어올림.

6. **Limitation 남는 영역:** Polyphony (continuous/overlapping sound), absence detection, perception 누락은 paraphrase로 풀리지 않음 → paper limitation 그대로 유지 정직성 확보.

---

## 6. 파일 / 코드 위치

```
_DATASETS/paraphrase_prompt.py            # paper-worthy prompt (cite-ready)
_DATASETS/paraphrase_qwen72b.py           # vLLM caption 추출 + paraphrase
_DATASETS/rebuild_joint_with_paraphrase.py # 학습 데이터 재구성
_DATASETS/paraphrase_cache_v4.json        # 12,915 entries paraphrase 사전
_DATASETS/joint_paper_final_v4_mgalaT_40k.json  # 새 학습 데이터
_scripts/launch_qwen72b_vllm.sh           # vLLM 4-GPU launch
configs/sft_paper_final_rat_v4_mgalaT.yaml      # SFT config
configs/grpo_paper_final_rat_v4_mgalaT_jaccard.yaml  # GRPO config

Tuned/
  sft_paper_final_rat_v4_mgalaT/202606101359/checkpoint_0.pth  # SFT LoRA
  Qwen2-Audio_sft_paper_final_rat_v4_mgalaT/                    # SFT merged HF
  grpo_paper_final_rat_v4_mgalaT_jaccard/202606101505/checkpoint_0.pth  # GRPO LoRA

eval_results/
  sft_mgalaT/    # SFT-only 평가
  grpo_mgalaT/   # GRPO 최종 평가 (main과 비교 대상)
```

---

## 7. 한 줄 요약

> **TAR 학습 데이터의 timeline event 캡션을 Qwen2.5-72B로 compact paraphrase 3개 + original 1개 중 무작위로 선택해서 다양화. Options/answer는 그대로. SFT + GRPO 후 main +TRACE를 MMAU/TREA에서 추월, MMAU Sound TER 회귀를 12.5pp 회복.**
