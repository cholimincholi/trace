# TREA Baseline Results (2026-05-24)

All baselines evaluated on TREA (n=600 = 200 order + 200 count + 200 duration).
Generation: greedy (do_sample=False, num_beams=1), max_new_tokens=200-300.
Parser: improved (stemming + word-to-digit + verbose-output tolerance). Only samples that the original parser failed on are re-attempted with the new parser — guarantees no regression.

## Final TREA Table

| Model | Size | Order | Count | Duration | Overall |
|---|---|---:|---:|---:|---:|
| Raw Qwen2-Audio-IT | 7B  | 33.00 | 17.50 | 38.00 | 29.50 |
| SALMONN-7B (Llama base) | 7B | — | — | — | broken |
| SALMONN-13B (official) | 13B | _running_ | _running_ | _running_ | _running_ |
| Audio Flamingo 2 | 3B  | 36.00 | 25.50 | 34.50 | **32.00** |
| DeSTA2.5-Audio | 8B  | 58.50 | 67.50 | 33.50 | **53.17** |
| Qwen2.5-Omni | 7B  | 81.50 | 30.50 | 55.50 | **55.83** |
| Qwen3-Omni-30B | 30B MoE | 77.50 | 77.50 | 52.00 | **69.00** |
| _Ours SFT-only_ | 7B  | 73.50 | 22.00 | 59.50 | 51.67 |
| **Ours (GRA + TCRR)** | 7B  | **82.00** | 25.50 | **66.50** | **58.00** |

## LaTeX rows (TREA)

```latex
% Method & Order & Count & Duration & Overall \\
Raw Qwen2-Audio-IT & 33.00 & 17.50 & 38.00 & 29.50 \\
Audio Flamingo 2 (3B) & 36.00 & 25.50 & 34.50 & 32.00 \\
DeSTA2.5-Audio (8B) & 58.50 & 67.50 & 33.50 & 53.17 \\
Qwen2.5-Omni (7B) & 81.50 & 30.50 & 55.50 & 55.83 \\
Qwen3-Omni (30B MoE) & 77.50 & 77.50 & 52.00 & 69.00 \\
\midrule
Ours SFT-only (7B) & 73.50 & 22.00 & 59.50 & 51.67 \\
\textbf{Ours GRA+TCRR (7B)} & \textbf{82.00} & 25.50 & \textbf{66.50} & 58.00 \\
```

## Notes

- **Qwen3-Omni 30B MoE** is the strongest baseline (69.00%). On `count` it scores 77.50% vs our 25.50% — a key gap.
- **GAMA**: skipped. `Sreyan88/GAMA` HF repo is an empty placeholder; weights distributed only via Google Drive (manual auth). User must download from `https://drive.google.com/drive/u/0/folders/1W8ZtlhXNZ2IdVcKWsQpLD4jVw98brYDM` to evaluate.
- **SALMONN-7B**: outputs only `<unk>` tokens with `salmonn_7b_v0.pth` + `salmonn-7b-llama-merged`. The 7B checkpoint variant appears non-functional in this setup (possibly an unofficial / partial training). Replaced with **SALMONN-13B (official: Vicuna-13B + salmonn_v1.pth)** which is currently running.
- **AF2** outputs natural-language counts ("there are three distinct sound sources"). Improved parser handles "three" → "3" — recovered 57 no_match samples on the `count` subtask, +2.67pt overall.
- **Reparse impact** (improved parser; only attempts re-parsing on previously-no_match samples):
  - AF2: 29.33 → 32.00 (+2.67) — word→digit
  - Raw Qwen2-Audio: 27.67 → 29.50 (+1.83)
  - SFT-only: 46.67 → 51.67 (+5.00)
  - Paper-final: 57.50 → 58.00 (+0.50)
  - Others (DeSTA, Qwen2.5-Omni, Qwen3-Omni): no change (already 100% parsed)

## Running

- Qwen3-Omni AMR (CM/UnAV/TUT) eval: batch=16, 2 shards across GPU 5,6. ETA ~30 min.
- SALMONN-13B (TREA): GPU 7. ETA ~30 min.

## Files

- `eval_qwen25omni_trea.py`, `eval_qwen3omni_all.py --benchmarks trea`
- `eval_af2_trea.py`
- `eval_salmonn_trea.py` (SALMONN-7B - broken)
- `eval_salmonn13b_trea.py` (SALMONN-13B - official, running)
- `eval_desta25_trea.py`
- Per-baseline raw results: `eval_results/baseline_*/trea/`
- Reparsed summaries: `eval_results/baseline_*/trea/summary_reparsed.json`
- Aggregator: `aggregate_trea_baselines.py`
- Reparser: `reparse_baselines.py`
- AMR merger: `merge_qwen3_amr_shards.py`
