# 20:20 Canonical Rebase — Full Experiment Queue

**목표**: canonical을 10:10→20:20으로 바꾸고, 논문 experiment 섹션의 모든 표/그림을 20:20 베이스로 재생성.

**이미 완료 (기존 20:20 canonical)**: CM 0.6115 / UnAV 0.6011 / TREA 78.00 / TSQA 35.00 / MMAU(running in fill) / TREA-2axis ✓
**진행 중 (fill_chain)**: MMAU(20:20) + TEC-val + TEC-2axis

**큐 (run_2020_full.sh, 순차, GPU0-3)**:
- WAVE0: TUT, SFT-20:20 MMAU(GRA arm), CASTELLA full+sliding60  ← Main/CASTELLA/MMAU 표 마감
- WAVE1 (GRA base GRPO, 신규 SFT 불필요): answeronly(=β0/outcome-only), answerseg(partial-timeline), beta0p5/2p0/4p0, joint10k(Q3 TAG+TAR)  ← reward_ablation + beta figure + training Q3
- WAVE2 (SFT arms): continued5k(Q2), sequential(Q1: seqA→seqB), nothink, freecot  ← training_ablation + format ablation
- WAVE3: 72B consistency judges (TREA-2axis + TECval-2axis for new dirs)

예상: 순차 ~25-30h. 실패 허용(한 잡 죽어도 다음 진행). 진행상황은 이 파일 하단에 timestamp로 누적.

---
## Progress

_(rerun after fixing GPU-free + MMAU ckpt bugs; first run OOM'd on stale 72B workers)_
- `06-21 02:35:32` === 20:20 FULL QUEUE START (rerun) ===
- `06-21 02:35:32` freeing GPU (kill my vLLM workers, poll until clear)
- `06-21 02:35:33` GPU0 used=0MiB
- `06-21 02:35:33` WAVE0: TUT on canonical 20:20
- `06-21 03:07:06` WAVE0: TUT + SFT-MMAU done
- `06-21 03:07:06` WAVE0: CASTELLA full + sliding60 (4 shards)
- `06-21 03:19:30` WAVE0 DONE
- `06-21 03:19:30` GRPO grpo_2020_answeronly START
- `06-21 04:54:33` GRPO grpo_2020_answeronly done ck=Tuned/grpo_2020_answeronly/202606210319/checkpoint_0.pth ; eval
- `06-21 05:43:18` GRPO grpo_2020_answeronly EVAL done
- `06-21 05:43:18` GRPO grpo_2020_answerseg START
- `06-21 07:15:47` GRPO grpo_2020_answerseg done ck=Tuned/grpo_2020_answerseg/202606210543/checkpoint_0.pth ; eval
- `06-21 08:06:00` GRPO grpo_2020_answerseg EVAL done
- `06-21 08:06:00` GRPO grpo_2020_beta0p5 START
- `06-21 09:28:59` GRPO grpo_2020_beta0p5 done ck=Tuned/grpo_2020_beta0p5/202606210806/checkpoint_0.pth ; eval
- `06-21 10:13:29` GRPO grpo_2020_beta0p5 EVAL done
- `06-21 10:13:29` GRPO grpo_2020_beta2p0 START
- `06-21 11:36:00` GRPO grpo_2020_beta2p0 done ck=Tuned/grpo_2020_beta2p0/202606211013/checkpoint_0.pth ; eval
- `06-21 12:22:42` GRPO grpo_2020_beta2p0 EVAL done
- `06-21 12:22:42` GRPO grpo_2020_beta4p0 START
- `06-21 13:46:03` GRPO grpo_2020_beta4p0 done ck=Tuned/grpo_2020_beta4p0/202606211222/checkpoint_0.pth ; eval
- `06-21 13:54:29` CMP waiting for beta4p0 EVAL done before pausing queue
- `06-21 13:54:29` CMP beta4p0 eval done; STOPPING master queue (1422252) before joint10k
- `06-21 13:54:42` CMP GPU0=0MiB ; starting comparison
- `06-21 13:54:42` CMP answerseg ckpt=Tuned/grpo_2020_answerseg/202606210543/checkpoint_0.pth
[06-21 13:56:05] CMP2 wait for evals (beta4p0 trea/tsqa + answerseg tecval) by PID
- `06-21 14:27:43` RSM ===== RESUME START =====
- `06-21 14:28:14` RSM GPU0=0MiB
- `06-21 14:28:14` RSM GRPO grpo_2020_joint10k START
- `06-21 17:11:36` RSM GRPO grpo_2020_joint10k done; eval
- `06-21 17:54:30` RSM GRPO grpo_2020_joint10k EVAL done
- `06-21 17:54:30` RSM SFT sft_2020_continued5k START
- `06-21 17:59:32` RSM SFT sft_2020_continued5k done; merge -> Tuned/Qwen2-Audio_sft_2020_continued5k
- `06-21 18:00:09` RSM SFT sft_2020_continued5k MERGED
- `06-21 18:44:22` RSM continued5k EVAL done
- `06-21 18:44:22` RSM SFT sft_2020_seqA_tag START
- `06-21 19:04:36` RSM SFT sft_2020_seqA_tag done; merge -> Tuned/Qwen2-Audio_sft_2020_seqA_tag
- `06-21 19:05:11` RSM SFT sft_2020_seqA_tag MERGED
- `06-21 19:05:11` RSM seqB ckpt=Tuned/sft_2020_seqA_tag/202606211844/checkpoint_0.pth
- `06-21 19:05:11` RSM SFT sft_2020_seqB_tar START
- `06-21 19:26:00` RSM SFT sft_2020_seqB_tar done; merge -> Tuned/Qwen2-Audio_sft_2020_seqB_tar
- `06-21 19:26:36` RSM SFT sft_2020_seqB_tar MERGED
[06-21 19:45:10] ORCH waiting for sequential EVAL done
- `06-21 20:46:57` RSM sequential EVAL done
- `06-21 20:46:57` RSM SFT sft_2020_nothink START
[06-21 20:47:11] ORCH sequential done; pausing queue for recount
[06-21 20:48:19] ORCH 72B up; running recount
[06-21 20:48:33] ORCH recount DONE -> Eval/recount_distinct_2020.log
[06-21 20:48:33] ORCH tail (no-think/free-CoT/WAVE3) relaunched
- `06-21 20:48:34` TAIL ===== TAIL START (no-think + free-CoT + judges) =====
- `06-21 20:48:44` TAIL GRPO grpo_2020_nojaccard START
[06-21 21:37:44] TSQARECHK waiting for a free GPU
- `06-21 22:13:31` TAIL GRPO grpo_2020_nojaccard done; eval
[06-21 22:42:56] SEQAEVAL waiting for tail queue (TAIL ALL DONE) then free GPU
[06-21 22:42:56] SEQAEVAL running TAG-only eval (CM/UnAV/TREA/TSQA, ckpt=null)
- `06-21 22:57:54` TAIL GRPO grpo_2020_nojaccard EVAL done
- `06-21 22:57:54` TAIL SFT sft_2020_nothink START
[06-21 23:23:43] SEQAEVAL TAG-only eval DONE -> Eval/sft_2020_seqA_tag
- `06-21 23:42:59` TAIL SFT sft_2020_nothink done; merge
- `06-21 23:43:37` TAIL SFT sft_2020_nothink MERGED
- `06-21 23:43:37` TAIL GRPO grpo_2020_nothink START
- `06-22 00:40:53` TAIL GRPO grpo_2020_nothink done; eval
[06-22 00:46:25] GRASEQA ALL DONE
- `06-22 00:54:04` TAIL GRPO grpo_2020_nothink EVAL done
- `06-22 00:54:04` TAIL SFT sft_2020_freecot START
- `06-22 01:35:12` TAIL SFT sft_2020_freecot done; merge
- `06-22 01:35:52` TAIL SFT sft_2020_freecot MERGED
- `06-22 01:35:52` TAIL GRPO grpo_2020_freecot START
- `06-22 03:26:33` TAIL GRPO grpo_2020_freecot done; eval
[06-22 03:44:59] DAQA ALL DONE
- `06-22 04:17:28` TAIL GRPO grpo_2020_freecot EVAL done
- `06-22 04:17:28` TAIL TAIL training done; WAVE3 judges
- `06-22 04:21:13` TAIL ===== TAIL ALL DONE =====
[06-24 13:12:14] DAQAMCQ2 DONE
[06-24 17:48:54] SCALE-DAQA DONE
[06-25 04:36:38] TARONLY DONE
[06-25 04:58:17] DAQA2AXIS DONE
[06-25 07:55:21] BETADAQA DONE
[06-30 15:39:36] REJUDGE-V2 DONE
[06-30 21:06:02] DAQA-GROUNDING DONE
[07-01 01:14:00] OTHER-TSQA DONE
