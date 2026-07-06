#!/bin/bash
# Other-model TSQA on GPU 6,7 (2-slot). GPU6: qwen3omni, qwen3omni+TRACE, salmonn ; GPU7: qwen25omni, desta25
source /opt/conda/etc/profile.d/conda.sh; conda activate qwen2audio-grpo
cd /home1/irteam/Qwen2Audio-GRPO
LG=logs/other_tsqa.log
lg(){ echo "[$(date '+%m-%d %T')] $*" >> "$LG"; }
Q3T="Tuned/grpo_qwen3omni_paper_final_rat_v4_mgalaT_joint_300s/202606111047/checkpoint_0.pth"

lg "===== START other-model TSQA ====="
# GPU6 queue
( CUDA_VISIBLE_DEVICES=6 python eval_qwen3omni_all.py --benchmarks tsqa > logs/tsqa_qwen3omni.log 2>&1; lg "qwen3omni done"
  CUDA_VISIBLE_DEVICES=6 python eval_qwen3omni_sft_all.py --ckpt "$Q3T" --benchmarks tsqa > logs/tsqa_qwen3omni_trace.log 2>&1; lg "qwen3omni+TRACE done"
  CUDA_VISIBLE_DEVICES=6 python eval_salmonn_trea.py --tsqa > logs/tsqa_salmonn.log 2>&1; lg "salmonn done" ) &
# GPU7 queue
( CUDA_VISIBLE_DEVICES=7 python eval_qwen25omni_trea.py --tsqa > logs/tsqa_qwen25omni.log 2>&1; lg "qwen25omni done"
  CUDA_VISIBLE_DEVICES=7 python eval_desta25_trea.py --tsqa > logs/tsqa_desta25.log 2>&1; lg "desta25 done" ) &
wait
lg "===== other-model TSQA ALL DONE ====="
echo "[$(date '+%m-%d %T')] OTHER-TSQA DONE" >> STATUS_2020.md
