#!/bin/bash
# =============================================================================
# lape_s2 双卡 A100 从头训练 DTU, run 名 LAPE_S2_2GPU。
# 这是投递器, 在登录节点直接 bash; 训练本体是 scripts/train_mvmono_umhpc.sh (网络和损失与单卡 lape_s2 相同)。
#
#   cd /scr/user/qinglong/projects/lapemvs && git checkout dev && git pull
#   bash scripts/train_lape_s2_2gpu_umhpc.sh
#
#   DRY_RUN=1 bash scripts/train_lape_s2_2gpu_umhpc.sh      # 只检查并打印 sbatch 命令, 不投
#   EPOCHS=8  bash scripts/train_lape_s2_2gpu_umhpc.sh      # 换 epoch 数; run 名变成 LAPE_S2_2GPU_E8, 互不影响
#
# 与单卡 run (MVMDS_LAPE_S2_DTU_E10) 的区别:
#   全局 batch 2 -> 4 (每卡仍是 2), 每 epoch 13,548 -> 6,774 步, lr 3e-4 -> 4.243e-4 (sqrt 缩放, 与 10 月双卡 LAPE 相同);
#   warmup 1000 步, cosine 在最后一步退火到底; 每个 epoch 末另存 epoch_XX.pth。
#
# 为什么是 10 epoch (67,740 步):
#   单卡 lape_s2 实测 2.79 s/步, 双卡同步按多 5-15% 估, 加上验证 -> 每 epoch 约 5.8-6.3 小时;
#   10 epoch 约 58-63 小时, 比 72 小时时限少 9 小时以上; 12 epoch 约 69-75 小时, 很可能超时。
#   双卡的同步开销是估的, 以日志里的 eta 为准。
# 万一超时: 提前 15 分钟存档并自动续投 (仍是双卡)。中断后重跑同一条命令: 已有 latest.pth 就续训, 没有才从头开始。
#
# 输出: log/experiments/LAPE_S2_2GPU/{model/{latest,best,epoch_XX}.pth, tensorboard, config.json}
#       logs/lape_s2_2gpu_<jobid>.out|.err
# =============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$ROOT/train_moa.py" ]] || { echo "找不到仓库根目录 (在登录节点用 bash 运行, 不要 sbatch)" >&2; exit 2; }
cd "$ROOT"
mkdir -p logs

EPOCHS=${EPOCHS:-10}
RUN_NAME=LAPE_S2_2GPU                     # 写死, 免得 shell 里残留的 RUN_NAME 写进别的 run
JOB_NAME=lape_s2_2gpu
if [[ "$EPOCHS" != "10" ]]; then
    RUN_NAME=${RUN_NAME}_E$EPOCHS
    JOB_NAME=${JOB_NAME}_e$EPOCHS
fi
LATEST="log/experiments/$RUN_NAME/model/latest.pth"

# 两个作业同时写同一个 run 目录会互相覆盖 checkpoint
QUEUED=$(squeue -h -u "$(id -un)" -n "$JOB_NAME" -o "%i %T" 2>/dev/null || true)
[[ -z "$QUEUED" ]] || { echo "队列里已有同名作业 $JOB_NAME, 不重复投: $QUEUED" >&2; exit 2; }

if [[ -f "$LATEST" ]]; then
    FRESH=0
    echo "续训: $(ls -la "$LATEST")"
else
    FRESH=1
    echo "从头训练: $RUN_NAME, $EPOCHS epoch"
fi

# 影响训练结果的量全部写明, 不用 shell 里残留的值; 逗号会被 --export 切开, 所以带逗号的 WARP_CHANNELS 直接清掉, 用默认值
unset WARP_CHANNELS MV_GRU_ITERS LR LR_REF LR_REF_BATCH WARMUP_STEPS SEED DA3_RES DETERMINISTIC VAL_INTERVAL CKPT_INTERVAL RESUME_REWARM
CMD=(sbatch --parsable --job-name="$JOB_NAME" --gres=gpu:2 --cpus-per-task=32 --mem=96G --time=3-00:00:00
     --export="ALL,FRESH=$FRESH,CHAIN=0,BRANCH=lape_s2,RUN_NAME=$RUN_NAME,NPROC=2,PER_GPU_BATCH=2,EPOCHS=$EPOCHS,STEPS=0,NUM_VIEWS=5,MV_NUM_SRC=2,MV_AGG=deepsets,DW=off,DW_LOGIT=on,REFINE=on,KEEP_EPOCH_CKPTS=1"
     scripts/train_mvmono_umhpc.sh)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN: ${CMD[*]}"
    exit 0
fi
if ! jid=$("${CMD[@]}" 2>&1); then
    echo "sbatch 失败: $jid" >&2
    exit 1
fi
jid=${jid##*$'\n'}                         # sbatch 若先打印警告, 只取最后一行的作业号
echo "已投递 job=$jid  run=$RUN_NAME  -> logs/${JOB_NAME}_${jid}.out"
echo "看速度和剩余时间: grep -E 'max_steps|eta=' logs/${JOB_NAME}_${jid}.out | tail -3"
