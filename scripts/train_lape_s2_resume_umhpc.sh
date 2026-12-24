#!/bin/bash
# =============================================================================
# 续训 mvmono lape_s2 (MVMDS_LAPE_S2_DTU_E10): 从 step ~86k (epoch 6.35) 接着跑完原定的 10 个 epoch。
# 这是投递器, 在登录节点直接 bash (误用 sbatch 也能投出去): 检查 checkpoint 后以 FRESH=0 投 scripts/train_mvmono_umhpc.sh。
#
#   cd /scr/user/qinglong/projects/lapemvs && git checkout dev && git pull
#   bash scripts/train_lape_s2_resume_umhpc.sh
#
#   DRY_RUN=1 bash scripts/train_lape_s2_resume_umhpc.sh             # 只检查并打印 sbatch 命令, 不投
#   RUN_NAME=XXX bash scripts/train_lape_s2_resume_umhpc.sh          # run 目录名不同时
#   RESUME_FROM=log/experiments/MVMDS_LAPE_S2_DTU_E10/model/best.pth bash scripts/train_lape_s2_resume_umhpc.sh
#                                                                    # 只在 latest.pth 丢失 / 损坏时用
# ConvGRU 分支的续训: bash scripts/train_gru_resume_umhpc.sh (设好 RESUME_BRANCH / RUN_NAME / JOB_NAME 后调用本脚本)。
#
# 原 run 为什么停在 6 个 epoch: 跑满 3 天时限 (71.7 h) 后正常存了 latest.pth, 但自动续投把
#   WARP_CHANNELS=128,128,128,128 写进 sbatch --export, 被逗号切成 128, 续投作业启动即退出 (可核对第二个作业的 .err: "--warp-channels 需要四个值")。
#   train_mvmono_umhpc.sh 已改 (12-24), 所以续训前要先 git pull。
#
# 还要多久: 10 epoch = 135,480 步, 剩约 49,500 步; 原 run 实测 3.0 s/步 -> 约 41 小时, 一个 3 天作业内跑完。
# 学习率: 沿用同一 run 的优化器状态和同一条 cosine 曲线 (按 10 epoch 退火到底), 所以 EPOCHS 必须是 10;
#   改 EPOCHS 会让恢复那一步的 lr 跳变。
#
# checkpoint: 默认读 log/experiments/$RUN_NAME/model/latest.pth (带优化器, 普通续训)。
#   best.pth (step 76000) 是论文 DTU 0.2874 用的权重, 续训中 val 变好会覆盖它, 所以先备份成 best_before_resume.pth。
#   RESUME_FROM=<.pth> 会被复制成 latest.pth, 原 latest.pth 先备份成 latest.pth.bak_<时间>。
#   best.pth 不带优化器: 用它续训时 step / lr 曲线照旧, AdamW 重新开始, 前 RESUME_REWARM 步 lr 从 0 线性升回原曲线。
#
# 输出: 同一个 log/experiments/$RUN_NAME/ (tensorboard 曲线接续), logs/mvmds_lape_s2_<jobid>.out|.err
# =============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$ROOT/train_moa.py" ]] || ROOT=${SLURM_SUBMIT_DIR:-$ROOT}     # 被 sbatch 时脚本在 slurm 的 spool 目录里
[[ -f "$ROOT/train_moa.py" ]] || { echo "找不到仓库根目录 (没有 train_moa.py): $ROOT" >&2; exit 2; }
cd "$ROOT"
mkdir -p logs

BRANCH=${RESUME_BRANCH:-lape_s2}         # 不直接读 BRANCH, 免得 shell 里残留的 BRANCH 配错 run
RUN_NAME=${RUN_NAME:-MVMDS_LAPE_S2_DTU_E10}
RESUME_FROM=${RESUME_FROM:-}
EPOCHS=${EPOCHS:-10}                     # 必须与原 run 相同 (10), 否则退火曲线改变
RESUME_REWARM=${RESUME_REWARM:-1000}     # 只在 checkpoint 不带优化器时生效
JOB_NAME=${JOB_NAME:-mvmds_lape_s2}
EXPECT_STEP=${EXPECT_STEP:-~86k}         # 只用于最后的提示
DRY_RUN=${DRY_RUN:-0}
MODEL_DIR="log/experiments/$RUN_NAME/model"
LATEST="$MODEL_DIR/latest.pth"

# 两个作业同时写同一个 run 目录会互相覆盖 checkpoint
QUEUED=$(squeue -h -u "$(id -un)" -n "$JOB_NAME" -o "%i %T" 2>/dev/null || true)
if [[ -n "$QUEUED" && "${FORCE:-0}" != "1" ]]; then
    echo "队列里已有同名作业 $JOB_NAME, 不重复投: $QUEUED  (确认不是同一个 run 后可加 FORCE=1)" >&2
    exit 2
fi

SRC=${RESUME_FROM:-$LATEST}
if [[ ! -f "$SRC" ]]; then
    echo "找不到 $SRC; $MODEL_DIR 里有:" >&2
    ls -la "$MODEL_DIR" >&2 || true
    echo "没有 latest.pth 时可用 RESUME_FROM=$MODEL_DIR/best.pth (从 best 那一步续, 优化器重新预热)" >&2
    exit 2
fi
echo "续训起点: $(ls -la "$SRC")"

CMD=(sbatch --parsable --job-name="$JOB_NAME"
     --export="ALL,FRESH=0,CHAIN=0,BRANCH=$BRANCH,RUN_NAME=$RUN_NAME,EPOCHS=$EPOCHS,RESUME_REWARM=$RESUME_REWARM"
     scripts/train_mvmono_umhpc.sh)
if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN: ${CMD[*]}"
    exit 0
fi

if [[ -n "$RESUME_FROM" && "$(realpath "$RESUME_FROM")" != "$(realpath -m "$LATEST")" ]]; then
    mkdir -p "$MODEL_DIR"
    if [[ -f "$LATEST" ]]; then
        BAK="$LATEST.bak_$(date -u +%Y%m%d_%H%M%S)"
        cp -p "$LATEST" "$BAK"
        echo "原 latest.pth 已备份 -> $BAK"
    fi
    cp -p "$RESUME_FROM" "$LATEST"
fi
KEEP="$MODEL_DIR/best_before_resume.pth"
if [[ -f "$MODEL_DIR/best.pth" && ! -f "$KEEP" ]]; then
    cp -p "$MODEL_DIR/best.pth" "$KEEP"
    echo "best.pth 已备份 -> $KEEP"
fi

# 登录节点只调 sbatch, 不激活 conda / 不 import torch。结构比对、优化器状态、是否已训完都由计算节点上的 train_moa 检查,
# 作业开头会打印 "[resume] ... at step N"。
if ! jid=$("${CMD[@]}" 2>&1); then
    echo "sbatch 失败: $jid" >&2
    exit 1
fi
echo "已投递 job=$jid  branch=$BRANCH  run=$RUN_NAME  -> logs/${JOB_NAME}_${jid}.out"
echo "确认接上了: grep -E '\[resume\]|max_steps' logs/${JOB_NAME}_${jid}.out     # 应为 step $EXPECT_STEP, max_steps=135480"
echo "训完测试:   CKPT=$MODEL_DIR/latest.pth RUN_NAME=$RUN_NAME TAG=${RUN_NAME}_final sbatch scripts/test_lape_dtu_umhpc.sh"
