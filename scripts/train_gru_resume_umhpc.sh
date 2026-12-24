#!/bin/bash
# =============================================================================
# 续训 mvmono ConvGRU 分支 (MVMDS_GRU_DTU_E10): 从 step ~43k (epoch 3.2) 接着跑完原定的 10 个 epoch。
# 投递器, 在登录节点直接 bash; 检查 / 备份 / 投递都由 scripts/train_lape_s2_resume_umhpc.sh 完成 (说明见那里),
# 这里只换分支、run 名和作业名。和 lape_s2 的续训各占一张卡, run 目录 / 日志 / 作业名都分开, 可以同时跑。
#
#   cd /scr/user/qinglong/projects/lapemvs && git checkout dev && git pull
#   bash scripts/train_gru_resume_umhpc.sh
#   DRY_RUN=1 bash scripts/train_gru_resume_umhpc.sh                 # 只检查, 不投
#   RUN_NAME=XXX bash scripts/train_gru_resume_umhpc.sh              # run 目录名不同时
#   RESUME_FROM=log/experiments/MVMDS_GRU_DTU_E10/model/best.pth bash scripts/train_gru_resume_umhpc.sh
#                                                                    # 只在 latest.pth 丢失 / 损坏时用 (从 step 40000 续)
#
# 原 run 停在 step 43,440, 只跑了 27.2 h, 不是 3 天时限 (tensorboard 里 loss 正常, 看不出原因):
#   续训前先看一眼 tail logs/mvmds_gru_*.err, 若是报错退出 (不是手动取消) 要先解决, 否则会再断一次。
# latest.pth 每 1000 步存一次, 所以大概率从 step 43,000 接着跑; 剩约 92,500 步, 实测 2.25 s/步 -> 约 58 小时, 一个 3 天作业内跑完。
# best.pth (step 40000, DTU 0.2906 用的权重) 会先备份成 best_before_resume.pth。
#
# 输出: 同一个 log/experiments/MVMDS_GRU_DTU_E10/, logs/mvmds_gru_<jobid>.out|.err
# =============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$ROOT/train_moa.py" ]] || ROOT=${SLURM_SUBMIT_DIR:-$ROOT}
export RESUME_BRANCH=gru
export RUN_NAME=${RUN_NAME:-MVMDS_GRU_DTU_E10}
export JOB_NAME=${JOB_NAME:-mvmds_gru}
export EXPECT_STEP=${EXPECT_STEP:-~43k}
exec bash "$ROOT/scripts/train_lape_s2_resume_umhpc.sh"
