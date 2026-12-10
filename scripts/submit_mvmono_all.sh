#!/bin/bash
# =============================================================================
# 同时训练 mvmono 的三个分支: 各投一个独立的单卡 A100 作业 (scripts/train_mvmono_umhpc.sh, 64G 内存)。
#
#   cd <仓库根目录> && mkdir -p logs && bash scripts/submit_mvmono_all.sh
#   TAG=_seed1 SEED=1 bash scripts/submit_mvmono_all.sh        # 另一组种子, run 名带后缀
#   EPOCHS=1 TAG=_E1 bash scripts/submit_mvmono_all.sh         # 先各跑 1 个 epoch 看速度/显存
#   BRANCHES="lape_s2" bash scripts/submit_mvmono_all.sh       # 只投其中一部分
#
# 三个作业的超参数、种子、数据顺序完全相同, 只差 --mv-mono lape / gru / lape_s2。记录分开保存:
#   log/experiments/MVM_LAPE_DTU_E10${TAG}/      logs/mvm_lape<TAG>_<jobid>.out|.err
#   log/experiments/MVM_GRU_DTU_E10${TAG}/       logs/mvm_gru<TAG>_<jobid>.out|.err
#   log/experiments/MVM_LAPE_S2_DTU_E10${TAG}/   logs/mvm_lape_s2<TAG>_<jobid>.out|.err
# 超时续投时各自沿用自己的 BRANCH / RUN_NAME / 作业名, 互不影响。
# 其余环境变量 (PER_GPU_BATCH, LR, EPOCHS, STEPS, MV_GRU_ITERS, REFINE, VAL_INTERVAL, ...) 原样传给每个作业。
# =============================================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p logs
TAG=${TAG:-}
BRANCHES=${BRANCHES:-"lape gru lape_s2"}
for br in $BRANCHES; do
    uc=$(echo "$br" | tr '[:lower:]' '[:upper:]')
    run=${RUN_PREFIX:-MVM}_${uc}_DTU_E${EPOCHS:-10}${TAG}
    jid=$(BRANCH=$br RUN_NAME=$run sbatch --parsable --job-name="mvm_${br}${TAG}" \
          --export=ALL,BRANCH=$br,RUN_NAME=$run scripts/train_mvmono_umhpc.sh)
    echo "branch=$br  run=$run  job=$jid  -> log/experiments/$run , logs/mvm_${br}${TAG}_${jid}.out"
done
