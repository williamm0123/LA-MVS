#!/bin/bash
# =============================================================================
# 同时训练 mvmono 的三个分支 (默认 deepsets 聚合单目体积): 各投一个独立的单卡 A100 作业 (scripts/train_mvmono_umhpc.sh, 64G 内存)。
#
#   cd <仓库根目录> && mkdir -p logs && bash scripts/submit_mvmono_all.sh
#   TAG=_seed1 SEED=1 bash scripts/submit_mvmono_all.sh        # 另一组种子, run 名带后缀
#   EPOCHS=1 TAG=_E1 bash scripts/submit_mvmono_all.sh         # 先各跑 1 个 epoch 看速度/显存
#   BRANCHES="lape_s2" bash scripts/submit_mvmono_all.sh       # 只投其中一部分
#
#   MV_AGG=concat bash scripts/submit_mvmono_all.sh            # 旧的固定槽位拼接 (run 名 MVM_*, 与 12-10 同名)
#   DW=on bash scripts/submit_mvmono_all.sh                    # + stage-1 MVS 假设降权 (run 名 MVMDSDW_*)
#   DW=on DW_LOGIT=off bash scripts/submit_mvmono_all.sh       # 降权只作输入通道, 不加 logit 修正 (配 TAG 区分)
#
# 单目体积进 stage-1 UNet 的方式 MV_AGG 默认 deepsets (逐视角共享 3D conv + masked mean/max 池化,
# 见 scripts/train_mvmono_umhpc.sh 第 2 点), run 名前缀 MVMDS, 不会和 12-10 的 MVM_* 作业撞名。
# 三个作业的超参数、种子、数据顺序完全相同, 只差 --mv-mono lape / gru / lape_s2。记录分开保存:
#   log/experiments/MVMDS_LAPE_DTU_E10${TAG}/      logs/mvmds_lape<TAG>_<jobid>.out|.err
#   log/experiments/MVMDS_GRU_DTU_E10${TAG}/       logs/mvmds_gru<TAG>_<jobid>.out|.err
#   log/experiments/MVMDS_LAPE_S2_DTU_E10${TAG}/   logs/mvmds_lape_s2<TAG>_<jobid>.out|.err
# 超时续投时各自沿用自己的 BRANCH / RUN_NAME / 作业名, 互不影响。
# 其余环境变量 (PER_GPU_BATCH, LR, EPOCHS, STEPS, MV_GRU_ITERS, REFINE, VAL_INTERVAL, ...) 原样传给每个作业。
# =============================================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p logs
TAG=${TAG:-}
BRANCHES=${BRANCHES:-"lape gru lape_s2"}
MV_AGG=${MV_AGG:-deepsets}
DW=${DW:-off}                            # on: mvmono.dw (见 scripts/train_mvmono_umhpc.sh 第 2b 点)
DW_LOGIT=${DW_LOGIT:-on}
for v in DW DW_LOGIT; do
    [[ "${!v}" == "on" || "${!v}" == "off" ]] || { echo "$v 必须是 on / off (现在是 '${!v}')" >&2; exit 2; }
done
case "$MV_AGG" in
    deepsets) DEF_PREFIX=MVMDS ;;
    concat)   DEF_PREFIX=MVM ;;
    *) echo "MV_AGG 必须是 deepsets / concat (现在是 '${MV_AGG}')" >&2; exit 2 ;;
esac
[[ "$DW" == "on" ]] && DEF_PREFIX=${DEF_PREFIX}DW
PREFIX=${RUN_PREFIX:-$DEF_PREFIX}
JOB_PREFIX=$(echo "$PREFIX" | tr '[:upper:]' '[:lower:]')
for br in $BRANCHES; do
    uc=$(echo "$br" | tr '[:lower:]' '[:upper:]')
    run=${PREFIX}_${uc}_DTU_E${EPOCHS:-10}${TAG}
    job="${JOB_PREFIX}_${br}${TAG}"
    jid=$(BRANCH=$br RUN_NAME=$run MV_AGG=$MV_AGG DW=$DW DW_LOGIT=$DW_LOGIT sbatch --parsable --job-name="$job" \
          --export=ALL,BRANCH=$br,RUN_NAME=$run,MV_AGG=$MV_AGG,DW=$DW,DW_LOGIT=$DW_LOGIT scripts/train_mvmono_umhpc.sh)
    echo "branch=$br  agg=$MV_AGG  dw=$DW/$DW_LOGIT  run=$run  job=$jid  -> log/experiments/$run , logs/${job}_${jid}.out"
done
