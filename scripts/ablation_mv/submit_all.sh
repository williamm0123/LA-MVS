#!/bin/bash
# =============================================================================
# 一次性投出 lape_s2 消融 (每个预设一个 sbatch 作业, 各占一张 A100-80GB), 训完各自自动投 DTU 测试。
# 在登录节点直接 bash (不要 sbatch)。实验表与指标: scripts/ablation_mv/README.md
#
#   DRY=1 bash scripts/ablation_mv/submit_all.sh               # 只打印命令 (先看)
#   bash scripts/ablation_mv/submit_all.sh                     # tier 1 (默认, 6 个作业)
#   TIERS="1 2" bash scripts/ablation_mv/submit_all.sh         # + CONCAT / NOVIS
#   EXPS="NOSRC NOS2" bash scripts/ablation_mv/submit_all.sh   # 只投指定的
#   SKIP="A0 NOMV" bash scripts/ablation_mv/submit_all.sh      # 已有等价 run 时跳过 (见 README 第 3 节)
#   SEEDS=1 bash scripts/ablation_mv/submit_all.sh             # 另投 FULL 的种子 #2 #3 (估计噪声)
#
# FULL 的种子 #1 就是 MVMDS_LAPE_S2_DTU_E10 (scripts/train_lape_s2_resume_umhpc.sh 续训到 E10), 不在这里投。
# =============================================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p logs

TIERS=${TIERS:-"1"}
SEEDS=${SEEDS:-0}
SKIP=${SKIP:-}
DRY=${DRY:-0}
if [[ -z "${EXPS:-}" ]]; then
    EXPS=$(python3 -c 'import sys, ablation_mv as a; t = {int(x) for x in sys.argv[1].split()}
print(" ".join(k for k, v in a.EXPERIMENTS.items() if v[0] in t and k != "FULL"))' "$TIERS")
fi

submit() {   # $1 = EXP, $2 = seed number
    local suffix=""
    [[ "$2" != "1" ]] && suffix="_S$2"
    local cmd=(sbatch -J "ablmv_$1$suffix" --export=ALL,EXP=$1,SEED=$2 scripts/ablation_mv/train_umhpc.sh)
    echo "${cmd[*]}"
    [[ "$DRY" == "1" ]] || "${cmd[@]}"
}

for e in $EXPS; do
    if [[ " $SKIP " == *" $e "* ]]; then
        echo "跳过 $e (SKIP)"
        continue
    fi
    submit "$e" 1
done
if [[ "$SEEDS" == "1" ]]; then
    for s in 2 3; do
        submit FULL "$s"
    done
fi
echo "=== 查看: squeue -u \$USER ;  汇总: python3 scripts/ablation/collect.py --suite mv ==="
