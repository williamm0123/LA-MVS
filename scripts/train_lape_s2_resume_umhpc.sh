#!/bin/bash
# =============================================================================
# 续训 mvmono lape_s2 (MVMDS_LAPE_S2_DTU_E10): 从这个 run 的 checkpoint 接着跑完原定的 10 个 epoch。
# 这是投递器 (在登录节点直接 bash, 不要 sbatch): 检查 checkpoint 后以 FRESH=0 投 scripts/train_mvmono_umhpc.sh,
# 超时续投仍由那个脚本负责 (CHAIN 从 0 重新计数)。
#
#   cd <仓库根目录> && git pull && mkdir -p logs
#   bash scripts/train_lape_s2_resume_umhpc.sh
#   RESUME_FROM=log/experiments/MVMDS_LAPE_S2_DTU_E10/model/best.pth bash scripts/train_lape_s2_resume_umhpc.sh
#   RUN_NAME=XXX bash scripts/train_lape_s2_resume_umhpc.sh          # run 目录名不同时
#
# 为什么是 "跑完原定 10 epoch" 而不是 "再加 5 epoch": 原 run 的 cosine 学习率按 10 epoch = 135,480 步退火,
#   中断时在 step 76k-86k (epoch 5-6), lr 还在半山腰。续训沿用同一 run、同一优化器状态和同一退火曲线,
#   剩下约 4-4.4 个 epoch (≈5 万-6 万步, A100 实测 3.0 s/步 -> 约 41-50 小时, 一次 3 天作业内跑完)。
#   若改 EPOCHS, 退火 horizon 跟着变, 恢复那一步 lr 会跳变; 真要加长请用新 RUN_NAME + --init-from 另起。
#
# checkpoint: 默认用 log/experiments/$RUN_NAME/model/latest.pth (train_moa --resume auto 读它)。
#   没有 latest.pth 时必须给 RESUME_FROM, 脚本会把它复制成 latest.pth 再投; 已有 latest.pth 而又给了
#   RESUME_FROM 时, 原 latest.pth 先备份成 latest.pth.bak_<时间>。
#   best.pth 只存权重 (optimizer=None): 用它续训时 step / lr 曲线照旧, AdamW 状态重新开始, 前
#   RESUME_REWARM 步 (默认 1000) 把 lr 从 0 线性升回原曲线, 免得冷启动的 Adam 在 ~1.2e-4 上猛走一步。
#   第一次存出的 latest.pth 起就带优化器, 之后超时续投是普通续训, 不会再预热。
#   (train_mvmono_umhpc.sh 在 FRESH=0 但找不到 latest.pth 时会静默从 step 0 开始, 所以这里先检查。)
#
# 结构检查: train_moa 续训时比对 checkpoint 的结构快照; 本地已核对 dev 当前代码与 step 76000 的快照一致。
# 输出: 同一个 log/experiments/$RUN_NAME/ (tensorboard 曲线接续), logs/mvmds_lape_s2_<jobid>.out
# =============================================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p logs

RUN_NAME=${RUN_NAME:-MVMDS_LAPE_S2_DTU_E10}
RESUME_FROM=${RESUME_FROM:-}
EPOCHS=${EPOCHS:-10}                     # 必须与原 run 相同 (10), 否则退火曲线改变
RESUME_REWARM=${RESUME_REWARM:-1000}     # 只在 checkpoint 不带优化器时生效
JOB_NAME=${JOB_NAME:-mvmds_lape_s2}
MODEL_DIR="log/experiments/$RUN_NAME/model"
LATEST="$MODEL_DIR/latest.pth"

if [[ -n "$RESUME_FROM" ]]; then
    [[ -f "$RESUME_FROM" ]] || { echo "RESUME_FROM 不存在: $RESUME_FROM" >&2; exit 2; }
    mkdir -p "$MODEL_DIR"
    if [[ -f "$LATEST" && "$(realpath "$RESUME_FROM")" != "$(realpath "$LATEST")" ]]; then
        BAK="$LATEST.bak_$(date -u +%Y%m%d_%H%M%S)"
        cp -p "$LATEST" "$BAK"
        echo "=== 原 latest.pth 已备份 -> $BAK ==="
    fi
    [[ "$(realpath "$RESUME_FROM")" == "$(realpath -m "$LATEST")" ]] || cp -p "$RESUME_FROM" "$LATEST"
fi
[[ -f "$LATEST" ]] || { echo "找不到 $LATEST; 用 RESUME_FROM=<带优化器状态的 .pth> 指定" >&2; exit 2; }

set +u
source ~/.bashrc
conda activate uprmvs
set -u
# 打印 checkpoint 位置, 并确认它是 lape_s2、带优化器、还没跑完
PYTHONNOUSERSITE=1 python - "$LATEST" "$EPOCHS" "$RESUME_REWARM" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
br = (ck.get("arch") or {}).get("mvmono", {}).get("branch")
step, spe, ms = int(ck["step"]), int(ck["steps_per_epoch"]), int(ck["max_steps"])
if br != "lape_s2":
    sys.exit(f"{sys.argv[1]} 的 mvmono.branch = {br!r}, 不是 lape_s2")
if ck.get("optimizer") is None:
    if int(sys.argv[3]) <= 0:
        sys.exit(f"{sys.argv[1]} 没有优化器状态; 设 RESUME_REWARM>0 以新 AdamW 续训")
    print(f"=== {sys.argv[1]} 只含权重: 新 AdamW, 前 {sys.argv[3]} 步 lr 重新预热 ===")
target = int(sys.argv[2]) * spe
if target != ms:
    print(f"!! 警告: checkpoint 的 max_steps={ms}, 而 EPOCHS={sys.argv[2]} -> {target}; 退火曲线会改变")
if step >= target:
    sys.exit(f"step {step} >= {target}: 已经训完, 无需续训")
print(f"=== 续训 {sys.argv[1]}: step {step} (epoch {step / spe:.2f}) -> {target}, "
      f"剩 {target - step} 步 ≈ {(target - step) / spe:.2f} epoch; "
      f"best {ck.get('best_metric_name')}={ck.get('best_metric'):.4f} ===")
PY

jid=$(sbatch --parsable --job-name="$JOB_NAME" \
      --export=ALL,FRESH=0,CHAIN=0,BRANCH=lape_s2,RUN_NAME=$RUN_NAME,EPOCHS=$EPOCHS,RESUME_REWARM=$RESUME_REWARM \
      scripts/train_mvmono_umhpc.sh)
echo "已投递 job=$jid  run=$RUN_NAME  -> logs/${JOB_NAME}_${jid}.out"
echo "训完: CKPT=$MODEL_DIR/latest.pth RUN_NAME=$RUN_NAME sbatch scripts/test_lape_dtu_umhpc.sh"
