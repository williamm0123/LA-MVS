#!/bin/bash -l
#SBATCH --job-name=mvmds_lape_s2_mix
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --qos=long
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# mvmono lape_s2 在 BlendedMVS + DTU 均衡混合数据上微调 (MVSFormer++ --balanced_training 配方),
# 单卡 A100-80GB, sbatch 提交。前提: DTU 续训 (scripts/train_lape_s2_resume_umhpc.sh) 已跑完。
#
#   cd <仓库根目录> && git pull && mkdir -p logs
#   sbatch scripts/train_lape_s2_mix_umhpc.sh                       # 默认从 MVMDS_LAPE_S2_DTU_E10/model/latest.pth 起
#   INIT_CKPT=log/experiments/XXX/model/best.pth RUN_NAME=XXX_MIX sbatch scripts/train_lape_s2_mix_umhpc.sh
#   EPOCHS=3 RUN_NAME=MVMDS_LAPE_S2_MIX_E3 sbatch scripts/train_lape_s2_mix_umhpc.sh   # 先看效果
#   bash scripts/train_lape_s2_mix2_umhpc.sh                        # mix2: DTU 训完后的 latest.pth 起, 单独的 run 目录
#   MIX_DTU=off RUN_NAME=MVMDS_LAPE_S2_BLD sbatch scripts/train_lape_s2_mix_umhpc.sh   # 只用 BlendedMVS
#
# 入口 train_blended.py (与 train_moa 同一训练循环):
#   - 结构取自 INIT_CKPT 的快照 (mvmono.branch = lape_s2, deepsets, DA3 在线推理), 严格加载;
#     只取权重: 新优化器 + 新 warmup/cosine。本地已用 MVSMDS_LAPE_S2/best.pth 在 16 GB 卡上跑通
#     320x448 的混合训练若干步 + Blended-val (bs 1 峰值 9.9 GB)。
#   - 数据: 每 epoch 从 DTU (lists/dtu/trainval.txt, 33271) 和 Blended-train (官方 106 场景, 16904)
#     各取 16904 个样本混洗 = 33808 个样本; batch 2 -> 每 epoch 16904 步, 10 epoch 169,040 步。
#     DTU 阶段实测 3.0 s/步, Blended 最大裁剪 576x768 比 DTU 640x896 小, 估计约 2.5-3 s/步
#     -> 10 epoch 约 5-6 天, 靠超时自动续投接力 (MAX_CHAIN 默认 4, 即最多 5 个 3 天作业)。
#   - lr 1e-4 (MVSFormer++ 微调值), warmup 500; 验证只在 Blended-val (误差以假设间隔为单位, 取 MAX_VAL_SAMPLES 个)。
#   - MVSFORMER_SAMPLING=on (默认, 照 MVSFormer++): 源视角从 pair 前 7 (Blended) / 全部 10 (DTU) 随机抽,
#     所以做单目 warp 的 2 个源视角也是随机的, 不一定是 top-2 (DTU 阶段固定 top-2, 测试也是 top-2);
#     MVSFORMER_SAMPLING=off 则两边都按 pair 顺序取 (同时关掉空 GT 裁剪重抽)。
#
# 超时: 提前 15 分钟 USR1 -> 存 latest.pth -> 以 FRESH=0 自动续投。手动续训: FRESH=0 RUN_NAME=... sbatch $0
# 输出: log/experiments/$RUN_NAME/{model/{latest,best}.pth, tensorboard, config.json}
# 训完 T&T: bash scripts/test_tnt_lape_s2_umhpc.sh   (默认就读本 run 的 latest.pth)
# =============================================================================

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
[[ -f "$PROJECT_DIR/train_blended.py" ]] || { echo "PROJECT_DIR=$PROJECT_DIR 不是仓库根目录 (没有 train_blended.py)" >&2; exit 2; }
cd "$PROJECT_DIR"

RUN_NAME=${RUN_NAME:-MVMDS_LAPE_S2_MIX_E10}
INIT_CKPT=${INIT_CKPT:-$PROJECT_DIR/log/experiments/MVMDS_LAPE_S2_DTU_E10/model/latest.pth}
BLENDED_ROOT=${BLENDED_ROOT:-/scr/user/qinglong/dataset/BlendedMVS_lowres}
TRAIN_LIST=${TRAIN_LIST:-$PROJECT_DIR/lists/blended/training_list.txt}
VAL_LIST=${VAL_LIST:-$PROJECT_DIR/lists/blended/validation_list.txt}
MIX_DTU=${MIX_DTU:-on}
MVSFORMER_SAMPLING=${MVSFORMER_SAMPLING:-on}
EPOCHS=${EPOCHS:-10}
STEPS=${STEPS:-0}                        # >0 则按步数跑 (覆盖 EPOCHS)
PER_GPU_BATCH=${PER_GPU_BATCH:-2}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-4}
NUM_VIEWS=${NUM_VIEWS:-5}
NUM_WORKERS=${NUM_WORKERS:-8}
LR=${LR:-1e-4}
WARMUP_STEPS=${WARMUP_STEPS:-500}
VAL_INTERVAL=${VAL_INTERVAL:-2000}
MAX_VAL_SAMPLES=${MAX_VAL_SAMPLES:-600}
CKPT_INTERVAL=${CKPT_INTERVAL:-1000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
SEED=${SEED:-20260526}
DETERMINISTIC=${DETERMINISTIC:-1}
FRESH=${FRESH:-1}
REQUIRE_INIT_DONE=${REQUIRE_INIT_DONE:-0}   # 1 = 新训练的 INIT_CKPT 没训完就退出 (mix2 用)
CHAIN=${CHAIN:-0}
MAX_CHAIN=${MAX_CHAIN:-4}
JOB_NAME=${SLURM_JOB_NAME:-mvmds_lape_s2_mix}

set +u
source ~/.bashrc
conda activate uprmvs
set -u

export UPRMVS_MACHINE=umhpc
export UPRMVS_PROFILE=umhpc
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/models:$PROJECT_DIR/models/Depth-Anything-3/src"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs

[[ -f "$INIT_CKPT" ]] || { echo "INIT_CKPT 不存在: $INIT_CKPT (先跑完 train_lape_s2_resume_umhpc.sh, 或 INIT_CKPT=... 指定)" >&2; exit 2; }
[[ -d "$BLENDED_ROOT" ]] || { echo "BLENDED_ROOT 不存在: $BLENDED_ROOT" >&2; exit 2; }

RUN_DIR="log/experiments/$RUN_NAME"
if [[ "$FRESH" == "1" ]]; then
    if [[ -e "$RUN_DIR" ]]; then
        RECENT=$(find "$RUN_DIR" -type f -mmin -60 -print -quit 2>/dev/null || true)
        if [[ -n "$RECENT" && "${FORCE_ARCHIVE:-0}" != "1" ]]; then
            echo "拒绝归档: $RUN_DIR 最近 60 分钟内仍有写入 ($RECENT); 换 RUN_NAME 或 FORCE_ARCHIVE=1" >&2
            exit 2
        fi
        ARCHIVE="log/experiments/_archive/${RUN_NAME}_$(date -u +%Y%m%d_%H%M%S)"
        mkdir -p "$(dirname "$ARCHIVE")"
        mv "$RUN_DIR" "$ARCHIVE"
        echo "=== 上一轮已归档 (未删除): $RUN_DIR -> $ARCHIVE ==="
    fi
    RESUME=off
else
    RESUME=auto
fi

echo "=================================================================="
echo " lape_s2 BlendedMVS+DTU mix  run=$RUN_NAME  job=${SLURM_JOB_ID:-manual} ($JOB_NAME)  host=$(hostname)"
echo " git=$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)  chain=$CHAIN/$MAX_CHAIN  fresh=$FRESH  resume=$RESUME"
echo " init=$INIT_CKPT"
echo " data=$BLENDED_ROOT  mix_dtu=$MIX_DTU  mvsformer_sampling=$MVSFORMER_SAMPLING  epochs=$EPOCHS steps=$STEPS"
echo " batch=$PER_GPU_BATCH (1 GPU) views=$NUM_VIEWS lr=$LR warmup=$WARMUP_STEPS seed=$SEED"
echo "=================================================================="
nvidia-smi -L || true
[[ "$FRESH" == "1" ]] || REQUIRE_INIT_DONE=0      # 续训读的是本 run 自己的 latest.pth
python - "$INIT_CKPT" "$REQUIRE_INIT_DONE" <<'PY' || exit 1
import sys, torch
from base.config import ProjectPaths
if not torch.cuda.is_available():
    sys.exit("没有可见 GPU —— 这个作业需要 --gres=gpu:1")
prop = torch.cuda.get_device_properties(0)
gib = prop.total_memory / 2**30
print(f"=== GPU 0: {prop.name}  {gib:.0f} GiB ===")
if "A100" not in prop.name or gib < 70:
    sys.exit(f"GPU 0 是 {prop.name} / {gib:.0f} GiB; 本脚本要求 A100 80GB")
w = ProjectPaths().da3_weights_file
if not (w / "model.safetensors").is_file():
    sys.exit(f"DA3 权重不在 {w}")
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
br = (ck.get("arch") or {}).get("mvmono", {}).get("branch")
if br != "lape_s2":
    sys.exit(f"INIT_CKPT 的 mvmono.branch = {br!r}, 不是 lape_s2")
step, ms = int(ck.get("step", 0)), int(ck.get("max_steps", 0))
print(f"=== init: step {step}/{ms}  {ck.get('best_metric_name')}={ck.get('best_metric')} ===")
if sys.argv[2] == "1" and (not ms or step < ms):
    sys.exit(f"INIT_CKPT 没训完 (step {step} < {ms}), 不开始训练; 确认要用它: REQUIRE_INIT_DONE=0")
if ms and step < ms:
    print(f"!! 警告: INIT_CKPT 还没训完 DTU 的 10 epoch (step {step} < {ms}); 续训未完成时请确认这是有意的")
PY

python scripts/blended_lists.py --root "$BLENDED_ROOT" --check-lists "$TRAIN_LIST" "$VAL_LIST" \
    || { echo "列表里的场景在 $BLENDED_ROOT 下不全 (见上面 !! 行)" >&2; exit 2; }

args=(
    --profile umhpc
    --name "$RUN_NAME"
    --init-from "$INIT_CKPT"
    --blended-root "$BLENDED_ROOT"
    --train-list "$TRAIN_LIST"
    --val-list "$VAL_LIST"
    --mix-dtu "$MIX_DTU"
    --mvsformer-sampling "$MVSFORMER_SAMPLING"
    --moa on
    --batch-size "$PER_GPU_BATCH"
    --val-batch-size "$VAL_BATCH_SIZE"
    --num-views "$NUM_VIEWS"
    --num-workers "$NUM_WORKERS"
    --lr "$LR"
    --warmup-steps "$WARMUP_STEPS"
    --amp on --amp-dtype bf16
    --multi-scale on
    --seed "$SEED"
    --log-interval "$LOG_INTERVAL"
    --val-interval "$VAL_INTERVAL"
    --max-val-samples "$MAX_VAL_SAMPLES"
    --ckpt-interval "$CKPT_INTERVAL"
    --resume "$RESUME"
)
if [[ "$STEPS" -gt 0 ]]; then
    args+=(--max-steps "$STEPS")
else
    args+=(--epochs "$EPOCHS")
fi
[[ "$DETERMINISTIC" == "1" ]] && args+=(--deterministic)

STOP_FILE=$(mktemp "$PROJECT_DIR/logs/${JOB_NAME}_stop_${SLURM_JOB_ID:-manual}.XXXXXX")
rm -f "$STOP_FILE"
# 分开打印: USR1 = 到时限前 15 分钟; TERM = 被 scancel / 管理员 / 集群策略终止 (原因看 sacct 的 State)
trap 'echo "=== $(date "+%F %T") 收到 USR1 (接近时限), 请求存档 ==="; touch "$STOP_FILE"' USR1
trap 'echo "=== $(date "+%F %T") 收到 TERM (作业被外部终止), 请求存档 ==="; touch "$STOP_FILE"' TERM
python train_blended.py --device cuda:0 "${args[@]}" --stop-file "$STOP_FILE" &
PID=$!
set +e
wait "$PID"
RC=$?
while [[ $RC -gt 128 ]] && kill -0 "$PID" 2>/dev/null; do
    wait "$PID"
    RC=$?
done
set -e
if [[ $RC -eq 0 && -f "$STOP_FILE" ]]; then
    RC=124
fi
rm -f "$STOP_FILE"
trap - USR1 TERM

if [[ $RC -eq 124 ]]; then
    if [[ $CHAIN -ge $MAX_CHAIN ]]; then
        echo "=== 已续投 $CHAIN 次 (MAX_CHAIN=$MAX_CHAIN), 不再自动续投; 手动: FRESH=0 RUN_NAME=$RUN_NAME INIT_CKPT=$INIT_CKPT sbatch --job-name=$JOB_NAME $0 ===" >&2
        exit 1
    fi
    NEXT=$((CHAIN + 1))
    echo "=== 超时存档完成, 续投第 $NEXT 次 ==="
    sbatch --job-name="$JOB_NAME" \
        --export=ALL,FRESH=0,CHAIN=$NEXT,RUN_NAME=$RUN_NAME,INIT_CKPT=$INIT_CKPT,BLENDED_ROOT=$BLENDED_ROOT,TRAIN_LIST=$TRAIN_LIST,VAL_LIST=$VAL_LIST,MIX_DTU=$MIX_DTU,MVSFORMER_SAMPLING=$MVSFORMER_SAMPLING,EPOCHS=$EPOCHS,STEPS=$STEPS,PER_GPU_BATCH=$PER_GPU_BATCH,LR=$LR,WARMUP_STEPS=$WARMUP_STEPS,SEED=$SEED,MAX_CHAIN=$MAX_CHAIN \
        "$PROJECT_DIR/scripts/train_lape_s2_mix_umhpc.sh"
    exit 0
fi
echo "=== train_blended.py 退出码 $RC ==="
exit $RC
