#!/bin/bash -l
#SBATCH --job-name=lapemvs_ablmv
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
# lape_s2 (多视角单目) 消融: 一个预设 = 一个作业 = 一张 A100-80GB。DTU 从头训练 EPOCHS (默认 10; submit_all.sh 按 tier 给 10 / 5),
# 训完自动投 DTU 测试作业 (scripts/ablation/test_umhpc.sh, 结果写到 log/ablation_mv/<run>/)。
# 全部说明 (实验表、预期、汇总): scripts/ablation_mv/README.md
#
#   cd <仓库根目录> && git checkout dev && git pull && mkdir -p logs
#   EXP=NOSRC sbatch -J ablmv_NOSRC scripts/ablation_mv/train_umhpc.sh      # run = ABLMV_NOSRC_E10
#   EXP=FULL SEED=2 sbatch -J ablmv_FULL_S2 scripts/ablation_mv/train_umhpc.sh   # run = ABLMV_FULL_E10_S2
#   EXP=NOS2 REUSE_FROM=MVMDS_LAPE_DTU_E10 sbatch scripts/ablation_mv/train_umhpc.sh   # 能复用就只测试, 否则照常训练
#   只能 sbatch: 不在 slurm 作业里 (登录节点直接 bash) 会立即退出, 不做 GPU 检查
#   bash scripts/ablation_mv/submit_all.sh                                 # 一次投完 (按 tier)
#   python ablation_mv.py --list                                           # 实验 id 一览
#
# 超参与 scripts/train_mvmono_umhpc.sh BRANCH=lape_s2 (= FULL 的 seed 1, MVMDS_LAPE_S2_DTU_E10) 完全一致:
#   单卡 batch 2, lr 3e-4, warmup 1000, warp 128x4, 5 视角, multi-scale, bf16, deterministic, 10 epoch
#   (13,548 步/epoch, 135,480 步; FULL 实测 3.0 s/步 ≈ 4.7 天, 3 天时限内要续投 1 次)。
#   SEED=1/2/3 是种子编号, 实际种子 = 20260526 + 1000*(SEED-1), SEED=1 与 FULL 相同。
# 超时自动续投: slurm 在超时前 15 分钟发 USR1, 保存 latest.pth 后以 FRESH=0 重投本脚本。
#   手动续训: FRESH=0 EXP=<id> [SEED=<n>] sbatch scripts/ablation_mv/train_umhpc.sh
# 训完 (退出码 0) 且 AUTO_TEST=1 (默认) 时自动投测试; 主点云按 "融合不平均" (CONF_KEEP_REF=-1) 存到
#   log/ablation_mv/<run>/ply_dypcd, AVG=1 时另存平均融合参考到 ply_avg。
#
# 输出: log/experiments/$RUN_NAME/{model/{latest,best}.pth, tensorboard, config.json}
# =============================================================================

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}
if [[ ! -f "$PROJECT_DIR/ablation_mv.py" ]]; then
    echo "PROJECT_DIR=$PROJECT_DIR 不像是本仓库的根目录 (没有 ablation_mv.py); 请在仓库根目录 sbatch" >&2
    exit 2
fi
cd "$PROJECT_DIR"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    # GPU 检查、复用核对和训练都只在计算节点上做; 登录节点只负责 sbatch
    echo "train_umhpc.sh 只能用 sbatch 提交 (EXP=<id> sbatch scripts/ablation_mv/train_umhpc.sh);" >&2
    echo "  一次投完: 在登录节点 bash scripts/ablation_mv/submit_all.sh" >&2
    exit 2
fi

EXP=${EXP:?需要 EXP=<id>, 见 python ablation_mv.py --list}
SEED=${SEED:-1}                          # 种子编号 1/2/3
EPOCHS=${EPOCHS:-10}
STEPS=${STEPS:-0}                        # >0 则按步数跑 (覆盖 EPOCHS); 0 = 按 EPOCHS
if [[ "$SEED" == "1" ]]; then SUFFIX=""; else SUFFIX="_S$SEED"; fi
RUN_NAME=${RUN_NAME:-ABLMV_${EXP}_E${EPOCHS}${SUFFIX}}
SEED_VALUE=$((20260526 + 1000 * (SEED - 1)))
WARP_CHANNELS=${WARP_CHANNELS:-128,128,128,128}
NPROC=1                                 # 单卡
PER_GPU_BATCH=${PER_GPU_BATCH:-2}
GLOBAL_BATCH=$((NPROC * PER_GPU_BATCH))
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-4}
NUM_VIEWS=${NUM_VIEWS:-5}
NUM_WORKERS=${NUM_WORKERS:-8}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
VAL_INTERVAL=${VAL_INTERVAL:-2000}       # 另外每个 epoch 末都验证一次
CKPT_INTERVAL=${CKPT_INTERVAL:-1000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
DETERMINISTIC=${DETERMINISTIC:-1}
DA3_RES=${DA3_RES:-518}
FRESH=${FRESH:-1}                        # 1 = 新 run (归档同名旧目录, --resume off); 0 = 续训
CHAIN=${CHAIN:-0}
MAX_CHAIN=${MAX_CHAIN:-8}
AUTO_TEST=${AUTO_TEST:-1}
AVG=${AVG:-0}                  # 1: 自动测试时另融一份多视角平均的参考 (ply_avg)
# lr: 3e-4 @ 全局 batch 2, 按 sqrt 缩放 (与 train_lape_gru_umhpc.sh 同一规则)
LR_REF=${LR_REF:-3e-4}
LR_REF_BATCH=${LR_REF_BATCH:-2}
LR=${LR:-$(awk -v l="$LR_REF" -v g="$GLOBAL_BATCH" -v r="$LR_REF_BATCH" 'BEGIN{printf "%.4g", l*sqrt(g/r)}')}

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

python -c 'import sys, ablation_mv as ablation; sys.exit(sys.argv[1] not in ablation.EXPERIMENTS)' "$EXP" \
    || { echo "EXP=$EXP 不认识 (python ablation_mv.py --list)" >&2; exit 2; }

# ---- 复用已有 run (submit_all.sh 的 REUSE="ID=run" 会带 REUSE_FROM=run 投到这里): 在计算节点上读 checkpoint
#   可复用 -> 链接 log/experiments/ABLMV_<ID>_E<ep> -> run, 投测试作业, 不训练
#   未训完 -> 不训练也不测试 (不起重复训练), 训完后再投一次
#   不一致 / 找不到 -> 本作业照常训练这个预设 (FULL 除外: FULL 种子 #1 只复用, 从不在这里重训)
REUSE_FROM=${REUSE_FROM:-}
export -n REUSE_FROM 2>/dev/null || true   # 不带进续投 / 测试作业 (它们用 sbatch --export=ALL)
if [[ -n "$REUSE_FROM" ]]; then
    if [[ "$SEED" != "1" || "$RUN_NAME" != "ABLMV_${EXP}_E${EPOCHS}" ]]; then
        echo "REUSE_FROM 只用于种子 #1 且 RUN_NAME 为默认的 ABLMV_${EXP}_E${EPOCHS} (现在 SEED=$SEED RUN_NAME=$RUN_NAME)" >&2
        exit 2
    fi
    echo "=== 复用检查: $EXP <- log/experiments/$REUSE_FROM (job=$SLURM_JOB_ID host=$(hostname)) ==="
    set +e
    python scripts/ablation_mv/reuse.py --exp "$EXP" --run "$REUSE_FROM" --epochs "$EPOCHS" --link
    RRC=$?
    set -e
    case $RRC in
        0)
            if [[ "$AUTO_TEST" == "1" ]]; then
                echo "=== 复用 $REUSE_FROM 作 $RUN_NAME, 投 DTU 测试 ==="
                sbatch -J "ablmv_test_${RUN_NAME#ABLMV_}" \
                    --export=ALL,RUN_NAME=$RUN_NAME,ROOT=log/ablation_mv/$RUN_NAME,CONF_KEEP_REF=-1,AVG=$AVG \
                    "$PROJECT_DIR/scripts/ablation/test_umhpc.sh"
            fi
            exit 0 ;;
        3)
            echo "=== $REUSE_FROM 还没训完: 不训练也不测试; 训完后在登录节点重投:" \
                 "REUSE=\"$EXP=$REUSE_FROM\" TRAIN=0 bash scripts/ablation_mv/submit_all.sh ==="
            exit 0 ;;
        *)
            if [[ "$EXP" == "FULL" ]]; then
                echo "=== FULL 种子 #1 ($REUSE_FROM) 不能复用 (退出码 $RRC, 见上面的差异), 不在这里重训 ===" >&2
                exit 1
            fi
            echo "=== $REUSE_FROM 不能复用 (退出码 $RRC), 本作业照常训练 $RUN_NAME ===" ;;
    esac
fi

RUN_DIR="log/experiments/$RUN_NAME"
if [[ "$FRESH" == "1" ]]; then
    if [[ -e "$RUN_DIR" ]]; then
        RECENT=$(find "$RUN_DIR" -type f -mmin -60 -print -quit 2>/dev/null || true)
        if [[ -n "$RECENT" && "${FORCE_ARCHIVE:-0}" != "1" ]]; then
            echo "拒绝归档: $RUN_DIR 最近 60 分钟内仍有写入 ($RECENT); 换 RUN_NAME 或确认结束后 FORCE_ARCHIVE=1" >&2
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

GIT_SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
echo "=================================================================="
echo " lape_s2 消融 EXP=$EXP  run=$RUN_NAME  job=${SLURM_JOB_ID:-manual}  host=$(hostname)"
echo " git=${GIT_SHA:0:12}  chain=$CHAIN/$MAX_CHAIN  fresh=$FRESH  resume=$RESUME"
echo " epochs=$EPOCHS steps=$STEPS per_gpu_batch=$PER_GPU_BATCH gpus=$NPROC views=$NUM_VIEWS warp=$WARP_CHANNELS da3_res=$DA3_RES"
echo " lr=$LR warmup=$WARMUP_STEPS seed#$SEED=$SEED_VALUE"
echo "=================================================================="
nvidia-smi -L || true
python - "$NPROC" "$EXP" <<'PY' || exit 1
import sys, torch
import ablation_mv as ablation
from base.config import ProjectPaths
if not torch.cuda.is_available() or torch.cuda.device_count() < int(sys.argv[1]):
    sys.exit("没有可见 GPU —— 这个作业需要 --gres=gpu:1")
for i in range(int(sys.argv[1])):
    prop = torch.cuda.get_device_properties(i)
    gib = prop.total_memory / 2**30
    print(f"=== GPU {i}: {prop.name}  {gib:.0f} GiB ===")
    if "A100" not in prop.name or gib < 70:
        sys.exit(f"GPU {i} 是 {prop.name} / {gib:.0f} GiB; 本脚本要求 A100 80GB")
w = ProjectPaths().da3_weights_file
if not (w / "model.safetensors").is_file():
    sys.exit(f"DA3 权重不在 {w} (需要 config.json + model.safetensors)")
import depth_anything_3.api  # noqa: F401  (fail here, not after the dataset is built)
import scipy.ndimage  # noqa: F401  (RAC region labelling)
print(f"=== DA3 weights {w} ===")
PY

args=(
    --profile umhpc
    --exp "$EXP"
    --name "$RUN_NAME"
    --da3-process-res "$DA3_RES"
    --warp-channels "$WARP_CHANNELS"
    --batch-size "$PER_GPU_BATCH"
    --val-batch-size "$VAL_BATCH_SIZE"
    --num-views "$NUM_VIEWS"
    --num-workers "$NUM_WORKERS"
    --lr "$LR"
    --warmup-steps "$WARMUP_STEPS"
    --amp on --amp-dtype bf16
    --multi-scale on
    --seed "$SEED_VALUE"
    --log-interval "$LOG_INTERVAL"
    --val-interval "$VAL_INTERVAL"
    --ckpt-interval "$CKPT_INTERVAL"
    --resume "$RESUME"
)
if [[ "$STEPS" -gt 0 ]]; then
    args+=(--max-steps "$STEPS")
else
    args+=(--epochs "$EPOCHS")
fi
[[ "$DETERMINISTIC" == "1" ]] && args+=(--deterministic)

STOP_FILE=$(mktemp "$PROJECT_DIR/logs/ablmv_stop_${SLURM_JOB_ID:-manual}.XXXXXX")
rm -f "$STOP_FILE"
trap 'echo "=== 收到超时信号, 请求存档 ==="; touch "$STOP_FILE"' USR1 TERM
python ablation_mv.py --device cuda:0 "${args[@]}" --stop-file "$STOP_FILE" &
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
        echo "=== 已续投 $CHAIN 次 (MAX_CHAIN=$MAX_CHAIN), 不再自动续投; 手动: FRESH=0 EXP=$EXP SEED=$SEED sbatch $0 ===" >&2
        exit 1
    fi
    NEXT=$((CHAIN + 1))
    echo "=== 超时存档完成, 续投第 $NEXT 次 ==="
    sbatch -J "ablmv_${RUN_NAME#ABLMV_}" \
        --export=ALL,FRESH=0,CHAIN=$NEXT,EXP=$EXP,SEED=$SEED,RUN_NAME=$RUN_NAME,PER_GPU_BATCH=$PER_GPU_BATCH,LR=$LR,EPOCHS=$EPOCHS,STEPS=$STEPS,WARP_CHANNELS=$WARP_CHANNELS,DA3_RES=$DA3_RES,AUTO_TEST=$AUTO_TEST,AVG=$AVG \
        "$PROJECT_DIR/scripts/ablation_mv/train_umhpc.sh"
    exit 0
fi
echo "=== ablation_mv.py 退出码 $RC ==="
if [[ $RC -eq 0 && "$AUTO_TEST" == "1" ]]; then
    echo "=== 训练完成, 投 DTU 测试: RUN_NAME=$RUN_NAME ==="
    # 主点云 = 融合不平均 (CONF_KEEP_REF=-1, PLAN.md 4.1); AVG=1 时另存平均融合参考到 ply_avg
    sbatch -J "ablmv_test_${RUN_NAME#ABLMV_}" \
        --export=ALL,RUN_NAME=$RUN_NAME,ROOT=log/ablation_mv/$RUN_NAME,CONF_KEEP_REF=-1,AVG=$AVG \
        "$PROJECT_DIR/scripts/ablation/test_umhpc.sh"
fi
exit $RC
