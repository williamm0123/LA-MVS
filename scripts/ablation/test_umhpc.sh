#!/bin/bash -l
#SBATCH --job-name=lapemvs_abl_test
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --qos=long
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# 消融模型的 DTU 测试 (一张 A100-80GB): 推理 -> 融合 -> [打分]。训练作业结束时会自动投它。
# 口径与 E10 / moa1 完全相同: 22 个测试 scan, 0.8 整幅 (960x1280), 5 视角, bf16,
#   conf_last > 0.55 + 动态几何一致性融合 (test_dtu.py), Fast-DTU-Evaluation 打分。
#
#   RUN_NAME=ABL_A0_E10 sbatch scripts/ablation/test_umhpc.sh
#   RUN_NAME=LAPE_GRU_DTU_E10 sbatch scripts/ablation/test_umhpc.sh      # FULL 的 seed 1
#   PHASE=fuse RUN_NAME=... sbatch scripts/ablation/test_umhpc.sh        # 只重融
#   PHASE=score RUN_NAME=... bash scripts/ablation/test_umhpc.sh         # 只打分 (可在本地跑)
#   PHASE=fuse CONF_KEEP_REF=-1 PLY_DIR=log/ablation/<run>/ply_noavg RUN_NAME=... sbatch ...   # 不平均融合
#   ROOT=log/ablation_mv/<run> RUN_NAME=<run> sbatch ...                 # lape_s2 消融 (scripts/ablation_mv)
#
# 融合口径 (CONF_KEEP_REF, test_dtu.py --conf-keep-ref; conf 超过它保留参考深度, 否则多视角平均):
#   lape_s2 消融 (ROOT 在 log/ablation_mv 下): 默认 -1 = 永不平均, 每个像素都用参考视角自己的深度
#     (2026-12-19 定: 与 MonoMVSNet 实际的融合行为一致; 也让各行的融合不再取决于各自 conf_last 的分布)。
#   单视角旧消融 (log/ablation): 默认 0.75, 与已测的 ABL_* 一致。
#   AVG=1: 主融合之外, 再按 0.75 (平均) 融合一份参考到 $ROOT/ply_avg 并打分 (collect.py 的 Overall(avg) 列)。
#   PLY 目录里的 fusion_manifest.json 记录口径; 往已有 PLY 的目录换口径重融会被 test_dtu.py 拒绝。
#
# CKPT 默认 latest.pth (退火到底的那一份; E10 论文数字也是 latest), 想用 best: CKPT_KIND=best
# 输出 (scripts/ablation/collect.py 从这里读):
#   log/ablation/$RUN_NAME/depth_cache/metrics.json   深度指标 + window (Cov_2..4, E_in/E_out)
#   log/ablation/$RUN_NAME/ply_dypcd/*.ply            融合点云
#   log/ablation/$RUN_NAME/ply_dypcd/fast_dtu_eval.log  Acc/Comp/Overall (打分后)
# 打分需要 Fast-DTU-Evaluation + DTU SampleSet GT: 设 FAST_DTU_DIR / DTU_GT_DIR; 不存在则跳过并
#   打印本地打分命令 (把 ply_dypcd 拷回本地, PHASE=score 跑本脚本即可)。
# =============================================================================

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}
[[ -f "$PROJECT_DIR/test_dtu.py" ]] || { echo "PROJECT_DIR=$PROJECT_DIR 不是仓库根目录" >&2; exit 2; }
cd "$PROJECT_DIR"

RUN_NAME=${RUN_NAME:?需要 RUN_NAME=<log/experiments 下的 run 名>}
CKPT_KIND=${CKPT_KIND:-latest}
CKPT=${CKPT:-log/experiments/$RUN_NAME/model/${CKPT_KIND}.pth}
PHASE=${PHASE:-all}                      # all | infer | fuse | score
NUM_VIEWS=${NUM_VIEWS:-5}
RESIZE=${RESIZE:-0.8}
NUM_WORKERS=${NUM_WORKERS:-8}
FUSE_WORKERS=${FUSE_WORKERS:-8}
ROOT=${ROOT:-log/ablation/$RUN_NAME}
OUT=$ROOT/depth_cache
PLY_DIR=${PLY_DIR:-$ROOT/ply_dypcd}     # collect.py 只读 ply_dypcd; 其他融合设置请另给 PLY_DIR
if [[ -z "${CONF_KEEP_REF:-}" ]]; then    # conf 超过它保留参考深度; -1 = 永不多视角平均 (见文件头)
    case "$ROOT" in
        log/ablation_mv/*|*/log/ablation_mv/*) CONF_KEEP_REF=-1 ;;
        *) CONF_KEEP_REF=0.75 ;;
    esac
fi
AVG=${AVG:-0}
AVG_PLY_DIR=${AVG_PLY_DIR:-$ROOT/ply_avg}
NO_SKIP=${NO_SKIP:-0}
FAST_DTU_DIR=${FAST_DTU_DIR:-$HOME/project/Fast-DTU-Evaluation}
DTU_GT_DIR=${DTU_GT_DIR:-$HOME/project/dataset/DTU/SampleSet/MVS Data}

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    set +u
    source ~/.bashrc
    conda activate uprmvs
    set -u
    export UPRMVS_MACHINE=umhpc
    export UPRMVS_PROFILE=umhpc
    PROFILE=umhpc
else
    PROFILE=${UPRMVS_PROFILE:-local}
fi
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/models:$PROJECT_DIR/models/Depth-Anything-3/src"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs "$ROOT"

echo "======================================================================"
echo " 消融 DTU 测试  run=$RUN_NAME  phase=$PHASE  ckpt=$CKPT  job=${SLURM_JOB_ID:-manual}  host=$(hostname)"
echo " resize=$RESIZE full_image=1 views=$NUM_VIEWS  git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo " fusion: conf_keep_ref=$CONF_KEEP_REF -> $PLY_DIR$( [[ "$AVG" == "1" ]] && echo "   + 平均融合参考 -> $AVG_PLY_DIR")"
echo " -> $ROOT"
echo "======================================================================"

if [[ "$PHASE" != "score" ]]; then
    if [[ "$PHASE" != "fuse" ]]; then
        [[ -f "$CKPT" ]] || { echo "找不到 checkpoint: $CKPT" >&2; exit 1; }
    fi
    nvidia-smi -L || true
    args=(--phase "$PHASE" --out "$OUT" --ply-dir "$PLY_DIR" --workers "$FUSE_WORKERS" --conf-keep-ref "$CONF_KEEP_REF")
    [[ "$NO_SKIP" == "1" ]] && args+=(--no-skip-existing)
    if [[ "$PHASE" != "fuse" ]]; then
        # 以下参数 test_dtu.py 原样转给 test_moa.py (结构从 checkpoint 的快照重建)
        args+=(--ckpt "$CKPT" --profile "$PROFILE" --split test --full-image --resize-scale "$RESIZE"
               --num-views "$NUM_VIEWS" --num-workers "$NUM_WORKERS")
    fi
    python test_dtu.py "${args[@]}"
    if [[ "$AVG" == "1" && "$PHASE" != "infer" ]]; then
        echo "=== 平均融合参考 (conf_keep_ref=0.75) -> $AVG_PLY_DIR ==="
        avg_args=(--phase fuse --out "$OUT" --ply-dir "$AVG_PLY_DIR" --workers "$FUSE_WORKERS" --conf-keep-ref 0.75)
        [[ "$NO_SKIP" == "1" ]] && avg_args+=(--no-skip-existing)
        python test_dtu.py "${avg_args[@]}"
    fi
    printf '{"run": "%s", "ckpt": "%s", "git": "%s", "conf_keep_ref": %s}\n' "$RUN_NAME" "$CKPT" \
        "$(git rev-parse HEAD 2>/dev/null || echo unknown)" "$CONF_KEEP_REF" > "$ROOT/test_info.json"
fi

score() {   # $1 = PLY 目录
    local dir=$1
    if [[ -f "$FAST_DTU_DIR/eval_dtu.py" && -d "$DTU_GT_DIR" ]]; then
        echo "=== Fast-DTU-Evaluation: $dir ==="
        local abs
        abs=$(cd "$dir" && pwd)
        (cd "$FAST_DTU_DIR" && python eval_dtu.py --voxel_factor 1.28 --pred_dir "$abs" \
            --gt_dir "$DTU_GT_DIR" --save --num_workers 1) 2>&1 | tee "$dir/fast_dtu_eval.log" | grep -E "acc|overall" || true
        grep -E "^mean (acc|comp|overall)" "$dir/fast_dtu_eval.log" || echo "WARNING 打分日志里没有 mean 行, 看 $dir/fast_dtu_eval.log" >&2
    else
        echo "=== 跳过打分: 没有 $FAST_DTU_DIR/eval_dtu.py 或 GT $DTU_GT_DIR ==="
        echo "    把 $dir 拷回本地同一路径后:  PHASE=score ROOT=$ROOT RUN_NAME=$RUN_NAME$( [[ "$AVG" == "1" ]] && echo " AVG=1") bash scripts/ablation/test_umhpc.sh"
    fi
}

if [[ "$PHASE" == "all" || "$PHASE" == "score" ]]; then
    score "$PLY_DIR"
    if [[ "$AVG" == "1" && -d "$AVG_PLY_DIR" ]]; then
        score "$AVG_PLY_DIR"
    fi
fi
echo "=== done -> $ROOT   (汇总: python scripts/ablation/collect.py) ==="
