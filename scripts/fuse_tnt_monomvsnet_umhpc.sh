#!/bin/bash -l
#SBATCH --job-name=tnt_mono_fuse
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# Tanks-and-Temples: 用 MonoMVSNet 原版的 T&T 融合代码重新融合已有的深度缓存, 并打包成官网提交格式。
# 只用 CPU, 不重新推理。融合函数和逐场景参数直接取自 third_party/monomvsnet (上游原文件, 未改动)。
#
#   cd /scr/user/qinglong/projects/lapemvs && git pull && mkdir -p logs
#   sbatch scripts/fuse_tnt_monomvsnet_umhpc.sh
#
# 源视角: $TNT_ROOT/new_pair/<split>/<Scene>/new_pair.txt (MonoMVSNet 用的列表, 每张图 19 个源视角)。
# 置信度: 缓存里的四级乘积 conf + MonoMVSNet 的逐场景阈值。原版 Lighthouse 只用第 4 级 > 0.8, 我们的网络约
#   0.1% 的像素能过, 点云会接近空, 所以默认也用 conf; 要严格照原版: LIGHTHOUSE_CONF=conf_last FUSE_DIR=... sbatch ...
# 输出: $OUT/fuse_monomvsnet/submission/   14 个 <Scene>.ply + <Scene>.log
# 中断后原样重投, 已融合完的场景会跳过。
# 其他权重的深度: OUT=log/tnt/XXX sbatch ...     子集: SCENES="advanced/Palace" sbatch ...
# =============================================================================

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
[[ -f "$PROJECT_DIR/scripts/fuse_tnt_monomvsnet.py" ]] || { echo "PROJECT_DIR=$PROJECT_DIR 不是仓库根目录 (在仓库根目录下 sbatch)" >&2; exit 2; }
cd "$PROJECT_DIR"

OUT=${OUT:-log/tnt/MVMDS_LAPE_S2_MIX_E10_best_step135232_v21_newpair_monosize}
DEPTH_ROOT=${DEPTH_ROOT:-$OUT/depth}
TNT_ROOT=${TNT_ROOT:-/scr/user/qinglong/dataset/TanksandTemples}
PAIR_ROOT=${PAIR_ROOT:-$TNT_ROOT/new_pair}
SCENES=${SCENES:-}                       # 空 = 官方 14 个场景
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}

[[ -d "$DEPTH_ROOT" ]] || { echo "深度缓存不存在: $DEPTH_ROOT (OUT=... 指定)" >&2; exit 2; }
[[ -d "$TNT_ROOT" ]] || { echo "TNT_ROOT 不存在: $TNT_ROOT (TNT_ROOT=... 指定)" >&2; exit 2; }
# 每个场景的 new_pair.txt 都要在, 缺一个就不开跑
ALL14="intermediate/Family intermediate/Francis intermediate/Horse intermediate/Lighthouse intermediate/M60 intermediate/Panther
intermediate/Playground intermediate/Train advanced/Auditorium advanced/Ballroom advanced/Courtroom advanced/Museum advanced/Palace advanced/Temple"
for s in ${SCENES:-$ALL14}; do
    [[ -f "$PAIR_ROOT/$s/new_pair.txt" ]] || { echo "缺少 $PAIR_ROOT/$s/new_pair.txt (PAIR_ROOT=... 指定)" >&2; exit 2; }
done
SCENE_ARGS=()
[[ -n "$SCENES" ]] && read -r -a _s <<< "$SCENES" && SCENE_ARGS=(--scenes "${_s[@]}")
LIGHTHOUSE_CONF=${LIGHTHOUSE_CONF:-conf}
FUSE_DIR=${FUSE_DIR:-$OUT/fuse_monomvsnet}

set +u
source ~/.bashrc
conda activate uprmvs
set -u
export PYTHONPATH="$PROJECT_DIR" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # 按视角分块并行, 每个进程单线程

echo "=== job=${SLURM_JOB_ID:-manual} host=$(hostname) git=$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown) workers=$WORKERS"
echo "=== depth=$DEPTH_ROOT  tnt=$TNT_ROOT  pair=$PAIR_ROOT  out=$FUSE_DIR"

python scripts/fuse_tnt_monomvsnet.py --depth-root "$DEPTH_ROOT" --tt-root "$TNT_ROOT" --out "$FUSE_DIR" \
    --pair-root "$PAIR_ROOT" --workers "$WORKERS" --lighthouse-conf "$LIGHTHOUSE_CONF" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"}
python scripts/tnt_submission.py pack --tt-root "$TNT_ROOT" --ply-dir "$FUSE_DIR/ply" \
    --out "$FUSE_DIR/submission" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"}
echo "=== 完成: 提交文件夹 $(realpath "$FUSE_DIR/submission") ==="
