#!/bin/bash -l
#SBATCH --job-name=tnt_lape_s2_mix
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --qos=long
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# Tanks-and-Temples: lape_s2 混合训练权重, 单卡 A100-80GB, 推理 -> 融合 -> 打包成官网提交格式。
#
#   cd /scr/user/qinglong/projects/lapemvs && git pull && mkdir -p logs
#   sbatch scripts/test_tnt_mix_a100.sh
#
# 与训练一致: 同型号 GPU、同一 conda 环境、checkpoint 里的网络结构快照和 bf16 autocast、原始前向 (整幅
#   1920x1080, 不切块不降分辨率)。开跑前比对 models/ base/ utils/geometry.py 与 checkpoint 记录的训练
#   commit, 有改动就退出 (确认无妨时加 ALLOW_CODE_DRIFT=1)。
# 训练是 5 视角; T&T 沿用本仓库的 7 视角。要和训练同视角数: NUM_VIEWS=5 sbatch ...
#
# 步骤: 1 检查 GPU / 权重 / 14 个场景的数据和 .log 位姿  2 推理  3 融合 (conf_last > 0.55, 动态几何
#   一致性, 不做多视角平均, 同 DTU 主结果)  4 打包并校验
#
# 输出 $OUT = log/tnt/<run>_step<步数>_v7_r1.0/
#   ckpt.pth                       本次用的权重副本 (训练还在写 latest.pth 也不会混用两个版本)
#   depth/<split>/<Scene>/*.npz    逐视角深度 (全部场景约 130 GB, 打分后可删)
#   perf_summary.{json,csv}        每场景前向耗时 / 峰值显存; perf/*.jsonl 是逐视角原始记录
#   run_manifest.json              权重步数、commit、参数量、推理设置
#   fuse_c0.55_noavg/submission/   14 个 <Scene>.ply + <Scene>.log, 即提交文件夹
# 提交: 把官网的 upload_t2_results.py 和 t2_submission_credentials.txt 放进 submission/ 后在里面运行
#   python upload_t2_results.py --group both
#
# 中断续跑: 原样重投, 已有的 NPZ / PLY 会跳过。若期间 latest.pth 又更新了, 用 OUT 指回旧目录,
#   会改用里面的 ckpt.pth:  OUT=log/tnt/xxx_step107658_v7_r1.0 sbatch scripts/test_tnt_mix_a100.sh
# 只换融合设置 (各自单独成目录):  PHASE=fuse CONF=0.45 OUT=... sbatch scripts/test_tnt_mix_a100.sh
#   CONF_KEEP_REF=0.75 是 MonoMVSNet 的平均融合, -1 (默认) 是不平均。
# 子集:  SCENES="intermediate/Family advanced/Temple" sbatch scripts/test_tnt_mix_a100.sh
# =============================================================================

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
[[ -f "$PROJECT_DIR/test_tt_moa.py" ]] || { echo "PROJECT_DIR=$PROJECT_DIR 不是仓库根目录 (在仓库根目录下 sbatch)" >&2; exit 2; }
cd "$PROJECT_DIR"

MODEL_DIR=${MODEL_DIR:-/scr/user/qinglong/projects/lapemvs/log/experiments/MVMDS_LAPE_S2_MIX_E10/model}
CKPT=${CKPT:-$MODEL_DIR/latest.pth}
TNT_ROOT=${TNT_ROOT:-/scr/user/qinglong/dataset/TanksandTemples}
TAG=${TAG:-$(basename "$(dirname "$(dirname "$CKPT")")")}
SCENES=${SCENES:-}                       # 空 = 官方 14 个场景
NUM_VIEWS=${NUM_VIEWS:-7}
RESIZE=${RESIZE:-1.0}
CONF=${CONF:-0.55}
CONF_KEEP_REF=${CONF_KEEP_REF:--1}
PHASE=${PHASE:-all}                      # all / infer / fuse
NUM_WORKERS=${NUM_WORKERS:-6}
SAVE_WORKERS=${SAVE_WORKERS:-6}
FUSE_WORKERS=${FUSE_WORKERS:-2}          # 每个进程整场景驻留内存 (Palace 约 30 GB), 64G 下不要超过 2
OUT=${OUT:-}

set +u
source ~/.bashrc
conda activate uprmvs
set -u

export UPRMVS_MACHINE=${UPRMVS_MACHINE:-umhpc}
export UPRMVS_PROFILE=${UPRMVS_PROFILE:-umhpc}
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/models:$PROJECT_DIR/models/Depth-Anything-3/src"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs

# ---- 1. 检查 (在占用 GPU 几小时之前把能错的都查完) ----------------------------
SCENE_ARGS=()
[[ -n "$SCENES" ]] && read -r -a _s <<< "$SCENES" && SCENE_ARGS=(--scenes "${_s[@]}")

[[ -n "$OUT" && -f "$OUT/ckpt.pth" ]] && CKPT=$OUT/ckpt.pth
[[ -f "$CKPT" ]] || { echo "权重不存在: $CKPT (MODEL_DIR=... 或 CKPT=... 指定)" >&2; exit 2; }
[[ -d "$TNT_ROOT" ]] || { echo "TNT_ROOT 不存在: $TNT_ROOT (TNT_ROOT=... 指定)" >&2; exit 2; }

read -r STEP MAX_STEPS TRAIN_COMMIT TRAIN_DIRTY < <(python - "$CKPT" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
if ck.get("kind") != "moa_mvsnet" or (ck["arch"].get("mvmono") or {}).get("branch") != "lape_s2":
    sys.exit(f"{sys.argv[1]} 不是 mvmono lape_s2 的 checkpoint")
git = ck.get("git") or {}
print(int(ck["step"]), int(ck.get("max_steps") or 0), git.get("commit") or "unknown", git.get("dirty"))
PY
) || { echo "读取权重失败: $CKPT" >&2; exit 2; }
OUT=${OUT:-log/tnt/${TAG}_step${STEP}_v${NUM_VIEWS}_r${RESIZE}}
AVG=$([[ "$CONF_KEEP_REF" == "-1" ]] && echo noavg || echo "keep$CONF_KEEP_REF")
FUSE_DIR=${FUSE_DIR:-$OUT/fuse_c${CONF}_${AVG}}

echo "=================================================================="
echo " T&T  job=${SLURM_JOB_ID:-manual}  host=$(hostname)  git=$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
echo " ckpt=$CKPT  step=$STEP  phase=$PHASE"
echo " tnt=$TNT_ROOT  scenes=${SCENES:-全部 14 个}  views=$NUM_VIEWS  resize=$RESIZE  conf>$CONF  $AVG"
echo " out=$OUT"
echo "=================================================================="
echo "=== 权重: step $STEP/$MAX_STEPS, 训练 commit $TRAIN_COMMIT (dirty=$TRAIN_DIRTY) ==="
if (( STEP < MAX_STEPS )); then echo "!! 注意: 混合训练还没跑完, 这是中途权重的结果"; fi

if git cat-file -e "$TRAIN_COMMIT^{commit}" 2>/dev/null; then
    DRIFT=$(git diff --name-only "$TRAIN_COMMIT" -- models base utils/geometry.py)
    if [[ -n "$DRIFT" ]]; then
        echo "!! 网络代码与训练时 ($TRAIN_COMMIT) 不同:"; echo "$DRIFT"
        [[ "${ALLOW_CODE_DRIFT:-0}" == "1" ]] || { echo "已退出; 确认改动不影响前向后用 ALLOW_CODE_DRIFT=1 重投" >&2; exit 2; }
    else
        echo "=== 网络代码与训练 commit 一致 ==="
    fi
else
    echo "!! 本地没有训练 commit $TRAIN_COMMIT, 无法核对网络代码"
fi

python scripts/tnt_submission.py check --tt-root "$TNT_ROOT" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"}

# ---- 2. 推理 -------------------------------------------------------------------
if [[ "$PHASE" != "fuse" ]]; then
    REQUIRE_A100=${REQUIRE_A100:-1} python - <<'PY'
import os, sys, torch
from base.config import ProjectPaths
if not torch.cuda.is_available():
    sys.exit("没有可见 GPU —— 这个作业需要 --gres=gpu:1")
prop = torch.cuda.get_device_properties(0)
gib = prop.total_memory / 2**30
print(f"=== GPU 0: {prop.name}  {gib:.0f} GiB  torch {torch.__version__} ===")
if os.environ["REQUIRE_A100"] == "1" and ("A100" not in prop.name or gib < 70):
    sys.exit(f"GPU 0 是 {prop.name} / {gib:.0f} GiB; 本脚本要求 A100 80GB")
w = ProjectPaths().da3_weights_file
if not (w / "model.safetensors").is_file():
    sys.exit(f"DA3 权重不在 {w}")
PY
    mkdir -p "$OUT"
    if [[ ! -f "$OUT/ckpt.pth" ]]; then
        cp "$CKPT" "$OUT/ckpt.pth.part" && mv "$OUT/ckpt.pth.part" "$OUT/ckpt.pth"
    fi
    python test_tt_moa.py --phase infer --profile "$UPRMVS_PROFILE" --ckpt "$OUT/ckpt.pth" \
        --tt-root "$TNT_ROOT" --out "$OUT" --num-views "$NUM_VIEWS" --resize-scale "$RESIZE" \
        --num-workers "$NUM_WORKERS" --save-workers "$SAVE_WORKERS" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"}
    echo "=== 推理完成, 前向耗时与峰值显存 ==="
    cat "$OUT/perf_summary.csv"
    [[ "$PHASE" == "infer" ]] && exit 0
fi

# ---- 3. 融合 (独立进程, 只用 CPU) -------------------------------------------------
python test_tt_moa.py --phase fuse --tt-root "$TNT_ROOT" --out "$OUT" --ply-dir "$FUSE_DIR/ply" \
    --conf "$CONF" --conf-keep-ref "$CONF_KEEP_REF" --workers "$FUSE_WORKERS" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"}

# ---- 4. 打包 + 校验 ---------------------------------------------------------------
python scripts/tnt_submission.py pack --tt-root "$TNT_ROOT" --ply-dir "$FUSE_DIR/ply" \
    --out "$FUSE_DIR/submission" ${SCENE_ARGS[@]+"${SCENE_ARGS[@]}"}
echo "=== 完成: 提交文件夹 $(realpath "$FUSE_DIR/submission") ==="
ls -la "$FUSE_DIR/submission"
