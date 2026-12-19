#!/bin/bash -l
#SBATCH --job-name=ablmv_submit
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --qos=long
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# =============================================================================
# lape_s2 消融的投递器: 每个预设一个 sbatch 训练作业 (各占一张 A100-80GB), 训完各自自动投 DTU 测试。
# 本身是一个几分钟的 sbatch 作业: 复用核对要 import torch 读 checkpoint, 登录节点没有 CUDA 库做不了,
# 所以核对和投子作业都在计算节点上做 (子作业照常从这里 sbatch 出去)。输出: logs/ablmv_submit_<jobid>.out
# 预设表: python3 ablation_mv.py --list
#
# ---- 按阶段投 (在仓库根目录 sbatch; 先 DRY=1 看日志里的命令, 确认后去掉 DRY=1 再投一次) ----------
#   cd ~/project/lapemvs && git checkout dev && git pull && mkdir -p logs
#
#   # P1: tier 1 (NOMV NOSRC NOS2 NOS2NC NOGRU NOREF A0, 10 epoch) + FULL 种子 #2 #3; 已训完的等价 run 直接复用
#   DRY=1 SEEDS=1 REUSE="FULL=MVMDS_LAPE_S2_DTU_E10 NOS2=MVMDS_LAPE_DTU_E10 A0=ABL_A0_E10" sbatch scripts/ablation_mv/submit_all.sh
#   # P2 (tier 1 出结果后): tier 2 (REGION NOVIS CONCAT SRC1 SRC4 GRUDS, 10 epoch)
#   DRY=1 TIERS=2 REUSE="GRUDS=MVMDS_GRU_DTU_E10" sbatch scripts/ablation_mv/submit_all.sh
#   # P3: tier 3/4 (stage 3-4 的 LAPE 证据 + σ 敏感性, 5 epoch) + 同配方对照 ABLMV_FULL_E5
#   DRY=1 TIERS="3 4" sbatch scripts/ablation_mv/submit_all.sh
#   # FULL 种子 #1 续训到 E10 后补它的测试 (只处理复用, 不投训练)
#   TRAIN=0 REUSE="FULL=MVMDS_LAPE_S2_DTU_E10" sbatch scripts/ablation_mv/submit_all.sh
#
#   看结果: cat logs/ablmv_submit_<jobid>.out    (sbatch 默认把当前环境变量 DRY/SEEDS/REUSE/... 带进作业)
#   不带 REUSE 时也可以在登录节点直接 bash 本脚本 (不需要 torch), DRY=1 立即出结果。

# ---- 选项 ---------------------------------------------------------------------------------------------
#   TIERS="1"     投哪些 tier (默认 1)。训练长度按 tier: 1-2 = 10 epoch, 3-4 = 5 epoch (各自余弦退火);
#                 投了 5 epoch 的行就自动加一份 FULL 的 5 epoch 对照 ABLMV_FULL_E5。
#   EXPS="A B"    只投这些预设 (覆盖 TIERS)。   SKIP="A B"  跳过 (可写 FULL_E5)。
#   EPOCHS=10     强制训练长度 (例如显卡够时 tier 3 也训满 10 epoch, 对照就是 FULL E10)。
#   SEEDS=1       另投 FULL 的种子 #2 #3 (ABLMV_FULL_E10_S2/_S3), 估计种子噪声。
#   REUSE="ID=run ..."  (只在 sbatch 作业里) 先核对 log/experiments/<run> 能否顶替预设 ID (scripts/ablation_mv/reuse.py:
#                 结构快照、训练配置、单卡、训满 10 epoch 都一致):
#                   可复用 -> 软链接 log/experiments/ABLMV_<ID>_E10 -> <run>, 只投测试作业, 不训练;
#                   未训完 -> 跳过 (不另起重复训练), 训完后用 TRAIN=0 REUSE=... 再跑一次补测试;
#                   不一致 -> 打印差异, 该行照常训练 (FULL 除外: FULL 只复用, 从不在这里重训种子 #1)。
#   TRAIN=0       不投训练作业 (只处理 REUSE)。
#   AVG=1         测试时另融一份多视角平均的参考 (ply_avg)。
#   FORCE=1       已有 run 目录 / 队列里已有同名作业的行也照投 (train_umhpc.sh 会把旧目录归档后重训)。
#   DRY=1         只打印 (到作业日志), 不 sbatch 子作业、不建链接。
#   REUSE_PY=...  复用核对用的解释器 (默认作业里 conda 环境的 python)。
#
# ---- 口径 (与 FULL = MVMDS_LAPE_S2_DTU_E10 完全相同) -----------------------------------------------
#   训练: DA3 在线特征, 单卡 batch 2, lr 3e-4, warmup 1000, warp 128x4, 5 视角, multi-scale, bf16,
#         deterministic, 种子 20260526 (+1000 per 种子编号); E10 = 135,480 步 ≈ 4.7 天 (自动续投), E5 ≈ 2.35 天。
#   测试: 22 个 DTU 测试 scan, 0.8 整幅, 5 视角; 点云融合 conf_last>0.55 + 动态几何一致性,
#         不做多视角平均 (CONF_KEEP_REF=-1, 每个点都用参考视角自己的深度) -> log/ablation_mv/<run>/ply_dypcd
#   汇总: python3 scripts/ablation/collect.py --suite mv   (-> log/ablation_mv/summary.{md,csv})
# =============================================================================
set -euo pipefail
# sbatch 会把脚本拷到 slurm 的目录里执行, 仓库根目录要用提交目录
PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}
if [[ ! -f "$PROJECT_DIR/ablation_mv.py" ]]; then
    echo "PROJECT_DIR=$PROJECT_DIR 不是仓库根目录 (没有 ablation_mv.py); 请在仓库根目录 sbatch / bash 本脚本" >&2
    exit 2
fi
cd "$PROJECT_DIR"
mkdir -p logs
if [[ -n "${SLURM_JOB_ID:-}" ]]; then      # 作业里: 与训练作业相同的环境
    set +eu
    source ~/.bashrc >/dev/null 2>&1
    conda activate uprmvs 2>/dev/null || { eval "$(conda shell.bash hook 2>/dev/null)"; conda activate uprmvs; }
    set -eu
    [[ "${CONDA_PREFIX:-}" == */uprmvs ]] || { echo "作业里激活不了 conda 环境 uprmvs (CONDA_PREFIX=${CONDA_PREFIX:-})" >&2; exit 2; }
    echo "=== ablmv_submit job=$SLURM_JOB_ID host=$(hostname) git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) ==="
elif [[ -n "${REUSE:-}" ]]; then
    echo "REUSE 要在计算节点上读 checkpoint, 登录节点不做; 把命令里的 bash 换成 sbatch:" >&2
    echo "  ... REUSE=\"$REUSE\" sbatch scripts/ablation_mv/submit_all.sh" >&2
    exit 2
fi

TIERS=${TIERS:-"1"}
SEEDS=${SEEDS:-0}
SKIP=${SKIP:-}
REUSE=${REUSE:-}
TRAIN=${TRAIN:-1}
AVG=${AVG:-0}
FORCE=${FORCE:-0}
DRY=${DRY:-0}
EPOCHS_OVERRIDE=${EPOCHS:-}
if [[ -z "${EXPS:-}" ]]; then
    EXPS=$(python3 -c 'import sys, ablation_mv as a; t = {int(x) for x in sys.argv[1].split()}
print(" ".join(k for k, v in a.EXPERIMENTS.items() if v[0] in t and k != "FULL"))' "$TIERS")
fi
epochs_of() {   # $1 = EXP -> epochs of its tier (EPOCHS=... overrides)
    if [[ -n "$EPOCHS_OVERRIDE" ]]; then echo "$EPOCHS_OVERRIDE"; return; fi
    python3 -c 'import sys, ablation_mv as a; print(a.TIER_EPOCHS[a.EXPERIMENTS[sys.argv[1]][0]])' "$1"
}
QUEUED=$(squeue -u "$USER" -h -o %j 2>/dev/null || true)
N_TRAIN=0
N_TEST=0

run_name() {    # $1 = EXP, $2 = seed number, $3 = epochs
    if [[ "$2" == "1" ]]; then echo "ABLMV_$1_E$3"; else echo "ABLMV_$1_E$3_S$2"; fi
}

submit() {   # $1 = EXP, $2 = seed number, $3 = epochs
    local run job
    run=$(run_name "$1" "$2" "$3")
    job="ablmv_${run#ABLMV_}"
    if [[ "$FORCE" != "1" ]]; then
        if [[ -e "log/experiments/$run" || -L "log/experiments/$run" ]]; then
            echo "跳过 $run: log/experiments/$run 已存在 (训练中 / 已训完 / 复用链接); 确要重训加 FORCE=1"
            return
        fi
        if grep -qx "$job" <<<"$QUEUED"; then
            echo "跳过 $run: 队列里已有作业 $job"
            return
        fi
    fi
    local cmd=(sbatch -J "$job" --export=ALL,EXP=$1,SEED=$2,EPOCHS=$3,AVG=$AVG scripts/ablation_mv/train_umhpc.sh)
    echo "${cmd[*]}"
    [[ "$DRY" == "1" ]] || "${cmd[@]}"
    N_TRAIN=$((N_TRAIN + 1))
}

submit_test() {   # $1 = run name under log/experiments (ABLMV_<ID>_E<ep>)
    local run=$1
    if [[ "$FORCE" != "1" ]]; then
        if [[ -f "log/ablation_mv/$run/depth_cache/metrics.json" ]]; then
            echo "跳过 $run 的测试: log/ablation_mv/$run 已有结果 (重测加 FORCE=1)"
            return
        fi
        if grep -qx "ablmv_test_${run#ABLMV_}" <<<"$QUEUED"; then
            echo "跳过 $run 的测试: 队列里已有作业 ablmv_test_${run#ABLMV_}"
            return
        fi
    fi
    local cmd=(sbatch -J "ablmv_test_${run#ABLMV_}"
               --export=ALL,RUN_NAME=$run,ROOT=log/ablation_mv/$run,CONF_KEEP_REF=-1,AVG=$AVG
               scripts/ablation/test_umhpc.sh)
    echo "${cmd[*]}"
    [[ "$DRY" == "1" ]] || "${cmd[@]}"
    N_TEST=$((N_TEST + 1))
}

# ---- 1. 复用已有 run
if [[ -n "$REUSE" ]]; then
    # 与训练作业 (train_umhpc.sh) 相同的 Python 环境: 不读 ~/.local 里的包, 同一个 PYTHONPATH
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$PWD:$PWD/models:$PWD/models/Depth-Anything-3/src"
    PY=${REUSE_PY:-python}               # 例: REUSE_PY=$CONDA_PREFIX/bin/python
    if ! py_err=$($PY -c 'import torch, sys; print(sys.executable, torch.__version__)' 2>&1); then
        echo "REUSE 要读 checkpoint, 但 '$PY -c \"import torch\"' 失败 (CONDA_PREFIX=${CONDA_PREFIX:-未激活}," >&2
        echo "  $PY = $(command -v $PY 2>/dev/null || echo 找不到)); 报错末尾:" >&2
        echo "$py_err" | tail -n 15 | sed 's/^/    /' >&2
        exit 2
    fi
    echo "=== 复用检查用 $py_err ==="
    for pair in $REUSE; do
        id=${pair%%=*}
        src=${pair#*=}
        [[ "$id" != "$pair" && -n "$src" ]] || { echo "REUSE 写法: ID=run, 收到 '$pair'" >&2; exit 2; }
        ep=$(epochs_of "$id")
        link_flag=(--link)
        [[ "$DRY" == "1" ]] && link_flag=()
        set +e
        $PY scripts/ablation_mv/reuse.py --exp "$id" --run "$src" --epochs "$ep" "${link_flag[@]}"
        rc=$?
        set -e
        case $rc in
            0) submit_test "$(run_name "$id" 1 "$ep")"; SKIP="$SKIP $id" ;;
            3) echo "    -> $id 不训练也不测试; $src 训完后: TRAIN=0 REUSE=\"$id=$src\" bash $0"; SKIP="$SKIP $id" ;;
            1) if [[ "$id" == "FULL" ]]; then
                   echo "    -> FULL 种子 #1 与预设不一致, 不进表; 先查上面的差异" >&2
               else
                   echo "    -> $id 照常训练"
               fi ;;
            *) echo "    -> $id: 复用检查出错 (退出码 $rc), 该行照常处理" >&2 ;;
        esac
    done
fi

# ---- 2. 训练
if [[ "$TRAIN" == "1" ]]; then
    SHORT=""
    for e in $EXPS; do
        if [[ " $SKIP " == *" $e "* ]]; then
            echo "跳过 $e (SKIP / 已复用)"
            continue
        fi
        ep=$(epochs_of "$e")
        submit "$e" 1 "$ep"
        [[ "$ep" != "10" && " $SHORT " != *" $ep "* ]] && SHORT="$SHORT $ep"
    done
    for ep in $SHORT; do    # 短程行的同配方对照
        if [[ " $SKIP " == *" FULL_E$ep "* ]]; then
            echo "跳过 FULL_E$ep (SKIP)"
            continue
        fi
        submit FULL 1 "$ep"
    done
    if [[ "$SEEDS" == "1" ]]; then
        for s in 2 3; do
            submit FULL "$s" 10
        done
    fi
fi
echo "=== $( [[ "$DRY" == "1" ]] && echo "[DRY] 将" )投训练 $N_TRAIN 个, 测试 $N_TEST 个 ==="
echo "=== 查看: squeue -u \$USER ;  汇总: python3 scripts/ablation/collect.py --suite mv ==="
