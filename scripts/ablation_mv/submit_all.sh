#!/bin/bash
# =============================================================================
# lape_s2 消融的投递器: 在登录节点直接 bash (不要 sbatch 它)。
# 这里只调用 squeue / sbatch: 不跑 python、不 import torch、不做 GPU 检查。GPU 检查、复用核对
# (读 checkpoint) 和训练都在各自的训练作业里 (scripts/ablation_mv/train_umhpc.sh, 一张 A100-80GB),
# 训完 / 复用成功后各自投 DTU 测试 (scripts/ablation/test_umhpc.sh)。
#
#   cd ~/project/lapemvs && git checkout dev && git pull && mkdir -p logs
#
#   # 全部消融 (tier 1-4) + FULL 种子 #2 #3; 已有的等价 run 交给作业核对后复用
#   DRY=1 TIERS="1 2 3 4" SEEDS=1 \
#       REUSE="FULL=MVMDS_LAPE_S2_DTU_E10 NOS2=MVMDS_LAPE_DTU_E10 A0=ABL_A0_E10 GRUDS=MVMDS_GRU_DTU_E10" \
#       bash scripts/ablation_mv/submit_all.sh          # 先看要投的命令
#   (确认后去掉 DRY=1 再跑一次)
#
#   # 只投某个阶段
#   bash scripts/ablation_mv/submit_all.sh                         # tier 1 (默认)
#   TIERS=2 REUSE="GRUDS=MVMDS_GRU_DTU_E10" bash scripts/ablation_mv/submit_all.sh
#   TIERS="3 4" bash scripts/ablation_mv/submit_all.sh             # 5 epoch + 对照 ABLMV_FULL_E5
#   # FULL 种子 #1 续训到 E10 后补它的测试 (只投复用作业, 不投训练)
#   TRAIN=0 REUSE="FULL=MVMDS_LAPE_S2_DTU_E10" bash scripts/ablation_mv/submit_all.sh
#
# ---- 选项 ---------------------------------------------------------------------------------------------
#   TIERS="1"     投哪些 tier (默认 1)。训练长度: tier 1-2 = 10 epoch, 3-4 = 5 epoch (各自余弦退火);
#                 投了 5 epoch 的行就自动加一份 FULL 的 5 epoch 对照 ABLMV_FULL_E5。
#   EXPS="A B"    只投这些预设 (覆盖 TIERS)。   SKIP="A B"  跳过 (可写 FULL_E5)。
#   EPOCHS=10     强制训练长度 (例如显卡够时 tier 3 也训满 10 epoch, 对照就是 FULL E10)。
#   SEEDS=1       另投 FULL 的种子 #2 #3 (ABLMV_FULL_E10_S2 / _S3), 估计种子噪声。
#   REUSE="ID=run ..."  预设 ID 先试着用 log/experiments/<run> 顶替: 投 train_umhpc.sh EXP=ID REUSE_FROM=run,
#                 作业里用 scripts/ablation_mv/reuse.py 核对结构快照、训练配置、单卡、是否训满:
#                   可复用 -> 链接 log/experiments/ABLMV_<ID>_E10 -> run, 投测试, 不训练;
#                   未训完 -> 作业直接结束 (不起重复训练), 训完后 TRAIN=0 REUSE=... 再投一次;
#                   不一致 -> 同一个作业照常训练这个预设 (FULL 除外: 种子 #1 只复用, 不重训)。
#                 链接已存在 (以前复用过) 时直接投测试。
#   TRAIN=0       不投训练作业 (只处理 REUSE)。
#   AVG=1         测试时另融一份多视角平均的参考 (ply_avg)。
#   FORCE=1       队列里已有 / 已有 checkpoint / 已有测试结果的行也照投 (train_umhpc.sh 会把旧目录归档后重训)。
#                 不加时: 队列里有同名作业 (含旧版本的 ablmv_<ID> 名字)、已有 model/latest.pth、复用链接、或目录最近
#                 60 分钟内有写入的行跳过; 只剩以前失败 / 取消留下的空目录的行照投。某个 sbatch 被拒 (例如作业数上限)
#                 时其余行照样投, 末尾逐行列出 已投 / 跳过 (原因) / 失败 (sbatch 报错); 有失败时退出码 1。
#   DRY=1         只打印, 不 sbatch。
#
# ---- 口径 (与 FULL = MVMDS_LAPE_S2_DTU_E10 完全相同) -----------------------------------------------
#   训练: DA3 在线特征, 单卡 batch 2, lr 3e-4, warmup 1000, warp 128x4, 5 视角, multi-scale, bf16,
#         deterministic, 种子 20260526 (+1000 per 种子编号); E10 = 135,480 步 ≈ 4.7 天 (自动续投), E5 ≈ 2.35 天。
#   测试: 22 个 DTU 测试 scan, 0.8 整幅, 5 视角; 点云融合 conf_last>0.55 + 动态几何一致性,
#         不做多视角平均 (CONF_KEEP_REF=-1) -> log/ablation_mv/<run>/ply_dypcd
#   汇总: python3 scripts/ablation/collect.py --suite mv   (-> log/ablation_mv/summary.{md,csv})
#   预设表与说明: ablation_mv.py (python3 ablation_mv.py --list), scripts/ablation_mv/{README,PLAN}.md
# =============================================================================
# 不用 set -e: 某个 sbatch 被拒 (例如 QOS / 账户的作业数上限) 时照样处理其余各行, 末尾逐行汇总原因。
set -uo pipefail
PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
if [[ ! -f "$PROJECT_DIR/ablation_mv.py" ]]; then
    echo "PROJECT_DIR=$PROJECT_DIR 不是仓库根目录 (没有 ablation_mv.py)" >&2
    exit 2
fi
cd "$PROJECT_DIR"
mkdir -p logs

# 预设 -> tier, 与 ablation_mv.py 的 EXPERIMENTS / TIER_EPOCHS 一致 (登录节点不跑 python;
# tests/test_ablation_mv_table.py 检查两边一致)
ORDER="NOMV NOSRC NOS2 NOS2NC NOGRU NOREF A0 REGION NOVIS CONCAT SRC1 SRC4 GRUDS CTR34 LOGIT ADPT NONCE DENS NOVM NOCAL SIG05 SIG2"
declare -A TIER=(
    [FULL]=1
    [NOMV]=1 [NOSRC]=1 [NOS2]=1 [NOS2NC]=1 [NOGRU]=1 [NOREF]=1 [A0]=1
    [REGION]=2 [NOVIS]=2 [CONCAT]=2 [SRC1]=2 [SRC4]=2 [GRUDS]=2
    [CTR34]=3 [LOGIT]=3 [ADPT]=3 [NONCE]=3 [DENS]=3 [NOVM]=3 [NOCAL]=3
    [SIG05]=4 [SIG2]=4
)
declare -A TIER_EPOCHS=([1]=10 [2]=10 [3]=5 [4]=5)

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
    EXPS=""
    for e in $ORDER; do
        for t in $TIERS; do
            [[ "${TIER[$e]}" == "$t" ]] && EXPS="$EXPS $e"
        done
    done
fi
for e in $EXPS; do
    [[ -n "${TIER[$e]:-}" ]] || { echo "不认识的预设 $e (可选: FULL $ORDER)" >&2; exit 2; }
done

epochs_of() {   # $1 = EXP -> epochs of its tier (EPOCHS=... overrides)
    if [[ -n "$EPOCHS_OVERRIDE" ]]; then echo "$EPOCHS_OVERRIDE"; else echo "${TIER_EPOCHS[${TIER[$1]}]}"; fi
}
run_name() {    # $1 = EXP, $2 = seed number, $3 = epochs
    if [[ "$2" == "1" ]]; then echo "ABLMV_$1_E$3"; else echo "ABLMV_$1_E$3_S$2"; fi
}
# 队列里的作业: "名字 作业号 状态"。名字按本脚本的 ablmv_<ID>_E<ep>[_S<n>], 也认更早版本的 ablmv_<ID>[_S<n>]
if ! QUEUED=$(squeue -u "$USER" -h -o "%j %i %T" 2>/dev/null); then
    echo "WARNING: squeue 不可用, 不检查队列里的重复作业" >&2
    QUEUED=""
fi
queued() {   # $1... = 作业名候选 -> "作业号 状态" (找不到则空)
    local n
    for n in "$@"; do
        awk -v n="$n" '$1 == n {print $2 " " $3; f = 1; exit} END {exit !f}' <<<"$QUEUED" && return 0
    done
    return 0
}
N_TRAIN=0
N_REUSE=0
N_TEST=0
OK_LIST=""
SKIP_LIST=""
FAIL_LIST=""
note() { echo "$2"; printf -v "$1" '%s\n  %s' "${!1}" "$2"; }   # $1 = 列表变量名, $2 = 一行

run_sbatch() {   # $1 = 标签 (run 名), 其余 = sbatch 参数; 失败不退出, 记进汇总
    local label=$1 out
    shift
    echo "sbatch $*"
    if [[ "$DRY" == "1" ]]; then
        printf -v OK_LIST '%s\n  %s' "$OK_LIST" "$label  [DRY]"
        return 0
    fi
    if out=$(sbatch "$@" 2>&1); then
        echo "    $out"
        printf -v OK_LIST '%s\n  %s' "$OK_LIST" "$label  job ${out##* }"
        return 0
    fi
    echo "    !! sbatch 失败: $out" >&2
    printf -v FAIL_LIST '%s\n  %s' "$FAIL_LIST" "$label  $(tr '\n' ' ' <<<"$out")"
    return 1
}

submit_train() {   # $1 = EXP, $2 = seed number, $3 = epochs [, $4 = REUSE_FROM]
    local r job legacy info dir recent extra=""
    r=$(run_name "$1" "$2" "$3")
    job="ablmv_${r#ABLMV_}"
    legacy="ablmv_$1$( [[ "$2" != "1" ]] && echo "_S$2" )"
    dir="log/experiments/$r"
    if [[ "$FORCE" != "1" ]]; then
        info=$(queued "$job" "$legacy")
        if [[ -n "$info" ]]; then
            note SKIP_LIST "跳过 $r: 队列里已有 (job $info)"
            return 0
        fi
        if [[ -L "$dir" ]]; then
            note SKIP_LIST "跳过 $r: 复用链接 -> $(readlink "$dir")"
            return 0
        fi
        if [[ -f "$dir/model/latest.pth" ]]; then
            note SKIP_LIST "跳过 $r: 已有 checkpoint 但没有作业在跑; 没训完就续训: FRESH=0 EXP=$1 SEED=$2 EPOCHS=$3 sbatch -J $job scripts/ablation_mv/train_umhpc.sh"
            return 0
        fi
        if [[ -d "$dir" ]]; then
            recent=$(find "$dir" -type f -mmin -60 -print -quit 2>/dev/null)
            if [[ -n "$recent" ]]; then
                note SKIP_LIST "跳过 $r: 没有 checkpoint, 但最近 60 分钟内有写入 ($recent), 可能有别的作业在用; 确认后 FORCE=1"
                return 0
            fi
            echo "$r: 目录是以前失败 / 取消的作业留下的 (没有 checkpoint, 没有作业), 重投; 训练脚本会先把它归档"
        fi
    fi
    [[ -n "${4:-}" ]] && extra=",REUSE_FROM=$4"
    if run_sbatch "$r" -J "$job" --export="ALL,EXP=$1,SEED=$2,EPOCHS=$3,AVG=$AVG$extra" scripts/ablation_mv/train_umhpc.sh; then
        if [[ -n "${4:-}" ]]; then N_REUSE=$((N_REUSE + 1)); else N_TRAIN=$((N_TRAIN + 1)); fi
    fi
    return 0
}

submit_test() {   # $1 = run name under log/experiments
    local r=$1 info
    if [[ "$FORCE" != "1" ]]; then
        if [[ -f "log/ablation_mv/$r/depth_cache/metrics.json" ]]; then
            note SKIP_LIST "跳过 $r 的测试: log/ablation_mv/$r 已有结果 (重测加 FORCE=1)"
            return 0
        fi
        info=$(queued "ablmv_test_${r#ABLMV_}")
        if [[ -n "$info" ]]; then
            note SKIP_LIST "跳过 $r 的测试: 队列里已有 (job $info)"
            return 0
        fi
    fi
    if run_sbatch "$r (测试)" -J "ablmv_test_${r#ABLMV_}" \
            --export="ALL,RUN_NAME=$r,ROOT=log/ablation_mv/$r,CONF_KEEP_REF=-1,AVG=$AVG" scripts/ablation/test_umhpc.sh; then
        N_TEST=$((N_TEST + 1))
    fi
    return 0
}

# ---- 1. 复用已有 run: 核对在作业里做
for pair in $REUSE; do
    id=${pair%%=*}
    src=${pair#*=}
    [[ "$id" != "$pair" && -n "$src" ]] || { echo "REUSE 写法: ID=run, 收到 '$pair'" >&2; exit 2; }
    [[ -n "${TIER[$id]:-}" ]] || { echo "REUSE 里不认识的预设 $id" >&2; exit 2; }
    SKIP="$SKIP $id"
    ep=$(epochs_of "$id")
    r=$(run_name "$id" 1 "$ep")
    if [[ -L "log/experiments/$r" && "$(readlink "log/experiments/$r")" == "$src" ]]; then
        echo "$r 已链接到 $src (以前复用过): 只补测试"
        submit_test "$r"
    elif [[ ! -d "log/experiments/$src" ]]; then
        if [[ "$id" == "FULL" ]]; then
            note SKIP_LIST "跳过 FULL 种子 #1: 没有 log/experiments/$src"
        else
            echo "REUSE: 没有 log/experiments/$src, $id 照常训练"
            SKIP=${SKIP% $id}
        fi
    else
        submit_train "$id" 1 "$ep" "$src"
    fi
done

# ---- 2. 训练
if [[ "$TRAIN" == "1" ]]; then
    SHORT=""
    for e in $EXPS; do
        [[ "$e" == "FULL" ]] && continue      # FULL 种子 #1 = MVMDS_LAPE_S2_DTU_E10, 只复用
        if [[ " $SKIP " == *" $e "* ]]; then
            echo "$e: 走复用 / SKIP, 不在这里投训练"
            continue
        fi
        ep=$(epochs_of "$e")
        submit_train "$e" 1 "$ep"
        [[ "$ep" != "10" && " $SHORT " != *" $ep "* ]] && SHORT="$SHORT $ep"
    done
    for ep in $SHORT; do    # 短程行的同配方对照
        if [[ " $SKIP " == *" FULL_E$ep "* ]]; then
            note SKIP_LIST "跳过 ABLMV_FULL_E$ep: SKIP"
            continue
        fi
        submit_train FULL 1 "$ep"
    done
    if [[ "$SEEDS" == "1" ]]; then
        for s in 2 3; do
            submit_train FULL "$s" 10
        done
    fi
fi
# ---- 3. 汇总
D=$( [[ "$DRY" == "1" ]] && echo "[DRY] " )
echo
echo "======================== 汇总 ========================"
echo "${D}已投: 训练 $N_TRAIN, 复用核对 $N_REUSE (不可复用时同一作业改为训练), 测试 $N_TEST${OK_LIST}"
[[ -n "$SKIP_LIST" ]] && echo "跳过:${SKIP_LIST}"
if [[ -n "$FAIL_LIST" ]]; then
    echo "sbatch 失败:${FAIL_LIST}"
    if grep -qiE "QOSMax|AssocMax|MaxSubmit|MaxJobs|limit" <<<"$FAIL_LIST"; then
        echo "看起来是 QOS / 账户的作业数上限。查看上限:  sacctmgr -n show qos long format=Name%12,MaxSubmitPU,MaxJobsPU,MaxTRESPU%30"
        echo "等前面的作业结束、名额空出来后, 原样再执行同一条命令: 已投 / 在队列里 / 已有 checkpoint 的行会自动跳过。"
    fi
fi
echo "查看: squeue -u \$USER ;  日志: logs/ablmv_<ID>_E<ep>_<jobid>.out ;  汇总: python3 scripts/ablation/collect.py --suite mv"
[[ -z "$FAIL_LIST" ]]
