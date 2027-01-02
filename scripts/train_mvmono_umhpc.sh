#!/bin/bash -l
#SBATCH --job-name=mvm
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
# 多视角单目先验 (mvmono) —— DTU 从头训练 (umhpc 单卡 A100-80GB, sbatch 提交), 一个作业训练一个分支。
#
#   cd <本 checkout 的根目录> && git checkout dev && git pull && mkdir -p logs
#   bash scripts/submit_mvmono_all.sh                                     # 三个分支各投一个单卡作业 (推荐)
#   BRANCH=lape sbatch --job-name=mvmds_lape scripts/train_mvmono_umhpc.sh  # 只训练 LAPE 分支
#   BRANCH=gru  sbatch --job-name=mvmds_gru  scripts/train_mvmono_umhpc.sh  # 只训练 ConvGRU 分支
#   BRANCH=lape_s2 sbatch --job-name=mvmds_lape_s2 scripts/train_mvmono_umhpc.sh  # 只训练 stage-2 两遍的 LAPE 分支
#   EPOCHS=1 RUN_NAME=MVMDS_GRU_E1 BRANCH=gru sbatch --job-name=mvmds_gru scripts/train_mvmono_umhpc.sh   # 先看速度/显存
#   MV_AGG=concat BRANCH=gru sbatch --job-name=mvm_gru scripts/train_mvmono_umhpc.sh   # 旧的固定槽位拼接
#   DW=on BRANCH=lape sbatch --job-name=mvmdsdw_lape scripts/train_mvmono_umhpc.sh     # + stage-1 MVS 假设降权 (第 2b 点)
#
# RUN_NAME 默认: MV_AGG=deepsets -> MVMDS_<BRANCH>_DTU_E10, concat -> MVM_<BRANCH>_DTU_E10 (与 12-10 的作业同名);
#   DW=on 时前缀再加 DW (MVMDSDW_<BRANCH>_DTU_E10 / MVMDW_...)。
# 续训 (FRESH=0) 且没给 MV_AGG / DW 时, 按该 run 的 config.json 取; 快照里没有 mono_agg = deepsets 之前的
#   run = concat, 没有 dw 的 run = 不降权。
#
# 网络 (base/config_moa.MVMonoConfig, models/moa/mv_mono.py, 三个分支共用到 stage 1 为止):
#   1 DA3 头在 ref + pair.txt 前 2 个源视角上推理单目深度 (DTU 训练不打乱源视角: 视角 1, 2 就是 top-2);
#     stage 1 第一遍 (纯匹配) -> 置信度头 + RAC 选锚点, ref 单目用一个全局仿射对齐 (RAC 主模型,
#     不分区域, 避免边缘断裂);
#     每个源视角: 锚点投影到源视角预对齐 -> z-buffer warp 到 ref 的 stage-1 网格 -> 可视过滤
#     (足够多的前表面点 + 遮挡检测: 用第一遍 MVS 深度和 ref 对齐单目两个代理, 两者都判遮挡才剔除)
#     -> 在 ref 网格上与锚点对齐 (每个视角一个全局仿射);
#   2 单目体积进 stage-1 UNet 的方式 (MV_AGG, 三个分支相同):
#     MV_AGG=deepsets (默认): 每个视角一个元素 [高斯 bin 质量 g (sigma = 1 个 stage-1 bin),
#         假设相对该视角单目的带符号偏移 z (单位 sigma, 截断 ±8), 有效 m, 是否 ref];
#         共享的两层 3x3x3 conv3d (8 通道) 逐视角编码 -> 对视角做 masked mean + masked max
#         (无效视角不参与, 而不是当 0 平均进去) + 有效视角比例 = 17 通道,
#         与 stage-1 cost volume 拼接 -> 新的 3D UNet -> 新的概率体与 stage-1 深度;
#     MV_AGG=concat (旧, 12-10 的 MVM_* 作业): 3 个高斯 + 2 个 "源 - ref" 深度差 (bin, 截断 ±8)
#         + 每个视角的有效通道, 按固定槽位拼接;
#     lape_s2 的 stage-2 单目体积不受 MV_AGG 影响 (仍是固定槽位);
#  2b DW=on (mvmono.dw, 默认 off): stage 1 降低第一遍 MVS 深度 y 所在假设的权重。
#     s = s_A * min(1, max(1 - r, 无源) + 0.25 * s_B):
#       s_A = |y - ref 单目| 软阈值 2 bin; r = 第一遍置信度; 无源 = cost volume 所有假设都没有源视角;
#       s_B = 源视角单目与 ref 单目一致而 y 不一致 (比值软阈值 3), 只作加分 (T&T Auditorium ref35 右侧
#             地面/墙面: 匹配源视角和单目源视角都看不到, 只能靠 ref 单目, 见 uprmvs01 test36);
#     q = (1 - s) P_A + s M (M = 各有效视角单目高斯的平均) 与 s 一起作为 2 个通道接进 stage-1 UNet;
#     DW_LOGIT=on (默认) 时 stage-1 logits 再加 gamma * clamp(log q - log P_A, ±4) (gamma 可学习, 初值 1,
#     tensorboard 记作 mv_dw_gamma; 另有 mv_dw_frac / mv_dw_s_mean / mv_dw_mvs_wrong / mv_dw_mono_closer);
#   3 三个分支的 stage 2-4 都逐级传递单目 (mvmono.carry_mono, 照 M2Depth 复用上一级的 D^mono_K):
#     每次过渡从上一级调整后的最终单目开始, 不再把原始 DA3 重采样后重新 RAC 对齐; 上采样到下一级
#     网格时加上 DA3 的亚网格细节 (乘以已累计的局部尺度)。
#     BRANCH=lape: stage 2-4 走 LAPE (专家 + LAPE-GRU 专家 + 法向证据 + 先验 adapter + gamma 融合)
#                  + 1/2 分辨率精修; 第 1 级从 stage-1 全局对齐的单目开始, 之后每级从上一级专家
#                  (单目部分) 混合均值开始, 锚点统计用恒等模型 (不重拟合);
#     BRANCH=gru:  完全不用 LAPE; 每次过渡 (->stage 2/3/4) 一个 ConvGRU (4/3/2 步), 输入照 M2Depth 的
#                  MVS-GA: G^mvs = [父级 cost volume, 概率体 PV, |PV 沿深度二阶差分|] (编码一次)
#                  + (MVS 深度, CasMVSNet 置信度) + 当前单目深度 (编码 + 原值旁路), 深度都用父级窗口的
#                  bin 坐标; 迭代更新单目的中心化仿射 (alpha, b~), 起点 = 上一级 GRU 的最终单目
#                  (第一次过渡 = stage-1 全局对齐的单目);
#                  抬升到子分辨率 DA3 后作为下一级窗口中心; stage 2-4 是纯 MVS 解码 + 同样的精修。
#     BRANCH=lape_s2: 和 lape 相同, 但 stage 2 也走两遍 (两个 3D UNet, 参数不共享):
#                  LAPE 第 1 级给出 stage-2 窗口和传递的单目 -> stage-2 第一遍 (纯匹配 UNet) ->
#                  在 stage-2 分辨率上用这个深度做 RAC, 原始 DA3 重新全局仿射得到 mono1, 源视角同样
#                  warp/对齐 -> [gain * mono1 的高斯, 传递单目的高斯, 源 - mono1 深度差, 有效通道]
#                  与 stage-2 cost volume 拼接 -> 第二个 UNet -> stage 2 (这一级不做 LAPE 融合);
#                  gain 可学习, 初值 0.2 (mvmono.s2_global_gain), tensorboard 记作 mv2_global_gain;
#                  LAPE 第 2 级用第二遍的 PV 和 stage-2 cost volume; stage 3-4 与 lape 相同。
#   三个分支的 RUN_NAME / tensorboard / checkpoint / slurm 日志 / stop-file 全部分开, 可以同时跑。
#   必须从 step 0 训练 (多了 stage-1 / stage-2 3D UNet 和新模块, 旧 checkpoint 不能续训)。
#
# 单卡: 普通 python 进程 (不经 torchrun, 超时退出码 124 才能原样传回); batch 2, lr 3e-4 (与 LAPE-GRU 同口径)。
#   每 epoch 13,548 步, 10 epoch 135,480 步, 远超 3 天时限, 靠自动续投接力。速度/显存以日志 eta / mem 为准。
# 双卡: NPROC=2, torchrun 一卡一进程, 每卡 batch 2 (全局 4), lr 按 sqrt 缩放; 资源由投递命令给 (scripts/train_lape_s2_2gpu_umhpc.sh)。
#
# 超时自动续投: slurm 在超时前 15 分钟发 USR1, 跑完当前 step 后保存 latest.pth 并退出;
#   脚本识别 stop-file 后以 FRESH=0 重投本脚本 (BRANCH / RUN_NAME / 作业名保持不变)。
#   手动续训: FRESH=0 BRANCH=gru RUN_NAME=MVMDS_GRU_DTU_E10 sbatch --job-name=mvmds_gru scripts/train_mvmono_umhpc.sh
#
# 输出: log/experiments/$RUN_NAME/{model/{latest,best}.pth, tensorboard, config.json}
#       logs/<作业名>_<jobid>.out / .err
# 训完: RUN_NAME=MVMDS_GRU_DTU_E10 CKPT=log/experiments/MVMDS_GRU_DTU_E10/model/latest.pth \
#       sbatch scripts/test_lape_dtu_umhpc.sh      (test_moa.py 按 checkpoint 快照重建分支)
# =============================================================================

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
if [[ ! -f "$PROJECT_DIR/train_moa.py" ]]; then
    echo "PROJECT_DIR=$PROJECT_DIR 不像是本仓库的根目录 (没有 train_moa.py); 请在仓库根目录 sbatch" >&2
    exit 2
fi
cd "$PROJECT_DIR"

BRANCH=${BRANCH:-}
if [[ "$BRANCH" != "lape" && "$BRANCH" != "gru" && "$BRANCH" != "lape_s2" ]]; then
    echo "BRANCH 必须是 lape / gru / lape_s2 (现在是 '${BRANCH}'), 例如: BRANCH=gru sbatch --job-name=mvm_gru $0" >&2
    exit 2
fi
BRANCH_UC=$(echo "$BRANCH" | tr '[:lower:]' '[:upper:]')
MV_AGG=${MV_AGG:-}                       # deepsets | concat; 空 = 新 run 用 deepsets, 续训沿用该 run 的快照
if [[ -n "$MV_AGG" && "$MV_AGG" != "deepsets" && "$MV_AGG" != "concat" ]]; then
    echo "MV_AGG 必须是 deepsets / concat (现在是 '${MV_AGG}')" >&2
    exit 2
fi
DW=${DW:-}                               # on | off; 空 = 新 run 关, 续训沿用该 run 的快照
DW_LOGIT=${DW_LOGIT:-}                   # on | off; 空 = on (续训沿用快照)
for v in DW DW_LOGIT; do
    if [[ -n "${!v}" && "${!v}" != "on" && "${!v}" != "off" ]]; then
        echo "$v 必须是 on / off (现在是 '${!v}')" >&2
        exit 2
    fi
done
RUN_PREFIX=MVMDS
[[ "$MV_AGG" == "concat" ]] && RUN_PREFIX=MVM
[[ "$DW" == "on" ]] && RUN_PREFIX=${RUN_PREFIX}DW
RUN_NAME=${RUN_NAME:-${RUN_PREFIX}_${BRANCH_UC}_DTU_E10}
JOB_NAME=${SLURM_JOB_NAME:-$(echo "$RUN_PREFIX" | tr '[:upper:]' '[:lower:]')_$BRANCH}
EPOCHS=${EPOCHS:-10}
STEPS=${STEPS:-0}                        # >0 则按步数跑 (覆盖 EPOCHS); 0 = 按 EPOCHS
WARP_CHANNELS=${WARP_CHANNELS:-128,128,128,128}
NPROC=${NPROC:-1}                        # 显卡数 = 训练进程数; >1 走 torchrun (申请的 --gres 要对应)
PER_GPU_BATCH=${PER_GPU_BATCH:-2}
GLOBAL_BATCH=$((NPROC * PER_GPU_BATCH))
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-4}
NUM_VIEWS=${NUM_VIEWS:-5}                # ref + 4 源视角做匹配, 其中前 MV_NUM_SRC 个源视角另做单目
MV_NUM_SRC=${MV_NUM_SRC:-2}
MV_GRU_ITERS=${MV_GRU_ITERS:-4,3,2}      # 只对 BRANCH=gru 生效: 过渡 ->stage 2/3/4 的迭代步数
REFINE=${REFINE:-on}                     # 末级 1/2 分辨率精修 (三个分支相同)
NUM_WORKERS=${NUM_WORKERS:-8}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
VAL_INTERVAL=${VAL_INTERVAL:-2000}       # 另外每个 epoch 末都验证一次
CKPT_INTERVAL=${CKPT_INTERVAL:-1000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
KEEP_EPOCH_CKPTS=${KEEP_EPOCH_CKPTS:-0}  # 1 = 每个 epoch 末另存 epoch_XX.pth (只含权重)
SEED=${SEED:-20260526}
DETERMINISTIC=${DETERMINISTIC:-1}
DA3_RES=${DA3_RES:-518}
FRESH=${FRESH:-1}                        # 1 = 新 run (归档同名旧目录, --resume off); 0 = 续训
CHAIN=${CHAIN:-0}
RESUME_REWARM=${RESUME_REWARM:-0}       # >0: latest.pth 只含权重 (由 best.pth 复制) 时也续训, 新 AdamW + 前 N 步 lr 重新预热
MAX_CHAIN=${MAX_CHAIN:-6}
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

RUN_DIR="log/experiments/$RUN_NAME"
if [[ -z "$MV_AGG" ]]; then
    MV_AGG=deepsets
    if [[ "$FRESH" != "1" && -f "$RUN_DIR/config.json" ]]; then
        # 续训沿用该 run 训练时的聚合方式 (否则 train_moa 的结构检查会拒绝续训)
        MV_AGG=$(python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("mvmono", {}).get("mono_agg", "concat"))' "$RUN_DIR/config.json")
        echo "=== 续训: $RUN_DIR/config.json -> MV_AGG=$MV_AGG ==="
    fi
fi
if [[ -z "$DW" || -z "$DW_LOGIT" ]]; then
    D_DW=off
    D_LOGIT=on
    if [[ "$FRESH" != "1" && -f "$RUN_DIR/config.json" ]]; then
        # 续训沿用该 run 的降权开关 (快照里没有 = 12-11 之前的 run = 不降权)
        read -r D_DW D_LOGIT < <(python -c 'import json, sys; m = json.load(open(sys.argv[1])).get("mvmono", {}); print("on" if m.get("dw", False) else "off", "on" if m.get("dw_logit", True) else "off")' "$RUN_DIR/config.json")
        echo "=== 续训: $RUN_DIR/config.json -> DW=$D_DW DW_LOGIT=$D_LOGIT ==="
    fi
    DW=${DW:-$D_DW}
    DW_LOGIT=${DW_LOGIT:-$D_LOGIT}
fi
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
    # 续训却没有 latest.pth 时 train_moa 会从 step 0 开训并写进同一目录; 宁可报错
    if [[ ! -f "$RUN_DIR/model/latest.pth" && "${ALLOW_EMPTY_RESUME:-0}" != "1" ]]; then
        echo "FRESH=0 但找不到 $RUN_DIR/model/latest.pth (RUN_NAME 对吗?); 确要从头开始请用 FRESH=1" >&2
        exit 2
    fi
fi

GIT_SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
echo "=================================================================="
echo " mvmono DTU  branch=$BRANCH  run=$RUN_NAME  job=${SLURM_JOB_ID:-manual} ($JOB_NAME)  host=$(hostname)"
echo " git=${GIT_SHA:0:12}  dirty=$([[ -n $(git status --porcelain 2>/dev/null) ]] && echo yes || echo no)  chain=$CHAIN/$MAX_CHAIN  fresh=$FRESH  resume=$RESUME"
echo " epochs=$EPOCHS steps=$STEPS per_gpu_batch=$PER_GPU_BATCH global_batch=$GLOBAL_BATCH gpus=$NPROC views=$NUM_VIEWS"
echo " mono src views=$MV_NUM_SRC  agg=$MV_AGG  dw=$DW (logit $DW_LOGIT)  gru_iters=$MV_GRU_ITERS (gru only)  refine=$REFINE  warp=$WARP_CHANNELS da3_res=$DA3_RES"
echo " lr=$LR warmup=$WARMUP_STEPS seed=$SEED"
echo "=================================================================="
nvidia-smi -L || true
python - "$PER_GPU_BATCH" "$NPROC" <<'PY' || exit 1
import sys, torch
from base.config import ProjectPaths
if not torch.cuda.is_available() or torch.cuda.device_count() < int(sys.argv[2]):
    sys.exit(f"可见 GPU {torch.cuda.device_count()} 张 —— 这个作业需要 --gres=gpu:{sys.argv[2]}")
for i in range(int(sys.argv[2])):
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
    --name "$RUN_NAME"
    --moa on --lape on --feat-backbone da3 --da3-process-res "$DA3_RES"
    --mv-mono "$BRANCH" --mv-num-src "$MV_NUM_SRC" --mv-agg "$MV_AGG" --mv-gru-iters "$MV_GRU_ITERS" --refine "$REFINE"
    --mv-dw "$DW" --mv-dw-logit "$DW_LOGIT"
    --warp-channels "$WARP_CHANNELS"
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
    --ckpt-interval "$CKPT_INTERVAL"
    --resume "$RESUME"
    --resume-rewarm "$RESUME_REWARM"
)
if [[ "$STEPS" -gt 0 ]]; then
    args+=(--max-steps "$STEPS")
else
    args+=(--epochs "$EPOCHS")
fi
[[ "$DETERMINISTIC" == "1" ]] && args+=(--deterministic)
[[ "$KEEP_EPOCH_CKPTS" == "1" ]] && args+=(--keep-epoch-ckpts)

# 每个分支 / 作业自己的 stop-file: 两个分支同时跑时互不触发
STOP_FILE=$(mktemp "$PROJECT_DIR/logs/${JOB_NAME}_stop_${SLURM_JOB_ID:-manual}.XXXXXX")
rm -f "$STOP_FILE"
# 分开打印: USR1 = 到时限前 15 分钟; TERM = 被 scancel / 管理员 / 集群策略终止 (原因看 sacct 的 State)
trap 'echo "=== $(date "+%F %T") 收到 USR1 (接近时限), 请求存档 ==="; touch "$STOP_FILE"' USR1
trap 'echo "=== $(date "+%F %T") 收到 TERM (作业被外部终止), 请求存档 ==="; touch "$STOP_FILE"' TERM
if (( NPROC > 1 )); then
    # 不向 torchrun 发 USR1 (会直接终止 launcher): 所有 rank 看到 stop-file 后同步存档, 正常退出
    LAUNCH=(python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$NPROC" --max-restarts=0 train_moa.py)
else
    LAUNCH=(python train_moa.py --device cuda:0)
fi
"${LAUNCH[@]}" "${args[@]}" --stop-file "$STOP_FILE" &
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
        echo "=== 已续投 $CHAIN 次 (MAX_CHAIN=$MAX_CHAIN), 不再自动续投; 手动: FRESH=0 BRANCH=$BRANCH MV_AGG=$MV_AGG DW=$DW DW_LOGIT=$DW_LOGIT RUN_NAME=$RUN_NAME sbatch --job-name=$JOB_NAME $0 ===" >&2
        exit 1
    fi
    NEXT=$((CHAIN + 1))
    echo "=== 超时存档完成, 续投第 $NEXT 次 ==="
    # 带逗号的值不能写进 --export: slurm 按逗号切分, WARP_CHANNELS=128,128,128,128 到了续投作业里只剩 128,
    # train_moa 会直接退出 (12-18 的 lape_s2 停在 71.7 h 没有接上, 与此吻合)。改为 export 到环境, 由 --export=ALL 原样带过去。
    export WARP_CHANNELS MV_GRU_ITERS
    RES=()                               # 多卡时文件头里的单卡资源不够, 续投要重新写明
    (( NPROC > 1 )) && RES=(--gres=gpu:"$NPROC" --cpus-per-task=$((16 * NPROC)) --mem=$((48 * NPROC))G)
    sbatch --job-name="$JOB_NAME" ${RES[@]+"${RES[@]}"} \
        --export=ALL,FRESH=0,CHAIN=$NEXT,NPROC=$NPROC,KEEP_EPOCH_CKPTS=$KEEP_EPOCH_CKPTS,BRANCH=$BRANCH,RUN_NAME=$RUN_NAME,PER_GPU_BATCH=$PER_GPU_BATCH,LR=$LR,EPOCHS=$EPOCHS,STEPS=$STEPS,DA3_RES=$DA3_RES,NUM_VIEWS=$NUM_VIEWS,MV_NUM_SRC=$MV_NUM_SRC,MV_AGG=$MV_AGG,DW=$DW,DW_LOGIT=$DW_LOGIT,REFINE=$REFINE,SEED=$SEED,RESUME_REWARM=$RESUME_REWARM \
        "$PROJECT_DIR/scripts/train_mvmono_umhpc.sh"
    exit 0
fi
echo "=== train_moa.py 退出码 $RC ==="
exit $RC
