#!/bin/bash
# =============================================================================
# T&T 推理: lape_s2 第一次 mix 的 best.pth (训满后验证误差最低的一份, step 135,232), new_pair,
#   MonoMVSNet 的 21 视角设置和图像尺寸。DTU overall: best 0.2749, 训满的 latest 0.2797。
# 这是投递器, 在登录节点直接 bash; 推理本体是 scripts/test_tnt_mix_a100.sh (单卡 A100, 只推理)。
#
#   cd /scr/user/qinglong/projects/lapemvs && git checkout dev && git pull
#   bash scripts/test_tnt_mix_full_umhpc.sh
#
#   DRY_RUN=1 bash scripts/test_tnt_mix_full_umhpc.sh                                  # 只检查并打印命令, 不投
#   SCENES="intermediate/Family advanced/Temple" bash scripts/test_tnt_mix_full_umhpc.sh   # 只跑部分场景
#
# 权重   log/experiments/MVMDS_LAPE_S2_MIX_E10/model/best.pth; 作业开头检查 step, 不是 135,232 就退出。
# 视角   $TNT_ROOT/new_pair/<split>/<Scene>/new_pair.txt; 该文件每张图 19 个源视角, 实际 20 个视角。
# 输出   log/tnt/MVMDS_LAPE_S2_MIX_E10_best_step135232_v21_newpair_monosize/  (与其他步数的结果分开, 约 130 GB)
# 时间   估计 5-6 小时, 时限 8 小时。中断或超时后重跑同一条命令, 已有的深度会跳过。
# 推理成功后用 CPU 作业融合打包, 投递成功时会打印那条命令。
# =============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$ROOT/test_tt_moa.py" ]] || { echo "找不到仓库根目录 (在登录节点用 bash 运行, 不要 sbatch)" >&2; exit 2; }
cd "$ROOT"
mkdir -p logs

# 全部写死, 不读环境变量, 免得 shell 里残留的 CKPT / OUT / NUM_VIEWS 混进来
RUN=MVMDS_LAPE_S2_MIX_E10
JOB_NAME=tnt_s2_mix_best
STEP=135232
CKPT=/scr/user/qinglong/projects/lapemvs/log/experiments/$RUN/model/best.pth
TNT_ROOT=/scr/user/qinglong/dataset/TanksandTemples
OUT=log/tnt/${RUN}_best_step${STEP}_v21_newpair_monosize

# 两个作业同时写同一个深度目录会互相覆盖
QUEUED=$(squeue -h -u "$(id -un)" -n "$JOB_NAME" -o "%i %T" 2>/dev/null || true)
[[ -z "$QUEUED" ]] || { echo "队列里已有同名作业 $JOB_NAME, 不重复投: $QUEUED" >&2; exit 2; }
[[ -f "$CKPT" ]] || { echo "找不到权重: $CKPT" >&2; exit 2; }
[[ -d "$TNT_ROOT/new_pair" ]] || { echo "找不到 $TNT_ROOT/new_pair" >&2; exit 2; }

echo "权重: $(ls -la "$CKPT")"
echo "场景: ${SCENES:-全部 14 个}"
[[ ! -d "$OUT/depth" ]] || echo "续跑: $OUT 已有 $(find "$OUT/depth" -name '[0-9]*.npz' | wc -l) 个视角"

CMD=(sbatch --parsable --job-name="$JOB_NAME"
     --export="ALL,EXPECT_STEP=$STEP,CKPT=$CKPT,OUT=$OUT,TNT_ROOT=$TNT_ROOT,PAIR_ROOT=$TNT_ROOT/new_pair,NUM_VIEWS=21,MONO_SIZE=1"
     scripts/test_tnt_mix_a100.sh)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN: ${CMD[*]}"
    exit 0
fi
if ! jid=$("${CMD[@]}" 2>&1); then
    echo "sbatch 失败: $jid" >&2
    exit 1
fi
jid=${jid##*$'\n'}                         # sbatch 若先打印警告, 只取最后一行的作业号
echo "已投递 job=$jid  -> logs/${JOB_NAME}_${jid}.out"
echo "融合 (CPU 作业, 现在就可以投, 推理成功后才会开始):"
echo "  ${SCENES:+SCENES=\"$SCENES\" }OUT=$OUT sbatch --dependency=afterok:$jid scripts/fuse_tnt_monomvsnet_umhpc.sh"
