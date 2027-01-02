#!/bin/bash
# =============================================================================
# lape_s2 第二次 BlendedMVS + DTU 混合训练 (mix2): 从训完 10 epoch 的 DTU 权重重新开始。
# 这是投递器, 在登录节点直接 bash; 训练本体仍是 scripts/train_lape_s2_mix_umhpc.sh (配置与第一次 mix 相同)。
#
#   cd /scr/user/qinglong/projects/lapemvs && git checkout dev && git pull
#   bash scripts/train_lape_s2_mix2_umhpc.sh
#
#   DRY_RUN=1 bash scripts/train_lape_s2_mix2_umhpc.sh     # 只检查并打印 sbatch 命令, 不投
#
# 与第一次 mix 的区别只有起点和名字:
#   mix   MVMDS_LAPE_S2_MIX_E10    起点 = 12-21 的 DTU latest.pth (当时只到 step ~86k / 135,480)
#   mix2  MVMDS_LAPE_S2_MIX2_E10   起点 = 续训完成后的 DTU latest.pth (step 135,480)
# 只取权重: 新优化器, step 从 0 开始, lr 1e-4, warmup 500, cosine, 10 epoch = 169,040 步。
# 第一次 mix 的目录不读也不写。
#
# 时间: 第一次 mix 实测 2.4 s/步 -> 约 113 小时 (4.7 天), 即两个 3 天作业, 到时限自动续投。
# 中断后重跑同一条命令即可: 本 run 已有 latest.pth 时自动续训, 没有才从 DTU 权重开始。
# 作业开头会检查起点是否训完 (step >= max_steps), 没训完就退出; 确认要用未训完的权重: REQUIRE_INIT_DONE=0。
#
# 输出: log/experiments/MVMDS_LAPE_S2_MIX2_E10/, logs/mvmds_lape_s2_mix2_<jobid>.out|.err
# =============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$ROOT/train_blended.py" ]] || ROOT=${SLURM_SUBMIT_DIR:-$ROOT}     # 被 sbatch 时脚本在 slurm 的 spool 目录里
[[ -f "$ROOT/train_blended.py" ]] || { echo "找不到仓库根目录 (没有 train_blended.py): $ROOT" >&2; exit 2; }
cd "$ROOT"
mkdir -p logs

# 名字写死, 不读环境变量, 免得 shell 里残留的 RUN_NAME 写进第一次 mix 的目录
RUN_NAME=MVMDS_LAPE_S2_MIX2_E10
JOB_NAME=mvmds_lape_s2_mix2
INIT_CKPT=/scr/user/qinglong/projects/lapemvs/log/experiments/MVMDS_LAPE_S2_DTU_E10/model/latest.pth
LATEST="log/experiments/$RUN_NAME/model/latest.pth"

# 两个作业同时写同一个 run 目录会互相覆盖 checkpoint
QUEUED=$(squeue -h -u "$(id -un)" -n "$JOB_NAME" -o "%i %T" 2>/dev/null || true)
if [[ -n "$QUEUED" ]]; then
    echo "队列里已有同名作业 $JOB_NAME, 不重复投: $QUEUED" >&2
    exit 2
fi
[[ -f "$INIT_CKPT" ]] || { echo "找不到起点权重: $INIT_CKPT" >&2; exit 2; }

if [[ -f "$LATEST" ]]; then
    FRESH=0
    echo "续训: $(ls -la "$LATEST")"
else
    FRESH=1
    echo "新训练, 起点: $(ls -la "$INIT_CKPT")"
fi

CMD=(sbatch --parsable --job-name="$JOB_NAME"
     --export="ALL,FRESH=$FRESH,CHAIN=0,RUN_NAME=$RUN_NAME,INIT_CKPT=$INIT_CKPT,REQUIRE_INIT_DONE=${REQUIRE_INIT_DONE:-1}"
     scripts/train_lape_s2_mix_umhpc.sh)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN: ${CMD[*]}"
    exit 0
fi
if ! jid=$("${CMD[@]}" 2>&1); then
    echo "sbatch 失败: $jid" >&2
    exit 1
fi
jid=${jid##*$'\n'}                         # sbatch 若先打印警告, 只取最后一行的作业号
echo "已投递 job=$jid  run=$RUN_NAME  -> logs/${JOB_NAME}_${jid}.out"
echo "确认起点: grep -E '=== init|\[init\]|\[resume\]|max_steps' logs/${JOB_NAME}_${jid}.out"
