#!/bin/bash
# =============================================================================
# Tanks-and-Temples 推理 + 融合: lape_s2 混合微调权重。投递器 (在登录节点直接 bash, 不要 sbatch)。
# 融合口径 = DTU 上 "LAPE_S2 不平均" (0.3085 / 0.2463 / 0.2774): MonoMVSNet 动态几何一致性,
#   conf_last > 0.55, 但永不做多视角平均 (CONF_KEEP_REF=-1, 每个点都用参考视角自己的深度)。
#   1. 推理 + 不平均融合 (主结果)                                          -> $OUT/ply/<Scene>.ply
#   2. 可选 AVG=1: 依赖 1 成功后只重融合, MonoMVSNet 原配置 (conf>0.75 保留参考深度,
#      其余多视角平均; DTU 上 0.2874) 作对照                                -> $OUT/ply_avg/<Scene>.ply
#
#   cd <仓库根目录> && git pull && mkdir -p logs
#   bash scripts/test_tnt_lape_s2_umhpc.sh                                     # 默认 MVMDS_LAPE_S2_MIX_E10 的 latest.pth
#   CKPT=log/experiments/MVMDS_LAPE_S2_DTU_E10/model/latest.pth bash scripts/test_tnt_lape_s2_umhpc.sh   # 对照: 纯 DTU 权重
#   SCENES="intermediate/Family advanced/Temple" bash scripts/test_tnt_lape_s2_umhpc.sh            # 子集
#   AVG=1 bash scripts/test_tnt_lape_s2_umhpc.sh                               # 另出一份平均融合对照
#   SCENES="training/Barn training/Ignatius" GT_ROOT=/path/tnt_eval_gt bash ...   # training 场景顺带离线 F-score
#
# 推理设置 (test_tt_moa.py): 整幅 1920x1080, NUM_VIEWS=7, 源视角按 pair.txt 顺序 (前 2 个做单目 warp),
#   网络结构按 checkpoint 快照重建 (mvmono lape_s2, DA3 在线, 无需 DA3 缓存), 深度 = depth_full。
#   逐视角 NPZ 缓存在 $OUT/depth/, 中断后原样重投会跳过已完成的视角和 PLY;
#   事后补对照: 再跑一次 AVG=1, 第 1 个作业会跳过已有的 NPZ 和 PLY, 实际只多出平均融合。
# 没有本地 GT 的 intermediate / advanced: 把 <Scene>.ply 和数据集自带的 <Scene>.log 上传 T&T 官网打分。
# 其余环境变量 (TNT_ROOT, RESIZE, CONF, FUSE_WORKERS, EVAL_WORKERS ...) 原样传给 test_tnt_umhpc.sh。
# =============================================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p logs

export CKPT=${CKPT:-log/experiments/MVMDS_LAPE_S2_MIX_E10/model/latest.pth}
export TAG=${TAG:-$(basename "$(dirname "$(dirname "$CKPT")")")}
export NUM_VIEWS=${NUM_VIEWS:-7}
export RESIZE=${RESIZE:-1.0}
export CONF=${CONF:-0.55}
export OUT=${OUT:-log/tnt/${TAG}_v${NUM_VIEWS}_r${RESIZE}}
AVG=${AVG:-0}
[[ -f "$CKPT" ]] || { echo "CKPT 不存在: $CKPT (混合训练还没完成? 或 CKPT=... 指定)" >&2; exit 2; }

j1=$(sbatch --parsable --job-name="tnt_${TAG}" \
     --export=ALL,PHASE=all,CONF_KEEP_REF=-1,PLY_DIR=$OUT/ply scripts/test_tnt_umhpc.sh)
echo "推理+不平均融合 job=$j1  ckpt=$CKPT  conf>$CONF  -> $OUT/ply   (logs/tnt_${TAG}_${j1}.out)"
if [[ "$AVG" == "1" ]]; then
    j2=$(sbatch --parsable --job-name="tnt_${TAG}_avg" --dependency=afterok:$j1 \
         --export=ALL,PHASE=fuse,CONF_KEEP_REF=0.75,PLY_DIR=$OUT/ply_avg scripts/test_tnt_umhpc.sh)
    echo "平均融合对照   job=$j2  (等 $j1 成功)        -> $OUT/ply_avg (logs/tnt_${TAG}_avg_${j2}.out)"
fi
