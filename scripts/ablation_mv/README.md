# lape_s2 (多视角单目先验) 消融实验手册

对象：当前论文模型 **LAPE_S2** = `mvmono` 的 `lape_s2` 分支（run `MVMDS_LAPE_S2_DTU_E10`）。
单视角 LAPE 的旧消融（A0/A1/B4–B10，`ablation.py`，`scripts/ablation/`）不变；这里只测 LAPE_S2 的模块。
**完整链路（模块拆解、顺序与闸门、指标、判读规则、预算、论文呈现、还缺的代码）见 `PLAN.md`**；本文件是操作手册。

## 0. 前提

1. **FULL = `scripts/train_mvmono_umhpc.sh BRANCH=lape_s2` 的配方**，种子 #1 就是 `MVMDS_LAPE_S2_DTU_E10`。
   它需要先用 `scripts/train_lape_s2_resume_umhpc.sh` 续训到 10 epoch（135,480 步）；所有行都和
   **训完的** FULL 比。
2. 每行从头训练，和 FULL **只差一个模块**。`ablation_mv.py` 在训练开始时打印该行的开关；
   本地已核对：每个预设的结构快照与 FULL 的差异正好是表里那几个字段。最初的 9 个预设在本地 16 GB 卡上
   跑过 2 步训练 + 验证（320×448，batch 1）；全部 23 个预设都在 CPU 上用 stub DA3 跑通了前向 + loss + 反向。
   每行有一个 **对照行**（默认 FULL；NOS2NC、GRUDS 的对照是 NOS2），`collect.py` 按它算 Δ。
3. 共用超参：DA3 特征（在线）、单卡 A100-80GB、batch 2、lr 3e-4、warmup 1000、warp 128×4、5 视角、
   multi-scale、bf16、deterministic、同一 DTU train 列表、种子 20260526。训练长度按 tier
   （`ablation_mv.TIER_EPOCHS`）：tier 1–2 为 10 epoch（13,548 步/epoch），tier 3–4 为 5 epoch（各自的余弦退火），
   并与同样 5 epoch 训练的 `ABLMV_FULL_E5` 比较。
4. 时长：FULL 实测 3.0 s/步，E10 约 4.7 天/行（中间自动续投 1 次），E5 约 2.35 天。A0 / NOMV / NOREF 更快，SRC4 更慢。
   tier 1 共 7 个作业 + FULL 种子 #2/#3，并行约 5 天出齐。

## 1. 实验表

`python ablation_mv.py --list` 打印同一张表。

| ID | tier | ep | 对照 | 改了什么 | 回答什么问题 |
|---|---|---|---|---|---|
| FULL | 1 | 10 | — | 无（种子 #1 = MVMDS_LAPE_S2_DTU_E10；#2 #3 估计噪声） | 基准；噪声量级 |
| NOMV | 1 | 10 | FULL | `mvmono.enabled=False`：单视角 LAPE（level-0 两遍 stage 1、stage 2 LAPE 融合）+ GRU + 精修，无 carried mono | 多视角单目先验整体（主贡献） |
| NOSRC | 1 | 10 | FULL | `mvmono.num_src=0`：stage-1/2 单目体积只有 ref 单目 | 源视角单目（warp + 对齐）本身 |
| NOS2 | 1 | 10 | FULL | `branch=lape`：stage 2 单遍 | 两遍 stage 2 |
| NOS2NC | 1 | 10 | NOS2 | NOS2 + `carry_mono=False`（lape_s2 必须开 carry，所以在 NOS2 上测） | carried mono；累加链的一环 |
| NOGRU | 1 | 10 | FULL | `lape.gru=False` | stage 2-4 的 LAPE-GRU 专家 |
| NOREF | 1 | 10 | FULL | `lape.refine=False` | 1/2 分辨率精修 |
| A0 | 1 | 10 | FULL | 完全没有单目先验（`moa` 关，DA3 只当匹配特征），无 GRU、无精修 | 下界 |
| REGION | 2 | 10 | FULL | `mvmono.align=region`：RAC 区域分段仿射 | 每视角一个全局仿射 |
| NOVIS | 2 | 10 | FULL | 源视角 warp 不做可视 / 遮挡过滤（`vis_min_hits=1`，遮挡阈值 ∞） | 可视过滤 |
| CONCAT | 2 | 10 | FULL | 单目体积用固定槽位拼接 | DeepSets 聚合 |
| SRC1 / SRC4 | 2 | 10 | FULL | `mvmono.num_src=1 / 4` | 源视角数（与 NOSRC、FULL 连成曲线） |
| GRUDS | 2 | 10 | NOS2 | `branch=gru`：stage 2-4 用 M2Depth 式 ConvGRU（= MVMDS_GRU_DTU_E10） | 下游 LAPE vs ConvGRU |
| CTR34 | 3 | 5 | FULL_E5 | stage 3-4 无先验证据：无 adapter、γ=0、无 NCE（先验只定窗口中心） | stage 3-4 的 LAPE 证据整体 |
| LOGIT / ADPT | 3 | 5 | FULL_E5 | 只留 logit 注入 / 只留代价 adapter | 两条注入路径 |
| NONCE | 3 | 5 | FULL_E5 | 无法向一致证据（lape_s2 中只有 stage 3 有） | NCE |
| DENS | 3 | 5 | FULL_E5 | 候选处的 pdf 重归一化（无箱质量、无质量门） | 箱质量 |
| NOVM | 3 | 5 | FULL_E5 | `reliability_gate=False`（v_M=0） | 匹配可靠性门 |
| NOCAL | 3 | 5 | FULL_E5 | 解析 σ，无标定器 | σ 标定器 |
| SIG05 / SIG2 | 4 | 5 | FULL_E5 | 单目体积高斯 σ = 0.5 / 2 bin | 敏感性 |

还需新开关的两行（S2NOGLOB：stage-2 不含 mono1 高斯；S2NOSRC：stage-2 不用源视角差）和推理期工具见 `PLAN.md` 第 8 节。

**分解关系**（写论文时这样读）：
- 累加链（每步只加一个模块）：A0 →(+单视角 LAPE+GRU+精修) NOMV →(+多视角 stage-1 体积) NOS2NC →(+carried mono) NOS2 →(+两遍 stage 2) FULL。
- 留一法：NOSRC（源视角）、NOGRU、NOREF。
- tier 2 是多视角单目内部的设计选择，tier 3 是 stage 3-4 的 LAPE 证据（只在扰动鲁棒性和标定上论证，见 PLAN.md）。

**没有放进来的**：
- `carry_mono=False` 与 lape_s2 不兼容（代码里直接报错），改在 NOS2 上测（NOS2NC）。
- stage-2 只去掉 mono1 通道 / 源视角差需要新开关（PLAN.md 第 8 节 S1/S2）。
- MVS 降权（`dw`）在 FULL 里是关的，不需要消融。
- 融合方式不是模块：主点云统一不平均，平均融合只作参考列（第 4 节）。

## 2. 投作业 (umhpc)

在 **登录节点直接 bash** `submit_all.sh`（不要 sbatch 它）。它只调用 squeue / sbatch：不跑 python、
不 import torch、不做 GPU 检查；GPU 检查、复用核对、训练都在各自的训练作业里（`train_umhpc.sh` 不在
slurm 作业里运行时会立即退出）。

```bash
cd ~/project/lapemvs && git checkout dev && git pull && mkdir -p logs
# 全部消融 (tier 1-4) + FULL 种子 #2 #3, 已有的等价 run 交给作业核对后复用; 先 DRY=1 看命令
DRY=1 TIERS="1 2 3 4" SEEDS=1 \
    REUSE="FULL=MVMDS_LAPE_S2_DTU_E10 NOS2=MVMDS_LAPE_DTU_E10 A0=ABL_A0_E10 GRUDS=MVMDS_GRU_DTU_E10" \
    bash scripts/ablation_mv/submit_all.sh
# 确认后去掉 DRY=1 再跑一次
bash scripts/ablation_mv/submit_all.sh                # 只投 tier 1 (默认)
TIERS="3 4" bash scripts/ablation_mv/submit_all.sh    # tier 3/4 (5 epoch) + 对照 ABLMV_FULL_E5
EXP=NOSRC sbatch -J ablmv_NOSRC_E10 scripts/ablation_mv/train_umhpc.sh   # 单个
```

- run 名：`ABLMV_<ID>_E<epochs>`，种子 #2/#3 加 `_S2/_S3`；作业名 `ablmv_<ID>_E<epochs>`。
- 已有 run 目录、或队列里已有同名作业的行会跳过，所以重复执行 submit_all.sh 是安全的（`FORCE=1` 才重投）。
- 超时前 15 分钟自动存档并续投（最多 8 次）。手动续训：`FRESH=0 EXP=<ID> sbatch scripts/ablation_mv/train_umhpc.sh`。
- 训完自动投 DTU 测试（`AUTO_TEST=0` 可关），结果写到 `log/ablation_mv/<run>/`。
- 进度：`squeue -u $USER`，`tail -f logs/ablmv_<ID>_E<ep>_<jobid>.out`（看 `eta=`）。

## 3. 已有的等价 run（可省 GPU）

| 预设 | 等价的已有 run | 条件 |
|---|---|---|
| FULL 种子 #1 | `MVMDS_LAPE_S2_DTU_E10` | 续训到 E10 (`scripts/train_lape_s2_resume_umhpc.sh`)；只复用，从不重训 |
| NOS2 | `MVMDS_LAPE_DTU_E10`（`submit_mvmono_all.sh` 的 lape 分支） | 训满 10 epoch |
| GRUDS | `MVMDS_GRU_DTU_E10`（`submit_mvmono_all.sh` 的 gru 分支） | 训满 10 epoch |
| A0 | `ABL_A0_E10`（旧消融） | 开关完全相同（moa 关，GRU/精修关） |

`REUSE="ID=run"` 让 submit_all.sh 投 `train_umhpc.sh EXP=ID REUSE_FROM=run`。作业在计算节点上用
`scripts/ablation_mv/reuse.py` 逐项核对结构快照、训练配置、单卡、是否训满：
- 可复用：链接 `log/experiments/ABLMV_<ID>_E10 -> run`，投测试，不训练；
- 未训完：作业直接结束，不起重复训练；训完后 `TRAIN=0 REUSE="ID=run" bash scripts/ablation_mv/submit_all.sh` 再投一次；
- 不一致 / 找不到：同一个作业照常训练这个预设（FULL 除外）。
链接已存在（以前复用过）时 submit_all.sh 直接投测试。

## 4. 测试

口径：22 个测试 scan，0.8 整幅 960×1280，5 视角，bf16，`conf_last>0.55` + 动态几何一致性，Fast-DTU 打分。
**点云融合不做多视角平均**（`--conf-keep-ref -1`：每个点都用参考视角自己的深度），与 FULL 本地
"不平均" 的 0.3085 / 0.2463 / 0.2774（step 76k）同口径；旧的平均融合（`conf>0.75` 才保留参考深度）是
0.2982 / 0.2765 / 0.2874。为什么这样定见 PLAN.md 4.1。

- `scripts/ablation/test_umhpc.sh` 在 `ROOT` 位于 `log/ablation_mv/` 下时默认 `CONF_KEEP_REF=-1`，
  训练脚本的自动测试也显式传了 -1；主点云仍写到 `ply_dypcd`（collect.py 读这里）。
- `AVG=1`：同一份深度缓存再按平均融合存一份参考到 `ply_avg` 并打分（collect.py 的 Overall(avg) 列）。
  默认不做（多一次融合 + 约 1 小时打分），建议只给 tier 1 做。
- 每个 PLY 目录的 `fusion_manifest.json` 记录了 `conf_keep_ref`。collect.py 会核对：主点云不是 -1 的行，
  点云指标不进表，并打印重融命令；往已有 PLY 的目录换口径重融会被 test_dtu.py 拒绝（要换目录或 `NO_SKIP=1`）。

```bash
# FULL 种子 #1 (续训完成后): 作业里核对配方 -> 链接成 ABLMV_FULL_E10 -> 投测试 (带平均融合参考)
AVG=1 TRAIN=0 REUSE="FULL=MVMDS_LAPE_S2_DTU_E10" bash scripts/ablation_mv/submit_all.sh
# 某一行补一份平均融合参考 (主点云已有, 会跳过)
PHASE=fuse AVG=1 ROOT=log/ablation_mv/ABLMV_NOSRC_E10 RUN_NAME=ABLMV_NOSRC_E10 sbatch scripts/ablation/test_umhpc.sh
# 某一行的主点云是按旧口径 (平均) 融合的: 全部重融
PHASE=fuse NO_SKIP=1 ROOT=log/ablation_mv/ABLMV_NOSRC_E10 RUN_NAME=ABLMV_NOSRC_E10 sbatch scripts/ablation/test_umhpc.sh
```

umhpc 上没有 Fast-DTU / GT 时，测试作业只做推理和融合。把 `log/ablation_mv/<run>/ply_dypcd`（和 `ply_avg`）
拷回本地同一路径，然后运行：

```bash
PHASE=score ROOT=log/ablation_mv/<run> RUN_NAME=<run> [AVG=1] bash scripts/ablation/test_umhpc.sh
```

## 5. 汇总

```bash
python3 scripts/ablation/collect.py --suite mv     # -> log/ablation_mv/summary.{md,csv}
```

按 (预设, epoch) 分组。列：Acc/Comp/Overall（点云，mm），MAE/Med./<k mm（深度），Cov2-4、E_in/E_out（窗口覆盖），
Overall(avg)（`ply_avg` 存在时），相对 **对照行（同 epoch）** 的 ΔOverall / ΔMAE，以及逐 scan 配对：
22 个 scan 中该行变差的个数和精确双侧符号检验 p（Overall 读 `ply_dypcd/result.txt`，MAE 读 metrics.json 的 per_scan）。

**判读**（PLAN.md 第 5 节）："有贡献" 要同时满足 Δ > 2σ_seed（FULL 三个种子）和 22 个 scan 中至少 17 个变差
（p < 0.05）；否则写 "持平"。没跑种子时，参考旧消融的种子噪声（A1D/B4–B9 互相持平，Overall 差约 0.002–0.005）。
