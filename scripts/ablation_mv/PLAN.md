# LAPE_S2 模块消融实验链路（设计稿，2026-12-19）

对象：**FULL = LAPE_S2**，即 `mvmono` 的 `lape_s2` 分支，配方等于 `scripts/train_mvmono_umhpc.sh BRANCH=lape_s2`
（种子 #1 = `MVMDS_LAPE_S2_DTU_E10`）。预设表在 `ablation_mv.py`（`python ablation_mv.py --list`），
投递与测试的操作手册在 `README.md`。本文给出全链路：模块 → 消融行 → 顺序与闸门 → 指标与判读 → 预算 → 论文呈现。

---

## 0. 原则

1. **一行只差一个模块**。每行相对它的 **对照行**（默认 FULL）只改一个模块，用结构快照核对
   （本地已核对：23 个预设的快照与 FULL 的差异正好是表中字段，且都能在 CPU 上用 stub DA3 完成
   前向 + loss + 反向）。对照行不是 FULL 的两行（NOS2NC、GRUDS）在表里写明。
2. **同配方**。数据、loss、batch、lr、warmup、种子、bf16、deterministic 与 FULL 完全一致；
   只有 tier 3/4 用 5 epoch，并与同样 5 epoch 训练的 `ABLMV_FULL_E5` 比，从不跨训练长度比较。
3. **同口径测试**。所有行（包括 FULL 种子 #1）都走 `scripts/ablation/test_umhpc.sh`：同一张卡型、
   同一融合（**不做多视角平均**，`--conf-keep-ref -1`，见 4.1）、同一 Fast-DTU 打分。
   当前的 0.2774（不平均）/ 0.2874（平均）是本地 5060 Ti 上 step 76k 的 best.pth，**不进表**；
   续训到 E10 后重测的 latest.pth 才进表。
4. **先写预期，再看结果**。每行在第 2 节写了它要回答的问题和预期，用来防止事后编故事。
5. **主张和指标一一对应**。整体 Overall 只是第一道筛选；每个模块还要在它自己声称起作用的
   像素子集或场景上给出证据（第 4 节）。单视角旧消融的经验是：LAPE 内部部件在干净的 DTU 上
   互相持平（A1D/B4–B8 在 ±0.024 mm 内），只能靠鲁棒性和标定来论证。

---

## 1. FULL 的模块拆解与消融行

| # | 模块（代码） | 论文要说的作用 | 消融行（对照） | 开关 | 主证据 |
|---|---|---|---|---|---|
| M1 | 多视角单目 stage-1 体积（`mv_mono.py`，整体） | 用多视角对齐的单目体积替代单视角 level-0 LAPE | **NOMV**（FULL），累加链 NOMV→NOS2NC | 已有 | Overall、MAE、弱纹理层 |
| M1a | 源视角 DA3 的 warp + 对齐 | 参考视角单目错的地方，源视角能纠正 | **NOSRC**、SRC1、SRC4；推理期源视角数扫描 | 已有（扫描需 T1） | 源可见层、T&T |
| M1b | 可见性 / 遮挡过滤 | 防止把被遮挡的源单目写进体积 | **NOVIS** | 已有 | 遮挡边界层、源单目扰动鲁棒性 |
| M1c | 每视角一个全局仿射（用户规则） | 区域仿射会在区域边界处产生深度断裂 | **REGION** | 已有 | 深度边界层、断裂可视化 |
| M1d | DeepSets 聚合 | 与视角顺序无关，可在推理时改变视角数 | **CONCAT** | 已有 | 推理期源视角数扫描（T1）|
| M1e | 高斯宽度 σ = 1 bin | 超参 | SIG05 / SIG2（tier 4）| 已有 | Overall、Cov |
| M2 | 两遍 stage 2（整体） | 在 stage 2 重拟合全局单目，救回 stage 1 漏掉的部分 | **NOS2**（FULL） | 已有 | Overall、Cov3/Cov4、继承漏检 |
| M2a | stage-2 全局单目通道（可学 gain） | 同上，单独看 mono1 那一路 | S2NOGLOB | **需新开关 S1** | Cov3/4、gain 曲线 |
| M2b | stage-2 源视角差通道 | stage 2 也用源视角 | S2NOSRC | **需新开关 S2** | 源可见层 |
| M3 | carried mono（逐级接力单目） | 各级不重新从原始 DA3 + RAC 起步 | **NOS2NC**（对照 NOS2，因为 lape_s2 必须开 carry） | 已有 | MAE、Cov |
| M4 | stage 3–4 的 LAPE 先验证据（整体） | 先验证据进入代价体和 logits | **CTR34**（tier 3） | 已有 | 鲁棒性、Cov4 |
| M4a–f | adapter / logit / NCE / 箱质量 / v_M 门 / σ 标定器 | 各子部件 | LOGIT、ADPT、NONCE、DENS、NOVM、NOCAL（tier 3） | 已有 | 鲁棒性（T2）、标定（T4） |
| M5 | LAPE-GRU 专家 | 迭代局部仿射 | **NOGRU** | 已有 | MAE、Cov |
| M6 | 1/2 分辨率精修 | 连续深度 | **NOREF** | 已有 | MAE、Acc |
| M7 | 下游用 LAPE 而不是 M2Depth 式 ConvGRU | 设计选择 | **GRUDS**（对照 NOS2；= `MVMDS_GRU_DTU_E10`） | 已有 | Overall、MAE |
| — | 下界：完全没有单目先验 | | **A0** | 已有 | — |
| — | 融合是否多视角平均 | 不是模块，是测试设置 | 主点云统一不平均；平均融合作参考（`AVG=1`） | 已有 | Overall(avg) |

**lape_s2 里不存在、因此不消融的**：stage-1 两遍 LAPE（B9；被多视角体积取代）、level-0 / stage-2 的
LAPE 融合（lape_s2 中是 Identity）、stage 4 的 NCE（默认就关）、LFR（默认关）、MVS 降权 `dw`（FULL 中关闭）。
在 lape_s2 中，LAPE 证据只在 stage 3–4 起作用，所以 tier 3 的各行只改这两级。

**累加链**（主表上半，每一步只加一个模块）：

```
A0 ──(+单视角 LAPE + GRU + 精修)──> NOMV ──(+多视角 stage-1 体积)──> NOS2NC ──(+carried mono)──> NOS2 ──(+两遍 stage 2)──> FULL
```

A0→NOMV 这一步打包了三个部件，它们的拆分见单视角旧消融（`ablation.py` 的 A0 / A0R / NOGRU / NOREF），
在新模型上则由 NOGRU / NOREF 两行留一法补足。

---

## 2. 实验矩阵

时长按 FULL 实测 3.0 s/步估算：E10 = 135,480 步 ≈ 4.7 天（中途自动续投 1 次），E5 ≈ 2.35 天（一个 3 天作业内跑完）。
A0 / NOMV / NOREF 更快，SRC4 更慢。

| ID | tier | ep | 对照 | 回答的问题 | 预期（先写下） | 可复用的已有 run |
|---|---|---|---|---|---|---|
| FULL ×3 | 1 | 10 | — | 种子噪声 σ_seed | S1 若明显偏离 S2/S3（S1 中途续训过、代码版本有变），就用 S2/S3 的均值作 FULL | S1 = `MVMDS_LAPE_S2_DTU_E10` |
| NOMV | 1 | 10 | FULL | 多视角单目整体 | 变差（主贡献）。目前只有不同配方、平均融合下的对比（E10 0.2926 vs 0.2874），这一行是关键 | `LAPE_GRU_DTU_E10`（需核对配方） |
| NOSRC | 1 | 10 | FULL | 源视角本身 | DTU 上增益小（test30：warp 过来的源单目 ≈ 只用参考视角），在源可见层和 T&T 上应更明显 | — |
| NOS2 | 1 | 10 | FULL | 两遍 stage 2 | Cov3/Cov4 变差，继承漏检增加 | `MVMDS_LAPE_DTU_E10` |
| NOS2NC | 1 | 10 | NOS2 | carried mono | 变差：各级重新做 RAC 会丢掉上一级的调整 | — |
| NOGRU | 1 | 10 | FULL | LAPE-GRU 专家 | 变差（11-26：相对 A0 的增益主要来自 GRU + 精修） | — |
| NOREF | 1 | 10 | FULL | 精修 | 明显变差，主要体现在 MAE 和 Acc | — |
| A0 | 1 | 10 | FULL | 下界 | 最差 | `ABL_A0_E10` |
| REGION | 2 | 10 | FULL | 全局仿射 vs 区域仿射 | 整体持平，甚至可能略好（12-10 用 GT 作 pass A 的检查：12 个样本中 11 个相同，scan28 两个表面上全局仿射反而更差，参考单目 3.5→5.4 mm）；选全局的理由是区域边界处的深度断裂，所以主证据是深度边界层 | — |
| NOVIS | 2 | 10 | FULL | 可见性过滤 | DTU 整体持平；遮挡层和源单目扰动下变差 | — |
| CONCAT | 2 | 10 | FULL | DeepSets | DTU 持平；推理期改变视角数时 CONCAT 不能用更多视角 | — |
| SRC1 / SRC4 | 2 | 10 | FULL | 源视角数（与 NOSRC=0、FULL=2 连成曲线） | 单调变好或饱和 | — |
| S2NOGLOB | 2 | 10 | FULL | stage-2 mono1 通道 | 与 NOS2 同向，幅度更小 | —（需 S1） |
| S2NOSRC | 2 | 10 | FULL | stage-2 源视角差 | 小 | —（需 S2） |
| GRUDS | 2 | 10 | NOS2 | 下游 LAPE vs ConvGRU | ConvGRU 的 comp 更好、acc 更差（已有 gru 分支 40k 步的 checkpoint：Acc/Comp 0.3181/0.2630，LAPE_S2 为 0.2982/0.2765；步数和对照都不同，只作方向参考） | `MVMDS_GRU_DTU_E10` |
| FULL_E5 | 3 | 5 | — | tier 3/4 的对照 | — | — |
| CTR34 | 3 | 5 | FULL_E5 | stage 3–4 先验证据整体 | 干净的 DTU 上持平或略差；扰动下变差 | — |
| LOGIT / ADPT | 3 | 5 | FULL_E5 | 两条注入路径 | 持平（旧 B7≈B8：两条路径冗余） | — |
| NONCE | 3 | 5 | FULL_E5 | 法向一致证据（只在 stage 3） | 持平 | — |
| DENS / NOVM | 3 | 5 | FULL_E5 | 箱质量 + 质量门 / v_M 门 | DTU 持平；扰动下变差（门的作用） | — |
| NOCAL | 3 | 5 | FULL_E5 | σ 标定器 | 深度持平，σ 的 NLL 变差（旧 B4：+0.6） | — |
| SIG05 / SIG2 | 4 | 5 | FULL_E5 | σ 敏感性 | 平坦即可 | — |

**复用已有 run 的条件**：`log/experiments/<run>/config.json` 里的结构快照和 train 段（batch、lr、epochs、
种子、num_views、deterministic、卡数）都要与预设一致，并且已训满 10 epoch。不一致或拿不准就重训。
复用的 run 用软链接放进 `log/ablation_mv/ABLMV_<ID>_E10`，投递时用 `SKIP="<ID>"` 跳过。

---

## 3. 链路与闸门

```
P0 现在 ──> P1 tier 1（9 个作业, ~5 天）──G1──> P2 tier 2（~5 天）──G2──> P3 tier 3+4（E5, ~2.5 天）──> P4 推理期分析 ──> P5 汇总
   │                                                                                                ▲
   └─ 同时开发：S1/S2 开关、T1–T4 工具（在 P1 训练期间写完，P2 开始前合入）─────────────────────────────┘
```

**P0（立即）**
- FULL S1 续训到 E10（`scripts/train_lape_s2_resume_umhpc.sh`），完成后用 test_umhpc.sh 重测。
- 投 tier 1 + FULL 种子 #2/#3：在登录节点 `SEEDS=1 REUSE="..." bash scripts/ablation_mv/submit_all.sh`
  （只调用 sbatch；能复用的 run 由作业在计算节点上核对，见 README 第 3 节）。
  tier 1 不依赖 FULL S1 训完，可以并行。
- 不训练的预检：在已有的 checkpoint（FULL S1 best、单视角 `ABL_B4/B5/B6/A1D`）上跑先验扰动测试（T2）。
  如果单视角的门控行在扰动下也不比 FULL 差，tier 3 就只保留 CTR34 + NOCAL，省下约 12 个 GPU·天。

**G1（tier 1 出齐后）**
- NOMV − FULL 不显著（判据见第 5 节）→ 多视角单目这一主贡献站不住：**暂停 tier 2**，先查原因
  （分层指标、T&T），不要继续烧 GPU。
- NOSRC ≈ FULL → DTU 上源视角没有贡献：tier 2 的 SRC1/SRC4/NOVIS 仍然要跑，但论证改放到源可见层和
  T&T 上；论文的说法从"多视角"收窄为"单目体积"。
- NOS2 ≈ FULL → 不跑 S2NOGLOB / S2NOSRC。
- NOS2NC 与 NOS2 的差距决定累加链里 carry 这一步写不写成贡献。

**G2（tier 2 出齐后）**：确定主表的行；如果 P0 预检和 CTR34 都显示 stage 3–4 的证据没有作用，
tier 3 的其余行改为附录或不跑。

**P4（所有行训完后，只做推理）**：tier 1 各行补平均融合参考（`AVG=1`）、计算分层指标（T3）、扰动鲁棒性（T2）、
标定（T4，tier 3 的行）、源视角数扫描（T1，FULL / CONCAT / SRC4）、T&T training 离线评测（tier 1 + NOVIS/REGION/SRC4）。

---

## 4. 评测口径与指标

### 4.1 主指标（每一行）
- DTU 22 个测试 scan，0.8 整幅 960×1280，5 视角，bf16，`conf_last>0.55` + 动态几何一致性，
  `conf>0.75` 保留参考深度，Fast-DTU：**Acc / Comp / Overall**。
- **主点云不做多视角平均**（`--conf-keep-ref -1`，每个点都用参考视角自己的深度，写到 `ply_dypcd`；2026-12-19 定）。理由：
  1. 与 MonoMVSNet 实际的融合行为一致：它的置信度大多超过 0.75，大部分像素本来就保留参考深度；
     我们的 conf_last 只有约 4% 像素超过 0.75，平均融合下几乎每个像素都被平均，各视角共有的
     0.15–0.25 mm 局部偏差留成一层薄壳，comp 吃亏（LAPE_S2 step 76k：平均 0.2874，不平均 0.2774，22 个 scan 中 19 个变好）。
  2. 对消融更干净：平均与否取决于每行自己 conf_last 的分布，不同行（例如 NOREF、NOCAL）的置信度分布不同，
     平均融合会把"置信度校准"混进模块差异里；不平均时各行只差深度本身和光度 / 几何过滤。
  代价：acc 变差约 0.010，comp 好约 0.030；深度本身的共同偏差并没有消失，所以深度指标（MAE、<1 mm）照样要看。
- 平均融合（`conf>0.75` 才保留参考深度）只作参考：`AVG=1` 另存到 `ply_avg`，collect.py 的 **Overall(avg)** 列。
  tier 1 各行都做一份，用来检查结论是否依赖融合方式；两种融合下方向相反的行，在论文里要单独说明。
- 每个 PLY 目录的 `fusion_manifest.json` 记录 `conf_keep_ref`；collect.py 核对后才让点云指标进表，
  test_dtu.py 拒绝往已有 PLY 的目录换口径重融。
- 深度：MAE、median、<1/2/4 mm；窗口：Cov2–4、E_in/E_out、out px% / out err%（都已在 metrics.json 里）。
- `python3 scripts/ablation/collect.py --suite mv` 一次汇总：按 (预设, epoch) 分组，对照行取同 epoch，
  给出 ΔOverall / ΔMAE、逐 scan 变差的个数和精确符号检验 p。

### 4.2 分层深度误差（T3，新脚本）
在 depth_cache（已存 depth/conf/image/K/E/src_views）和 DTU GT 上，按像素分层计算 MAE 和 <1 mm：

| 层 | 定义 | 对应模块 |
|---|---|---|
| 弱纹理 | 参考图 7×7 平均梯度最低的 30% | M1、M2 |
| 源视角不可见 | 用 GT 深度投影到 top-2 源视角并做 z 检验，可见数为 0 | M1a、M1b |
| 遮挡边界带 | 源视角可见性发生变化处，膨胀 3 px | M1b |
| 深度边界带 | GT 的 ∣∇log d∣ > τ，膨胀 2 px | M1c（REGION 的断裂） |
| 单目粗差区 | 全局对齐后的 DA3 与 GT 之差 > 4 mm | M1、M4（需要 `--dump-mono`，见第 8 节） |

论文里每个模块的主张，都写成"在它的层上变差多少"，而不只是整体的 Δ。

### 4.3 先验扰动鲁棒性（T2，推理期，新开关）
只算深度指标，不融合（便宜）。扰动强度分 3 档：
- C1 整幅全局仿射（理应被对齐吸收，用作健全性检查）；
- C2 平滑低频乘性场，幅度 5 / 10 / 20%（全局仿射吸收不了）；
- C3 K 个 64×64 局部块，缩放 ±10 / 20 / 30%（与训练期 `mono_perturb` 同类，但更强）；
- C4 只扰动源视角的 DA3（检验可见性过滤和 DeepSets）；
- C5 整幅先验丢弃（退化到纯 MVS，应接近 A0）。

参与的行：FULL、NOMV、NOSRC、NOVIS、CONCAT、REGION、tier 3 全部、A0（应完全不受影响）。
报告 MAE 随扰动强度的曲线和斜率；tier 3 各行的主张写成"扰动下比 FULL_E5 多掉多少"。

### 4.4 标定（T4，tier 3）
stage 3/4 上 σ 的 NLL、PIT 直方图，以及用 σ 检出先验粗差（∣先验 − GT∣ > 2 个当前级 bin）的 AUROC。
NOCAL 的主张只靠这一项；DENS / NOVM 也报告。

### 4.5 跨数据集（T&T training 7 个场景，离线 F-score）
用 DTU 训练的模型零样本，`scripts/eval_tnt_training.py`（官方工具箱的移植），只比较行之间的相对差，
不与公开榜单比较。行：FULL、NOMV、NOSRC、NOS2、NOVIS、REGION、SRC4。T&T 融合之前出现过 OOM，投作业前先用一个场景试跑。

### 4.6 val 曲线（免费的辅助证据）
tensorboard 的 val abs_err，每 2k 步一个点，取 20k 步到结束的逐点配对差的均值和标准差（11-26 的分析方法）。
只在 DTU 测试差距小于噪声时作参考，不单独作为结论。

---

## 5. 统计与判读

- **噪声**：σ_seed = FULL 三个种子 Overall / MAE 的标准差。只有 FULL 跑多种子，其余行假设噪声相同。
- **"有贡献"** 必须同时满足两条：
  1. Δ（行 − 对照）> 2 σ_seed；
  2. 逐 scan 配对：22 个 scan 中至少 17 个变差（精确符号检验 p < 0.05）。
- 只满足其中一条，或 Δ 为负 → 写成"持平"，不写成贡献；可以写成"在 X 层 / 扰动下有作用"，
  前提是 4.2 / 4.3 的对应指标同样满足这两条判据（按图像或按扰动档位做配对）。
- 对照行不是 FULL 的行（NOS2NC、GRUDS）只和它的对照行比，表里标明。
- tier 3/4 只和 FULL_E5 比；论文中单列一块，注明"5 epoch，同配方的 FULL 一并给出"。
- 一行的点云和深度结论方向相反时（例如 Acc 变好、Comp 变差），分开报告，不合并成 Overall 一个数。

---

## 6. 预算（A100-80GB·天，上界按 3.0 s/步）

| 阶段 | 作业 | GPU·天 | 复用后 |
|---|---|---|---|
| tier 1 | NOMV NOSRC NOS2 NOS2NC NOGRU NOREF A0 + FULL S2/S3（9 个） | 42 | 33（复用 NOS2、A0） |
| tier 2 | REGION NOVIS CONCAT SRC1 SRC4 S2NOGLOB S2NOSRC（7 个；GRUDS 复用） | 33 | 33 |
| tier 3 | CTR34 LOGIT ADPT NONCE DENS NOVM NOCAL + FULL_E5（8 个，E5） | 19 | 7（P0 预检后只留 CTR34、NOCAL） |
| tier 4 | SIG05 SIG2（E5） | 5 | 5 |
| 测试 | 每行 1 个推理 + 融合作业；P4 的扰动 / 分层 / T&T 另算 | — | — |
| **合计** | | **≈ 99** | **≈ 78** |

若能同时跑 8 张卡：tier 1 约 5 天，tier 2 约 5 天，tier 3+4 约 2.5 天，加上 P4，全链路约 2.5–3 周。

---

## 7. 论文中的呈现

- **表 A 主消融（E10）**：上半为累加链 A0 → NOMV → NOS2NC → NOS2 → FULL；下半为留一法 NOSRC / NOGRU / NOREF。
  列：Acc / Comp / Overall（不平均融合）/ Overall(avg) / MAE / <1 mm / Cov4，以及"变差的 scan 数"。FULL 一行写成 mean ± std（3 个种子）。
- **表 B 多视角单目的设计选择（E10）**：REGION、NOVIS、CONCAT、S2NOGLOB、S2NOSRC、GRUDS（对照 NOS2）；
  外加分层列：弱纹理、源不可见、深度边界。
- **图 C 源视角数**：训练期的曲线（NOSRC=0、SRC1、FULL=2、SRC4）与推理期的扫描（FULL / SRC4 / CONCAT 在测试时屏蔽源视角）画在一张图里。
- **表 D stage 3–4 的 LAPE 证据（E5）**：FULL_E5、CTR34、LOGIT、ADPT、NONCE、DENS、NOVM、NOCAL；
  列：DTU 整体指标、C2/C3 扰动下的 ΔMAE、σ 的 NLL / AUROC。
- **图 E 鲁棒性曲线**：MAE 随扰动强度变化，对比 FULL / NOMV / NOSRC / NOVIS / A0。
- **附录**：SIG05/SIG2、T&T training F-score、逐 scan 结果表。

---

## 8. 还需要写的代码

| 代号 | 内容 | 放在哪里 | 什么时候需要 |
|---|---|---|---|
| S1 | `mvmono.s2_global`（默认 True）：False 时 stage-2 体积不含 mono1 高斯，gain 固定为 0 | `base/config_moa.py`、`mv_mono.py`、LEGACY_FIELDS、单元测试、预设 S2NOGLOB | P2 之前 |
| S2 | `mvmono.s2_num_src`（默认 -1 表示与 num_src 相同）：0 时 stage-2 不用源视角差 | 同上，预设 S2NOSRC | P2 之前 |
| T1 | `test_moa.py --mv-src-keep K`：推理时把第 K 个之后的源视角标为无效（stage 1、2 都屏蔽） | `network_moa._mono` 的推理分支 | P4 |
| T2 | `test_moa.py --mono-corrupt KIND:LEVEL[:ref|src|all]`：C1–C5 扰动，固定随机种子 | 同上（复用 `_augment_prior` 的写法，推理期启用） | P0 预检 |
| T3 | `scripts/ablation_mv/strata.py`：读 depth_cache + DTU GT，输出各层 MAE / <1 mm 和像素占比；单目粗差层需要 `test_moa.py --dump-mono` 另存对齐后的 DA3 | 新脚本 | P4 |
| T4 | σ 标定诊断（NLL、PIT、AUROC），按级别输出 | 新脚本（论文 4.5 节用的诊断脚本不在仓库里，需要重写） | P4 |

已经完成：23 个预设（`ablation_mv.py`，tier / epoch / 对照行），`submit_all.sh` 按 tier 选 epoch 并自动补
`ABLMV_FULL_E5` 对照，`collect.py` 按 (预设, epoch) 分组、对照行取同 epoch、核对融合口径、输出 Overall(avg) 列和逐 scan 符号检验；
消融的主点云按不平均融合保存（test_umhpc.sh 对 `log/ablation_mv` 默认 -1，训练脚本的自动测试显式传 -1）。

---

## 9. 没有纳入的项目及原因

- **MVS 降权 `dw`**：FULL 中关闭，属于未采纳的扩展，不是 FULL 的模块。若 `MVMDSDW_LAPE_S2` 已训完，可放附录作为"加上它会怎样"。
- **lape_s2 中关闭 carry**：代码里不允许（stage-2 体积要用 carried mono），所以在 NOS2 的语境下用 NOS2NC 测。
- **单独去掉参考视角单目、只用源视角**：需要新开关；问题不在论文主线上，等 G1 之后看需要再加。
- **loss 权重**（ce_s2a、mv_conf、mv2_conf 等）：属于训练目标而不是模块；如果审稿人问，再按 tier 4 的方式补。
- **A0W / A0FPN / A0R**：单视角旧消融已经覆盖，与多视角无关。
- **oracle 实验**（GT 锚点、GT 先验）：属于诊断上界，不是消融；需要时在 P4 用推理期开关另做。
