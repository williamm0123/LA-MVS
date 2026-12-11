"""Configuration for the MoA network (models/network_moa.py, train_moa.py, test_moa.py).

A separate tree from ``base/config.MVSConfig`` on purpose: the new network has no
prior / SPRE / depth-range sections, so nothing in here can switch them back on.
Machine-independent building blocks (paths, FPN, SVA, DINO, augmentation) are
reused from ``base/config`` unchanged.
"""
from __future__ import annotations

import dataclasses
import os
import typing
from dataclasses import dataclass, field

from base.config import (
    AugmentConfig, DINOConfig, FPNConfig, ProjectPaths, SPREConfig, SVAConfig,
)


@dataclass(frozen=True)
class CascadeConfig:
    """Four stages at strides 8/4/2/1, all axes uniform in inverse depth."""

    num_depths: tuple[int, int, int, int] = (48, 16, 8, 4)
    # v2: 四级全 128 (v1 是 128/64/32/16)。加宽的代价几乎全在 warp 张量
    # [B,C,D,H,W] 上 —— 它每个 source 都要留给反向。本地实测每样本 26.4 ->
    # 42.2 GiB/Mpx (+60%), 每步 +43%; 按集群 v1 的 98%@batch4 反推, 640x896
    # 上 batch 2 约 63 GiB (79%), batch 3 放不下。
    warp_channels: tuple[int, int, int, int] = (128, 128, 128, 128)
    num_groups: int = 8
    warp_use_half: bool = True
    unet_base_channels: int = 16
    unet_depth: int = 3
    # DepthDecoder regression window (+-bins around the argmax) per stage.
    mode_windows: tuple[int, int, int, int] = (2, 2, 1, 1)
    # Stage 2/3/4 window half-width, in units of the parent stage's spacing.
    window_halfwidth_bins: tuple[float, float, float] = (3.0, 2.0, 1.0)
    # MoA.md §9: h' = max(h_base, |c - y| + h_keep) so the window still holds the MVS centre.
    keep_margin_bins: tuple[float, float, float] = (1.0, 1.0, 0.5)


@dataclass(frozen=True)
class MoAConfig:
    enabled: bool = True
    # widths
    emb_dim: int = 16
    shape_width: int = 32
    feat_dim: int = 16
    evidence_dim: int = 16
    evidence_hidden: int = 16
    conf_hidden: int = 32
    mix_hidden: int = 32
    # DA3 edge barrier. tau_edge: log-depth jump between adjacent full-res pixels;
    # tau_jump: endpoint log-depth difference at the working resolution.
    tau_edge: float = 0.03
    tau_jump: float = 0.10
    edge_dilate: bool = False
    # local WLS (3x3 / 5x5 / 7x7)
    spatial_sigma: tuple[float, float, float] = (1.0, 2.0, 3.0)
    tau_shape_init: float = 0.5
    # Ridge toward the identity. x lives in [0,1], so a 3x3 window on a typical slope
    # has Sw*Var(x) ~ 1e-4: anything near that would dominate the fit. Flat windows are
    # handled by the offset-only branch (tau_var), not by the ridge.
    lambda_a: float = 1e-6
    lambda_b: float = 1e-6
    tau_var: float = 1e-6
    min_neff: tuple[float, float, float] = (2.0, 4.0, 6.0)
    a_range: tuple[float, float] = (0.2, 5.0)
    b_max: float = 0.25
    # global affine (per sample). Per transition (->stage 2/3/4): "ransac" = weighted
    # RANSAC + Tukey IRLS with residuals in stage-1 bins (tau = inlier threshold);
    # "huber" = Huber/MAD IRLS (global_iters / global_huber_k), which DA3's far-tail
    # leverage anchors drag off the object (test19: stage1 mono error 14.7 -> 5.7 mm).
    global_solver: tuple[str, str, str] = ("ransac", "ransac", "ransac")
    global_ransac_tau: float = 0.5
    global_iters: int = 3
    global_huber_k: float = 1.345
    global_min_eff: float = 64.0
    # Per transition (->stage 2/3/4): largest centre move, in parent spacings.
    max_shift_bins: tuple[float, float, float] = (8.0, 4.0, 2.0)
    # Per transition: ceiling on the mixture mass the monocular experts may hold.
    # Stage 4 searches an already narrow window, where a local affine cannot be
    # exact on the true surface, so its residual shape error is noise rather
    # than a correction — MoA keeps the coarse stages and steps back at the end.
    # LAPE-GRU: (1, 1, 1). The cap suppressed the monocular experts at every transition
    # (inference ablation on the LAPE 10k checkpoint: abs_err 2.798 -> 2.705 with no cap).
    moa_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Per transition: at a DA3 depth edge, snap the centre to whichever of
    # {MVS centre, monocular surface} the mixture already leans to, instead of
    # blending them. A blend of a foreground and a background estimate lands on
    # neither surface, which is exactly the failure the barrier cannot prevent
    # (the two experts disagree *at* the same pixel, not across a neighbourhood).
    edge_snap: tuple[bool, bool, bool] = (True, True, True)
    # depth conflict c_d = sigmoid((gap/(sigma+du) - t_d)/T_d); tighter at finer stages
    conflict_t_d: tuple[float, float, float] = (3.0, 2.0, 1.5)
    conflict_T_d: tuple[float, float, float] = (0.5, 0.5, 0.5)
    conflict_tau_s: float = 1.0
    # mixture head starts leaning on MVS (softmax logit bias of expert 0)
    mvs_bias_init: float = 1.0


@dataclass(frozen=True)
class FeatureConfig:
    """Which frozen ViT feeds the SVA, and where the monocular depth comes from.

    ``da3``: Depth Anything 3 (DA3MONO-LARGE, DINOv2 ViT-L/14) replaces DINOv3 — the
    MonoMVSNet recipe of taking the monocular model's own encoder features. One DA3
    forward per step serves both consumers: the intermediate tokens of every view go
    through ``SVAFusion`` into the FPN exactly where the DINOv3 tokens used to, and
    the DPT head on the reference view gives the online monocular depth (no cache).
    ``dinov3``: the old MVSFormer++-style DINOv3 ViT-B/16 + the offline DA3 cache —
    only for checkpoints trained before this section existed (moa1 / moa2).
    """

    backbone: str = "da3"                       # da3 | dinov3 (legacy) | none (pure-MVS ablation)
    # DA3 input: longest side -> process_res, then each side rounded to a multiple of 14
    # (DA3's own upper_bound_resize). 518 is where its shape is best (test18).
    process_res: int = 518
    sva_layers: tuple[int, ...] = (0, 1, 2, 3)  # indices into DA3's out_layers (4, 11, 17, 23)
    sky_threshold: float = 0.3                  # DA3 sky probability above this -> no mono depth


@dataclass(frozen=True)
class LAPEConfig:
    """Local-Affine Prior Evidence (docs: LAPE 终版方案). ``enabled=False`` = the MoA cascade.

    (1) RAC: sequential multi-model RANSAC + Tukey global alignment, each pixel takes
    the model voted by the anchors of its DA3-edge-bounded region; (2) four monocular
    experts (RAC region model + 3x3 / 7x7 / 11x11 local WLS), each with a calibrated
    sigma; (3) normal-consistent evidence: neighbours' matching cost carried along the
    monocular plane (GoMVS-style), stages 1-3; (4) low-frequency recall: re-centre the
    next window on the monocular depth where MVS has visibly collapsed; (5) the prior's
    bin mass enters the cost volume (gated adapter) and the logits (bounded gamma*log q).
    Stage 1 is regularised twice on the same cost volume.
    """

    enabled: bool = True
    stage1_two_pass: bool = True
    # (1) RAC
    rac_max_models: int = 3
    rac_a_ratio: tuple[float, float] = (0.5, 2.0)
    rac_min_frac: float = 0.1
    # dilate the DA3 edge 3x3 before excluding it from the anchor candidates (every level).
    # Off: on E10 the ring held correct-MVS pixels almost exclusively (diag_anchor_funnel.py).
    rac_edge_dilate: bool = False
    # local model vote (sigma in stage-1 pixels, scaled to each level's grid): inside a region
    # whose anchors span several models, each pixel takes the locally dominant model instead of
    # the region-wide majority. 0 = region vote only (pre-2026-11-11 behaviour).
    rac_vote_sigma: float = 2.0
    # (2) local experts: 3x3 dense, 7x7 dense, 11x11 on offsets {0, +-1, +-3, +-5}
    spatial_sigma: tuple[float, float, float] = (1.0, 2.0, 4.0)
    min_neff: tuple[float, float, float] = (3.0, 6.0, 8.0)   # Kish effective anchors per window
    sigma_floor_bins: float = 0.1               # c0, in stage-1 bins
    delta0: float = 4.0                         # anchor-distance scale, parent pixels
    # (3) normal-consistent evidence, per stage 1..4
    nce_stages: tuple[bool, bool, bool, bool] = (True, True, True, False)
    nce_dilation: tuple[int, int, int, int] = (1, 1, 2, 1)
    nce_radius: int = 2                         # 5x5 neighbourhood
    nce_kappa_init: float = 0.25
    # (4) low-frequency recall, per transition (->stage 2/3/4). Off in LAPE-GRU: the hard
    # re-centre on the RAC depth hurt (ablation: abs_err 2.798 -> 2.782 without it), and the
    # GRU expert, which sees the matching evidence along the mono depth, replaces it.
    lfr: bool = False
    lfr_levels: tuple[bool, bool, bool] = (True, True, False)
    lfr_tau_rgb: float = 0.5
    lfr_tau_mono: float = 0.25
    lfr_rho: float = 4.0
    lfr_gap_floor_bins: float = 2.0             # C3 also needs |y - mu_RAC| > this many stage-1 bins
    lfr_slope_min: float = 0.3                  # C4b: MVS ignores the mono shape (collapsed) ...
    lfr_mono_var_bins: float = 0.25             # ... where the mono depth varies >= this (parent bins)
    lfr_tau_region: float = 0.5
    lfr_delta_max: float = 16.0
    # C0: the matching is not trusted there (7x7 mean of the MoA confidence head). "y does not
    # follow x" alone cannot tell a collapsed MVS from a wrongly shaped DA3; low confidence can.
    lfr_conf_max: float = 0.5
    # (5) candidate evidence + bounded fusion
    mass_min: float = 0.2
    eps_floor: float = 0.05
    log_prior_clip: float = 4.0
    gamma_max: float = 2.0
    gamma_bias_init: float = -4.0
    reliable_mass: float = 0.9                  # v_M: posterior mass within +-1 bin of the argmax
    reliable_src_std: float = 1.0               # v_M: normalised source disagreement at the argmax
    reliable_nvalid: float = 0.5                # v_M: fraction of sources that see the argmax voxel
    # (6) LAPE-GRU (models/moa/affine_gru.py): ConvGRU iterations on the centred local affine
    # (alpha, b~) per level 0..3, added as the 5th monocular expert. 0 iterations = the
    # inverse-variance mix of the window experts (no GRU module at that level).
    gru: bool = True
    gru_iters: tuple[int, int, int, int] = (4, 4, 3, 0)
    gru_hidden: int = 64
    gru_radius: int = 2                         # matching lookups at x + k * parent spacing, |k| <= r
    gru_alpha_step: float = 0.1                 # largest |d alpha| per iteration
    gru_b_step_bins: float = 2.0                # largest |d b~| per iteration, parent spacings
    # (7) final refinement (models/moa/refine.py): 1/2-res ConvGRU on the stage-4 depth,
    # re-sweeping 2r+1 candidates per iteration, residual convex-upsampled to full res.
    refine: bool = True
    refine_iters: int = 4
    refine_hidden: int = 64
    refine_radius: int = 2
    refine_warp_channels: int = 32
    # (8) ablation switches (ablation.py, scripts/ablation/README.md); the defaults are the full model.
    prior_mass: str = "bin"                     # bin: mass over the candidate bins + M_min gate;
    #                                             density: mixture pdf at the candidate centres,
    #                                             renormalised over the window, no mass gate (B5)
    reliability_gate: bool = True               # False: v_M == 0, the prior acts everywhere (B6)
    cost_adapter: bool = True                   # False: no prior evidence before the 3D UNet (B7)
    sigma_calibrator: bool = True               # False: analytic sigma = sqrt(s_ho^2 + sigma_par^2) (B4)
    refine_without_prior: bool = False          # build the refiner with moa.enabled = False (A0-R)


@dataclass(frozen=True)
class MVMonoConfig:
    """Multi-view monocular prior at stage 1 + the cascade branch after it (models/moa/mv_mono.py).

    ``enabled``: DA3's head runs on the reference and the top ``num_src`` source views
    (pair.txt order = views 1..num_src). Stage 1 pass A (pure matching) -> anchors
    (MVS confidence head + RAC, as LAPE level 0) -> the reference DA3 aligned by one global
    affine (``align``); each source DA3 is pre-aligned with the anchors projected into it,
    splatted (z-buffer) onto the reference stage-1 grid, visibility-filtered and re-aligned
    (one affine) to the anchors on the reference grid. ``mono_agg = deepsets`` (default): every
    view gives an element [Gaussian, signed offset of each hypothesis, validity, is_ref], a shared
    3D conv runs on each, masked mean / max over the views (+ n_valid / V) are concatenated with
    the stage-1 cost volume; ``concat`` (old): three Gaussians + the two source-minus-reference
    differences (+ per-view validity) in fixed view slots. Either is regularised by a new 3D
    UNet -> stage 1.
    ``branch`` (stages 2-4): ``lape`` = the LAPE transitions exactly as before (levels 1-3,
    normal evidence, prior adapter, gamma fusion, refine); ``gru`` = no LAPE at all, a ConvGRU
    per transition (M2Depth's MVS-guided alignment, conditioned on G^mvs = [CV, PV, |d2 PV|])
    aligns the monocular depth to the MVS evidence and gives the next centre; ``lape_s2`` =
    ``lape`` with a two-pass stage 2 (see ``s2_global_gain``).
    """

    enabled: bool = False
    branch: str = "lape"                        # lape | gru | lape_s2
    num_src: int = 2                            # source views whose DA3 is warped (top-k of pair.txt)
    # warp + visibility
    splat_stride: int = 1                       # splat every N-th full-res source pixel
    splat_radius_px: float = 1.5                # a splat feeds a cell within this many pixels of its centre pixel
    edge_dilate: int = 1                        # source DA3 edge (flying pixels) dilation before splatting
    vis_min_hits: int = 2                       # a reference cell needs >= this many front splats
    vis_front_bins: float = 1.0                 # a splat is "front" within this many stage-1 bins of the z-min
    vis_occ_bins: float = 3.0                   # occluded: the source sees >= this many bins nearer (both proxies)
    align: str = "global"                       # global: ONE affine per view (ref = RAC primary model,
                                                # sources fitted to the anchors); RAC only picks anchors.
                                                # region: ref by RAC region models, sources per model
                                                # (piecewise: breaks the depth at region borders)
    # mono volume
    mono_agg: str = "deepsets"                  # deepsets: shared 3D conv per view + masked mean/max
                                                # over the views; concat: fixed view slots (old runs)
    set_dim: int = 8                            # deepsets: channels of the shared per-view 3D conv
    sigma_bins: float = 1.0                     # Gaussian std, stage-1 bins
    diff_clip_bins: float = 8.0                 # concat: source - reference difference, clipped, stage-1
                                                # bins; deepsets: hypothesis offset clipped at this many sigma
    valid_channels: bool = True                 # concat: + one validity channel per view
    # stage 1: downweight the pass-A hypothesis (MultiViewMono._downweight). Where the pass-A depth
    # y is far from the reference mono m0 (A) and matching has no support there — low MVS
    # confidence r, or no source view at any hypothesis — its mass goes to the views' mono
    # Gaussians; sources whose mono agrees with m0 while y does not (B) only add to the gate:
    #   s = s_A * min(1, max(1 - r, no_src) + dw_b_bonus * s_B)
    #   q = (1 - s) P_A + s M            M = mean of the valid views' Gaussian bin masses
    #   stage-1 UNet input += [q, s];  dw_logit: logits += gamma * clamp(log q - log P_A, +-dw_delta_max)
    # (T&T Auditorium ref35: the right wall / floor no source sees, test36; off = old runs)
    dw: bool = False
    dw_tau_bins: float = 2.0                    # A: soft threshold of |y - m0|, stage-1 bins
    dw_b_tau: float = 3.0                       # B: soft threshold of |y - m0| / (max_j |m_j - m0| + 0.5 bin)
    dw_b_bonus: float = 0.25                    # B's share of the gate (sources seldom see what pass A misses)
    dw_logit: bool = True                       # + the log-ratio correction on the stage-1 logits
    dw_gamma: float = 1.0                       # its initial weight gamma (learned, softplus)
    dw_delta_max: float = 4.0                   # clamp of the log-ratio, nats
    # stages 2-4 (both branches): each transition starts from the previous one's final mono
    # (multi-scale local affine / ConvGRU result) lifted to its grid, as M2Depth reuses D^mono_K;
    # off: every stage re-samples the raw DA3 and re-aligns it (LAPE: RAC per level)
    carry_mono: bool = True
    # branch lape_s2: stage 2 runs twice like stage 1. Pass A (plain UNet) -> RAC on the raw DA3
    # at stage-2 resolution -> one global affine (mono1) + the top-k sources warped / aligned
    # there -> [Gaussian(mono1) * gain, Gaussian(carried mono), source - mono1 differences,
    # validity] + stage-2 cost volume -> a second UNet (own weights) -> stage 2. gain is learned,
    # starting low so the re-fitted global mono only rescues what the network learns to trust.
    s2_global_gain: float = 0.2
    # GRU branch (one ConvGRU per transition -> stage 2 / 3 / 4)
    gru_iters: tuple[int, int, int] = (4, 3, 2)
    # inputs follow M2Depth's MVS-GA: G^mvs = [CV, PV, |d2 PV|], (D^mvs, C^mvs), D^mono_k
    gru_hidden: int = 64
    gru_alpha_step: float = 0.1
    gru_b_step_bins: float = 2.0                # largest |d b~| per iteration, parent spacings
    gru_init: str = "mono"                      # mono: D^mono_0 = aligned mono (as M2Depth); mvs: the parent
                                                # MVS depth (ablation: then the GRU never sees the mono shape)


@dataclass(frozen=True)
class MoALossConfig:
    stage_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.5, 2.0)
    moa_stage_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    w_center: float = 1.0
    w_shape: float = 0.5
    w_conf: float = 0.5
    # GT depth discontinuity (log-depth jump between neighbours) excluded from L_shape
    gt_edge_tau: float = 0.03
    # LAPE: deep supervision of stage-1 pass A, and the Gaussian NLL that calibrates sigma
    w_ce_stage1a: float = 0.5
    w_ce_stage2a: float = 0.5                   # mvmono branch lape_s2: stage-2 pass A
    w_sigma_nll: float = 0.1
    sigma_nll_cap_bins: float = 20.0            # residuals beyond this (stage-1 bins) are capped
    sigma_nll_huber: float = 3.0                # NLL tails become linear beyond this many sigma
    # LAPE-GRU
    w_prior_mix: float = 0.1                    # mixture NLL of the monocular prior (trains its weights)
    w_gru: float = 1.0                          # sequence loss of the GRU expert (parent resolution)
    w_gru_child: float = 0.5                    # GRU field lifted onto the child-res DA3 (trains alpha)
    w_gru_tv: float = 0.02                      # edge-aware smoothness of (alpha, b~/D1)
    gru_gamma: float = 0.8                      # sequence weights gamma^(T-1-t)
    w_refine: float = 2.0                       # final refinement, sequence loss at full resolution
    w_refine_conf: float = 0.2
    refine_cap: float = 8.0                     # supervise where |stage4 - GT| <= this many stage-4 spacings
    # multi-view mono prior (mvmono): stage-1 anchor confidence head; GRU branch
    w_mv_conf: float = 0.5
    w_mgru: float = 1.0                         # sequence loss of the transition GRU (parent grid)
    w_mgru_child: float = 1.0                   # lifted field = the child-stage centre (trains alpha)
    w_mgru_tv: float = 0.02                     # edge-aware smoothness of alpha
    w_mgru_nll: float = 0.1                     # sigma of the GRU output (refine input)


@dataclass(frozen=True)
class MoATrainConfig:
    profile: str = "umhpc"
    epochs: int = 10
    max_steps: int = 0                 # 0 = epochs x steps_per_epoch
    lr_schedule_steps: int = 0         # 0 = 跟随实际停止步数
    batch_size: int = 2
    val_batch_size: int = 4
    num_views: int = 5
    num_workers: int = 12
    lr: float = 3e-4
    weight_decay: float = 1.0e-4
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    amp: bool = True
    amp_dtype: str = "bf16"
    seed: int = 20260526
    log_interval: int = 20
    val_interval: int = 2000           # 0 = only at epoch ends
    ckpt_interval: int = 1000
    multi_scale: bool = True
    height: int = 512                  # used when multi_scale is off
    width: int = 640
    da3_missing: str = "error"         # error / skip (legacy offline DA3 cache only)
    nan_grad_patience: int = 10
    # LAPE training-time prior augmentation (per sample, train mode only):
    # drop the whole monocular prior, or perturb one 64x64 block of the DA3 depth
    # (scale +-10%, shift +-2% of the block median) before RAC sees it.
    # LAPE-GRU: both off — the prior is used as DA3 gives it, never dropped or perturbed.
    prior_dropout: float = 0.0
    mono_perturb: float = 0.0


def _train_profile(profile: str) -> MoATrainConfig:
    if profile == "umhpc":
        return MoATrainConfig(profile="umhpc")
    if profile == "local":
        return MoATrainConfig(profile="local", epochs=2, batch_size=1, val_batch_size=1,
                              num_views=3, num_workers=4, lr=1e-4, warmup_steps=500,
                              val_interval=1000, ckpt_interval=500, multi_scale=False,
                              da3_missing="skip")
    raise ValueError(f"unknown profile {profile!r}")


@dataclass(frozen=True)
class MoAMVSConfig:
    paths: ProjectPaths = field(default_factory=ProjectPaths)
    fpn: FPNConfig = field(default_factory=FPNConfig)
    sva: SVAConfig = field(default_factory=lambda: SVAConfig(full=True))
    dino: DINOConfig = field(default_factory=DINOConfig)
    # DinoSVA's constructor takes a SPREConfig; only its SVAFusion widths are read.
    dino_fusion: SPREConfig = field(default_factory=SPREConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    moa: MoAConfig = field(default_factory=MoAConfig)
    feat: FeatureConfig = field(default_factory=FeatureConfig)
    lape: LAPEConfig = field(default_factory=LAPEConfig)
    mvmono: MVMonoConfig = field(default_factory=MVMonoConfig)
    loss: MoALossConfig = field(default_factory=MoALossConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    train: MoATrainConfig = field(default_factory=lambda: _train_profile(
        os.environ.get("UPRMVS_PROFILE", "umhpc")))


def build_moa_config(profile: str | None = None) -> MoAMVSConfig:
    prof = profile or os.environ.get("UPRMVS_PROFILE", "umhpc")
    return MoAMVSConfig(train=_train_profile(prof))


# Sections that define the network. Saved in every checkpoint and restored by
# test_moa.py, so inference rebuilds exactly what was trained.
ARCH_SECTIONS = ("fpn", "sva", "dino", "dino_fusion", "cascade", "moa", "feat", "lape", "mvmono")

# What a section means when a checkpoint predates it. A whole missing section is
# not "today's default": moa1 / moa2 were trained with DINOv3 features, the offline
# DA3 cache and no LAPE, so that is what they must be rebuilt with.
LEGACY_SECTIONS = {
    "feat": FeatureConfig(backbone="dinov3"),
    "lape": LAPEConfig(enabled=False),
    "mvmono": MVMonoConfig(enabled=False),
}
# Fields whose absence in a snapshot means "trained before this module existed".
LEGACY_FIELDS = {("lape", "gru"): False, ("lape", "refine"): False, ("lape", "rac_edge_dilate"): True,
                 ("lape", "rac_vote_sigma"): 0.0,
                 ("mvmono", "mono_agg"): "concat", ("mvmono", "set_dim"): 8,
                 ("mvmono", "dw"): False, ("mvmono", "dw_tau_bins"): 2.0, ("mvmono", "dw_b_tau"): 3.0,
                 ("mvmono", "dw_b_bonus"): 0.25, ("mvmono", "dw_logit"): True, ("mvmono", "dw_gamma"): 1.0,
                 ("mvmono", "dw_delta_max"): 4.0}


def fill_legacy_fields(snapshot: dict, verbose: bool = False) -> dict:
    """A copy of an arch snapshot with the LEGACY_FIELDS a checkpoint predates filled in with what
    it was trained with (for rebuilding it, and for comparing it to today's config on resume)."""
    snapshot = {k: (dict(v) if isinstance(v, dict) else v) for k, v in snapshot.items()}
    for (sec, fname), val in LEGACY_FIELDS.items():
        if sec in snapshot and fname not in snapshot[sec]:
            snapshot[sec][fname] = val
            if verbose:
                print(f"[config] 快照没有 {sec}.{fname} (旧 checkpoint): 按 {val!r} 重建")
    return snapshot


def _to_plain(v):
    if dataclasses.is_dataclass(v):
        return {f.name: _to_plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, (tuple, list)):
        return [_to_plain(x) for x in v]
    if isinstance(v, os.PathLike):
        return str(v)
    return v


def arch_snapshot(cfg: MoAMVSConfig) -> dict:
    return {name: _to_plain(getattr(cfg, name)) for name in ARCH_SECTIONS}


def config_snapshot(cfg: MoAMVSConfig) -> dict:
    return _to_plain(cfg)


def _to_tuple(v):
    return tuple(_to_tuple(x) for x in v) if isinstance(v, list) else v


def _from_dict(cls, data: dict):
    hints = typing.get_type_hints(cls)
    kw = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        v = data[f.name]
        if dataclasses.is_dataclass(hints.get(f.name)) and isinstance(v, dict):
            v = _from_dict(hints[f.name], v)
        kw[f.name] = _to_tuple(v)
    unknown = set(data) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        print(f"[config] {cls.__name__}: ignoring unknown keys {sorted(unknown)}")
    return cls(**kw)


def apply_arch_snapshot(cfg: MoAMVSConfig, snapshot: dict) -> MoAMVSConfig:
    """Replace the architecture sections of ``cfg`` with a checkpoint's snapshot.

    Fields the snapshot does not carry take today's defaults. That is silent by
    construction — a config-only field (no weights attached) changes behaviour
    without changing the state dict — so they are reported: a checkpoint from
    before such a field existed would otherwise be evaluated under semantics it
    was never trained with.
    """
    hints = typing.get_type_hints(MoAMVSConfig)
    snapshot = fill_legacy_fields(snapshot, verbose=True)
    upd ={name: _from_dict(hints[name], snapshot[name]) for name in ARCH_SECTIONS if name in snapshot}
    legacy = {name: LEGACY_SECTIONS[name] for name in LEGACY_SECTIONS if name not in snapshot}
    meaning = {"feat": "feat.backbone=dinov3 + 离线 DA3 缓存", "lape": "lape.enabled=False",
               "mvmono": "mvmono.enabled=False (单视角单目)"}
    if legacy:
        print(f"[config] 快照里没有 {sorted(legacy)} 段 (旧 checkpoint): 按旧语义重建 "
              f"({', '.join(meaning.get(k, k) for k in sorted(legacy))})")
    out = dataclasses.replace(cfg, **upd, **legacy)
    missing = [f"{sec}.{f.name}={getattr(getattr(out, sec), f.name)!r}"
               for sec in ARCH_SECTIONS if sec in snapshot
               for f in dataclasses.fields(getattr(out, sec)) if f.name not in snapshot[sec]]
    if missing:
        print("[config] WARNING 这份 checkpoint 的快照里没有以下字段, 将使用当前代码的默认值 "
              "(训练时的行为可能与此不同):\n  " + "\n  ".join(missing))
    return out
