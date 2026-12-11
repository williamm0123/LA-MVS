"""Multi-view monocular prior for stage 1 (cfg.mvmono): ref + top-k source DA3, aligned on one grid.

    stage-1 pass A (pure matching) -> MVS confidence r (same head as LAPE level 0)
    RAC (models/moa/rac.py) on the reference DA3 + pass-A depth + r -> anchors (RAC only picks them)
    align = global (default): every view gets ONE affine (piecewise region affines break the
            depth at region borders). Reference: RAC's primary model = RANSAC + Tukey of DA3 ->
            pass-A depth over all candidates, applied to the whole image -> z_ref.
    align = region: the reference under the RAC region models, sources per RAC model (old).
    for every source view j (pair.txt order: views 1..num_src):
      1 pre-align   anchors -> world -> source j; the source DA3 at the projected pixels,
                    RANSAC + Tukey  a_j * DA3_j + b_j ~ anchor depth in camera j. Anchors the
                    source does not see (occluded / outside) sample another surface and are
                    rejected by RANSAC.
      2 warp        a_j * DA3_j + b_j minus the dilated DA3 edge (flying pixels) -> world ->
                    reference camera -> z-buffer on the stage-1 grid (front = largest u). A splat
                    counts for a cell only within splat_radius_px of the image pixel that cell
                    stands for (cell i <-> pixel i*stride, as the plane sweep and the reference
                    DA3 sampling): a whole-cell z-buffer would fatten foreground edges by half a cell.
      3 visibility  a cell keeps the warp only if it got >= vis_min_hits front splats and the
                    reference point is not occluded in the source: projected with the pass-A
                    depth *and* with z_ref into source j, the source DA3 there is >= vis_occ_bins
                    nearer (or the point leaves the frame) for both proxies -> occluded.
                    Both have to agree so that one wrong proxy cannot throw away a source
                    that is right exactly where the reference is wrong.
      4 align       the visible warp is fitted to the anchors on the reference grid (RANSAC +
                    Tukey, one affine for the image; align = region: per RAC model) -> z_src_j.
    volume on the stage-1 axis (u uniform in inverse depth, s = sigma_bins stage-1 bins), mono_agg:
      deepsets (default): one element per view, [B, V, 4, D, h, w] (v = ref, src_1 .. src_k):
        g_v   = Phi((u_up - u_v) / s) - Phi((u_lo - u_v) / s)  Gaussian bin mass, 0 where invalid
        z_v   = clip((u_j - u_v) / s, +-C) / C                signed offset of hypothesis j, 0 where invalid
        m_v   = valid_v                                        (broadcast over D)
        ref_v = 1 for the reference, 0 for the sources        (broadcast over D)
        -> MonoSetEncoder (in the network, trained): shared 3D conv phi per view, masked mean + max
           over the views, + n_valid / V -> [B, 2F+1, D, h, w], concatenated with the cost volume.
      concat (old): [B, C, D, h, w] in fixed view slots
        g_v (as above), d_j = clip((u_src_j - u_ref) / du, +-C) / C (j = 1 .. k, broadcast over D),
        m_v = valid_v (optional, broadcast over D)

``mvmono.dw`` (stage 1): the pass-A hypothesis is downweighted where it is far from the reference
mono and matching has no support there (``_downweight``; y = pass-A depth, m_v = aligned views, bins):
    s_A = soft(|y - m0| >= dw_tau_bins),  s_B = soft(|y - m0| / (max_j |m_j - m0| + 0.5) >= dw_b_tau)
    s   = s_A * min(1, max(1 - r, no_src) + dw_b_bonus * s_B)      no_src = n_valid = 0 at every hypothesis
    q   = (1 - s) P_A + s M,  M = mean over the valid views of their Gaussian bin mass (renormalised)
    -> the network appends [q, s] to the stage-1 UNet input and (dw_logit) adds
       gamma * clamp(log(q + eps) - log(P_A + eps), +-dw_delta_max) to its logits (0 where s = 0).
    soft(x >= tau) = sigmoid((log x - log tau) / 0.25). B only adds: on T&T the views pass A misses
    are mostly the ones the top-2 sources do not see either (test36), and on BlendedMVS sources that
    agree with m0 against pass A were nearly always wrong together with it (test35).

Everything except the confidence head (and the learned gamma) is geometry without gradients (as RAC).

``stage = 2`` (mvmono branch lape_s2): the same geometry on the stage-2 grid, anchored to the
stage-2 pass-A depth (own confidence head), but the volume lives on the stage-2 windows:
    g_glob  = gain * bin mass of N(u_mono1, (sigma_bins stage-1 bins)^2)   mono1 = the reference
              under one global affine fitted at stage 2; gain = sigmoid(learned), starts at
              s2_global_gain; sigma in stage-1 bins = the accuracy of a global fit
    g_carry = bin mass of N(u_carry, (sigma_bins stage-2 spacings)^2)       the carried mono
    d_j     = clip((u_src_j - u_mono1) / spacing, +-C) / C                 j = 1 .. k
    m       = validity of mono1, the sources and the carried mono (optional)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.moa.edge import downsample_edge, log_depth_edge
from models.moa.evidence import (
    MVSConfidenceHead, MVSEvidenceEncoder, gather_depth, normalize_cost, normalize_src_std,
    posterior_stats, pv_curvature,
)
from models.moa.geometry import axis_spacing, depth_to_u, sample_at_feature_pixels, upsample_nearest
from models.moa.global_affine import ransac_tukey_global_affine
from models.moa.prior_evidence import bin_edges
from models.moa.rac import RACAligner, RACResult

U_LO, U_HI = -0.25, 1.25          # accepted u range of an aligned mono depth (as LAPE)
DW_TEMP = 0.25                     # soft thresholds of mvmono.dw, in log units
DW_B_FLOOR_BINS = 0.5              # B: floor of the source disagreement, stage-1 bins
DW_EPS = 1e-3                      # floor of q and P_A in the log-ratio correction


@dataclass
class MVMonoOutput:
    # MVS side (stage-1 grid), the confidence head's loss reads these
    mvs_u: torch.Tensor           # [B,1,h,w] pass-A depth in u
    du: torch.Tensor              # [B,1,h,w] stage-1 spacing
    mvs_confidence: torch.Tensor  # [B,1,h,w]
    mvs_conf_logit: torch.Tensor  # [B,1,h,w] (grad -> confidence head)
    rac: RACResult
    # aligned monocular depths, view 0 = reference
    z: torch.Tensor               # [B,V,h,w] metric depth (1 where invalid)
    u: torch.Tensor               # [B,V,h,w] in u (0 where invalid)
    valid: torch.Tensor           # [B,V,h,w] bool
    # float32, no grad. Stage 1 with mono_agg = deepsets: per-view elements [B,V,4,D,h,w] for the
    # network's MonoSetEncoder; otherwise the decoder channels [B,C,D,h,w]
    volume: torch.Tensor
    # source diagnostics, [B,S] / [B,S,h,w]
    pre_ok: torch.Tensor
    post_ok: torch.Tensor
    pre_a: torch.Tensor
    post_a: torch.Tensor
    warp_hit: torch.Tensor        # cell got any splat
    visible: torch.Tensor         # after the visibility filter
    gain: torch.Tensor | None = None   # stage 2: learned weight of the global-mono Gaussian
    # mvmono.dw (stage 1, no grad): gate s [B,1,h,w], mixture q / log-ratio delta [B,D,h,w],
    # no_src [B,1,h,w] (no source view at any hypothesis); dw_gamma is set by the network
    dw_s: torch.Tensor | None = None
    dw_q: torch.Tensor | None = None
    dw_delta: torch.Tensor | None = None
    dw_nosrc: torch.Tensor | None = None
    dw_gamma: torch.Tensor | None = None


# --------------------------------------------------------------------------- geometry helpers
def _relative(E_from: torch.Tensor, E_to: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-to-camera extrinsics [B,4,4] -> (R [B,3,3], t [B,3,1]) mapping camera ``from`` to ``to``."""
    T = E_to.double() @ torch.linalg.inv(E_from.double())
    return T[:, :3, :3].float(), T[:, :3, 3:4].float()


def _backproject(xy: torch.Tensor, z: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """xy [B,N,2] image pixels, z [B,N] -> camera points [B,3,N]."""
    ones = torch.ones_like(xy[..., :1])
    pix = torch.cat([xy, ones], dim=-1).transpose(1, 2)                   # [B,3,N]
    return torch.linalg.inv(K.double()).float() @ pix * z.unsqueeze(1)


def _project(X: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """camera points [B,3,N] -> (xy [B,N,2] image pixels, z [B,N])."""
    p = K.float() @ X
    z = p[:, 2]
    xy = p[:, :2] / z.clamp_min(1e-6).unsqueeze(1)
    return xy.transpose(1, 2), z


def _grid_xy(h: int, w: int, stride: int, device) -> torch.Tensor:
    """Image pixel of every cell of an h x w grid at ``stride`` (cell i looks at pixel i*stride), [1,h*w,2]."""
    ys = torch.arange(h, device=device, dtype=torch.float32) * stride
    xs = torch.arange(w, device=device, dtype=torch.float32) * stride
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).view(1, h * w, 2)


def _sample_nearest(maps: torch.Tensor, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """maps [B,C,H,W], xy [B,N,2] image pixels -> (values [B,C,N], inside [B,N]). Nearest, exact values."""
    B, C, H, W = maps.shape
    xi = torch.round(xy[..., 0])
    yi = torch.round(xy[..., 1])
    inside = torch.isfinite(xi) & torch.isfinite(yi) & (xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1)
    idx = torch.where(inside, yi * W + xi, torch.zeros_like(xi)).long()
    vals = maps.flatten(2).gather(2, idx.unsqueeze(1).expand(-1, C, -1))
    return vals, inside


def _dilate(mask: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return mask
    return F.max_pool2d(mask.float(), 2 * r + 1, stride=1, padding=r) > 0.5


def ref_affine(rac: RACResult, hw: tuple[int, int], align: str = "global") -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel (a, b) [B,1,h,w] of the reference DA3 -> metric map on grid ``hw``: global = RAC's
    primary model everywhere; region = the RAC region models (model map nearest-upsampled)."""
    B = rac.a.shape[0]
    if align == "global":
        return (rac.a[:, :1].view(B, 1, 1, 1).expand(B, 1, *hw),
                rac.b[:, :1].view(B, 1, 1, 1).expand(B, 1, *hw))
    if align != "region":
        raise ValueError(f"mvmono.align must be global / region, got {align!r}")
    mm = upsample_nearest(rac.model_map.float(), hw).long().flatten(1)
    return rac.a.gather(1, mm).view(B, 1, *hw), rac.b.gather(1, mm).view(B, 1, *hw)


def rac_mono_at(rac: RACResult, mono_depth: torch.Tensor, mono_valid: torch.Tensor, hw: tuple[int, int],
                vmin: torch.Tensor, vmax: torch.Tensor, align: str = "global") -> tuple[torch.Tensor, torch.Tensor]:
    """The stage-1 reference alignment (``ref_affine``) applied to the DA3 sampled on another grid
    ``hw``. Returns (u [B,1,h,w], valid [B,1,h,w] bool)."""
    B = mono_depth.shape[0]
    zc = sample_at_feature_pixels(mono_depth.float(), hw)
    mvc = (sample_at_feature_pixels(mono_valid.float(), hw) > 0.5) & torch.isfinite(zc) & (zc > 0)
    a_px, b_px = ref_affine(rac, hw, align)
    z = a_px * zc + b_px
    v = mvc & rac.primary_ok.view(B, 1, 1, 1) & torch.isfinite(z) & (z > 0)
    u = depth_to_u(torch.where(v, z, torch.ones_like(z)), vmin, vmax)
    v = v & (u > U_LO) & (u < U_HI)
    return torch.where(v, u, torch.zeros_like(u)), v


def gaussian_bin_mass(u_hyp: torch.Tensor, mu: torch.Tensor, sigma: float | torch.Tensor,
                      valid: torch.Tensor) -> torch.Tensor:
    """u_hyp [B,D,h,w]; mu / valid [B,V,h,w] -> [B,V,D,h,w] bin mass of N(mu, sigma^2), 0 where invalid."""
    up, lo = bin_edges(u_hyp)
    up, lo = up.unsqueeze(1), lo.unsqueeze(1)
    m = mu.float().unsqueeze(2)
    s = sigma if isinstance(sigma, float) else sigma.float().unsqueeze(2)
    g = torch.special.ndtr((up - m) / s) - torch.special.ndtr((lo - m) / s)
    return g.clamp_min(0.0) * valid.float().unsqueeze(2)


# --------------------------------------------------------------------------- DeepSets aggregation
ELEM_CHANNELS = 4          # per-view element of the deepsets volume: [g, z, m, is_ref]


class MonoSetEncoder(nn.Module):
    """DeepSets over the views: phi (two 3x3x3 conv3d, shared by every view) on each view's
    element [g, z, m, is_ref], then masked mean and masked max over the views (invalid views are
    left out of the set, not averaged in as zeros) and the fraction of valid views.

    elems [B,V,E,D,h,w], valid [B,V,h,w] bool -> [B, 2*dim+1, D, h, w]. The output does not depend
    on the order of the views (the reference is told apart by its is_ref channel) nor on their
    number; a pixel no view covers gets mean = max = 0 and n_valid = 0."""

    def __init__(self, in_channels: int = ELEM_CHANNELS, dim: int = 8) -> None:
        super().__init__()
        self.dim = int(dim)
        self.phi = nn.Sequential(
            nn.Conv3d(in_channels, self.dim, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(self.dim, self.dim, 3, padding=1), nn.ReLU(inplace=True))

    @property
    def out_channels(self) -> int:
        return 2 * self.dim + 1

    def forward(self, elems: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, V = elems.shape[:2]
        f = self.phi(elems.flatten(0, 1)).unflatten(0, (B, V))           # [B,V,F,D,h,w]
        w = valid.to(f.dtype)[:, :, None, None]                          # [B,V,1,1,h,w]
        n = w.sum(1)                                                     # [B,1,1,h,w]
        f_mean = (f * w).sum(1) / n.clamp_min(1.0)
        f_max = torch.where(w > 0, f, torch.full_like(f, -1e4)).amax(1)
        f_max = torch.where(n > 0, f_max, torch.zeros_like(f_max))
        frac = (n / float(V)).expand(-1, 1, f.shape[3], -1, -1)
        return torch.cat([f_mean, f_max, frac], dim=1)


class DownweightGamma(nn.Module):
    """mvmono.dw_logit: the learned weight gamma = softplus(raw) of the stage-1 log-ratio
    correction, logits + gamma * delta (delta = clamp(log q - log P_A), 0 where s = 0). Sits in the
    network's backbone group: it is trained by the stage-1 cross-entropy, not by a prior loss."""

    def __init__(self, gamma0: float = 1.0) -> None:
        super().__init__()
        g = max(float(gamma0), 1e-4)
        self.raw = nn.Parameter(torch.tensor(math.log(math.expm1(g))))

    @property
    def gamma(self) -> torch.Tensor:
        return F.softplus(self.raw)

    def fuse(self, delta: torch.Tensor):
        """The decoder's branch_prior callback: logits_raw [B,D,h,w] -> logits_raw + gamma * delta."""
        gamma = self.gamma

        def apply(logits: torch.Tensor) -> torch.Tensor:
            return logits + (gamma * delta).to(logits.dtype)

        return apply


# --------------------------------------------------------------------------- module
class MultiViewMono(nn.Module):
    def __init__(self, mcfg, lcfg, vcfg, num_groups: int, num_depths_stage1: int, stage: int = 1) -> None:
        super().__init__()
        self.mcfg, self.lcfg, self.vcfg = mcfg, lcfg, vcfg
        if int(stage) not in (1, 2):
            raise ValueError(f"MultiViewMono stage must be 1 / 2, got {stage}")
        self.stage = int(stage)
        if self.stage == 2:
            g = min(max(float(vcfg.s2_global_gain), 1e-4), 1.0 - 1e-4)
            self.gain_logit = nn.Parameter(torch.tensor(math.log(g / (1.0 - g))))
        self.du_global = 1.0 / float(num_depths_stage1 - 1)
        self.num_src = int(vcfg.num_src)
        if str(vcfg.align) not in ("global", "region"):
            raise ValueError(f"mvmono.align must be global / region, got {vcfg.align!r}")
        if str(vcfg.mono_agg) not in ("deepsets", "concat"):
            raise ValueError(f"mvmono.mono_agg must be deepsets / concat, got {vcfg.mono_agg!r}")
        # the stage-2 volume (branch lape_s2) keeps its fixed channels
        self.deepsets = self.stage == 1 and str(vcfg.mono_agg) == "deepsets"
        self.dw = self.stage == 1 and bool(vcfg.dw)
        self.evidence = MVSEvidenceEncoder(num_groups, dim=mcfg.evidence_dim, hidden=mcfg.evidence_hidden)
        self.conf = MVSConfidenceHead(mcfg.evidence_dim, hidden=mcfg.conf_hidden)
        self.rac = RACAligner(tau=mcfg.global_ransac_tau, min_eff=mcfg.global_min_eff,
                              max_models=lcfg.rac_max_models, a_ratio=tuple(lcfg.rac_a_ratio),
                              min_frac=lcfg.rac_min_frac, edge_dilate=lcfg.rac_edge_dilate)

    @property
    def num_channels(self) -> int:
        """Channels this module adds to the decoder input (deepsets: after MonoSetEncoder; dw: + [q, s])."""
        V = 1 + self.num_src
        if self.stage == 2:                     # g_glob, g_carry, diffs, validity (+ carried)
            return 2 + self.num_src + ((V + 1) if self.vcfg.valid_channels else 0)
        dw = 2 if self.dw else 0
        if self.deepsets:                       # masked mean + max of phi, n_valid / V
            return 2 * int(self.vcfg.set_dim) + 1 + dw
        return V + self.num_src + (V if self.vcfg.valid_channels else 0) + dw

    @property
    def global_gain(self) -> torch.Tensor | None:
        return torch.sigmoid(self.gain_logit) if self.stage == 2 else None

    # ------------------------------------------------------------------ MVS confidence
    def _confidence(self, cv, prob, u_hyp, n_valid, src_std, num_src):
        st = posterior_stats(prob, u_hyp)
        idx = st["mode_idx"]
        curv = pv_curvature(prob)
        nvf = n_valid / float(max(num_src, 1))
        ssn = normalize_src_std(src_std, cv)
        cv_n = normalize_cost(cv)
        if self.training and torch.is_grad_enabled():
            _, F_mvs = checkpoint(self.evidence, cv_n, prob, curv, nvf, ssn, use_reentrant=False)
        else:
            _, F_mvs = self.evidence(cv_n, prob, curv, nvf, ssn)
        du = axis_spacing(u_hyp)
        sig_bins = st["sigma_u"] / (du + 1e-8)
        stats = torch.cat([st["pmax"], st["entropy"], st["gap"], gather_depth(curv, idx),
                           sig_bins.clamp(max=50.0), gather_depth(nvf, idx), gather_depth(ssn, idx)], dim=1)
        r_logit, r = self.conf(F_mvs, stats)
        return r_logit, r, du

    # ------------------------------------------------------------------ forward
    def forward(self, *, mono_depth, mono_valid, mono_edge, src_depth, src_valid, z_mvs, prob, u_hyp,
                cvo, K, E, vmin, vmax, stride: int, carry_u=None, carry_valid=None) -> MVMonoOutput:
        """mono_*: reference DA3 [B,1,H,W] (edge = log-depth edge); src_depth / src_valid [B,S,H,W]
        (views 1..S); z_mvs / prob / u_hyp: pass A of this stage on the h x w grid; K / E [B,V,...].
        ``carry_u`` / ``carry_valid`` [B,1,h,w]: the carried mono (stage 2 only)."""
        dev = z_mvs.device
        with torch.autocast(device_type=dev.type, enabled=False):
            r_logit, r, du = self._confidence(
                cvo.cv.detach().float(), prob.detach().float(), u_hyp.detach().float(),
                cvo.n_valid.detach().float(), cvo.src_std.detach().float(), cvo.num_src)
            with torch.no_grad():
                geo = self._geometry(mono_depth.detach().float(), mono_valid.detach().float(),
                                     mono_edge.detach().float(),
                                     None if src_depth is None else src_depth.detach().float(),
                                     None if src_valid is None else src_valid.detach(),
                                     z_mvs.detach().float(), r.detach(), u_hyp.detach().float(), du,
                                     K.float(), E.float(), vmin.float(), vmax.float(), int(stride))
            if self.stage == 2:
                if carry_u is None:
                    raise ValueError("stage-2 MultiViewMono needs the carried mono (carry_u / carry_valid)")
                geo["volume"] = self._volume2(u_hyp.detach().float(), geo["u"], geo["valid"],
                                              carry_u.detach().float(), carry_valid.detach().bool())
            if self.dw:
                s, q, delta, nosrc = self._downweight(
                    prob.detach().float(), u_hyp.detach().float(), depth_to_u(z_mvs.detach().float(), vmin, vmax),
                    r.detach(), cvo.n_valid.detach().float(), geo["u"], geo["valid"])
                geo.update(dw_s=s, dw_q=q, dw_delta=delta, dw_nosrc=nosrc)
        y = depth_to_u(z_mvs.detach(), vmin, vmax)
        return MVMonoOutput(mvs_u=y, du=du, mvs_confidence=r, mvs_conf_logit=r_logit, gain=self.global_gain, **geo)

    def _geometry(self, mono_depth, mono_valid, mono_edge, src_depth, src_valid, z_mvs, r, u_hyp, du,
                  K, E, vmin, vmax, stride):
        mcfg, vc = self.mcfg, self.vcfg
        B, _, h, w = z_mvs.shape
        hw = (h, w)
        dg = self.du_global
        inv_bin = 1.0 / ((vmax - vmin).reshape(B).float() * dg)

        # ---- reference: RAC (= LAPE level 0) ---------------------------------------
        zm = sample_at_feature_pixels(mono_depth, hw)
        mv = (sample_at_feature_pixels(mono_valid, hw) > 0.5) & torch.isfinite(zm) & (zm > 0)
        zm = torch.where(mv, zm, torch.ones_like(zm))
        edge_bin = (downsample_edge(mono_edge, hw, dilate=mcfg.edge_dilate) >= mcfg.tau_edge).float()
        # rac_vote_sigma is in stage-1 cells: the stage-2 grid is twice as fine
        rac = self.rac(zm, mv, z_mvs, r, edge_bin, inv_bin, vmin, vmax, dg,
                       vote_sigma=float(self.lcfg.rac_vote_sigma) * 2.0 ** (self.stage - 1))
        a_px, b_px = ref_affine(rac, hw, vc.align)
        z_al = a_px * zm + b_px
        ok_ref = mv & rac.primary_ok.view(B, 1, 1, 1) & torch.isfinite(z_al) & (z_al > 0)
        u_ref = depth_to_u(torch.where(ok_ref, z_al, torch.ones_like(z_al)), vmin, vmax)
        v_ref = ok_ref & (u_ref > U_LO) & (u_ref < U_HI)
        z_ref = torch.where(v_ref, z_al, torch.ones_like(z_al))

        zs, vs = [z_ref], [v_ref]
        S = 0 if src_depth is None else min(self.num_src, src_depth.shape[1], K.shape[1] - 1)
        diag = {k: [] for k in ("pre_ok", "post_ok", "pre_a", "post_a", "warp_hit", "visible")}
        for j in range(S):
            zj, vj, dj = self._source(j + 1, src_depth[:, j:j + 1], src_valid[:, j:j + 1], rac, z_mvs, z_ref,
                                      v_ref, K, E, vmin, vmax, inv_bin, du, stride)
            zs.append(zj)
            vs.append(vj)
            for k in diag:
                diag[k].append(dj[k])
        for j in range(S, self.num_src):          # fewer views than configured: empty channels
            zs.append(torch.ones_like(z_ref))
            vs.append(torch.zeros_like(v_ref))
            for k, shape in (("pre_ok", (B,)), ("post_ok", (B,)), ("pre_a", (B,)), ("post_a", (B,))):
                diag[k].append(torch.zeros(shape, device=z_ref.device, dtype=torch.bool if "ok" in k else torch.float32))
            for k in ("warp_hit", "visible"):
                diag[k].append(torch.zeros_like(v_ref[:, 0]))

        z = torch.cat(zs, dim=1)
        valid = torch.cat(vs, dim=1)
        u = torch.where(valid, depth_to_u(z, vmin, vmax), torch.zeros_like(z))
        volume = self._volume(u_hyp, u, valid) if self.stage == 1 else None
        stack = lambda k: torch.stack(diag[k], dim=1) if diag[k] else torch.zeros(B, 0, device=z.device)
        return dict(rac=rac, z=z, u=u, valid=valid, volume=volume,
                    pre_ok=stack("pre_ok"), post_ok=stack("post_ok"), pre_a=stack("pre_a"),
                    post_a=stack("post_a"), warp_hit=stack("warp_hit"), visible=stack("visible"))

    # ------------------------------------------------------------------ one source view
    def _source(self, v, D, Dv, rac, z_mvs, z_ref, v_ref, K, E, vmin, vmax, inv_bin, du, stride):
        mcfg, vc = self.mcfg, self.vcfg
        B, _, h, w = z_mvs.shape
        H, W = D.shape[-2:]
        dev = z_mvs.device
        dg = self.du_global
        Kr, Ks = K[:, 0], K[:, v]
        R_rs, t_rs = _relative(E[:, 0], E[:, v])          # ref cam -> src cam
        R_sr, t_sr = _relative(E[:, v], E[:, 0])          # src cam -> ref cam
        Dv = Dv.bool() & torch.isfinite(D) & (D > 0)
        edge = _dilate(log_depth_edge(D, Dv) >= mcfg.tau_edge, int(vc.edge_dilate))
        usable = Dv & ~edge

        # 1 pre-align: anchors projected into the source
        xy_cell = _grid_xy(h, w, stride, dev).expand(B, -1, -1)
        aw = rac.anchor_w.float().flatten(1)                              # [B,h*w]
        Xs = R_rs @ _backproject(xy_cell, z_mvs.flatten(1), Kr) + t_rs
        xy_s, z_s = _project(Xs, Ks)
        samp, inside = _sample_nearest(torch.cat([D, usable.float()], 1), xy_s)
        ok_s = inside & (z_s > 1e-3) & (samp[:, 1] > 0.5)
        w_pre = (aw * ok_s.float()).view(B, 1, h, w)
        x_pre = torch.where(ok_s, samp[:, 0], torch.ones_like(samp[:, 0])).view(B, 1, h, w)
        a0, b0, ok0 = ransac_tukey_global_affine(x_pre, z_s.clamp_min(1e-3).view(B, 1, h, w), w_pre, inv_bin,
                                                 tau=mcfg.global_ransac_tau, min_eff=mcfg.global_min_eff)
        Zp = a0.view(B, 1, 1, 1) * D + b0.view(B, 1, 1, 1)               # pre-aligned source depth
        good = usable & ok0.view(B, 1, 1, 1) & torch.isfinite(Zp) & (Zp > 1e-3)

        # 2 warp: splat the source onto the reference stage-1 grid, z-buffer in u (front = max u)
        st = max(int(vc.splat_stride), 1)
        Zsub, gsub = Zp[..., ::st, ::st], good[..., ::st, ::st]
        hs, ws = Zsub.shape[-2:]
        ys = torch.arange(hs, device=dev, dtype=torch.float32) * st
        xs = torch.arange(ws, device=dev, dtype=torch.float32) * st
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        xy_src = torch.stack([gx, gy], -1).view(1, -1, 2).expand(B, -1, -1)
        Xr = R_sr @ _backproject(xy_src, Zsub.flatten(1), Ks) + t_sr
        xy_r, z_r = _project(Xr, Kr)
        ci = torch.round(xy_r[..., 0] / stride)
        cj = torch.round(xy_r[..., 1] / stride)
        rad = float(vc.splat_radius_px)
        near_px = ((xy_r[..., 0] - ci * stride).abs() <= rad) & ((xy_r[..., 1] - cj * stride).abs() <= rad)
        u_pt = depth_to_u(z_r.clamp_min(1e-3), vmin.view(B, 1), vmax.view(B, 1))
        ok_pt = (gsub.flatten(1) & (z_r > 1e-3) & torch.isfinite(ci) & torch.isfinite(cj) & near_px
                 & (ci >= 0) & (ci <= w - 1) & (cj >= 0) & (cj <= h - 1) & (u_pt > U_LO) & (u_pt < U_HI))
        N = h * w
        idx = torch.where(ok_pt, cj * w + ci, torch.full_like(ci, float(N))).long()
        front = torch.full((B, N + 1), float("-inf"), device=dev)
        front.scatter_reduce_(1, idx, torch.where(ok_pt, u_pt, torch.full_like(u_pt, float("-inf"))),
                              reduce="amax", include_self=True)
        near = ok_pt & (u_pt >= front.gather(1, idx) - float(vc.vis_front_bins) * dg)
        hits = torch.zeros(B, N + 1, device=dev).scatter_add_(1, idx, near.float())
        front, hits = front[:, :N].view(B, 1, h, w), hits[:, :N].view(B, 1, h, w)
        hit = torch.isfinite(front)
        u_w = torch.where(hit, front, torch.zeros_like(front))
        # u_w is the u of a real point (z > 0), so vmin + u_w (vmax - vmin) = 1 / z > 0
        z_w = torch.where(hit, 1.0 / (vmin + u_w * (vmax - vmin)).clamp_min(1e-12), torch.ones_like(u_w))

        # 3 visibility: enough front splats, and not occluded in the source under both proxies
        occ = self._occluded(z_mvs, xy_cell, Kr, Ks, R_rs, t_rs, Zp, good, vmin, vmax, dg)
        occ_m = self._occluded(z_ref, xy_cell, Kr, Ks, R_rs, t_rs, Zp, good, vmin, vmax, dg)
        occ = torch.where(v_ref, occ & occ_m, occ)
        vis = hit & (hits >= float(vc.vis_min_hits)) & ~occ

        # 4 align the visible warp to the anchors on the reference grid
        a1, ok1, a_pix, b_pix, ok_pix = self._align(z_w, vis, z_mvs, rac, inv_bin)
        z_al = a_pix * z_w + b_pix
        u_al = depth_to_u(z_al.clamp_min(1e-3), vmin, vmax)
        valid = vis & ok_pix & torch.isfinite(z_al) & (z_al > 1e-3) & (u_al > U_LO) & (u_al < U_HI)
        z_al = torch.where(valid, z_al, torch.ones_like(z_al))
        diag = {"pre_ok": ok0, "post_ok": ok1, "pre_a": a0, "post_a": a1,
                "warp_hit": hit[:, 0], "visible": vis[:, 0]}
        return z_al, valid, diag

    def _occluded(self, z_proxy, xy_cell, Kr, Ks, R_rs, t_rs, Zp, good, vmin, vmax, dg):
        """Reference cells (at depth ``z_proxy``) the source does not see: outside its frame, or its
        pre-aligned DA3 there is >= vis_occ_bins nearer. Cells whose source pixel has no usable DA3
        are not judged (False). [B,1,h,w] bool."""
        B, _, h, w = z_proxy.shape
        X = R_rs @ _backproject(xy_cell, z_proxy.flatten(1), Kr) + t_rs
        xy, z = _project(X, Ks)
        samp, inside = _sample_nearest(torch.cat([Zp, good.float()], 1), xy)
        inside = inside & (z > 1e-3)
        seen = inside & (samp[:, 1] > 0.5)
        u_src = depth_to_u(samp[:, 0].clamp_min(1e-3), vmin.view(B, 1), vmax.view(B, 1))
        u_pt = depth_to_u(z.clamp_min(1e-3), vmin.view(B, 1), vmax.view(B, 1))
        nearer = seen & (u_src - u_pt > float(self.vcfg.vis_occ_bins) * dg)
        return (~inside | nearer).view(B, 1, h, w)

    def _align(self, z_w, vis, z_mvs, rac, inv_bin):
        """Fit the warped depth to the anchors: one affine for the image (align = global), and with
        align = region one per RAC model (its own anchors, applied to its region) where that fit succeeds."""
        mcfg = self.mcfg
        B = z_w.shape[0]
        aw = rac.anchor_w.float() * vis.float()
        fit = lambda wt: ransac_tukey_global_affine(z_w, z_mvs, wt, inv_bin, tau=mcfg.global_ransac_tau,
                                                    min_eff=mcfg.global_min_eff)
        a, b, ok = fit(aw)
        a_pix = a.view(B, 1, 1, 1).expand_as(z_w).clone()
        b_pix = b.view(B, 1, 1, 1).expand_as(z_w).clone()
        ok_pix = ok.view(B, 1, 1, 1).expand_as(z_w).clone()
        if self.vcfg.align == "region" and rac.anchor_model is not None:
            for k in range(rac.ok.shape[1]):
                if not bool(rac.ok[:, k].any()):
                    continue
                ak, bk, okk = fit(aw * (rac.anchor_model == k + 1).float())
                use = (rac.model_map == k) & (okk & rac.ok[:, k]).view(B, 1, 1, 1)
                a_pix = torch.where(use, ak.view(B, 1, 1, 1), a_pix)
                b_pix = torch.where(use, bk.view(B, 1, 1, 1), b_pix)
                ok_pix = ok_pix | use
        return a, ok_pix.flatten(1).any(1), a_pix, b_pix, ok_pix

    # ------------------------------------------------------------------ pass-A downweighting
    @torch.no_grad()
    def _downweight(self, prob, u_hyp, y, r, n_valid, u, valid):
        """mvmono.dw (module docstring). prob / u_hyp / n_valid [B,D,h,w] (pass A); y / r [B,1,h,w];
        u / valid [B,V,h,w] (aligned views, ref first). Returns s [B,1,h,w], q / delta [B,D,h,w],
        no_src [B,1,h,w] (float)."""
        vc = self.vcfg
        dg = self.du_global

        def soft_ge(x, tau):
            return torch.sigmoid((x.clamp_min(1e-6).log() - math.log(float(tau))) / DW_TEMP)

        ub, yb = u / dg, y / dg
        v0 = valid[:, :1]
        em = (yb - ub[:, :1]).abs()
        s_a = soft_ge(em, vc.dw_tau_bins) * v0.float()
        no_src = (n_valid.amax(1, keepdim=True) <= 0).float()
        gate = torch.maximum(1.0 - r.float(), no_src)
        if u.shape[1] > 1:
            vs = valid[:, 1:] & v0
            d = torch.where(vs, (ub[:, 1:] - ub[:, :1]).abs(), torch.zeros_like(ub[:, 1:]))
            s_b = soft_ge(em / (d.amax(1, keepdim=True) + DW_B_FLOOR_BINS), vc.dw_b_tau) * vs.any(1, keepdim=True)
            gate = gate + float(vc.dw_b_bonus) * s_b
        s = s_a * gate.clamp(0.0, 1.0)
        # M: the views' Gaussians, averaged over the valid views and renormalised on the axis
        G = gaussian_bin_mass(u_hyp, u, float(vc.sigma_bins) * dg, valid)          # [B,V,D,h,w]
        M = G.sum(1) / valid.float().sum(1, keepdim=True).clamp_min(1.0)
        mass = M.sum(1, keepdim=True)
        M = M / mass.clamp_min(1e-6)
        s = s * (mass > 0.5).float()            # the views' mass mostly outside the axis: leave pass A
        P = prob / prob.sum(1, keepdim=True).clamp_min(1e-8)
        q = (1.0 - s) * P + s * M
        dmax = float(vc.dw_delta_max)
        delta = ((q + DW_EPS).log() - (P + DW_EPS).log()).clamp(-dmax, dmax)
        return s, q, delta, no_src

    # ------------------------------------------------------------------ volume
    def _volume(self, u_hyp, u, valid):
        """Stage-1 axis = full range, uniform in u with spacing du_global."""
        vc = self.vcfg
        dg = self.du_global
        S = u.shape[1] - 1
        D = u_hyp.shape[1]
        s = float(vc.sigma_bins) * dg
        g = gaussian_bin_mass(u_hyp, u, s, valid)
        if self.deepsets:                        # [B,V,4,D,h,w]: g, z, m, is_ref per view
            C = float(vc.diff_clip_bins)
            m = valid.float().unsqueeze(2).expand_as(g)
            z = ((u_hyp.unsqueeze(1) - u.unsqueeze(2)) / s).clamp(-C, C) / C * m
            is_ref = torch.zeros_like(g)
            is_ref[:, 0] = 1.0
            return torch.stack([g, z, m, is_ref], dim=2)
        chans = [g]
        if S > 0:
            C = float(vc.diff_clip_bins)
            both = (valid[:, 1:] & valid[:, :1]).float()
            d = ((u[:, 1:] - u[:, :1]) / dg).clamp(-C, C) / C * both
            chans.append(d.unsqueeze(2).expand(-1, -1, D, -1, -1))
        if vc.valid_channels:
            chans.append(valid.float().unsqueeze(2).expand(-1, -1, D, -1, -1))
        return torch.cat(chans, dim=1)

    def _volume2(self, u_hyp, u, valid, carry_u, carry_valid):
        """Stage-2 axis = the per-pixel windows (spacing from ``u_hyp``); see the module docstring."""
        vc = self.vcfg
        D = u_hyp.shape[1]
        du = axis_spacing(u_hyp).clamp_min(1e-8)
        g_glob = gaussian_bin_mass(u_hyp, u[:, :1], float(vc.sigma_bins) * self.du_global, valid[:, :1])
        g_car = gaussian_bin_mass(u_hyp, carry_u, float(vc.sigma_bins) * du, carry_valid)
        chans = [self.global_gain * g_glob, g_car]
        if u.shape[1] > 1:
            C = float(vc.diff_clip_bins)
            both = (valid[:, 1:] & valid[:, :1]).float()
            d = ((u[:, 1:] - u[:, :1]) / du).clamp(-C, C) / C * both
            chans.append(d.unsqueeze(2).expand(-1, -1, D, -1, -1))
        if vc.valid_channels:
            m = torch.cat([valid, carry_valid], dim=1).float()
            chans.append(m.unsqueeze(2).expand(-1, -1, D, -1, -1))
        return torch.cat(chans, dim=1)
