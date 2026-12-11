"""Loss for MoAMVSNet (MoA.md §11).

    L = sum_s w_s CE_s  +  sum_{s=2..4} lam_s (w_c L_center + w_sh L_shape + w_r L_conf)
        + LAPE: sigma NLL + prior-mixture NLL + GRU sequence / child-res / TV
        + refine: full-res sequence loss + confidence BCE
        + mvmono: stage-1 anchor confidence BCE; GRU branch: sequence / child-grid centre /
          sigma NLL / alpha TV per transition

CE_s is the two-bin soft-label CE of each MVS stage, restricted to pixels whose
GT lies inside that stage's window (a GT outside the window has no correct bin;
getting it inside is the job of the centre, i.e. of L_center). GT is used only
here, never in the forward pass.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from base.config_moa import MoALossConfig
from losses.depth_loss import soft_label_cross_entropy
from models.moa.geometry import depth_to_u, sample_at_feature_pixels, u_to_depth
from models.moa.prior_evidence import normalized_weights

MONO_NAMES = ("rac", "w3", "w7", "w11", "gru")


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.float()
    return (x * m).sum() / m.sum().clamp_min(1.0)


def _gt_at(gt: torch.Tensor, mask: torch.Tensor, hw) -> tuple[torch.Tensor, torch.Tensor]:
    g = sample_at_feature_pixels(gt.unsqueeze(1), hw)
    m = sample_at_feature_pixels(mask.float().unsqueeze(1), hw) > 0.5
    return g, m & (g > 0)


def _smooth_l1(res: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(res, torch.zeros_like(res), reduction="none")


def _shape_loss(pred_u, u_gt, g, m, tau: float, dg: float) -> torch.Tensor:
    """Gradient matching in u (stage-1 bins), excluding GT depth discontinuities."""
    gxc = pred_u[..., :, 1:] - pred_u[..., :, :-1]
    gyc = pred_u[..., 1:, :] - pred_u[..., :-1, :]
    gxg = u_gt[..., :, 1:] - u_gt[..., :, :-1]
    gyg = u_gt[..., 1:, :] - u_gt[..., :-1, :]
    lg = torch.where(m, g, torch.ones_like(g)).log()
    mx = m[..., :, 1:] & m[..., :, :-1] & ((lg[..., :, 1:] - lg[..., :, :-1]).abs() < tau)
    my = m[..., 1:, :] & m[..., :-1, :] & ((lg[..., 1:, :] - lg[..., :-1, :]).abs() < tau)
    hx = _smooth_l1((gxc - gxg) / dg)
    hy = _smooth_l1((gyc - gyg) / dg)
    return ((hx * mx).sum() + (hy * my).sum()) / (mx.sum() + my.sum()).clamp_min(1)


def _tv(f: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    tx = (f[..., :, 1:] - f[..., :, :-1]).abs() * w[..., :, 1:] * w[..., :, :-1]
    ty = (f[..., 1:, :] - f[..., :-1, :]).abs() * w[..., 1:, :] * w[..., :-1, :]
    return (tx.sum() + ty.sum()) / (w.sum() * 2).clamp_min(1.0)


class MoALoss:
    def __init__(self, cfg: MoALossConfig, num_depths_stage1: int) -> None:
        self.cfg = cfg
        self.du_global = 1.0 / float(num_depths_stage1 - 1)

    def __call__(self, outputs: dict, batch: dict, diagnostics: bool = False
                 ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Returns (loss, logs). Log values are detached 0-d tensors (no host sync);
        ``diagnostics`` adds coverage / error / MoA statistics — meant for log steps."""
        cfg = self.cfg
        gt = batch["depth_gt"].float()
        dv = batch["depth_values"].float()
        mask = batch["mask"].float() > 0.5
        mask &= (gt >= dv.amin(dim=1).view(-1, 1, 1)) & (gt <= dv.amax(dim=1).view(-1, 1, 1))
        vmin, vmax = outputs["vmin"], outputs["vmax"]
        total = gt.new_zeros(())
        logs: dict[str, torch.Tensor] = {}

        for s in range(1, 5):
            st = outputs[f"stage{s}"]
            hyp = st["depth_hypos"]
            g, m = _gt_at(gt, mask, tuple(hyp.shape[-2:]))
            inside = (g >= hyp[:, :1]) & (g <= hyp[:, -1:])
            ce = soft_label_cross_entropy(st["logits"], hyp, g[:, 0], (m & inside)[:, 0])
            total = total + cfg.stage_weights[s - 1] * ce
            logs[f"ce_s{s}"] = ce.detach()
            if diagnostics:
                with torch.no_grad():
                    logs[f"cover_s{s}"] = _masked_mean(inside.float(), m)
                    logs[f"err_s{s}_mm"] = _masked_mean((st["depth"] - g).abs(), m)
                    fu = outputs.get(f"fusion{s}")
                    if fu is not None:
                        logs.update(fusion_diagnostics(st, fu, g, m & inside, s))

        for key, w in (("1a", cfg.w_ce_stage1a), ("2a", cfg.w_ce_stage2a)):
            sa = outputs.get(f"stage{key}")
            if sa is None:
                continue
            hyp = sa["depth_hypos"]
            g, m = _gt_at(gt, mask, tuple(hyp.shape[-2:]))
            inside = (g >= hyp[:, :1]) & (g <= hyp[:, -1:])
            ce = soft_label_cross_entropy(sa["logits"], hyp, g[:, 0], (m & inside)[:, 0])
            total = total + w * ce
            logs[f"ce_s{key}"] = ce.detach()
            if diagnostics:
                with torch.no_grad():
                    logs[f"err_s{key}_mm"] = _masked_mean((sa["depth"] - g).abs(), m)

        # LAPE sigma calibration (Gaussian NLL, residual capped) + level-0 confidence
        for key in ("lape1", "moa2", "moa3", "moa4"):
            lo = outputs.get(key)
            if lo is None or not hasattr(lo, "sigma"):
                continue
            hw = tuple(lo.mu.shape[-2:])
            g, m = _gt_at(gt, mask, hw)
            u_gt = depth_to_u(torch.where(m, g, torch.ones_like(g)), vmin, vmax)
            dg = self.du_global
            res = ((lo.mu.detach() - u_gt) / dg).clamp(-cfg.sigma_nll_cap_bins, cfg.sigma_nll_cap_bins)
            sb = lo.sigma / dg
            z = (res / sb).abs()
            c = cfg.sigma_nll_huber
            # Gaussian NLL with Huber tails beyond c sigma: still pushes sigma up for outliers
            # (d/dsigma of c|res|/sigma < 0), but grows linearly, so a prior that is far off
            # early in training cannot dominate the loss.
            nll = torch.log(sb) + torch.where(z <= c, 0.5 * z * z, c * z - 0.5 * c * c)
            vm = (lo.expert_valid > 0.5) & m
            l_nll = (nll * vm).sum() / vm.sum().clamp_min(1)
            total = total + cfg.w_sigma_nll * l_nll
            logs[f"{key}_nll"] = l_nll.detach()

            # prior-mixture NLL: trains the monocular weights the bin mass uses (detached
            # experts / sigmas; level 0 has no centre loss, so this is its only signal)
            if cfg.w_prior_mix > 0 and lo.mixture_weights_raw.shape[1] == lo.mu.shape[1] + 1:
                ev = lo.expert_valid > 0.5
                w = normalized_weights(lo.mixture_weights_raw[:, 1:], ev.float())
                sbd = (lo.sigma.detach() / dg).clamp_min(1e-3)
                zz = (res / sbd).clamp(-c, c)
                logp = torch.log(w.clamp_min(1e-8)) - 0.5 * zz * zz - torch.log(sbd)
                logp = torch.where(ev, logp, torch.full_like(logp, -1e4))
                mm = m & ev.any(dim=1, keepdim=True)
                l_mix = _masked_mean(-torch.logsumexp(logp, dim=1, keepdim=True), mm)
                total = total + cfg.w_prior_mix * l_mix
                logs[f"{key}_mixnll"] = l_mix.detach()

            # LAPE-GRU: sequence loss + shape at the parent grid, the child-res field, smoothness
            if getattr(lo, "gru_seq", None):
                gv = m & (lo.mono_valid > 0.5)
                T = len(lo.gru_seq)
                cap = cfg.sigma_nll_cap_bins
                l_seq = sum(cfg.gru_gamma ** (T - 1 - t)
                            * _masked_mean(_smooth_l1(((xt - u_gt) / dg).clamp(-cap, cap)), gv)
                            for t, xt in enumerate(lo.gru_seq))
                l_seq = l_seq + cfg.w_shape * _shape_loss(lo.gru_seq[-1], u_gt, g, gv, cfg.gt_edge_tau, dg)
                ok = (lo.mono_valid > 0.5) & (lo.edge < 0.5)
                l_tv = _tv(lo.gru_alpha, ok.float()) + _tv(lo.gru_bt / dg, ok.float())
                total = total + cfg.w_gru * l_seq + cfg.w_gru_tv * l_tv
                logs[f"{key}_gru"] = l_seq.detach()
                logs[f"{key}_gru_tv"] = l_tv.detach()
                if diagnostics:
                    with torch.no_grad():
                        logs[f"{key}_gru_err0_mm"] = _masked_mean(
                            (u_to_depth(lo.gru_x0, vmin, vmax) - g).abs(), gv)
                        logs[f"{key}_gru_errT_mm"] = _masked_mean(
                            (u_to_depth(lo.gru_seq[-1], vmin, vmax) - g).abs(), gv)
            if getattr(lo, "gru_child_u", None) is not None and getattr(lo, "gru_seq", None):
                hc = tuple(lo.gru_child_u.shape[-2:])
                gc, mc = _gt_at(gt, mask, hc)
                uc = depth_to_u(torch.where(mc, gc, torch.ones_like(gc)), vmin, vmax)
                mc = mc & lo.gru_child_valid
                cap = cfg.sigma_nll_cap_bins
                l_child = _masked_mean(_smooth_l1(((lo.gru_child_u - uc) / dg).clamp(-cap, cap)), mc)
                total = total + cfg.w_gru_child * l_child
                logs[f"{key}_gru_child"] = l_child.detach()
            if key == "lape1":
                target = torch.exp(-(lo.mvs_u - u_gt).abs() / (lo.du + 1e-8)).detach()
                l_conf = _masked_mean(F.binary_cross_entropy_with_logits(
                    lo.mvs_conf_logit, target, reduction="none"), m)
                total = total + cfg.moa_stage_weights[0] * cfg.w_conf * l_conf
                logs["lape1_conf"] = l_conf.detach()
            if diagnostics:
                logs.update(lape_diagnostics(lo, g, m, u_gt, vmin, vmax, key, dg))

        for s in range(2, 5):
            mo = outputs.get(f"moa{s}")
            if mo is None:
                continue
            hw = tuple(mo.center_u.shape[-2:])
            g, m = _gt_at(gt, mask, hw)
            u_gt = depth_to_u(torch.where(m, g, torch.ones_like(g)), vmin, vmax)
            dg = self.du_global

            l_center = _masked_mean(
                F.smooth_l1_loss((mo.center_u - u_gt) / dg, torch.zeros_like(u_gt), reduction="none"), m)

            l_shape = _shape_loss(mo.center_u, u_gt, g, m, cfg.gt_edge_tau, dg)

            target = torch.exp(-(mo.mvs_u - u_gt).abs() / (mo.du + 1e-8)).detach()
            l_conf = _masked_mean(F.binary_cross_entropy_with_logits(
                mo.mvs_conf_logit, target, reduction="none"), m)

            lam = cfg.moa_stage_weights[s - 2]
            total = total + lam * (cfg.w_center * l_center + cfg.w_shape * l_shape + cfg.w_conf * l_conf)
            logs[f"moa{s}_center"] = l_center.detach()
            logs[f"moa{s}_shape"] = l_shape.detach()
            logs[f"moa{s}_conf"] = l_conf.detach()
            if diagnostics and not hasattr(mo, "sigma"):
                logs.update(moa_diagnostics(mo, g, m, vmin, vmax, s))
            elif diagnostics:
                with torch.no_grad():
                    p = f"moa{s}_"
                    e_c = (mo.center_depth - g).abs()
                    e_m = (u_to_depth(mo.mvs_u, vmin, vmax) - g).abs()
                    logs[p + "err_center_mm"] = _masked_mean(e_c, m)
                    logs[p + "err_mvs_mm"] = _masked_mean(e_m, m)
                    logs[p + "better_frac"] = _masked_mean((e_c < e_m).float(), m)
                    logs[p + "override_rate"] = (mo.alpha > 0.5).float().mean()
                    for j, name in enumerate(("mvs",) + MONO_NAMES[:mo.mixture_weights.shape[1] - 1]):
                        logs[p + f"pi_{name}"] = mo.mixture_weights[:, j].mean()
                    if mo.lfr_flag is not None:
                        f = mo.lfr_flag & m
                        logs[p + "lfr_rate"] = mo.lfr_flag.float().mean()
                        logs[p + "lfr_good"] = ((e_c < e_m) & f).float().sum() / f.float().sum().clamp_min(1)

        for key, pre in (("mvmono", "mv_"), ("mvmono2", "mv2_")):
            mvo = outputs.get(key)
            if mvo is None:
                continue
            hw = tuple(mvo.mvs_u.shape[-2:])
            g, m = _gt_at(gt, mask, hw)
            u_gt = depth_to_u(torch.where(m, g, torch.ones_like(g)), vmin, vmax)
            # stage 2: the target scale is the stage-1 bin (the accuracy RAC asks of an anchor)
            du_t = mvo.du if key == "mvmono" else torch.full_like(mvo.du, self.du_global)
            target = torch.exp(-(mvo.mvs_u - u_gt).abs() / (du_t + 1e-8)).detach()
            l_conf = _masked_mean(F.binary_cross_entropy_with_logits(
                mvo.mvs_conf_logit, target, reduction="none"), m)
            total = total + cfg.w_mv_conf * l_conf
            logs[pre + "conf"] = l_conf.detach()
            if diagnostics:
                logs.update(mvmono_diagnostics(mvo, g, m, vmin, vmax, pre))

        for s in range(2, 5):
            mg = outputs.get(f"mgru{s}")
            if mg is None:
                continue
            l_g, lg = self._mgru_loss(mg, gt, mask, vmin, vmax, s, diagnostics)
            total = total + l_g
            logs.update(lg)

        rf = outputs.get("refine")
        if rf is not None and rf["seq"]:
            hw = tuple(rf["u0"].shape[-2:])
            g, m = _gt_at(gt, mask, hw)
            u_gt = depth_to_u(torch.where(m, g, torch.ones_like(g)), vmin, vmax)
            du = rf["du"].clamp_min(1e-8)
            T = len(rf["seq"])
            # the refinement moves at most T spacings: pixels farther off are the cascade's job
            reach = m & ((rf["u0"] - u_gt).abs() <= cfg.refine_cap * du)
            l_ref = sum(cfg.gru_gamma ** (T - 1 - t) * _masked_mean(_smooth_l1((ut - u_gt) / du), reach)
                        for t, ut in enumerate(rf["seq"]))
            target = torch.exp(-(rf["u"].detach() - u_gt).abs() / du)
            l_rc = _masked_mean(F.binary_cross_entropy_with_logits(rf["conf_logit"], target, reduction="none"), m)
            total = total + cfg.w_refine * l_ref + cfg.w_refine_conf * l_rc
            logs["refine"] = l_ref.detach()
            logs["refine_conf"] = l_rc.detach()
            if diagnostics:
                with torch.no_grad():
                    logs["refine_err0_mm"] = _masked_mean((u_to_depth(rf["u0"], vmin, vmax) - g).abs(), m)
                    logs["refine_errT_mm"] = _masked_mean((rf["depth"] - g).abs(), m)

        logs["loss"] = total.detach()
        return total, logs

    def _mgru_loss(self, mg, gt, mask, vmin, vmax, s: int, diagnostics: bool):
        """GRU branch, transition -> stage s. Residuals in the parent stage's spacing (the unit the
        child window is measured in), capped at ``sigma_nll_cap_bins`` spacings."""
        cfg = self.cfg
        p = f"mgru{s}_"
        logs: dict[str, torch.Tensor] = {}
        total = gt.new_zeros(())
        cap = cfg.sigma_nll_cap_bins
        hw = tuple(mg.mvs_u.shape[-2:])
        g, m = _gt_at(gt, mask, hw)
        u_gt = depth_to_u(torch.where(m, g, torch.ones_like(g)), vmin, vmax)
        du = mg.du.clamp_min(1e-8)
        if mg.seq:
            T = len(mg.seq)
            l_seq = sum(cfg.gru_gamma ** (T - 1 - t) * _masked_mean(_smooth_l1(((ut - u_gt) / du).clamp(-cap, cap)), m)
                        for t, ut in enumerate(mg.seq))
            ok = mg.x_valid & (mg.edge < 0.5)
            l_tv = _tv(mg.alpha, ok.float())
            # sigma of the final estimate: Gaussian NLL with Huber tails (as the LAPE sigma)
            res = ((mg.seq[-1].detach() - u_gt) / du).clamp(-cap, cap)
            sb = (mg.sigma / du).clamp_min(1e-3)
            z = (res / sb).abs()
            c = cfg.sigma_nll_huber
            l_nll = _masked_mean(torch.log(sb) + torch.where(z <= c, 0.5 * z * z, c * z - 0.5 * c * c), m)
            total = total + cfg.w_mgru * l_seq + cfg.w_mgru_tv * l_tv + cfg.w_mgru_nll * l_nll
            logs.update({p + "seq": l_seq.detach(), p + "tv": l_tv.detach(), p + "nll": l_nll.detach()})
        hc = tuple(mg.child_u.shape[-2:])
        gc, mc = _gt_at(gt, mask, hc)
        uc = depth_to_u(torch.where(mc, gc, torch.ones_like(gc)), vmin, vmax)
        du_c = torch.nn.functional.interpolate(du, size=hc, mode="nearest")
        if mg.seq:                                   # no GRU at this transition: nothing to train
            l_child = _masked_mean(_smooth_l1(((mg.child_u - uc) / du_c).clamp(-cap, cap)), mc)
            total = total + cfg.w_mgru_child * l_child
            logs[p + "child"] = l_child.detach()
        if diagnostics:
            with torch.no_grad():
                e_c = (u_to_depth(mg.center_u, vmin, vmax) - gc).abs()
                e_m = (u_to_depth(torch.nn.functional.interpolate(mg.mvs_u, size=hc, mode="nearest"),
                                  vmin, vmax) - gc).abs()
                logs[p + "err_center_mm"] = _masked_mean(e_c, mc)
                logs[p + "err_mvs_mm"] = _masked_mean(e_m, mc)
                logs[p + "better_frac"] = _masked_mean((e_c < e_m).float(), mc)
                logs[p + "lifted_frac"] = _masked_mean(mg.child_valid.float(), mc)
                logs[p + "err0_mm"] = _masked_mean((u_to_depth(mg.u0, vmin, vmax) - g).abs(), m)
                if mg.seq:
                    logs[p + "errT_mm"] = _masked_mean((u_to_depth(mg.seq[-1], vmin, vmax) - g).abs(), m)
                    logs[p + "sigma_bins"] = _masked_mean(mg.sigma / du, m)
                    logs[p + "alpha_abs"] = _masked_mean(mg.alpha.abs(), m & mg.x_valid)
        return total, logs


@torch.no_grad()
def mvmono_diagnostics(mvo, g, m, vmin, vmax, pre: str = "mv_") -> dict[str, torch.Tensor]:
    """Its own grid: per aligned view (ref, src1, ...) error / validity, source warp funnel;
    ``pre`` = mv_ (stage 1) / mv2_ (stage 2, also the learned global-mono gain)."""
    out = {}
    for v in range(mvo.z.shape[1]):
        name = "ref" if v == 0 else f"src{v}"
        vm = mvo.valid[:, v:v + 1] & m
        out[f"{pre}{name}_err_mm"] = _masked_mean((mvo.z[:, v:v + 1] - g).abs(), vm)
        out[f"{pre}{name}_valid"] = _masked_mean(vm.float(), m)
    out[pre + "anchor_frac"] = (mvo.rac.anchor_w > 0).float().mean()
    out[pre + "err_mvs_mm"] = _masked_mean((u_to_depth(mvo.mvs_u, vmin, vmax) - g).abs(), m)
    if mvo.pre_ok.numel():
        out[pre + "src_pre_ok"] = mvo.pre_ok.float().mean()
        out[pre + "src_post_ok"] = mvo.post_ok.float().mean()
        out[pre + "src_pre_a"] = mvo.pre_a.float().mean()
        out[pre + "src_hit"] = mvo.warp_hit.float().mean()
        out[pre + "src_visible"] = mvo.visible.float().mean()
    if mvo.gain is not None:
        out[pre + "global_gain"] = mvo.gain.detach().float()
    if mvo.dw_s is not None:
        # mvmono.dw: how much of the pass-A hypothesis is moved, and whether it should have been
        u_gt = depth_to_u(torch.where(m, g, torch.ones_like(g)), vmin, vmax)
        du = mvo.du.clamp_min(1e-8)
        e_mvs = (mvo.mvs_u - u_gt).abs() / du
        e_ref = (mvo.u[:, :1] - u_gt).abs() / du
        fl = (mvo.dw_s > 0.5) & m
        out[pre + "dw_s_mean"] = _masked_mean(mvo.dw_s, m)
        out[pre + "dw_frac"] = _masked_mean(fl.float(), m)
        out[pre + "dw_nosrc"] = mvo.dw_nosrc.float().mean()
        out[pre + "dw_mvs_wrong"] = _masked_mean((e_mvs >= 2.0).float(), fl)       # flagged: pass A >= 2 bins off
        out[pre + "dw_mono_closer"] = _masked_mean((e_ref < e_mvs).float(), fl & mvo.valid[:, :1])
        if mvo.dw_gamma is not None:
            out[pre + "dw_gamma"] = mvo.dw_gamma.float()
    return out


@torch.no_grad()
def lape_diagnostics(lo, g, m, u_gt, vmin, vmax, key: str, dg: float) -> dict[str, torch.Tensor]:
    """Per monocular expert: error, sigma calibration (mean z^2, share within 1 sigma); RAC state."""
    out = {}
    for j, name in enumerate(MONO_NAMES[:lo.mu.shape[1]]):
        vm = (lo.expert_valid[:, j:j + 1] > 0.5) & m
        e = (u_to_depth(lo.mu[:, j:j + 1], vmin, vmax) - g).abs()
        z = (lo.mu[:, j:j + 1] - u_gt) / lo.sigma[:, j:j + 1].clamp_min(1e-8)
        out[f"{key}_{name}_err_mm"] = _masked_mean(e, vm)
        out[f"{key}_{name}_valid"] = _masked_mean(vm.float(), m)
        out[f"{key}_{name}_sigma_bins"] = _masked_mean(lo.sigma[:, j:j + 1] / dg, vm)
        out[f"{key}_{name}_in1sigma"] = _masked_mean((z.abs() < 1.0).float(), vm)
    out[f"{key}_rac_models"] = lo.rac_ok.float().sum(1).mean()
    out[f"{key}_rac_supported"] = _masked_mean(lo.rac_supported.float(), m)
    out[f"{key}_global_ok"] = lo.global_ok.float().mean()
    return out


@torch.no_grad()
def fusion_diagnostics(st: dict, fu: dict, g: torch.Tensor, m: torch.Tensor, s: int) -> dict[str, torch.Tensor]:
    """Where the prior changed the winner: did it move toward the GT (flip_good) or away?"""
    out = {}
    hyp = st["depth_hypos"]
    a_raw = st["logits_raw"].argmax(1, keepdim=True)
    a_fus = st["logits"].argmax(1, keepdim=True)
    d_raw = hyp.gather(1, a_raw)
    d_fus = hyp.gather(1, a_fus)
    flip = (a_raw != a_fus) & m
    better = (d_fus - g).abs() < (d_raw - g).abs()
    n = m.float().sum().clamp_min(1)
    out[f"fuse_s{s}_flip_good"] = (flip & better).float().sum() / n
    out[f"fuse_s{s}_flip_bad"] = (flip & ~better).float().sum() / n
    for k in ("gamma", "M"):
        if k in fu:
            out[f"fuse_s{s}_{k}"] = fu[k].float().mean()
    if "vM" in fu:
        out[f"fuse_s{s}_vM"] = fu["vM"].float().mean()
    if "active" in fu:
        out[f"fuse_s{s}_active"] = fu["active"].float().mean()
    if "nce_gate" in fu:
        out[f"fuse_s{s}_nce_gate"] = fu["nce_gate"].float().mean()
    return out


@torch.no_grad()
def moa_diagnostics(mo, g: torch.Tensor, m: torch.Tensor, vmin, vmax, s: int) -> dict[str, torch.Tensor]:
    """Is MoA moving the centre closer to GT than the MVS centre it started from?"""
    p = f"moa{s}_"
    z_mvs = u_to_depth(mo.mvs_u, vmin, vmax)
    e_c = (mo.center_depth - g).abs()
    e_m = (z_mvs - g).abs()
    out = {
        p + "err_center_mm": _masked_mean(e_c, m),
        p + "err_mvs_mm": _masked_mean(e_m, m),
        p + "better_frac": _masked_mean((e_c < e_m).float(), m),
        p + "override_rate": (mo.alpha > 0.5).float().mean(),
        p + "conflict": mo.conflict.mean(),
        p + "r_mvs": mo.mvs_confidence.mean(),
        p + "mono_valid": mo.mono_valid.mean(),
        p + "global_ok": mo.global_ok.float().mean(),
        p + "edge_frac": mo.edge.mean(),
        # share of edge pixels the snap sent to the monocular surface (rest -> MVS)
        p + "snap_mono_frac": mo.edge_snap_mono.sum() / mo.edge.sum().clamp_min(1.0),
    }
    for j, name in enumerate(("mvs", "glob", "l3", "l5", "l7")):
        out[p + f"pi_{name}"] = mo.mixture_weights[:, j].mean()
    for j, name in enumerate(("3", "5", "7")):
        out[p + f"aff_valid_{name}"] = mo.affine_valid[:, j].mean()
        out[p + f"offset_only_{name}"] = mo.affine_offset_only[:, j].mean()
        out[p + f"barrier_{name}"] = mo.edge_barrier_rate[:, j].mean()
    return out
