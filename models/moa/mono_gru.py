"""GRU branch of cfg.mvmono: per transition, a ConvGRU aligns the monocular depth to the MVS.

The update follows the MVS-guided alignment (MVS-GA) branch of M2Depth (Lee et al. 2026,
"M2Depth: Unifying Monocular Depth Foundation Priors with Multi-View Stereo", Sec. III-B).
No LAPE at all (no window experts, calibrators, mixture, normal evidence, prior adapter or
gamma fusion). For the transition stage s -> s+1 (t = s-1 = 0, 1, 2), on the stage-s grid:

    G^mvs   = [CV_multi, PV, |d2 PV|]  [B, G+2, D, h, w]                    (M2Depth Eq. 1-2)
              CV_multi: stage-s group-wise correlation (z-scored along D per group: raw
                        magnitudes differ ~200x between stages)
              PV:       stage-s probability volume
              |d2 PV|:  |PV[d+1] - 2 PV[d] + PV[d-1]| (PV = 0 outside the window), peak sharpness
    C^mvs   = PV mass of the 4 bins around the expected index (CasMVSNet photometric confidence)
    D^mono_0 = x: with carry_mono (default) the previous transition's final mono, lifted to this
              grid (M2Depth: D^mono_K is upsampled and reused by the next stage); the first
              transition starts from the stage-1 global affine of DA3 (RAC primary model, robust
              RANSAC + Tukey; M2Depth: global least squares). carry_mono = off: every transition
              restarts from the globally aligned DA3 on its grid.  [gru_init = mono; mvs: the MVS]
    for k = 0..K-1:
        x_k  = [Enc_g(G^mvs), Enc_mvs(D^mvs, C^mvs), Enc_mono(D^mono_k, valid), D^mono_k]
        h_k  = SepConvGRU(h_{k-1}, x_k)                    h_0 = tanh(conv(reference FPN feature))
        head(h_k) -> d b~ (M2Depth's additive residual on D^mono, bounded: <= b_step stage spacings),
                     d alpha (bounded), log sigma
        D^mono_{k+1} = x + b~_{k+1}
    final mono on the child grid (stage s+1), also its window centre:
        up(x + b~) + (1 + alpha) * A * (m_c - up(m_s))
        m_s / m_c: the globally aligned DA3 on this / the child grid, so the detail below the
        stage-s resolution comes from DA3, not from upsampling; A = the local scale the
        previous transitions already applied (1 at the first), carried as up(A (1 + alpha)).
        With A = 1 and x = m_s this is m_c + b~ + alpha (m_c - m_s), the per-stage form.

Enc_g folds D into channels (each transition has its own module, so D = 48 / 16 / 8 is fixed).
The depths enter in that same axis, the window index (u_hyp[0] - u) / spacing / (D - 1), so
the volume and the depth inputs are commensurate at every stage (M2Depth feeds metric depth;
here the cascade windows are per pixel). Enc_g(G^mvs) and Enc_mvs do not change over k and are
computed once. The head is zero-initialised: the cascade starts with the window centred on the
initial D^mono (the window always stretches back to cover the MVS depth). Inputs are detached;
the losses (sequence, child-grid centre, sigma NLL, alpha TV) train only this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.moa.affine_gru import SepConvGRU
from models.moa.evidence import normalize_cost
from models.moa.geometry import axis_spacing, depth_to_u, upsample_nearest


@dataclass
class MonoGRUOutput:
    level: int                    # transition t: stage t+1 -> stage t+2
    x: torch.Tensor               # [B,1,h,w] D^mono_0 in u: carried / aligned mono (y where invalid)
    x_valid: torch.Tensor         # [B,1,h,w] bool
    mvs_u: torch.Tensor           # [B,1,h,w] y
    du: torch.Tensor              # [B,1,h,w] stage spacing
    edge: torch.Tensor            # [B,1,h,w] DA3 edge (float)
    u0: torch.Tensor              # initial u (detached)
    alpha: torch.Tensor           # [B,1,h,w] final (grad -> GRU)
    bt: torch.Tensor
    seq: list                     # u after every iteration (grad through that step)
    sigma: torch.Tensor           # [B,1,h,w] std of the final u (grad -> GRU)
    child_u: torch.Tensor         # [B,1,H,W] centre on the child grid (grad -> GRU)
    child_valid: torch.Tensor     # [B,1,H,W] bool: mono-lifted (else the upsampled u)
    center_u: torch.Tensor        # child_u, detached: the next window centre (and the next x)
    conf: torch.Tensor            # [B,1,h,w] C^mvs (detached)
    child_scale: torch.Tensor     # [B,1,H,W] accumulated local scale A on the child grid (detached)


def gmvs_volume(cv: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """G^mvs = [CV_multi, PV, |second difference of PV along D|]: [B,G,D,h,w] + [B,D,h,w] -> [B,G+2,D,h,w]."""
    pv = prob.float()
    pp = F.pad(pv, (0, 0, 0, 0, 1, 1))                         # PV = 0 outside the window
    curv = (pp[:, 2:] - 2.0 * pv + pp[:, :-2]).abs()
    return torch.cat([normalize_cost(cv), pv.unsqueeze(1), curv.unsqueeze(1)], dim=1)


def photometric_confidence(prob: torch.Tensor) -> torch.Tensor:
    """CasMVSNet confidence: PV mass of bins d-1..d+2 around the (floored) expected index d. [B,1,h,w]."""
    p = prob.float()
    D = p.shape[1]
    s4 = 4.0 * F.avg_pool3d(F.pad(p.unsqueeze(1), (0, 0, 0, 0, 1, 2)), (4, 1, 1), stride=1).squeeze(1)
    idx = (p * torch.arange(D, device=p.device, dtype=p.dtype).view(1, D, 1, 1)).sum(dim=1, keepdim=True)
    return s4.gather(1, idx.long().clamp(0, D - 1)).clamp(0.0, 1.0)


def _encoder(cin: int, mid: int, cout: int, k: int) -> nn.Sequential:
    """Two-layer conv encoder (M2Depth / MonSter style)."""
    return nn.Sequential(nn.Conv2d(cin, mid, k, padding=k // 2), nn.SiLU(),
                         nn.Conv2d(mid, cout, 3, padding=1), nn.SiLU())


class TransitionGRU(nn.Module):
    G_OUT, MVS_OUT, MONO_OUT = 96, 32, 32

    def __init__(self, num_groups: int, num_depths: int, fpn_channels: int, hidden: int = 64,
                 alpha_step: float = 0.1, b_step_bins: float = 2.0) -> None:
        super().__init__()
        self.num_depths = int(num_depths)
        self.enc_g = _encoder((num_groups + 2) * self.num_depths, 128, self.G_OUT, 1)
        self.enc_mvs = _encoder(2, 64, self.MVS_OUT, 7)            # (D^mvs, C^mvs)
        self.enc_mono = _encoder(2, 64, self.MONO_OUT, 7)          # (D^mono_k, mono valid)
        self.ctx = nn.Sequential(nn.Conv2d(fpn_channels, hidden, 1), nn.SiLU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1))
        self.gru = SepConvGRU(hidden, self.G_OUT + self.MVS_OUT + self.MONO_OUT + 1)
        self.head = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(hidden, 3, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.alpha_step = float(alpha_step)
        self.b_step = float(b_step_bins)

    def forward(self, iters: int, *, x, xv, y, du, u_first, conf, gvol, ref_feat, a0, b0,
                a_lim: tuple[float, float]):
        """All maps [B,C,h,w] on the stage grid, detached; ``gvol`` = G^mvs [B,G+2,D,h,w];
        ``u_first`` = the first hypothesis of every window. Returns (alpha, b~, seq, sigma)."""
        if gvol.shape[2] != self.num_depths:
            raise ValueError(f"G^mvs has D={gvol.shape[2]}, this transition was built for {self.num_depths}")
        n = float(max(self.num_depths - 1, 1))
        pos = lambda u: ((u_first - u) / du / n).clamp(-1.0, 2.0)      # window index, 0..1 inside
        g = self.enc_g(gvol.flatten(1, 2))
        m = self.enc_mvs(torch.cat([pos(y), conf], dim=1))
        h = torch.tanh(self.ctx(ref_feat))
        mv = xv > 0.5
        a, b = a0, b0
        seq, o = [], None
        for _ in range(iters):
            a, b = a.detach(), b.detach()
            pu = pos(x + b)
            xk = torch.cat([g, m, self.enc_mono(torch.cat([pu, xv], dim=1)), pu], dim=1)
            h = self.gru(h, xk)
            o = self.head(h).float()
            a = torch.where(mv, (a + self.alpha_step * torch.tanh(o[:, 0:1])).clamp(*a_lim), a)
            b = b + self.b_step * du * torch.tanh(o[:, 1:2])
            seq.append(x + b)
        ls = o[:, 2:3].clamp(-6.0, 6.0) if o is not None else torch.zeros_like(x)
        sigma = (du * torch.exp(ls)).clamp_min(1e-6)
        return a, b, seq, sigma


class MonoGRUCascade(nn.Module):
    """One TransitionGRU per transition (iters 0 = no module: the initial state is passed through)."""

    def __init__(self, vcfg, mcfg, num_groups: int, fpn_channels: int,
                 num_depths: tuple[int, ...]) -> None:
        super().__init__()
        self.vcfg, self.mcfg = vcfg, mcfg
        if str(vcfg.gru_init) not in ("mvs", "mono"):
            raise ValueError(f"mvmono.gru_init must be mvs / mono, got {vcfg.gru_init!r}")
        self.iters = tuple(int(i) for i in vcfg.gru_iters)
        if len(self.iters) != 3:
            raise ValueError("mvmono.gru_iters needs 3 entries (transitions -> stage 2 / 3 / 4)")
        self.grus = nn.ModuleList(
            TransitionGRU(num_groups, int(num_depths[t]), fpn_channels, hidden=vcfg.gru_hidden,
                          alpha_step=vcfg.gru_alpha_step, b_step_bins=vcfg.gru_b_step_bins)
            if n > 0 else nn.Identity() for t, n in enumerate(self.iters))

    def forward(self, t: int, *, x, xv, m_p, mv_p, m_c, mv_c, child_hw, z_prev, prob, u_hyp, cv, ref_feat,
                edge, vmin, vmax, scale=None, carry: bool = True) -> MonoGRUOutput:
        """``x`` / ``xv``: D^mono_0 on this grid (u, bool): the carried mono, or the aligned DA3;
        ``scale``: its accumulated local scale A (None = 1); ``m_p`` / ``mv_p``, ``m_c`` / ``mv_c``:
        the globally aligned DA3 on this / the child grid (for the sub-grid detail). Every other
        map is the stage-(t+1) output on this grid (``cv`` [B,G,D,h,w] raw correlation)."""
        dev = z_prev.device
        f = lambda z: z.detach().float()
        with torch.autocast(device_type=dev.type, enabled=False):
            return self._forward(int(t), f(x), xv.detach(), None if scale is None else f(scale), f(m_p),
                                 mv_p.detach(), f(m_c), mv_c.detach(), tuple(child_hw), f(z_prev), f(prob),
                                 f(u_hyp), f(cv), f(ref_feat), f(edge), vmin.float(), vmax.float(), bool(carry))

    def _forward(self, t, x, xv, scale, m_p, mv_p, m_c, mv_c, child_hw, z_prev, prob, u_hyp, cv, ref_feat,
                 edge, vmin, vmax, carry) -> MonoGRUOutput:
        mcfg = self.mcfg
        y = depth_to_u(z_prev, vmin, vmax)
        du = axis_spacing(u_hyp).clamp_min(1e-8)
        xvf = xv.float()
        x = torch.where(xv, x, y)
        A = torch.ones_like(x) if scale is None else scale
        b0 = y - x if self.vcfg.gru_init == "mvs" else torch.zeros_like(x)
        a0 = torch.zeros_like(x)
        a_lim = (mcfg.a_range[0] - 1.0, mcfg.a_range[1] - 1.0)
        conf = photometric_confidence(prob)

        gru = self.grus[t]
        if isinstance(gru, TransitionGRU) and self.iters[t] > 0:
            a, b, seq, sigma = gru(self.iters[t], x=x, xv=xvf, y=y, du=du, u_first=u_hyp[:, :1], conf=conf,
                                   gvol=gmvs_volume(cv, prob), ref_feat=ref_feat, a0=a0, b0=b0, a_lim=a_lim)
        else:
            a, b, seq, sigma = a0, b0, [], du.clone()

        u_t = x + b
        up = lambda z: upsample_nearest(z, child_hw)
        dv = mv_c & (up(mv_p.float()) > 0.5)                      # DA3 detail exists on both grids
        detail = torch.where(dv, up(A) * (m_c - up(m_p)), torch.zeros_like(m_c))
        lifted = up(u_t) + (1.0 + up(a)) * detail
        # carried: the mono stays valid where it was (the detail is added where DA3 has it);
        # per stage: only where the child DA3 exists, as the next transition re-samples it anyway
        child_valid = (up(xvf) > 0.5) & (dv | carry)
        child_u = torch.where(child_valid, lifted, up(u_t))
        child_scale = up((A * (1.0 + a.detach())).clamp(*mcfg.a_range))
        return MonoGRUOutput(level=t, x=x, x_valid=xv, mvs_u=y, du=du, edge=edge, u0=(x + b0).detach(),
                             alpha=a, bt=b, seq=seq, sigma=sigma, child_u=child_u, child_valid=child_valid,
                             center_u=child_u.detach(), conf=conf, child_scale=child_scale)
