"""Synthetic unit tests for the multi-view mono prior (cfg.mvmono) and its two cascade branches.

    pytest tests/test_mvmono_unit.py -q

CPU only, stub DA3 (tests/test_lape_unit.py), no weights.
"""
from __future__ import annotations

import dataclasses

import torch

from base.config_moa import arch_snapshot, apply_arch_snapshot, build_moa_config
from models.moa.edge import log_depth_edge
from models.moa.geometry import axis_spacing, depth_to_u, sample_at_feature_pixels, stage1_u_hypotheses
from models.moa.mv_mono import MultiViewMono
from test_lape_unit import _StubDA3, _batch

VMIN = torch.tensor(1.0 / 935.0).view(1, 1, 1, 1)
VMAX = torch.tensor(1.0 / 425.0).view(1, 1, 1, 1)
H, W, STRIDE = 128, 160, 8
F_PX = 160.0


def _K():
    return torch.tensor([[F_PX, 0.0, W / 2], [0.0, F_PX, H / 2], [0.0, 0.0, 1.0]])


def _E(cx: float, cy: float = 0.0):
    """World-to-camera of a camera at (cx, cy, 0) looking down +z (R = I)."""
    E = torch.eye(4)
    E[0, 3], E[1, 3] = -cx, -cy
    return E


def _render(E: torch.Tensor, box=(-120.0, 60.0, -90.0, 60.0), z_box=480.0, z_bg=620.0, slope=0.4):
    """Depth of a slanted background plane z = z_bg + slope * Y with a box face z = z_box in front."""
    c = -E[:3, 3]
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                            indexing="ij")
    dx, dy = (xs - W / 2) / F_PX, (ys - H / 2) / F_PX
    depth = (z_bg + slope * c[1] - c[2]) / (1.0 - slope * dy)          # ray-plane, camera z = t (R = I)
    X, Y = c[0] + dx * (z_box - c[2]), c[1] + dy * (z_box - c[2])
    on_box = (X >= box[0]) & (X <= box[1]) & (Y >= box[2]) & (Y <= box[3])
    depth = torch.where(on_box, torch.full_like(depth, z_box - float(c[2])), depth)
    return depth.view(1, 1, H, W)


def _cfg(**mv):
    cfg = build_moa_config("local")
    return dataclasses.replace(cfg, moa=dataclasses.replace(cfg.moa, global_min_eff=4.0),
                               mvmono=dataclasses.replace(cfg.mvmono, enabled=True, **mv))


def _geometry(cfg, src_cx=30.0, a_src=400.0, b_src=100.0):
    """Run MultiViewMono's geometry on the synthetic scene (perfect MVS, every pixel trusted)."""
    E = torch.stack([_E(0.0), _E(src_cx)]).unsqueeze(0)
    K = _K().view(1, 1, 3, 3).repeat(1, 2, 1, 1)
    z_ref, z_src = _render(E[0, 0]), _render(E[0, 1])
    d_ref = (z_ref - 100.0) / 400.0                  # DA3: an affine of the true depth, own per view
    d_src = (z_src - b_src) / a_src
    ones = torch.ones_like(d_ref)
    h, w = H // STRIDE, W // STRIDE
    z_mvs = z_ref[..., ::STRIDE, ::STRIDE].contiguous()
    u_hyp = stage1_u_hypotheses(1, cfg.cascade.num_depths[0], (h, w), torch.device("cpu"))
    mv = MultiViewMono(cfg.moa, cfg.lape, cfg.mvmono, cfg.cascade.num_groups, cfg.cascade.num_depths[0]).eval()
    with torch.no_grad():
        geo = mv._geometry(d_ref, ones, log_depth_edge(d_ref, ones > 0), d_src, ones > 0, z_mvs,
                           torch.ones_like(z_mvs), u_hyp, axis_spacing(u_hyp), K, E, VMIN, VMAX, STRIDE)
    return geo, z_mvs, mv, u_hyp


def test_source_warp_recovers_the_reference_depth():
    """A source DA3 in its own scale, warped and aligned, lands on the reference depth."""
    geo, z_gt, _, _ = _geometry(_cfg(num_src=1))
    v = geo["valid"][:, 1:2]
    assert bool(geo["pre_ok"].all()) and bool(geo["post_ok"].all())
    assert float(v.float().mean()) > 0.6
    err = (geo["z"][:, 1:2] - z_gt).abs()[v]
    assert float(err.median()) < 0.5, float(err.median())
    assert float((err < 2.0).float().mean()) > 0.9                 # only cells at the box rim may differ
    # the reference itself (one global affine; its DA3 is one affine of the truth) is exact too
    assert float((geo["z"][:, :1] - z_gt).abs()[geo["valid"][:, :1]].max()) < 1e-2


def test_visibility_rejects_cells_the_source_cannot_see():
    """Background next to the box that the shifted source sees only as the box: never taken from
    the box (see-through / occlusion) — invalid or the right background depth."""
    geo, z_gt, _, _ = _geometry(_cfg(num_src=1), src_cx=60.0)
    v = geo["valid"][:, 1:2]
    bg = z_gt > 520.0
    wrong = v & bg & ((geo["z"][:, 1:2] - z_gt).abs() > 20.0)
    assert int(wrong.sum()) == 0, int(wrong.sum())
    hidden = bg & ~geo["visible"][:, 0:1]
    assert int(hidden.sum()) > 0                                   # the occluded strip is reported


def test_occlusion_test_flags_the_hidden_background_strip():
    """Shadow-map test with the true depth as proxy: the background strip left of the box is hidden
    from a source moved right; the rest of the background and the box are seen."""
    from models.moa.mv_mono import _grid_xy, _relative
    cfg = _cfg(num_src=1)
    mv = MultiViewMono(cfg.moa, cfg.lape, cfg.mvmono, cfg.cascade.num_groups, cfg.cascade.num_depths[0])
    cx = 120.0
    E = torch.stack([_E(0.0), _E(cx)]).unsqueeze(0)
    K = _K().view(1, 1, 3, 3).repeat(1, 2, 1, 1)
    z_ref, z_src = _render(E[0, 0]), _render(E[0, 1])
    h, w = H // STRIDE, W // STRIDE
    z_cell = z_ref[..., ::STRIDE, ::STRIDE].contiguous()
    R, t = _relative(E[:, 0], E[:, 1])
    occ = mv._occluded(z_cell, _grid_xy(h, w, STRIDE, "cpu"), K[:, 0], K[:, 1], R, t, z_src,
                       torch.ones_like(z_src) > 0, VMIN, VMAX, 1.0 / 47.0)[0, 0]
    # ground truth by ray casting: is the reference point the first surface the source sees?
    X = (torch.arange(w) * STRIDE - W / 2) / F_PX * z_cell[0, 0]            # camera x (= world x)
    xs = (X - cx) / z_cell[0, 0] * F_PX + W / 2                          # its column in the source
    ys = torch.arange(h).view(h, 1).float().expand(h, w) * STRIDE
    inside = (xs >= 0) & (xs <= W - 1)
    zs = z_src[0, 0][ys.long().clamp(0, H - 1), xs.round().long().clamp(0, W - 1)]
    truth = ~inside | (zs < z_cell[0, 0] - 5.0)
    assert int(truth.sum()) > int((~inside).sum())                       # the scene has a hidden strip
    assert torch.equal(occ, truth)


def test_global_alignment_is_one_affine_per_view():
    """align = global: the reference keeps ONE affine even where its DA3 scale differs per surface
    (no region seams); the source re-alignment returns one affine; align = region is piecewise."""
    from types import SimpleNamespace
    from models.moa.mv_mono import ref_affine
    cfg = _cfg(num_src=1)
    assert cfg.mvmono.align == "global"
    geo, _, _, _ = _geometry(cfg)
    zr, vr = geo["z"][0, 0], geo["valid"][0, 0]
    zm = sample_at_feature_pixels(((_render(_E(0.0)) - 100.0) / 400.0), zr.shape)[0, 0]
    A = torch.stack([zm[vr], torch.ones_like(zm[vr])], 1)
    coef = torch.linalg.lstsq(A.double(), zr[vr].double().unsqueeze(1)).solution
    assert float((A.double() @ coef - zr[vr].double().unsqueeze(1)).abs().max()) < 1e-3
    # ref_affine: global = model 0 everywhere, region = per model map
    rac = SimpleNamespace(a=torch.tensor([[2.0, 3.0]]), b=torch.tensor([[1.0, -1.0]]),
                          model_map=torch.tensor([[[[0, 1], [1, 0]]]]))
    a_g, b_g = ref_affine(rac, (2, 2), "global")
    assert torch.equal(a_g, torch.full((1, 1, 2, 2), 2.0)) and torch.equal(b_g, torch.full((1, 1, 2, 2), 1.0))
    a_r, _ = ref_affine(rac, (2, 2), "region")
    assert torch.equal(a_r[0, 0], torch.tensor([[2.0, 3.0], [3.0, 2.0]]))
    # source: two halves with different affines to the anchors
    h, w = 16, 20
    z_mvs = torch.linspace(500.0, 700.0, h * w).view(1, 1, h, w)
    left = torch.arange(w).view(1, 1, 1, w).expand(1, 1, h, w) < w // 2
    z_w = torch.where(left, (z_mvs - 20.0) / 1.0, (z_mvs - 60.0) / 1.2)
    srac = SimpleNamespace(anchor_w=torch.ones(1, 1, h, w), anchor_model=torch.where(left, 1, 2),
                           model_map=torch.where(left, 0, 1), ok=torch.tensor([[True, True]]))
    inv_bin = torch.tensor([47.0 / (1 / 425.0 - 1 / 935.0)])        # 1 / (stage-1 bin width, 1/mm)
    for align, n_aff in (("global", 1), ("region", 2)):
        c = _cfg(num_src=1, align=align)
        mvm = MultiViewMono(c.moa, c.lape, c.mvmono, c.cascade.num_groups, c.cascade.num_depths[0])
        _, _, a_pix, _, ok_pix = mvm._align(z_w, torch.ones_like(left), z_mvs, srac, inv_bin)
        assert bool(ok_pix.all())
        assert len(torch.unique(a_pix.round(decimals=4))) == n_aff, (align, torch.unique(a_pix))


def test_volume_channels_and_gaussian_mass():
    cfg = _cfg(num_src=1, mono_agg="concat")
    geo, _, mv, u_hyp = _geometry(cfg)
    vol = geo["volume"]
    D = u_hyp.shape[1]
    assert vol.shape[1] == mv.num_channels == 2 + 1 + 2
    assert vol.shape[2] == D
    mass = vol[:, :2].sum(2)                                       # per view, over the axis
    v = geo["valid"]
    assert float((mass[v] - 1.0).abs().max()) < 1e-3
    assert float(mass[~v].abs().max()) == 0.0
    # difference channel: constant over D, 0 where either view is invalid
    d = vol[:, 2]
    assert torch.allclose(d, d[:, :1].expand_as(d))
    both = v[:, 0] & v[:, 1]
    assert float(d[:, 0][~both].abs().max()) == 0.0
    assert torch.equal(vol[:, 3:5, 0] > 0.5, v)


def test_deepsets_elements():
    """Default mono_agg = deepsets: one element [g, z, m, is_ref] per view, [B, V, 4, D, h, w]."""
    cfg = _cfg(num_src=1)
    assert cfg.mvmono.mono_agg == "deepsets"
    geo, _, mv, u_hyp = _geometry(cfg)
    el, v, u = geo["volume"], geo["valid"], geo["u"]
    D = u_hyp.shape[1]
    assert mv.deepsets and el.shape == (1, 2, 4, D) + tuple(v.shape[-2:])
    assert mv.num_channels == 2 * cfg.mvmono.set_dim + 1
    g, z, m, ref = el.unbind(2)
    mass = g.sum(2)
    assert float((mass[v] - 1.0).abs().max()) < 1e-3 and float(mass[~v].abs().max()) == 0.0
    assert torch.equal(m[:, :, 0] > 0.5, v) and torch.equal(m, m[:, :, :1].expand_as(m))
    assert float(ref[:, 0].min()) == 1.0 and float(ref[:, 1].abs().max()) == 0.0
    # z = signed offset of each hypothesis from the view's mono, in sigma, clipped and scaled to [-1, 1]
    s = cfg.mvmono.sigma_bins * mv.du_global
    C = cfg.mvmono.diff_clip_bins
    raw = (u_hyp.unsqueeze(1) - u.unsqueeze(2)) / s
    vv = v.unsqueeze(2).expand_as(z)
    inner = vv & (raw.abs() < C)
    assert float((z[inner] - raw[inner] / C).abs().max()) < 1e-5
    assert float((z[vv & (raw.abs() >= C)].abs() - 1.0).abs().max()) < 1e-6
    assert float(z[~vv].abs().max()) == 0.0
    # inside the axis, the Gaussian peaks at the hypothesis nearest the mono (|offset| <= half a bin)
    k = g.argmax(2, keepdim=True)
    on_axis = (v & (u >= 0.0) & (u <= 1.0)).unsqueeze(2)
    assert bool(on_axis.any())
    assert float(z.gather(2, k)[on_axis].abs().max()) <= 0.5 / cfg.mvmono.sigma_bins / C + 1e-5


def test_mono_set_encoder_order_free_and_masked():
    from models.moa.mv_mono import ELEM_CHANNELS, MonoSetEncoder
    torch.manual_seed(0)
    enc = MonoSetEncoder(ELEM_CHANNELS, dim=6)
    B, V, D, h, w = 2, 3, 7, 5, 6
    x = torch.randn(B, V, ELEM_CHANNELS, D, h, w)
    valid = torch.rand(B, V, h, w) > 0.3
    valid[:, :, 0, 0] = False                                       # a pixel no view covers
    out = enc(x, valid)
    assert out.shape == (B, enc.out_channels, D, h, w) and enc.out_channels == 13
    # same set in another order -> same output
    p = torch.tensor([2, 0, 1])
    assert torch.allclose(enc(x[:, p], valid[:, p]), out, atol=1e-6)
    # a view invalid everywhere is out of the set: its content does not matter, and mean / max
    # equal those of the set without it (n_valid / V still counts the configured views)
    v1 = valid.clone()
    v1[:, 1] = False
    x2 = x.clone()
    x2[:, 1] = 123.0
    o1 = enc(x, v1)
    assert torch.equal(enc(x2, v1), o1)
    keep = torch.tensor([0, 2])
    assert torch.allclose(enc(x[:, keep], v1[:, keep])[:, :12], o1[:, :12], atol=1e-6)
    # empty pixel: mean = max = 0, n_valid = 0; elsewhere n_valid = count / V
    assert float(out[:, :, :, 0, 0].abs().max()) == 0.0
    assert torch.allclose(out[:, -1, 0], valid.float().sum(1) / V)
    out.sum().backward()
    assert enc.phi[0].weight.grad is not None and float(enc.phi[0].weight.grad.abs().sum()) > 0


def _net(branch: str, **mv):
    from models.network_moa import MoAMVSNet
    cfg = _cfg(branch=branch, **mv)
    return cfg, MoAMVSNet(cfg, da3_net=_StubDA3())


def _gt_batch():
    b = _batch(V=3)
    b["depth_gt"] = torch.full((1, 64, 80), 600.0)
    b["mask"] = torch.ones(1, 64, 80)
    return b


def test_network_mvmono_lape_forward_backward():
    from losses.moa_loss import MoALoss
    cfg, net = _net("lape")
    assert net.lape_on and net.mono_gru is None and net.mono_decoder is not None
    assert isinstance(net.moa.adapters[0], torch.nn.Identity)            # no level-0 LAPE
    net.train()
    b = _gt_batch()
    out = net(b)
    for k in ("stage1a", "stage1", "stage2", "stage3", "stage4", "mvmono", "moa2", "moa3", "moa4",
              "fusion2", "fusion3", "fusion4", "refine"):
        assert k in out, k
    assert "lape1" not in out and "fusion1" not in out
    assert out["mvmono"].z.shape[1] == 3
    loss, logs = MoALoss(cfg.loss, cfg.cascade.num_depths[0])(out, b, diagnostics=True)
    assert torch.isfinite(loss) and "mv_conf" in logs and "mv_src2_valid" in logs
    loss.backward()
    assert net.mono_decoder.unet.input.conv.weight.grad is not None
    assert net.mv.conf.net[0].weight.grad is not None
    g = net.mono_set.phi[0].weight.grad                                    # deepsets phi is trained
    assert g is not None and float(g.abs().sum()) > 0
    assert all(p.grad is None for p in net.da3_sva.da3.parameters())


def test_mono_set_in_backbone_group_and_concat_still_builds():
    cfg, net = _net("lape")
    assert net.mono_set is not None
    assert net.mono_decoder.unet.input.conv.weight.shape[1] == cfg.cascade.num_groups + 1 + 2 * cfg.mvmono.set_dim + 1
    prior_ids = {id(p) for m in net.prior_modules() for p in m.parameters()}
    assert not any(id(p) in prior_ids for p in net.mono_set.parameters())
    cfg_c, net_c = _net("lape", mono_agg="concat")
    assert net_c.mono_set is None
    assert net_c.mono_decoder.unet.input.conv.weight.shape[1] == cfg_c.cascade.num_groups + 1 + 3 + 2 + 3
    net_c.eval()
    with torch.no_grad():
        out = net_c(_gt_batch())
    assert torch.isfinite(out["stage1"]["depth"]).all() and out["mvmono"].volume.dim() == 5


def test_network_mvmono_gru_forward_backward():
    from losses.moa_loss import MoALoss
    cfg, net = _net("gru")
    assert not net.lape_on and net.moa is None and net.mono_gru is not None and net.refiner is not None
    net.train()
    b = _gt_batch()
    out = net(b)
    for k in ("stage1", "stage2", "stage3", "stage4", "mvmono", "mgru2", "mgru3", "mgru4", "refine"):
        assert k in out, k
    assert not any(k.startswith(("moa", "fusion", "lape")) for k in out)
    loss, logs = MoALoss(cfg.loss, cfg.cascade.num_depths[0])(out, b, diagnostics=True)
    for k in ("mgru2_seq", "mgru3_seq", "mgru4_seq", "mgru2_child", "mgru4_nll", "mv_conf", "refine"):
        assert k in logs and torch.isfinite(logs[k]), k
    loss.backward()
    for t in range(3):
        g = net.mono_gru.grus[t].head[-1].weight.grad
        assert g is not None and float(g.abs().sum()) > 0, t


def test_gru_branch_starts_at_the_initial_mono():
    """Zero-init head: each transition's estimate is its D^mono_0 (gru_init mono = RAC mono, mvs = MVS)."""
    for init, ref in (("mono", "x"), ("mvs", "mvs_u")):
        _, net = _net("gru", gru_init=init)
        net.eval()
        with torch.no_grad():
            out = net(_gt_batch())
        for s in (2, 3, 4):
            mg = out[f"mgru{s}"]
            assert torch.allclose(mg.seq[-1], getattr(mg, ref), atol=1e-6), (init, s)
            assert torch.allclose(mg.u0, getattr(mg, ref), atol=1e-6), (init, s)


def test_gmvs_volume_and_confidence():
    """G^mvs = [z-scored CV, PV, |d2 PV|] (PV = 0 outside the window); C^mvs = CasMVSNet 4-bin mass."""
    from models.moa.mono_gru import gmvs_volume, photometric_confidence
    B, G, D, h, w = 2, 8, 6, 3, 4
    cv = torch.randn(B, G, D, h, w) * 50.0 + 7.0
    prob = torch.zeros(B, D, h, w)
    prob[:, 2] = 1.0                                             # one-hot at d = 2
    g = gmvs_volume(cv, prob)
    assert g.shape == (B, G + 2, D, h, w)
    assert torch.allclose(g[:, :G].mean(dim=2), torch.zeros(B, G, h, w), atol=1e-4)
    assert torch.equal(g[:, G], prob)
    curv = g[:, G + 1, :, 0, 0]
    assert torch.allclose(curv[0], torch.tensor([0.0, 1.0, 2.0, 1.0, 0.0, 0.0]))
    edge = torch.zeros(1, D, 1, 1)
    edge[:, 0] = 1.0                                             # peak on the window border
    assert float(gmvs_volume(torch.randn(1, G, D, 1, 1), edge)[0, G + 1, 0]) == 2.0
    assert torch.allclose(photometric_confidence(prob), torch.ones(B, 1, h, w))
    flat = torch.full((1, D, 1, 1), 1.0 / D)
    assert abs(float(photometric_confidence(flat)) - 4.0 / D) < 1e-6
    split = torch.zeros(1, D, 1, 1)
    split[:, 0] = split[:, 5] = 0.5                              # bimodal: expectation sits between
    assert abs(float(photometric_confidence(split)) - 0.0) < 1e-6


def test_gru_inputs_follow_gmvs():
    """Each transition encodes (G+2)*D channels of its own stage; the GRU sees D^mono in window bins."""
    cfg, net = _net("gru")
    G = cfg.cascade.num_groups
    for t in range(3):
        gru = net.mono_gru.grus[t]
        assert gru.enc_g[0].in_channels == (G + 2) * cfg.cascade.num_depths[t], t
        assert gru.enc_mvs[0].in_channels == 2 and gru.enc_mono[0].in_channels == 2


def _force_rac(net):
    """Stage-1 RAC always accepts a model (one median-ratio scale): with a randomly initialised
    pass A it often finds none on the stub scene, and every mono would then be invalid."""
    orig = net.mv.rac.forward

    def fwd(z_mono, mono_valid, z_mvs, *a, **k):
        r = orig(z_mono, mono_valid, z_mvs, *a, **k)
        m = mono_valid.bool()
        r.a[:, 0], r.b[:, 0], r.ok[:, 0] = z_mvs[m].median() / z_mono[m].median(), 0.0, True
        return dataclasses.replace(r, primary_ok=torch.ones_like(r.primary_ok))
    net.mv.rac.forward = fwd
    return net


def _run(br, **mv):
    cfg, net = _net(br, **mv)
    _force_rac(net)
    net.eval()
    with torch.no_grad():
        out = net(_gt_batch())
    return cfg, net, out


def test_transitions_start_from_the_previous_final_mono():
    """carry_mono: transition k+1 starts from transition k's final mono (GRU: its centre; LAPE: the
    mono-only mixture mean of its lifted experts), not from the re-sampled raw DA3."""
    from models.moa.mv_mono import rac_mono_at
    for br, pre in (("gru", "mgru"), ("lape", "moa")):
        _, net, out = _run(br)
        vmin, vmax = out["vmin"], out["vmax"]
        for s in (3, 4):
            prv, cur = out[f"{pre}{s - 1}"], out[f"{pre}{s}"]
            hw = tuple(cur.x.shape[-2:])
            if br == "gru":
                exp, ev = prv.center_u, prv.child_valid
            else:
                pri = net.moa.lift(prv, hw, out["mono_depth"], out["mono_valid"], vmin, vmax)
                exp, ev = pri["carry"]["u"], pri["carry"]["valid"]
                assert cur.carry is not None
            v = cur.x_valid
            assert bool(v.any()) and not bool((v & ~ev).any()), (br, s)
            assert torch.allclose(cur.x[v], exp[v], atol=1e-6), (br, s)
    # off: LAPE re-runs RAC per level, the GRU re-samples the globally aligned DA3
    _, _, out = _run("lape", carry_mono=False)
    assert all(out[f"moa{s}"].carry is None for s in (2, 3, 4))
    _, _, out = _run("gru", carry_mono=False)
    for s in (2, 3, 4):
        mg = out[f"mgru{s}"]
        raw, rv = rac_mono_at(out["mvmono"].rac, out["mono_depth"], out["mono_valid"], tuple(mg.x.shape[-2:]),
                              out["vmin"], out["vmax"])
        assert torch.equal(mg.x_valid, rv) and torch.allclose(mg.x[rv], raw[rv]), s


def test_carried_mono_keeps_the_da3_detail_and_the_adjustment():
    """Zero-init GRU: the carried chain is exactly the aligned DA3 on every grid (lifting adds DA3's
    sub-grid detail, nothing is lost); a shift made at transition 1 survives into transitions 2-3
    only with carry_mono."""
    from models.moa.mv_mono import rac_mono_at
    _, _, out = _run("gru")
    for s in (2, 3, 4):
        mg = out[f"mgru{s}"]
        hw = tuple(mg.center_u.shape[-2:])
        raw, rv = rac_mono_at(out["mvmono"].rac, out["mono_depth"], out["mono_valid"], hw, out["vmin"], out["vmax"])
        both = rv & mg.child_valid
        assert bool(both.any()) and torch.allclose(mg.center_u[both], raw[both], atol=1e-5), s
        assert torch.allclose(mg.child_scale, torch.ones_like(mg.child_scale)), s
    shift = {}
    for carry in (True, False):
        cfg, net = _net("gru", carry_mono=carry)
        _force_rac(net)
        with torch.no_grad():
            net.mono_gru.grus[0].head[-1].bias[1] = 5.0           # transition 1: b~ += 2 bins x tanh(5) / step
        net.eval()
        with torch.no_grad():
            out = net(_gt_batch())
        mg = out["mgru3"]
        raw, rv = rac_mono_at(out["mvmono"].rac, out["mono_depth"], out["mono_valid"], tuple(mg.x.shape[-2:]),
                              out["vmin"], out["vmax"])
        v = rv & mg.x_valid
        shift[carry] = float(((mg.x - raw)[v] / out["mgru2"].du.max()).median())
    assert shift[True] > 4.0 and abs(shift[False]) < 1e-6, shift


def test_carried_rac_is_an_identity_model():
    """Statistics of an already aligned mono: model 0 = identity, anchors = Tukey-consistent
    candidates (the offset block is rejected), residual scale ~ the noise."""
    from models.moa.rac import carried_rac
    torch.manual_seed(0)
    B, h, w, dg = 1, 24, 32, 1.0 / 47.0
    y = torch.linspace(0.2, 0.8, h * w).view(1, 1, h, w)
    x = y + 0.1 * dg * torch.randn_like(y)
    x[..., :8, :8] += 6.0 * dg                                   # a wrongly carried block
    v = torch.ones_like(y, dtype=torch.bool)
    edge = torch.zeros_like(y)
    r = carried_rac(x, v, y, torch.ones_like(y), edge, torch.ones_like(y), dg, 3, min_eff=4.0)
    assert bool(r.primary_ok.all()) and torch.equal(r.a, torch.ones(1, 3)) and torch.equal(r.b, torch.zeros(1, 3))
    assert r.ok.tolist() == [[True, False, False]]
    anc = r.anchor_w > 0
    assert not bool(anc[..., :8, :8].any()) and float(anc.float().mean()) > 0.85
    assert 0.05 * dg < float(r.scale_u[0, 0]) < 0.3 * dg
    assert torch.equal(r.delta[anc], torch.zeros(int(anc.sum())))
    assert bool(r.supported.all()) and int(r.model_map.abs().sum()) == 0


def test_prior_losses_do_not_touch_the_matching_network():
    """Without CE, the GRU / confidence losses train only the prior modules."""
    from losses.moa_loss import MoALoss
    cfg, net = _net("gru")
    net.train()
    b = _gt_batch()
    out = net(b)
    lcfg = dataclasses.replace(cfg.loss, stage_weights=(0.0,) * 4, w_ce_stage1a=0.0, w_refine=0.0,
                               w_refine_conf=0.0)
    loss, _ = MoALoss(lcfg, cfg.cascade.num_depths[0])(out, b)
    loss.backward()
    for mod in (net.fpn, net.sva_pathway, net.cost_volumes, net.decoders, net.mono_decoder, net.da3_sva):
        for p in mod.parameters():
            assert p.grad is None or float(p.grad.abs().max()) == 0.0


def test_snapshot_without_mvmono_rebuilds_single_view():
    snap = arch_snapshot(_cfg(branch="gru"))
    assert snap["mvmono"]["enabled"] and snap["mvmono"]["branch"] == "gru"
    cfg = apply_arch_snapshot(build_moa_config("local"), snap)
    assert cfg.mvmono.enabled and cfg.mvmono.branch == "gru"
    snap.pop("mvmono")
    cfg = apply_arch_snapshot(build_moa_config("local"), snap)
    assert not cfg.mvmono.enabled


def test_snapshot_before_deepsets_rebuilds_concat():
    """A run trained before mvmono.mono_agg existed was concat: rebuilt and resumed as such."""
    from base.config_moa import fill_legacy_fields
    snap = arch_snapshot(_cfg(branch="lape"))
    assert snap["mvmono"]["mono_agg"] == "deepsets"
    for k in ("mono_agg", "set_dim"):
        snap["mvmono"].pop(k)
    assert apply_arch_snapshot(build_moa_config("local"), snap).mvmono.mono_agg == "concat"
    # resume check (train_moa): the old run equals today's config only with --mv-agg concat
    assert fill_legacy_fields(snap) == arch_snapshot(_cfg(branch="lape", mono_agg="concat"))
    assert fill_legacy_fields(snap) != arch_snapshot(_cfg(branch="lape"))


def test_cli_selects_the_branch():
    import train_moa
    for br in ("lape", "gru", "lape_s2"):
        args = train_moa.parse_args(["--profile", "local", "--num-views", "5", "--mv-mono", br])
        cfg = train_moa.build_config(args)
        assert cfg.mvmono.enabled and cfg.mvmono.branch == br and cfg.mvmono.num_src == 2
        assert cfg.lape.enabled == (br != "gru") and cfg.lape.refine      # the GRU branch has no LAPE
        assert cfg.mvmono.mono_agg == "deepsets"
    args = train_moa.parse_args(["--profile", "local", "--num-views", "5", "--mv-mono", "gru", "--mv-agg", "concat"])
    assert train_moa.build_config(args).mvmono.mono_agg == "concat"
    cfg = train_moa.build_config(train_moa.parse_args(["--profile", "local"]))
    assert not cfg.mvmono.enabled


# --------------------------------------------------------------------------- branch lape_s2
def test_stage2_volume_channels_and_gain():
    """Stage-2 volume = [gain * G(mono1), G(carried), src - mono1, validity]; gain starts low."""
    cfg = _cfg(num_src=1)
    mv2 = MultiViewMono(cfg.moa, cfg.lape, cfg.mvmono, cfg.cascade.num_groups, cfg.cascade.num_depths[0],
                        stage=2)
    assert abs(float(mv2.global_gain) - cfg.mvmono.s2_global_gain) < 1e-6
    B, D, h, w = 1, 16, 4, 5
    u_mid = torch.full((B, 1, h, w), 0.5)
    u_hyp = u_mid + (7.5 - torch.arange(D, dtype=torch.float32)).view(1, D, 1, 1) * 0.005   # descending
    u = torch.cat([u_mid, u_mid + 0.01], 1)                     # ref mono1 at the centre, src 2 spacings up
    valid = torch.ones(B, 2, h, w, dtype=torch.bool)
    vol = mv2._volume2(u_hyp, u, valid, u_mid - 0.01, torch.ones(B, 1, h, w, dtype=torch.bool))
    assert vol.shape == (B, mv2.num_channels, D, h, w) and mv2.num_channels == 2 + 1 + 3
    g_glob, g_car = vol[:, 0], vol[:, 1]
    # mono1's Gaussian has the width of a stage-1 bin: spread over the window, scaled by the gain
    assert float(g_glob.sum(1).max()) <= float(mv2.global_gain) + 1e-5
    assert int(g_car.argmax(1)[0, 0, 0]) > int(g_glob.argmax(1)[0, 0, 0])     # carried mono is deeper
    d = vol[0, 2, 0, 0, 0]
    assert abs(float(d) - 2.0 / cfg.mvmono.diff_clip_bins) < 1e-4
    vol.sum().backward()
    assert mv2.gain_logit.grad is not None and float(mv2.gain_logit.grad.abs()) > 0


def test_network_mvmono_lape_s2_forward_backward():
    from losses.moa_loss import MoALoss
    cfg, net = _net("lape_s2")
    assert net.lape_on and net.s2 and net.mv2 is not None and net.mono_decoder2 is not None
    assert net.mono_decoder2 is not net.decoders[1]
    assert isinstance(net.prior_adapters[1], torch.nn.Identity) and isinstance(net.gamma_heads[1], torch.nn.Identity)
    assert not isinstance(net.prior_adapters[2], torch.nn.Identity)
    assert net.mv2 in net.prior_modules()
    net.train()
    b = _gt_batch()
    out = net(b)
    for k in ("stage1a", "stage1", "stage2a", "stage2", "stage3", "stage4", "mvmono", "mvmono2",
              "moa2", "moa3", "moa4", "fusion3", "fusion4", "refine"):
        assert k in out, k
    assert "fusion2" not in out
    s2a, s2 = out["stage2a"], out["stage2"]
    assert torch.equal(s2a["u_hypos"], s2["u_hypos"])            # same window, two passes
    assert out["mvmono2"].mvs_u.shape[-2:] == s2["depth"].shape[-2:]
    assert out["mvmono2"].z.shape[1] == 3 and out["mvmono2"].gain is not None
    loss, logs = MoALoss(cfg.loss, cfg.cascade.num_depths[0])(out, b, diagnostics=True)
    for k in ("ce_s2a", "err_s2a_mm", "mv_conf", "mv2_conf", "mv2_global_gain", "mv2_src2_valid"):
        assert k in logs, k
    assert torch.isfinite(loss)
    loss.backward()
    assert net.mono_decoder2.unet.input.conv.weight.grad is not None
    assert net.decoders[1].unet.input.conv.weight.grad is not None          # pass A trained by its CE
    assert net.mv2.conf.net[0].weight.grad is not None
    assert net.mv2.gain_logit.grad is not None
    assert all(p.grad is None for p in net.da3_sva.da3.parameters())


def test_lape_s2_needs_the_carried_mono():
    import pytest
    with pytest.raises(ValueError):
        _net("lape_s2", carry_mono=False)


# --------------------------------------------------------------------------- mvmono.dw (stage 1)
def test_downweight_gate_and_mixture():
    """s = s_A * min(1, max(1 - r, no_src) + dw_b_bonus * s_B); q = (1 - s) P_A + s M."""
    from models.moa.mv_mono import gaussian_bin_mass
    cfg = _cfg(num_src=1, dw=True)
    mv = MultiViewMono(cfg.moa, cfg.lape, cfg.mvmono, cfg.cascade.num_groups, cfg.cascade.num_depths[0]).eval()
    assert mv.dw and mv.num_channels == 2 * cfg.mvmono.set_dim + 1 + 2
    D, dg, n = cfg.cascade.num_depths[0], mv.du_global, 6
    u_hyp = stage1_u_hypotheses(1, D, (1, n), torch.device("cpu"))
    y = torch.full((1, 1, 1, n), 20.0 * dg)
    # px: 0 far + low r | 1 far, confident | 2 far, no source view | 3 agrees with m0 (0.5 bin)
    #     4 far, confident, the source agrees with m0 (B) | 5 far, confident, the source disagrees
    m0 = torch.tensor([30.0, 30.0, 30.0, 20.5, 30.0, 30.0]) * dg
    m1 = torch.tensor([0.0, 0.0, 0.0, 0.0, 30.2, 25.0]) * dg
    v1 = torch.tensor([False, False, False, False, True, True])
    r = torch.tensor([0.1, 0.95, 0.95, 0.0, 0.95, 0.95]).view(1, 1, 1, n)
    n_valid = torch.ones(1, D, 1, n)
    n_valid[..., 2] = 0.0
    u = torch.stack([m0, m1]).view(1, 2, 1, n)
    valid = torch.stack([torch.ones(n, dtype=torch.bool), v1]).view(1, 2, 1, n)
    P = gaussian_bin_mass(u_hyp, y, dg, torch.ones_like(y, dtype=torch.bool))[:, 0]
    P = P / P.sum(1, keepdim=True)
    s, q, delta, no_src = mv._downweight(P, u_hyp, y, r, n_valid, u, valid)
    s = s.flatten()
    assert float(s[0]) > 0.85 and float(s[1]) < 0.1 and float(s[2]) > 0.95 and float(s[3]) < 0.05
    assert 0.2 < float(s[4]) < 0.35 and float(s[5]) < 0.1                # B only adds dw_b_bonus
    assert no_src.flatten().tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert torch.allclose(q.sum(1), torch.ones(1, 1, n), atol=1e-4)
    k = q.argmax(1)[0, 0]                                                 # [n]
    uk = u_hyp[0, :, 0].gather(0, k.view(1, n)).flatten()
    assert abs(float(uk[2]) - float(m0[2])) <= dg and abs(float(uk[1]) - float(y.flatten()[1])) <= dg
    assert float(delta[..., 3].abs().max()) < 0.1                       # s ~ 0: no correction
    assert float(delta.abs().max()) <= cfg.mvmono.dw_delta_max + 1e-6


def test_network_mvmono_dw_forward_backward():
    from losses.moa_loss import MoALoss
    for agg, base in (("deepsets", None), ("concat", 3 + 2 + 3)):
        cfg, net = _net("lape", dw=True, mono_agg=agg)
        base = 2 * cfg.mvmono.set_dim + 1 if base is None else base
        assert net.mv.dw and net.mono_dw is not None
        assert net.mono_decoder.unet.input.conv.weight.shape[1] == cfg.cascade.num_groups + 1 + base + 2
        prior_ids = {id(p) for m in net.prior_modules() for p in m.parameters()}
        assert not any(id(p) in prior_ids for p in net.mono_dw.parameters())   # backbone group
    net.train()
    b = _gt_batch()
    out = net(b)
    mvo, st = out["mvmono"], out["stage1"]
    D = cfg.cascade.num_depths[0]
    assert mvo.dw_q.shape[1] == D and mvo.dw_s.shape[1] == 1 and mvo.dw_delta.shape == mvo.dw_q.shape
    assert torch.allclose(mvo.dw_q.sum(1), torch.ones_like(mvo.dw_q[:, 0]), atol=1e-4)
    # the stage-1 logits are the UNet's plus gamma * delta (the decoder max-shifts per pixel)
    diff = st["logits"].float() - st["logits_raw"].float() - float(net.mono_dw.gamma) * mvo.dw_delta
    assert float((diff - diff.mean(1, keepdim=True)).abs().max()) < 1e-3
    loss, logs = MoALoss(cfg.loss, cfg.cascade.num_depths[0])(out, b, diagnostics=True)
    assert torch.isfinite(loss) and "mv_dw_frac" in logs and "mv_dw_gamma" in logs and "mv_dw_s_mean" in logs
    loss.backward()
    assert net.mono_dw.raw.grad is not None
    # dw_logit off: inputs only, no gamma
    cfg2, net2 = _net("gru", dw=True, dw_logit=False)
    assert net2.mono_dw is None
    net2.eval()
    with torch.no_grad():
        o2 = net2(_gt_batch())
    assert o2["mvmono"].dw_q is not None and o2["mvmono"].dw_gamma is None
    assert torch.isfinite(o2["stage1"]["depth"]).all()


def test_snapshot_before_dw_rebuilds_without_it():
    from base.config_moa import fill_legacy_fields
    import train_moa
    snap = arch_snapshot(_cfg(branch="lape"))
    for k in [k for k in snap["mvmono"] if k.startswith("dw")]:
        snap["mvmono"].pop(k)
    assert not apply_arch_snapshot(build_moa_config("local"), snap).mvmono.dw
    assert fill_legacy_fields(snap) == arch_snapshot(_cfg(branch="lape"))      # old runs resume unchanged
    args = train_moa.parse_args(["--profile", "local", "--num-views", "5", "--mv-mono", "lape", "--mv-dw", "on"])
    cfg = train_moa.build_config(args)
    assert cfg.mvmono.dw and cfg.mvmono.dw_logit
    args = train_moa.parse_args(["--profile", "local", "--mv-mono", "gru", "--mv-dw", "on", "--mv-dw-logit", "off"])
    cfg = train_moa.build_config(args)
    assert cfg.mvmono.dw and not cfg.mvmono.dw_logit
    assert not train_moa.build_config(train_moa.parse_args(["--profile", "local", "--mv-mono", "lape"])).mvmono.dw
