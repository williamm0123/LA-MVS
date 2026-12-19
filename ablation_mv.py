"""Retrained ablations of the multi-view mono model (mvmono lape_s2 = MVMDS_LAPE_S2_DTU_E10): one
preset per row, each differing from FULL in one module and nothing else.

    python ablation_mv.py --list                                         # the preset table
    python ablation_mv.py --exp NOSRC --name ABLMV_NOSRC_E10 --epochs 10 # umhpc, DTU
    python ablation_mv.py --exp NOS2 --profile local --name ablmv_smoke --max-steps 3

FULL = the LAPE_S2 recipe of scripts/train_mvmono_umhpc.sh (BRANCH=lape_s2, today's defaults):
DA3 features (online), multi-view mono stage 1 (ref + top-2 source DA3, warp + visibility + one
global affine each, DeepSets mono volume, new stage-1 UNet; MVS downweight off), carried mono,
two-pass stage 2 with the re-fitted global mono, LAPE transitions (+ LAPE-GRU expert) at
stages 2-4, 1/2-res refinement. Same loop / data / loss / schedule as train_moa.py
(train_moa.run); the switches are architecture fields, recorded in the checkpoint snapshot, so
test_moa.py / test_dtu.py rebuild each variant as trained. Batch scripts, testing and the table:
scripts/ablation_mv/README.md.
"""
from __future__ import annotations

import dataclasses

# base = scripts/train_mvmono_umhpc.sh with BRANCH=lape_s2 (args train_moa would get there)
BASE_ARGS = {"moa": "on", "lape": "on", "feat_backbone": "da3", "mv_mono": "lape_s2", "mv_num_src": 2,
             "mv_agg": "deepsets", "mv_dw": "off", "mv_dw_logit": "on", "refine": "on"}
NO_VIS = {"vis_min_hits": 1, "vis_occ_bins": 1.0e6}        # any splat counts, occlusion never fires
NO_NCE = {"nce_stages": (False,) * 4}                       # with lape_s2 only stage 3 has NCE at all

# Schedule per tier: tiers 1-2 train the full 10 epochs; tiers 3-4 (LAPE internals at stages 3-4,
# sensitivity) train 5 epochs (own cosine) and are compared with FULL trained the same way (ABLMV_FULL_E5).
TIER_EPOCHS = {1: 10, 2: 10, 3: 5, 4: 5}

# id -> (tier, question it answers, base-arg overrides, mvmono overrides, lape overrides, reference row)
# The reference row is what the row differs from in exactly one module (FULL unless stated).
EXPERIMENTS = {
    # ---- tier 1: the modules of the paper: leave-one-out from FULL, the cumulative chain, the lower bound
    "FULL": (1, "full LAPE_S2 (seed 1 = MVMDS_LAPE_S2_DTU_E10; extra seeds measure noise)", {}, {}, {}, "FULL"),
    "NOMV": (1, "no multi-view mono at all: single-view LAPE everywhere (level-0 two-pass stage 1, LAPE "
                "fusion at stage 2) + GRU + refine, no carried mono", {"mv_mono": "off"}, {}, {}, "FULL"),
    "NOSRC": (1, "multi-view -> ref only: stage-1 / stage-2 mono volumes see no warped source DA3",
              {"mv_num_src": 0}, {}, {}, "FULL"),
    "NOS2": (1, "one-pass stage 2 (branch lape): no stage-2 global mono re-fit / second UNet",
             {"mv_mono": "lape"}, {}, {}, "FULL"),
    "NOS2NC": (1, "NOS2 without the carried mono (every stage re-samples raw DA3 + RAC); vs NOS2, as lape_s2 "
                  "needs carry. Cumulative chain: A0 -> NOMV -> NOS2NC -> NOS2 -> FULL", {"mv_mono": "lape"},
               {"carry_mono": False}, {}, "NOS2"),
    "NOGRU": (1, "no LAPE-GRU expert in the stage 2-4 transitions", {}, {}, {"gru": False}, "FULL"),
    "NOREF": (1, "no 1/2-res refinement (final depth = stage 4)", {"refine": "off"}, {}, {}, "FULL"),
    "A0": (1, "no monocular prior anywhere (DA3 only as matching features), no refinement",
           {"moa": "off", "mv_mono": "off", "refine": "off"}, {}, {"gru": False}, "FULL"),
    # ---- tier 2: design choices inside the multi-view mono / two-pass stage 2 (10 epochs)
    "REGION": (2, "piecewise RAC-region affines instead of ONE global affine per view", {}, {"align": "region"}, {},
               "FULL"),
    "NOVIS": (2, "warped source DA3 without the visibility / occlusion filter", {}, NO_VIS, {}, "FULL"),
    "CONCAT": (2, "mono volume by fixed view slots instead of DeepSets", {"mv_agg": "concat"}, {}, {}, "FULL"),
    "SRC1": (2, "one warped source view (top-1) instead of two", {"mv_num_src": 1}, {}, {}, "FULL"),
    "SRC4": (2, "four warped source views (all of the 5-view input) instead of two", {"mv_num_src": 4}, {}, {},
             "FULL"),
    "GRUDS": (2, "stages 2-4 by the M2Depth-style ConvGRU (branch gru) instead of LAPE; vs NOS2 "
                 "(= MVMDS_GRU_DTU_E10)", {"mv_mono": "gru"}, {}, {}, "NOS2"),
    # ---- tier 3: LAPE evidence at stages 3-4 (the only stages lape_s2 fuses it), 5 epochs vs FULL_E5
    "CTR34": (3, "no prior evidence at stages 3-4: no cost adapter, gamma = 0, no NCE (prior = centres only)",
              {}, {}, {"cost_adapter": False, "gamma_max": 0.0, **NO_NCE}, "FULL"),
    "LOGIT": (3, "logit injection only (no cost adapter)", {}, {}, {"cost_adapter": False}, "FULL"),
    "ADPT": (3, "cost adapter only (gamma = 0)", {}, {}, {"gamma_max": 0.0}, "FULL"),
    "NONCE": (3, "no normal-consistent evidence (stage 3)", {}, {}, NO_NCE, "FULL"),
    "DENS": (3, "pdf at the candidates, renormalised (no bin mass, no mass gate)", {}, {},
             {"prior_mass": "density"}, "FULL"),
    "NOVM": (3, "no matching-reliability gate (v_M = 0, the prior acts everywhere)", {}, {},
             {"reliability_gate": False}, "FULL"),
    "NOCAL": (3, "analytic sigma, no calibrator", {}, {}, {"sigma_calibrator": False}, "FULL"),
    # ---- tier 4: sensitivity of the mono-volume Gaussian width (5 epochs vs FULL_E5)
    "SIG05": (4, "mono-volume Gaussian sigma 0.5 bin (default 1)", {}, {"sigma_bins": 0.5}, {}, "FULL"),
    "SIG2": (4, "mono-volume Gaussian sigma 2 bins (default 1)", {}, {"sigma_bins": 2.0}, {}, "FULL"),
}
# collect.py: which row each row is compared with (Δ, paired per-scan test)
REFERENCE = {k: v[5] for k, v in EXPERIMENTS.items()}


def describe() -> str:
    rows = [f"{'id':7s} tier  ep  vs     description"]
    rows += [f"{k:7s} {v[0]:>4d}  {TIER_EPOCHS[v[0]]:>2d}  {v[5]:6s} {v[1]}" for k, v in EXPERIMENTS.items()]
    return "\n".join(rows)


def parse_args(argv=None):
    import train_moa        # torch: kept out of module scope so the table imports on a login node

    p = train_moa.build_parser()
    p.description = __doc__
    p.add_argument("--exp", choices=list(EXPERIMENTS), default=None, help="ablation preset (see --list)")
    p.add_argument("--list", action="store_true", help="print the preset table and exit")
    args = p.parse_args(argv)
    if args.list:
        print(describe())
        raise SystemExit(0)
    if args.exp is None:
        p.error("--exp is required (see --list)")
    # the preset is the architecture: refuse switches that would silently change it
    fixed = {"moa": "on", "lape": None, "feat_backbone": None, "mv_mono": None, "mv_num_src": None,
             "mv_agg": None, "mv_dw": None, "mv_dw_logit": None, "refine": None}
    bad = [k for k, v in fixed.items() if getattr(args, k) != v]
    if bad:
        p.error(f"{', '.join('--' + k.replace('_', '-') for k in bad)} are fixed by --exp")
    if args.freeze_backbone or args.moa_dim or args.init_from:
        p.error("--freeze-backbone / --moa-dim / --init-from: ablations train from scratch at the default width")
    for k, v in {**BASE_ARGS, **EXPERIMENTS[args.exp][2]}.items():
        setattr(args, k, v)
    if args.name == "MOA":
        args.name = f"ABLMV_{args.exp}"
    return args


def build_config(args):
    import train_moa

    _, desc, _, mv_upd, lape_upd, _ = EXPERIMENTS[args.exp]
    cfg = train_moa.build_config(args)
    cfg = dataclasses.replace(cfg, mvmono=dataclasses.replace(cfg.mvmono, **mv_upd),
                              lape=dataclasses.replace(cfg.lape, **lape_upd))
    mv, lc = cfg.mvmono, cfg.lape
    print(f"[ablation_mv] {args.exp}: {desc}")
    print(f"[ablation_mv] moa={cfg.moa.enabled} lape={lc.enabled} gru={lc.gru} refine={lc.refine} "
          f"mvmono={mv.enabled and mv.branch} num_src={mv.num_src} agg={mv.mono_agg} dw={mv.dw} "
          f"carry={mv.carry_mono} vis_hits={mv.vis_min_hits} vis_occ={mv.vis_occ_bins} "
          f"feat={cfg.feat.backbone} depths={cfg.cascade.num_depths} warp={cfg.cascade.warp_channels}")
    return cfg


def main(argv=None) -> None:
    import train_moa

    train_moa.run(parse_args(argv), config_fn=build_config)


if __name__ == "__main__":
    main()
