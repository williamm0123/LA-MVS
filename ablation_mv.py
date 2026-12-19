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

# id -> (tier, question it answers, base-arg overrides, mvmono overrides, lape overrides)
EXPERIMENTS = {
    "FULL": (1, "full LAPE_S2 (seed 1 = MVMDS_LAPE_S2_DTU_E10; extra seeds measure noise)", {}, {}, {}),
    "NOMV": (1, "no multi-view mono at all: single-view LAPE (+GRU, refine), one-pass stages 1-2",
             {"mv_mono": "off"}, {}, {}),
    "NOSRC": (1, "multi-view -> ref only: stage-1 / stage-2 mono volumes see no warped source DA3",
              {"mv_num_src": 0}, {}, {}),
    "NOS2": (1, "one-pass stage 2 (branch lape): no stage-2 global mono re-fit / second UNet",
             {"mv_mono": "lape"}, {}, {}),
    "NOGRU": (1, "no LAPE-GRU expert in the stage 2-4 transitions", {}, {}, {"gru": False}),
    "NOREF": (1, "no 1/2-res refinement (final depth = stage 4)", {"refine": "off"}, {}, {}),
    "A0": (1, "no monocular prior anywhere (DA3 only as matching features), no refinement",
           {"moa": "off", "mv_mono": "off", "refine": "off"}, {}, {"gru": False}),
    "CONCAT": (2, "mono volume by fixed view slots instead of DeepSets", {"mv_agg": "concat"}, {}, {}),
    "NOVIS": (2, "warped source DA3 without the visibility / occlusion filter", {}, NO_VIS, {}),
}


def describe() -> str:
    rows = [f"{'id':7s} tier  description"]
    rows += [f"{k:7s} {v[0]:>4d}  {v[1]}" for k, v in EXPERIMENTS.items()]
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

    _, desc, _, mv_upd, lape_upd = EXPERIMENTS[args.exp]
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
