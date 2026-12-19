"""Can an existing run stand in for an ablation_mv preset? (submit_all.sh REUSE="ID=run" -> train_umhpc.sh
REUSE_FROM=run runs this inside the job, on the compute node: the login node never imports torch)

    conda activate uprmvs
    python scripts/ablation_mv/reuse.py --exp NOS2 --run MVMDS_LAPE_DTU_E10            # check only
    python scripts/ablation_mv/reuse.py --exp NOS2 --run MVMDS_LAPE_DTU_E10 --link     # + symlink

Reads log/experiments/<run>/model/latest.pth (CPU) and compares it with what
scripts/ablation_mv/train_umhpc.sh would train for the preset (seed #1, 10 epochs):
    architecture   the checkpoint's arch snapshot (legacy fields filled) == the preset's
    training       batch / lr / seed / views / warmup / AMP / multi-scale / ... == the preset's,
                   single GPU (global batch = per-GPU batch), DA3 process resolution
    finished       step == max_steps == epochs x steps_per_epoch
--link makes log/experiments/ABLMV_<EXP>_E<epochs> a symlink to the run, so the test job
(RUN_NAME=ABLMV_<EXP>_E<epochs>, ROOT=log/ablation_mv/...) and collect.py treat it as the preset.

Exit code: 0 reusable (and linked), 1 a mismatch (train the preset instead), 3 same recipe but not
finished yet (do not start a duplicate; reuse it once it is done), 2 missing run / usage error.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# the recipe of scripts/ablation_mv/train_umhpc.sh (its defaults, seed #1)
TRAIN_ARGS = ["--profile", "umhpc", "--da3-process-res", "518", "--warp-channels", "128,128,128,128",
              "--batch-size", "2", "--val-batch-size", "4", "--num-views", "5", "--num-workers", "8",
              "--lr", "3e-4", "--warmup-steps", "1000", "--amp", "on", "--amp-dtype", "bf16",
              "--multi-scale", "on", "--seed", "20260526", "--deterministic"]
TRAIN_FIELDS = ("batch_size", "lr", "weight_decay", "warmup_steps", "grad_clip", "amp", "amp_dtype", "seed",
                "num_views", "multi_scale", "lr_schedule_steps", "prior_dropout", "mono_perturb")
STEPS_PER_EPOCH = 13548           # DTU train list at batch 2 (FULL)
DA3_RES = 518


def flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        else:
            out[pre + k] = v
    return out


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def expected_cfg(exp: str, epochs: int):
    import ablation_mv
    args = ablation_mv.parse_args(["--exp", exp, "--name", f"ABLMV_{exp}_E{epochs}", "--epochs", str(epochs)]
                                  + TRAIN_ARGS)
    with contextlib.redirect_stdout(io.StringIO()):
        return ablation_mv.build_config(args)


def check(exp: str, run: str, epochs: int, ckpt_kind: str) -> tuple[int, list[str]]:
    import torch
    from base.config_moa import arch_snapshot, fill_legacy_fields

    ckpt = REPO / "log" / "experiments" / run / "model" / f"{ckpt_kind}.pth"
    if not ckpt.is_file():
        return 2, [f"没有 {ckpt.relative_to(REPO)}"]
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = expected_cfg(exp, epochs)
    bad = []
    want, have = flat(arch_snapshot(cfg)), flat(fill_legacy_fields(ck.get("arch") or {}))
    for k in sorted(set(want) | set(have)):
        if not same(want.get(k), have.get(k)):
            bad.append(f"结构 {k}: 预设 {want.get(k)!r}, run {have.get(k)!r}")
    t_have = (ck.get("config") or {}).get("train", {})
    for k in TRAIN_FIELDS:
        if not same(getattr(cfg.train, k), t_have.get(k)):
            bad.append(f"训练 {k}: 预设 {getattr(cfg.train, k)!r}, run {t_have.get(k)!r}")
    ws, gb = ck.get("world_size", 1), ck.get("global_batch_size", t_have.get("batch_size"))
    if ws != 1 or gb != cfg.train.batch_size:
        bad.append(f"卡数 / 全局 batch: 预设 1 / {cfg.train.batch_size}, run {ws} / {gb}")
    if ck.get("da3_process_res", DA3_RES) != DA3_RES:
        bad.append(f"DA3 分辨率: 预设 {DA3_RES}, run {ck.get('da3_process_res')}")
    spe, ms, step = int(ck["steps_per_epoch"]), int(ck["max_steps"]), int(ck["step"])
    if spe != STEPS_PER_EPOCH:
        bad.append(f"每 epoch 步数: 预设 {STEPS_PER_EPOCH}, run {spe} (训练列表或 batch 不同)")
    if ms != epochs * spe:
        bad.append(f"总步数: 预设 {epochs} epoch = {epochs * spe}, run {ms}")
    if bad:
        return 1, bad
    if step < ms:
        return 3, [f"配方一致, 但只训到 step {step}/{ms} (epoch {step / spe:.2f})"]
    return 0, [f"配方一致, 已训完 step {step}/{ms}; git {str((ck.get('git') or {}).get('commit', '?'))[:12]}"]


def link(exp: str, run: str, epochs: int) -> str:
    name = f"ABLMV_{exp}_E{epochs}"
    dst = REPO / "log" / "experiments" / name
    if dst.is_symlink() and os.readlink(dst) == run:
        return f"已链接: log/experiments/{name} -> {run}"
    if dst.exists() or dst.is_symlink():
        raise SystemExit(f"log/experiments/{name} 已存在且不是指向 {run} 的链接; 先挪走再复用")
    dst.symlink_to(run)                     # relative: the run sits in the same directory
    return f"链接: log/experiments/{name} -> {run}"


def main(argv=None) -> None:
    import ablation_mv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, choices=list(ablation_mv.EXPERIMENTS))
    p.add_argument("--run", required=True, help="run name under log/experiments")
    p.add_argument("--epochs", type=int, default=None, help="default: the preset's tier (ablation_mv.TIER_EPOCHS)")
    p.add_argument("--ckpt-kind", default="latest", help="latest (default) | best")
    p.add_argument("--link", action="store_true", help="symlink log/experiments/ABLMV_<EXP>_E<ep> to the run if reusable")
    a = p.parse_args(argv)
    epochs = a.epochs or ablation_mv.TIER_EPOCHS[ablation_mv.EXPERIMENTS[a.exp][0]]
    code, msgs = check(a.exp, a.run, epochs, a.ckpt_kind)
    tag = {0: "可复用", 1: "不可复用", 2: "错误", 3: "未训完"}[code]
    print(f"[reuse] {a.exp} <- {a.run}: {tag}")
    for m in msgs[:40]:
        print(f"[reuse]   {m}")
    if len(msgs) > 40:
        print(f"[reuse]   ... 另有 {len(msgs) - 40} 处不同")
    if code == 0 and a.link:
        print(f"[reuse]   {link(a.exp, a.run, epochs)}")
    sys.exit(code)


if __name__ == "__main__":
    main()
