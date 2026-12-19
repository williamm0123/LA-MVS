"""Collect the DTU results of every ablation run into one table (scripts/ablation/README.md).

    python scripts/ablation/collect.py                      # -> stdout + log/ablation/summary.{md,csv}
    python scripts/ablation/collect.py --full-seed1 LAPE_GRU_DTU_E10
    python scripts/ablation/collect.py --suite mv           # lape_s2 suite (ablation_mv.py, log/ablation_mv)

Reads, per run directory log/ablation/<RUN>/ (written by scripts/ablation/test_umhpc.sh):
    depth_cache/metrics.json     overall.{abs_err, median, acc_1mm, acc_2mm, acc_4mm} and
                                 window.{cov2, cov3, cov4, e_in_mm, e_out_mm, out_pixel_share, out_error_share}
    ply_dypcd/fast_dtu_eval.log  "mean acc / comp / overall" (Fast-DTU-Evaluation), or result.txt
    ply_dypcd/result.txt         per-scan acc / comp / overall (paired per-scan test against the reference row)
    ply_dypcd/fusion_manifest.json  the fusion it was made with: its conf_keep_ref must be the suite's main
                                 fusion (lape: 0.75 = multi-view averaging; mv: -1 = never average, the
                                 reference view's own depth), else the row's point-cloud numbers are dropped
    ply_noavg/ (lape) | ply_avg/ (mv)  the other fusion of the same depth cache, optional extra column
Run names map to presets as <PREFIX>_<EXP>_E<epochs>[_S<seed>]; --full-seed1 names the run that is
FULL's seed 1 (at 10 epochs). Rows are grouped by (preset, epochs) and compared with their reference
row (the suite's REFERENCE, default FULL) trained for the same number of epochs: ΔOverall / ΔMAE and,
over the scans both have, how many scans the row is worse on plus the exact two-sided sign-test p.
Rows with several seeds are reported as mean +- std (sample std) over seeds; per-scan values are
averaged over seeds before the paired test. No torch needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import ablation  # noqa: E402  (torch-free table)
import ablation_mv  # noqa: E402

# suite -> (preset module, run-name prefix, default results root, FULL seed-1 run)
SUITES = {"lape": (ablation, "ABL", "log/ablation", "LAPE_GRU_DTU_E10"),
          "mv": (ablation_mv, "ABLMV", "log/ablation_mv", "MVMDS_LAPE_S2_DTU_E10")}
# suite -> point-cloud fusion (test_dtu.py --conf-keep-ref): main = ply_dypcd, alt = the optional other one.
# lape_s2 (mv) fuses without multi-view averaging since 2026-12-19 (scripts/ablation_mv/PLAN.md 4.1).
FUSION = {"lape": {"main": 0.75, "alt": ("ply_noavg", "Overall(noavg)", -1.0)},
          "mv": {"main": -1.0, "alt": ("ply_avg", "Overall(avg)", 0.75)}}
PRE_FLAG_KEEP_REF = 0.75      # manifests from before --conf-keep-ref fused with this

# (key, header, scale, digits, lower is better)
COLUMNS = [
    ("acc", "Acc.", 1.0, 4, True),
    ("comp", "Comp.", 1.0, 4, True),
    ("overall", "Overall", 1.0, 4, True),
    ("abs_err", "MAE", 1.0, 3, True),
    ("median", "Med.", 1.0, 3, True),
    ("acc_1mm", "<1mm%", 100.0, 2, False),
    ("acc_2mm", "<2mm%", 100.0, 2, False),
    ("acc_4mm", "<4mm%", 100.0, 2, False),
    ("cov2", "Cov2%", 100.0, 2, False),
    ("cov3", "Cov3%", 100.0, 2, False),
    ("cov4", "Cov4%", 100.0, 2, False),
    ("e_in_mm", "E_in", 1.0, 3, True),
    ("e_out_mm", "E_out", 1.0, 2, True),
    ("out_pixel_share", "out px%", 100.0, 2, True),
    ("out_error_share", "out err%", 100.0, 2, True),
    ("overall_alt", "Overall(alt)", 1.0, 4, True),      # header set per suite (FUSION[...]["alt"])
]
MEAN_RE = re.compile(r"mean\s+(acc|comp|overall)\s*:?\s*([0-9.]+)")
SCAN_RE = re.compile(r"^(scan\d+)\s+acc:\s*([0-9.]+)\s+comp:\s*([0-9.]+)\s+overall:\s*([0-9.]+)", re.M)


def point_cloud(ply_dir: Path) -> dict[str, float]:
    for name in ("fast_dtu_eval.log", "result.txt", "python_eval_result.txt"):
        f = ply_dir / name
        if f.is_file():
            found = {k: float(v) for k, v in MEAN_RE.findall(f.read_text(errors="ignore"))}
            if len(found) == 3:
                return found
    return {}


def per_scan_overall(ply_dir: Path) -> dict[str, float]:
    f = ply_dir / "result.txt"
    if not f.is_file():
        return {}
    return {m[0]: float(m[3]) for m in SCAN_RE.findall(f.read_text(errors="ignore"))}


def fused_keep_ref(ply_dir: Path) -> float | None:
    """conf_keep_ref the PLYs in ply_dir were fused with (fusion_manifest.json of test_dtu.py), None if unknown.
    The top-level fusion.conf_keep_ref is the one used; params.conf_keep_ref was the constant default."""
    f = ply_dir / "fusion_manifest.json"
    if not f.is_file():
        return None
    fusion = json.loads(f.read_text(encoding="utf-8")).get("fusion", {})
    return float(fusion.get("conf_keep_ref", PRE_FLAG_KEEP_REF))


def load_run(root: Path, fusion: dict, problems: list[str]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Scalar metrics of a run, and its per-scan values {"overall": {scan: v}, "abs_err": {scan: v}}.
    Point clouds fused otherwise than the suite's fusion are left out (and reported in ``problems``)."""
    row: dict[str, float] = {}
    scans: dict[str, dict[str, float]] = {}
    mj = root / "depth_cache" / "metrics.json"
    if mj.is_file():
        m = json.loads(mj.read_text())
        row.update({k: v for k, v in m.get("overall", {}).items() if isinstance(v, (int, float))})
        row.update(m.get("window", {}))
        scans["abs_err"] = {k: v["abs_err"] for k, v in m.get("per_scan", {}).items() if "abs_err" in v}
    main = root / "ply_dypcd"
    pc = point_cloud(main)
    if pc:
        used = fused_keep_ref(main)
        if used is None:
            problems.append(f"{root.name}: {main.name} 没有 fusion_manifest.json, 无法核对融合口径 "
                            f"(应为 conf_keep_ref={fusion['main']:g}), 先照用")
        if used is not None and used != fusion["main"]:
            problems.append(f"{root.name}: {main.name} 是按 conf_keep_ref={used:g} 融合的, 本套件主口径是 "
                            f"{fusion['main']:g} -> 点云指标不进表; 重融: PHASE=fuse NO_SKIP=1 "
                            f"CONF_KEEP_REF={fusion['main']:g} ROOT=<该行目录> RUN_NAME={root.name} test_umhpc.sh")
        else:
            row.update(pc)
            scans["overall"] = per_scan_overall(main)
    alt_dir, _, alt_keep = fusion["alt"]
    alt = point_cloud(root / alt_dir)
    if "overall" in alt:
        used = fused_keep_ref(root / alt_dir)
        if used is not None and used != alt_keep:
            problems.append(f"{root.name}: {alt_dir} 是按 conf_keep_ref={used:g} 融合的 (应为 {alt_keep:g}), 不进表")
        else:
            row["overall_alt"] = alt["overall"]
    return row, scans


def identify(run: str, full_seed1: str, prefix: str, table: dict) -> tuple[str, int, int] | None:
    """(preset, epochs, seed) of a run directory name, None if it is not part of the suite."""
    if run == full_seed1:
        m = re.search(r"_E(\d+)$", run)
        return "FULL", int(m[1]) if m else 10, 1
    m = re.match(rf"^{prefix}_(?P<exp>[A-Z0-9]+)_E(?P<ep>\d+)(?:_S(?P<seed>\d+))?$", run)
    if not m or m["exp"] not in table:
        return None
    return m["exp"], int(m["ep"]), int(m["seed"] or 1)


def sign_test(worse: int, better: int) -> float:
    """Exact two-sided binomial sign test (ties dropped)."""
    n = worse + better
    if n == 0:
        return float("nan")
    k = min(worse, better)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def seed_mean_scans(seeds: dict[int, dict], key: str) -> dict[str, float]:
    per: dict[str, list[float]] = {}
    for sc in seeds.values():
        for scan, v in sc.get(key, {}).items():
            per.setdefault(scan, []).append(v)
    return {k: sum(v) / len(v) for k, v in per.items()}


def mean_std(vals: list[float]) -> tuple[float, float]:
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else float("nan")
    return mu, sd


def fmt(mu: float | None, sd: float, scale: float, digits: int) -> str:
    if mu is None:
        return "-"
    s = f"{mu * scale:.{digits}f}"
    return s + (f"±{sd * scale:.{digits}f}" if not math.isnan(sd) else "")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=list(SUITES), default="lape",
                   help="lape: ablation.py (single-view LAPE); mv: ablation_mv.py (lape_s2)")
    p.add_argument("--root", default=None, help="default log/ablation (lape) / log/ablation_mv (mv)")
    p.add_argument("--full-seed1", default=None, help="run name that is FULL seed 1 (default per suite)")
    p.add_argument("--out", default=None, help="default <root>/summary")
    args = p.parse_args(argv)
    mod, prefix, def_root, def_full = SUITES[args.suite]
    table = mod.EXPERIMENTS
    root = Path(args.root) if args.root else REPO / def_root
    full_seed1 = args.full_seed1 or def_full
    reference = getattr(mod, "REFERENCE", {})
    fusion = FUSION[args.suite]
    columns = [(k, fusion["alt"][1] if k == "overall_alt" else h, sc, dg, lo) for k, h, sc, dg, lo in COLUMNS]
    problems: list[str] = []
    runs: dict[tuple[str, int], dict[int, dict]] = {}       # (preset, epochs) -> seed -> metrics
    scans: dict[tuple[str, int], dict[int, dict]] = {}      # (preset, epochs) -> seed -> per-scan values
    per_run = []
    for d in sorted(root.glob("*/")) if root.is_dir() else []:
        ident = identify(d.name, full_seed1, prefix, table)
        if ident is None:
            continue
        row, sc = load_run(d, fusion, problems)
        if not row:
            continue
        exp, ep, seed = ident
        runs.setdefault((exp, ep), {})[seed] = row
        scans.setdefault((exp, ep), {})[seed] = sc
        per_run.append({"run": d.name, "exp": exp, "epochs": ep, "seed": seed, **row})
    if not per_run:
        raise SystemExit(f"没有找到结果: {root}/<{prefix}_*>/depth_cache/metrics.json (先跑 scripts/ablation/test_umhpc.sh)")

    def agg_of(key: tuple[str, int], metric: str) -> float | None:
        vals = [r[metric] for r in runs.get(key, {}).values() if metric in r]
        return mean_std(vals)[0] if vals else None

    header = (["ID", "paper" if args.suite == "lape" else "tier", "ep", "n", "vs"] + [c[1] for c in columns]
              + ["ΔOverall", "ΔMAE", "worse scans (Overall)", "p", "worse scans (MAE)", "p"])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    order = {k: i for i, k in enumerate(table)}
    for exp, ep in sorted(runs, key=lambda k: (k[1] != 10, k[1], order[k[0]])):
        seeds = runs[(exp, ep)]
        ref = (reference.get(exp, "FULL"), ep)
        cells = []
        for key, _, scale, digits, _ in columns:
            vals = [r[key] for r in seeds.values() if key in r]
            cells.append(fmt(*mean_std(vals), scale, digits) if vals else "-")
        is_ref = ref[0] == exp
        for key, digits in (("overall", 4), ("abs_err", 3)):
            mu, mu_ref = agg_of((exp, ep), key), agg_of(ref, key)
            cells.append(f"{mu - mu_ref:+.{digits}f}" if not is_ref and mu is not None and mu_ref is not None else "-")
        for key in ("overall", "abs_err"):
            a_s, r_s = seed_mean_scans(scans[(exp, ep)], key), seed_mean_scans(scans.get(ref, {}), key)
            common = sorted(set(a_s) & set(r_s))
            if is_ref or not common:
                cells += ["-", "-"]
                continue
            worse = sum(a_s[c] > r_s[c] for c in common)
            better = sum(a_s[c] < r_s[c] for c in common)
            cells += [f"{worse}/{len(common)}", f"{sign_test(worse, better):.3g}"]
        ref_txt = "-" if is_ref else (ref[0] if ref in runs else ref[0] + "(缺)")
        lines.append("| " + " | ".join([exp, str(table[exp][0]), str(ep), str(len(seeds)), ref_txt] + cells) + " |")

    table = "\n".join(lines)
    main_txt = ("never averaged: every point is the reference view's own depth (--conf-keep-ref -1)"
                if fusion["main"] < 0 else f"multi-view averaged unless conf > {fusion['main']:g} (--conf-keep-ref)")
    note = (f"Acc/Comp/Overall: DTU point cloud (mm, Fast-DTU-Evaluation), fused {main_txt}. "
            f"{fusion['alt'][1]}: the same depth cache fused with --conf-keep-ref {fusion['alt'][2]:g} "
            f"({fusion['alt'][0]}). MAE/Med.: depth (mm) over valid GT "
            "in the depth range; <k mm: share of those pixels. CovS: GT inside the stage-S candidate interval. "
            "E_in/E_out: final-depth MAE of pixels inside/outside the stage-4 window; out px/err: their share of "
            "pixels / of the total abs error. "
            "Δ = row - reference row at the same epochs (positive = the row is worse = the removed module helps). "
            "worse scans: scans on which the row is worse than its reference (seed-averaged), p: exact two-sided "
            "sign test. ± = std over seeds.")
    if problems:
        note += "\n\n融合口径问题:\n" + "\n".join("- " + x for x in problems)
    print(table)
    print("\n" + note)
    out = Path(args.out) if args.out else root / "summary"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(table + "\n\n" + note + "\n", encoding="utf-8")
    keys = ["run", "exp", "epochs", "seed"] + [c[0] for c in columns]
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_run)
    print(f"\n-> {out.with_suffix('.md')}  {out.with_suffix('.csv')} (per run)")


if __name__ == "__main__":
    main()
