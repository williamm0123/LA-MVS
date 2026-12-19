"""逐 GT 点覆盖对比 (第二步): 覆盖分类 + "只有 B 覆盖" 的 GT 点在 A 里为什么没覆盖。

A = 我们 (test_dtu.py 的 NPZ 深度缓存 + --save-masks 的 photo/geo/final 掩码),
B = MonoMVSNet (test_dtu_dypcd.py 的输出目录: <scan>/depth_est/*.pfm, cams/, mask/*_final.png)。

1. 覆盖分类 (阈值 tau mm, 距离来自 coverage_gt_dist.py): 都覆盖 / 仅 B / 仅 A / 都没覆盖,
   以及每类对 comp 差 (A-B) 的贡献 (用 min(d,20) 近似 Fast-DTU 的 <20 mm 截断)。
2. 对 "仅 B" 的点 (最多 --max-pts 个随机抽样) 投到 49 个视角:
   B 可见视角 V+ = 在图内 & B final 掩码为真 & |B 深度 - z| < tol  (B 正是从这些视角覆盖它的)
   在 V+ 的同一 3D 点上看 A: 深度对否 (|A 深度 - z| < tol), photo / geo 掩码。
   每点归类 (按优先级):
     kept      A 某个 V+ 视角深度对且 final 通过 (融合深度平均后偏了, 应当很少)
     photo     A 某个 V+ 视角深度对、geo 过、photo 没过   (放宽光度门槛可救)
     geo       A 某个 V+ 视角深度对、photo 过、geo 没过   (放宽几何门槛可救)
     both      A 有深度对的 V+ 视角, 但都是 photo 和 geo 双双不过
     depth     A 在所有 V+ 视角深度都错 (再按最小误差分 tol~4mm / >4mm)
     untraced  没有 V+ 视角 (B 的覆盖来自融合平均, 追不到单一视角)
   对 photo 类再记下 A 在那些像素的 conf_last / conf_refine。

    python scripts/diag/coverage_attrib.py --dist log/coverage_diag/lapes2_vs_mono \
        --a-cache log/eval_mvmds_lape_s2/depth_cache --b-dir <MonoMVSNet outdir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode().rstrip()
        ch = 3 if header == "PF" else 1
        dims = re.match(r"^(\d+)\s(\d+)\s$", f.readline().decode())
        w, h = map(int, dims.groups())
        scale = float(f.readline().decode().rstrip())
        data = np.fromfile(f, ("<" if scale < 0 else ">") + "f")
    data = data.reshape((h, w, ch) if ch == 3 else (h, w))
    return np.flipud(data).astype(np.float32)


def read_cam(path: Path):
    lines = [l.rstrip() for l in open(path)]
    E = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ").reshape(4, 4)
    K = np.fromstring(" ".join(lines[7:10]), dtype=np.float32, sep=" ").reshape(3, 3)
    return K, E


def project(X: np.ndarray, K: np.ndarray, E: np.ndarray, h: int, w: int):
    """X (N,3) world -> 最近像素 (iy, ix), 深度 z, 图内掩码。像素约定与两边融合一致 (无 0.5 偏移)。"""
    Xc = (E[:3, :3].astype(np.float64) @ X.T + E[:3, 3:4]).T
    z = Xc[:, 2]
    uv = (K.astype(np.float64) @ Xc.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = uv[:, 0] / z, uv[:, 1] / z
    ix, iy = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    inb = (z > 0) & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    return np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1), z, inb


def attrib_scan(sid: int, args, rng) -> dict:
    z = np.load(Path(args.dist) / f"scan{sid}.npz")
    stl, da, db = z["stl"], z["d_a"], z["d_b"]
    tau, M = args.tau, len(stl)
    ca, cb = da < tau, db < tau
    cats = {"both": ca & cb, "b_only": cb & ~ca, "a_only": ca & ~cb, "neither": ~ca & ~cb}
    diff = np.minimum(da, 20) - np.minimum(db, 20)
    cover = {k: {"frac": float(m.mean()), "dcomp": float(diff[m].sum() / M)} for k, m in cats.items()}
    out = {"stl_pts": int(M), "comp_a": float(da[da < 20].mean()), "comp_b": float(db[db < 20].mean()),
           "cover": cover}

    idx = np.flatnonzero(cats["b_only"])
    if len(idx) > args.max_pts:
        idx = rng.choice(idx, args.max_pts, replace=False)
    X = stl[idx].astype(np.float64)
    n = len(X)
    a_dir = Path(args.a_cache) / "depth" / f"scan{sid}"
    m_dir = Path(args.a_cache) / "mask" / f"scan{sid}"
    b_dir = Path(args.b_dir) / f"scan{sid}"
    tol = args.tol
    has_vplus = np.zeros(n, bool)
    a_ok_any = np.zeros(n, bool)
    kept = np.zeros(n, bool)
    photo_only = np.zeros(n, bool)
    geo_only = np.zeros(n, bool)
    min_err = np.full(n, np.inf)
    n_vplus = np.zeros(n, np.int32)
    conf_ph = {"conf_last": [], "conf_refine": []}
    for f in sorted(a_dir.glob("*.npz")):
        v = int(f.stem)
        A = np.load(f)
        ha, wa = A["depth"].shape
        Kb, Eb = read_cam(b_dir / "cams" / f"{v:08d}_cam.txt")
        db_map = read_pfm(b_dir / "depth_est" / f"{v:08d}.pfm")
        hb, wb = db_map.shape
        fb = cv2.imread(str(b_dir / "mask" / f"{v:08d}_final.png"), cv2.IMREAD_GRAYSCALE) > 127
        by, bx, bz, binb = project(X, Kb, Eb, hb, wb)
        vplus = binb & fb[by, bx] & (np.abs(db_map[by, bx] - bz) < tol)
        if not vplus.any():
            continue
        ay, ax, az, ainb = project(X, A["K"], A["E"], ha, wa)
        vplus &= ainb
        if not vplus.any():
            continue
        photo = cv2.imread(str(m_dir / f"{v:08d}_photo.png"), cv2.IMREAD_GRAYSCALE) > 127
        geo = cv2.imread(str(m_dir / f"{v:08d}_geo.png"), cv2.IMREAD_GRAYSCALE) > 127
        err = np.abs(A["depth"][ay, ax] - az)
        ok = vplus & (err < tol)
        p, g = photo[ay, ax], geo[ay, ax]
        has_vplus |= vplus
        n_vplus += vplus
        a_ok_any |= ok
        kept |= ok & p & g
        photo_only |= ok & g & ~p
        geo_only |= ok & p & ~g
        min_err = np.where(vplus, np.minimum(min_err, err), min_err)
        sel = ok & g & ~p
        for k in conf_ph:
            if k in A.files:
                conf_ph[k].append(A[k][ay[sel], ax[sel]])
    cls = np.full(n, "untraced", dtype=object)
    cls[has_vplus & ~a_ok_any & (min_err >= 4)] = "depth_gt4mm"
    cls[has_vplus & ~a_ok_any & (min_err < 4)] = "depth_tol_4mm"
    cls[a_ok_any] = "both"
    cls[a_ok_any & geo_only] = "geo"
    cls[a_ok_any & photo_only] = "photo"
    cls[kept] = "kept"
    # 每类 "仅 B" 点对 comp 差的贡献 (按抽样比例放大回全体)
    w_all = cats["b_only"].sum() / max(n, 1)
    dsub = diff[idx]
    attrib = {}
    for c in ("kept", "photo", "geo", "both", "depth_tol_4mm", "depth_gt4mm", "untraced"):
        m = cls == c
        attrib[c] = {"frac_of_b_only": float(m.mean()) if n else 0.0,
                     "dcomp": float(dsub[m].sum() * w_all / M)}
    out["b_only_attrib"] = attrib
    out["b_only_sampled"] = int(n)
    out["vplus_views_median"] = float(np.median(n_vplus[has_vplus])) if has_vplus.any() else 0.0
    for k, vals in conf_ph.items():
        if vals:
            c = np.concatenate(vals)
            out[f"photo_cls_{k}_q10_50_90"] = np.quantile(c, [0.1, 0.5, 0.9]).round(3).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", required=True)
    ap.add_argument("--a-cache", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scans", type=int, nargs="+", default=None)
    ap.add_argument("--tau", type=float, default=1.0, help="GT 点被 '覆盖' 的距离阈值 (mm)")
    ap.add_argument("--tol", type=float, default=1.0, help="视角内深度 '正确' 的阈值 (mm, 沿光轴)")
    ap.add_argument("--max-pts", type=int, default=200000)
    args = ap.parse_args()
    scans = args.scans or sorted(int(p.stem[4:]) for p in Path(args.dist).glob("scan*.npz"))
    rng = np.random.default_rng(0)
    res = {}
    for sid in scans:
        res[str(sid)] = r = attrib_scan(sid, args, rng)
        a = r["b_only_attrib"]
        print(f"scan{sid}: comp A {r['comp_a']:.4f} B {r['comp_b']:.4f} | b_only {r['cover']['b_only']['frac']:.3f} "
              f"(dcomp {r['cover']['b_only']['dcomp']:+.4f}) a_only {r['cover']['a_only']['frac']:.3f} "
              f"({r['cover']['a_only']['dcomp']:+.4f}) | " +
              " ".join(f"{k}={v['frac_of_b_only']:.2f}" for k, v in a.items()), flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
