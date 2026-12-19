"""逐 GT 点覆盖对比 (第一步): 对每个 scan 的地面以上 STL 点, 分别算到两份预测点云的最近距离。

与 Fast-DTU-Evaluation eval_utils.comput_one_scan_cuda 的 comp 完全同口径:
预测点云 voxel 降采样 (1.28*0.2 mm) -> 只留 BB 扩 patch 的范围 -> chamfer3D 最近距离;
STL 只取 Plane 以上的点; comp = 距离 < 20 mm 的均值。

    python scripts/diag/coverage_gt_dist.py --a <ply_dir_A> --b <ply_dir_B> --out <dir> [--scans 1 4 ...]

输出 <out>/scan{id}.npz: stl (M,3) float32, d_a, d_b (M,) float32, 以及 summary.json (逐 scan comp 复算值)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

FAST_DTU = Path("/home/william/project/Fast-DTU-Evaluation")
sys.path.insert(0, str(FAST_DTU))
from eval_utils import read_ply, voxel_downsample, chamLoss  # noqa: E402
from scipy.io import loadmat  # noqa: E402

SCANS = [1, 4, 9, 10, 11, 12, 13, 15, 23, 24, 29, 32, 33, 34, 48, 49, 62, 75, 77, 110, 114, 118]
GT_DIR = Path("/home/william/project/dataset/DTU/SampleSet/MVS Data")


def pred_points(ply: Path, BB: torch.Tensor, dev, patch=60.0, voxel=1.28 * 0.2) -> torch.Tensor:
    p = torch.from_numpy(read_ply(str(ply))).to(dev)
    p, _ = voxel_downsample(p, voxel)
    inb = ((p >= BB[:1] - patch) & (p < BB[1:] + patch * 2)).sum(-1) == 3
    return p[inb]


def s2d(stl: torch.Tensor, pcd: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        _, d, _, _ = chamLoss()(pcd.unsqueeze(0).contiguous(), stl.unsqueeze(0).contiguous())
    return d.squeeze(0).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="方法 A 的 ply 目录 (mvsnet%03d_l3.ply)")
    ap.add_argument("--b", required=True, help="方法 B 的 ply 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scans", type=int, nargs="+", default=SCANS)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    summ_path = out / "summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.is_file() else {}
    for sid in args.scans:
        f = out / f"scan{sid}.npz"
        if f.is_file():
            print(f"scan{sid} 已有, 跳过", flush=True)
            continue
        m = loadmat(str(GT_DIR / f"ObsMask/ObsMask{sid}_10.mat"))
        BB = torch.from_numpy(m["BB"]).to(dev).float()
        P = torch.from_numpy(loadmat(str(GT_DIR / f"ObsMask/Plane{sid}.mat"))["P"]).to(dev)
        stl = torch.from_numpy(read_ply(str(GT_DIR / f"Points/stl/stl{sid:03d}_total.ply"))).to(dev)
        above = (P.reshape(1, 4) * torch.cat([stl, torch.ones_like(stl[:, :1])], -1)).sum(-1) > 0
        stl = stl[above]
        res = {}
        for tag, d in (("a", args.a), ("b", args.b)):
            pcd = pred_points(Path(d) / f"mvsnet{sid:03d}_l3.ply", BB, dev)
            res[tag] = s2d(stl, pcd).float().cpu().numpy()
            del pcd
            torch.cuda.empty_cache()
        np.savez_compressed(f, stl=stl.float().cpu().numpy(), d_a=res["a"], d_b=res["b"])
        comp = {t: float(v[v < 20].mean()) for t, v in res.items()}
        summ[str(sid)] = comp
        summ_path.write_text(json.dumps(summ, indent=1))
        print(f"scan{sid}: {len(stl):,} STL 点  comp A={comp['a']:.4f}  B={comp['b']:.4f}", flush=True)


if __name__ == "__main__":
    main()
