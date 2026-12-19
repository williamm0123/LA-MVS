"""Offline Tanks-and-Temples evaluation on the 7 *training* scenes (public GT).

A port of the official python_toolbox/evaluation (isl-org/TanksAndTemples, written for
Open3D 0.9) to the current Open3D API, same algorithm and constants:

    1. camera-centre RANSAC (Umeyama with scale, 0.2 threshold, 6 points) from our trajectory
       to <Scene>_COLMAP_SfM.log, composed with <Scene>_trans.txt
    2. ICP refinement: voxel tau / thr 80 tau, voxel tau/2 / thr 20 tau, uniform / thr 2 tau
       (each 20 iterations in the original call; see ICP_CRIT below)
    3. crop with <Scene>.json, voxel-downsample both clouds at tau/2, nearest-neighbour
       distances both ways, precision / recall = fraction < tau, F = harmonic mean

GT folder (the toolbox's "evaluation data", Google Drive link in its README):

    <gt-root>/<Scene>/<Scene>.ply  <Scene>.json  <Scene>_trans.txt  <Scene>_COLMAP_SfM.log
                      [<Scene>_mapping_reference.txt]

Our trajectory: <tt-root>/training/<Scene>/<Scene>.log from scripts/tnt_training_prep.py
(or --traj official to use <Scene>_COLMAP_SfM.log itself — for a cloud already in the
official COLMAP frame, e.g. the toolbox's <Scene>_COLMAP.ply sanity check).

    pip install open3d matplotlib
    python scripts/eval_tnt_training.py --gt-root /data/tnt_eval_gt --tt-root /data/TankandTemples \
        --ply-dir log/tnt/XXX/ply [--scenes Barn Ignatius] [--workers 2]

    # sanity check of the port: the toolbox README reports Ignatius_COLMAP.ply -> F 0.7806
    python scripts/eval_tnt_training.py --gt-root /data/tnt_eval_gt --scenes Ignatius --traj official \
        --ply /data/tnt_eval_gt/Ignatius/Ignatius_COLMAP.ply --out /tmp/tnt_check

Outputs (<out>, default <ply-dir>/eval_training): <Scene>/{<Scene>.precision.ply, .recall.ply,
.prf_tau.txt, PR_<Scene>.png, transform.txt}, summary.json, summary.md.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SCENES_TAU = {"Barn": 0.01, "Caterpillar": 0.005, "Church": 0.025, "Courthouse": 0.025,
              "Ignatius": 0.003, "Meetingroom": 0.01, "Truck": 0.005}
MAX_POINT_NUMBER = 4e6


def o3d_mod():
    import open3d as o3d
    return o3d


# ------------------------------------------------------------ trajectory ----
def read_trajectory(path: Path) -> list[np.ndarray]:
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    if len(lines) % 5:
        raise ValueError(f"{path}: not a .log trajectory (line count {len(lines)} % 5 != 0)")
    return [np.array([list(map(float, lines[i + r].split())) for r in range(1, 5)])
            for i in range(0, len(lines), 5)]


def read_mapping(path: Path) -> np.ndarray:
    lines = Path(path).read_text().split("\n")
    n = int(lines[0])
    return np.array([list(map(int, lines[2 + i].split())) for i in range(n)])


def centres_pcd(o3d, traj):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([T[:3, 3] for T in traj]))
    return pcd


def trajectory_alignment(o3d, map_file: Path, traj, gt_traj, gt_trans, seed: int):
    reg = o3d.pipelines.registration
    ref = centres_pcd(o3d, gt_traj)
    ref.transform(gt_trans)
    if len(traj) > 1600:        # a log with every video frame: subsample with the mapping
        traj = [traj[int(m[1] - 1)] for m in read_mapping(map_file)]
    if len(traj) != len(gt_traj):
        raise ValueError(f"trajectory has {len(traj)} poses, the reference {len(gt_traj)} — "
                         "the .log must have one entry per training image, in sorted order")
    corres = o3d.utility.Vector2iVector(np.stack([np.arange(len(gt_traj))] * 2, 1))
    if hasattr(o3d.utility, "random"):          # Open3D >= 0.16; older builds are unseeded
        o3d.utility.random.seed(seed)
    r = reg.registration_ransac_based_on_correspondence(
        centres_pcd(o3d, traj), ref, corres, 0.2,
        reg.TransformationEstimationPointToPoint(True), 6, [],
        reg.RANSACConvergenceCriteria(100000, 0.999999))
    return r.transformation


# ---------------------------------------------------------- registration ----
def icp_crit(o3d, max_itr: int):
    # The toolbox calls ICPConvergenceCriteria(1e-6, max_itr), which under Open3D 0.9's positional
    # order is (relative_fitness=1e-6, relative_rmse=max_itr, max_iteration=30): the rmse test is an
    # absolute difference and always passes, so ICP stops on fitness change < 1e-6 or 30 iterations.
    return o3d.pipelines.registration.ICPConvergenceCriteria(1e-6, float(max_itr), 30)


def crop_and_downsample(pcd, vol, method="voxel", voxel_size=0.01, trans=np.eye(4)):
    p = copy.deepcopy(pcd)
    p.transform(trans)
    p = vol.crop_point_cloud(p)
    if method == "voxel":
        return p.voxel_down_sample(voxel_size)
    if len(p.points) > MAX_POINT_NUMBER:
        return p.uniform_down_sample(int(round(len(p.points) / MAX_POINT_NUMBER)))
    return p


def icp(o3d, s, t, threshold, init, max_itr):
    reg = o3d.pipelines.registration
    r = reg.registration_icp(s, t, threshold, np.eye(4),
                             reg.TransformationEstimationPointToPoint(True), icp_crit(o3d, max_itr))
    return r.transformation @ init


def refine(o3d, pcd, gt, init, vol, tau):
    T = init
    for voxel, thr in ((tau, tau * 80), (tau / 2.0, tau * 20)):
        s = crop_and_downsample(pcd, vol, "voxel", voxel, T)
        t = crop_and_downsample(gt, vol, "voxel", voxel)
        T = icp(o3d, s, t, thr, T, 20)
    s = crop_and_downsample(pcd, vol, "uniform", trans=T)
    t = crop_and_downsample(gt, vol, "uniform")
    return icp(o3d, s, t, 2 * tau, T, 20)


# ------------------------------------------------------------ evaluation ----
def write_color_distances(o3d, path, pcd, d, max_d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pcd.colors = o3d.utility.Vector3dVector(plt.get_cmap("hot_r")(np.minimum(d, max_d) / max_d)[:, :3])
    o3d.io.write_point_cloud(str(path), pcd)


def plot_pr(path, scene, tau, stretch, d1, d2, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.arange(0, tau * stretch, tau / 100)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for d, lab, c in ((d1, "precision", "tab:red"), (d2, "recall", "tab:blue")):
        h, e = np.histogram(d, bins)
        ax.plot(e[1:] * 100, np.cumsum(h) / max(len(d), 1) * 100, c=c, label=lab)
    ax.axvline(tau * 100, c="k", ls="--", lw=1)
    ax.set(xlabel="distance (cm)", ylabel="%", ylim=(0, 100), title=f"{scene}  tau={tau}  F={f * 100:.2f}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(o3d, pcd, gt, T, vol, tau, out_dir: Path, scene: str, stretch=5):
    s = copy.deepcopy(pcd)
    s.transform(T)
    s = vol.crop_point_cloud(s).voxel_down_sample(tau / 2.0)
    t = vol.crop_point_cloud(copy.deepcopy(gt)).voxel_down_sample(tau / 2.0)
    d1 = np.asarray(s.compute_point_cloud_distance(t))
    d2 = np.asarray(t.compute_point_cloud_distance(s))
    if len(d1) and len(d2):
        precision, recall = float((d1 < tau).mean()), float((d2 < tau).mean())
        f = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    else:
        precision = recall = f = 0.0
    write_color_distances(o3d, out_dir / f"{scene}.precision.ply", s, d1, 3 * tau)
    write_color_distances(o3d, out_dir / f"{scene}.recall.ply", t, d2, 3 * tau)
    np.savetxt(out_dir / f"{scene}.prf_tau.txt", np.array([precision, recall, f, tau, stretch]))
    plot_pr(out_dir / f"PR_{scene}.png", scene, tau, stretch, d1, d2, f)
    return precision, recall, f, len(d1), len(d2)


def eval_scene(job) -> dict:
    scene, gt_dir, ply, traj_path, out_dir, seed = job
    o3d = o3d_mod()
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    t0 = time.time()
    tau = SCENES_TAU[scene]
    out_dir.mkdir(parents=True, exist_ok=True)
    pcd = o3d.io.read_point_cloud(str(ply))
    gt = o3d.io.read_point_cloud(str(gt_dir / f"{scene}.ply"))
    if not len(pcd.points):
        raise ValueError(f"{ply}: empty point cloud")
    T0 = trajectory_alignment(o3d, gt_dir / f"{scene}_mapping_reference.txt", read_trajectory(traj_path),
                              read_trajectory(gt_dir / f"{scene}_COLMAP_SfM.log"),
                              np.loadtxt(gt_dir / f"{scene}_trans.txt"), seed)
    vol = o3d.visualization.read_selection_polygon_volume(str(gt_dir / f"{scene}.json"))
    T = refine(o3d, pcd, gt, T0, vol, tau)
    np.savetxt(out_dir / "transform.txt", T)
    p, r, f, ns, nt = evaluate(o3d, pcd, gt, T, vol, tau, out_dir, scene)
    return {"scene": scene, "tau": tau, "precision": p, "recall": r, "fscore": f,
            "points": len(pcd.points), "eval_src_pts": ns, "eval_gt_pts": nt,
            "scale": float(np.cbrt(abs(np.linalg.det(T[:3, :3])))),
            "ply": str(ply), "traj": str(traj_path), "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt-root", required=True, help="<gt-root>/<Scene>/{<Scene>.ply,.json,_trans.txt,_COLMAP_SfM.log}")
    p.add_argument("--ply-dir", default=None, help="fused clouds <ply-dir>/<Scene>.ply")
    p.add_argument("--ply", default=None, help="single cloud (with exactly one --scenes)")
    p.add_argument("--tt-root", default=None, help="prep output root: <tt-root>/training/<Scene>/<Scene>.log")
    p.add_argument("--traj", default="ours", help="'ours' (tt-root log), 'official' (<Scene>_COLMAP_SfM.log) "
                                                 "or a .log path (single scene)")
    p.add_argument("--scenes", nargs="*", default=None)
    p.add_argument("--out", default=None, help="default <ply-dir>/eval_training")
    p.add_argument("--workers", type=int, default=1, help="scenes in parallel (each holds GT + cloud in RAM)")
    p.add_argument("--seed", type=int, default=0, help="RANSAC seed")
    args = p.parse_args(argv)

    gt_root = Path(args.gt_root)
    if args.ply:
        if not args.scenes or len(args.scenes) != 1:
            p.error("--ply needs exactly one --scenes")
        plys = {args.scenes[0]: Path(args.ply)}
    elif args.ply_dir:
        cand = args.scenes or list(SCENES_TAU)
        plys = {s: Path(args.ply_dir) / f"{s}.ply" for s in cand if (Path(args.ply_dir) / f"{s}.ply").is_file()}
        if args.scenes and len(plys) != len(args.scenes):
            p.error(f"missing clouds: {sorted(set(args.scenes) - set(plys))} in {args.ply_dir}")
    else:
        p.error("give --ply-dir or --ply")
    if not plys:
        raise SystemExit(f"no <Scene>.ply of {list(SCENES_TAU)} in {args.ply_dir}")
    bad = [s for s in plys if s not in SCENES_TAU]
    if bad:
        raise SystemExit(f"{bad}: not T&T training scenes (GT exists only for {list(SCENES_TAU)})")

    out = Path(args.out) if args.out else Path(args.ply_dir or Path(args.ply).parent) / "eval_training"
    jobs = []
    for s, ply in plys.items():
        gd = gt_root / s
        need = [gd / f"{s}{x}" for x in (".ply", ".json", "_trans.txt", "_COLMAP_SfM.log")]
        miss = [str(x) for x in need if not x.is_file()]
        if miss:
            raise SystemExit(f"{s}: missing GT files {miss}")
        if args.traj == "official":
            traj = gd / f"{s}_COLMAP_SfM.log"
        elif args.traj == "ours":
            if not args.tt_root:
                p.error("--traj ours needs --tt-root (or pass --traj official / a .log path)")
            traj = Path(args.tt_root) / "training" / s / f"{s}.log"
        else:
            if len(plys) != 1:
                p.error("an explicit --traj path needs a single scene")
            traj = Path(args.traj)
        if not traj.is_file():
            raise SystemExit(f"{s}: trajectory {traj} not found (run scripts/tnt_training_prep.py)")
        jobs.append((s, gd, ply, traj, out / s, args.seed))

    print(f"[tnt-eval] {len(jobs)} scenes -> {out}", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for r in ex.map(eval_scene, jobs):
            results.append(r)
            print(f"[tnt-eval] {r['scene']:<12} tau={r['tau']:.3f}  P={r['precision'] * 100:6.2f}  "
                  f"R={r['recall'] * 100:6.2f}  F={r['fscore'] * 100:6.2f}  ({r['seconds']}s)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    spath = out / "summary.json"
    old = {r["scene"]: r for r in json.loads(spath.read_text())["scenes"]} if spath.is_file() else {}
    old.update({r["scene"]: r for r in results})
    rows = [old[s] for s in SCENES_TAU if s in old]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("precision", "recall", "fscore")}
    spath.write_text(json.dumps({"timestamp": datetime.datetime.now().astimezone().isoformat(),
                                 "mean": mean, "n_scenes": len(rows), "scenes": rows}, indent=2))
    md = ["| Scene | tau | P | R | F |", "|---|---|---|---|---|"]
    md += [f"| {r['scene']} | {r['tau']} | {r['precision'] * 100:.2f} | {r['recall'] * 100:.2f} | "
           f"{r['fscore'] * 100:.2f} |" for r in rows]
    md.append(f"| **Mean ({len(rows)})** | | {mean['precision'] * 100:.2f} | {mean['recall'] * 100:.2f} | "
              f"**{mean['fscore'] * 100:.2f}** |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
