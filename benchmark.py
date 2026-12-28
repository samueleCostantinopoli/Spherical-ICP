"""Registration on the Stanford Bunny and on MaiCity with point2point, point2plane, spherical and quadric2quadric.

Bunny:   two independent noisy clouds of the mesh (mesh_to_dataset with two seeds and camera sets, so no exact
         correspondences exist); one is moved with a known transform and registered back.
MaiCity: consecutive LiDAR scans; the initial guess is the ground-truth relative pose plus a random perturbation.

Every trial gives the rotation error RE (deg) and translation error TE; success means RE and TE below the
declared thresholds. On the Bunny TE is the shift of the center of the registered part (part_center_error); the CSV
also keeps TE_origin, the error of t at the origin of the frame. On MaiCity the origin is the sensor, so TE is ||t - t_gt||. Runtime is split into preparation (kd-tree aside: normals, spheres) and ICP.

Examples
  python benchmark.py bunny   --data ../Spherical-ICP-data --angles 5 10 20 30
  python benchmark.py bunny   --data ../Spherical-ICP-data --region ears
  python benchmark.py maicity --data ../Spherical-ICP-data --sequence 00 --pairs 50
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import open3d as o3d

import main as icp_module
from scipy.spatial.transform import Rotation

from main import (ALIGNMENT_FUNCTIONS, FIT_K, MAX_ITER, apply_transform, estimate_normals,
                  fit_algebraic_spheres, fit_algebraic_spheres_rimls, icp, rotate_spheres,
                  rotation_error_deg, translation_error)

# ---------------------------------------------------------------- loading
def load_points(path):
	"""Points (N,3) of a .ply, without the invalid returns that some scans store at the origin."""
	points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
	points = points[np.linalg.norm(points, axis=1) > 1e-6]
	if len(points) == 0:
		raise SystemExit(f"No points read from {path}")
	return points


def voxel_downsample(points, voxel):
	"""One point per voxel (the mean of the points inside): even density and fewer points to process."""
	cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
	return np.asarray(cloud.voxel_down_sample(voxel).points)


def load_bunny_run(folder):
	"""All the scans of one mesh_to_dataset run, merged: the scans are already in the world frame."""
	files = sorted(Path(folder).glob("*.ply"))
	if not files:
		raise SystemExit(f"No .ply in {folder}: run mesh_to_dataset first (see the README)")
	return np.vstack([load_points(f) for f in files])


def load_kitti_poses(path):
	"""KITTI poses file: one 3x4 matrix per line (row-major) -> (N,4,4). MaiCity has identity calibration,
	so these are already the LiDAR poses in the world frame."""
	rows = np.loadtxt(path).reshape(-1, 3, 4)
	poses = np.tile(np.eye(4), (len(rows), 1, 1))
	poses[:, :3, :] = rows
	return poses


# ---------------------------------------------------------------- perturbations
def perturbation(angle_deg, translation, rng):
	"""Rotation of exactly angle_deg about a random axis and translation of exactly this norm in a random
	direction: fixed magnitudes, so success rate can be plotted against the initial perturbation."""
	axis = rng.normal(size=3)
	axis /= np.linalg.norm(axis)
	direction = rng.normal(size=3)
	direction /= np.linalg.norm(direction)
	return Rotation.from_rotvec(np.deg2rad(angle_deg) * axis).as_matrix(), translation * direction


def part_center_error(R, t, R0, t0, center):
	"""How far the center of the registered part (in the frame of the moved source) ends from its true place.
	||t - t0|| is the error at the origin of the frame, about 17 cm from the ears: there a rotation error of 0.5 deg
	alone gives 1.5 mm, so TE would mostly repeat RE."""
	return np.linalg.norm((R @ center + t) - (R0 @ center + t0))


def to_matrix(R, t):
	T = np.eye(4)
	T[:3, :3], T[:3, 3] = R, t
	return T


# ---------------------------------------------------------------- target preparation
def prepare_target(Q, method, viewpoint=None, fit_k=FIT_K):
	"""What the alignment needs from the target: nothing, normals or spheres. Returns (data, seconds)."""
	start = time.perf_counter()
	if method == "point2point":
		data = None
	else:
		normals = estimate_normals(Q, k=20, viewpoint=viewpoint)
		if method == "point2plane":
			data = normals
		elif method == "spherical_rimls":
			data = fit_algebraic_spheres_rimls(Q, normals, k=fit_k, beta=1.0)
		else:
			data = fit_algebraic_spheres(Q, normals, k=fit_k, beta=1.0)
	return data, time.perf_counter() - start


def prepare_source(P, method, viewpoint=None, fit_k=FIT_K):
	"""quadric2quadric only: the spheres of the source, in the frame of P before it is moved (rotate_spheres
	turns them with the cloud). None for the other methods. Returns (spheres, seconds)."""
	if method != "quadric2quadric":
		return None, 0.0
	return prepare_target(P, method, viewpoint, fit_k)


def register(P, Q, method, data, max_dist, P_spheres=None):
	"""ICP with timing. Never raises: a failed run counts as a failure."""
	start = time.perf_counter()
	try:
		R, t, _, iters = icp(P, Q, method, Q_normals=data, max_dist=max_dist, P_spheres=P_spheres)
	except (RuntimeError, np.linalg.LinAlgError):
		R, t, iters = np.full((3, 3), np.nan), np.full(3, np.nan), MAX_ITER
	return R, t, iters, time.perf_counter() - start


# ---------------------------------------------------------------- report
def summary(rows, re_thr, te_thr):
	"""Print one line per (method, level): success rate, mean and median RE and TE, iterations, ICP time."""
	print(f"\n  success: RE < {re_thr} deg and TE < {te_thr}")
	print(f"  {'method':<15} {'level':>7} {'n':>4} {'success':>8} {'RE mean':>9} {'RE med':>8} "
	      f"{'TE mean':>9} {'TE med':>9} {'iter':>5} {'ICP ms':>7} {'prep ms':>8}")
	keys = sorted({(r["method"], r["level"]) for r in rows}, key=lambda k: (list(ALIGNMENT_FUNCTIONS).index(k[0]), k[1]))
	for method, level in keys:
		sel = [r for r in rows if r["method"] == method and r["level"] == level]
		re = np.array([r["RE"] for r in sel])
		te = np.array([r["TE"] for r in sel])
		ok = np.nan_to_num(re, nan=np.inf) < re_thr
		ok &= np.nan_to_num(te, nan=np.inf) < te_thr
		print(f"  {method:<15} {level:>7g} {len(sel):>4} {100 * ok.mean():>7.0f}% {np.nanmean(re):>9.3f} "
		      f"{np.nanmedian(re):>8.3f} {np.nanmean(te):>9.2e} {np.nanmedian(te):>9.2e} "
		      f"{np.median([r['iters'] for r in sel]):>5.0f} {1000 * np.mean([r['icp_s'] for r in sel]):>7.0f} "
		      f"{1000 * np.mean([r['prep_s'] for r in sel]):>8.0f}")


def save_csv(rows, path):
	if path is None:
		return
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)
	print(f"\n  {len(rows)} trials saved in {path}")


def methods_of(arg):
	return list(ALIGNMENT_FUNCTIONS) if arg == "all" else [arg]


# ---------------------------------------------------------------- Bunny
def crop_region(Q, P, region, radius):
	"""Masks of the patch of both clouds around a seed point of Q, to compare parts of the Bunny (the professor's
	hint: the flank should be easier than the ears). ears: around the highest point (y is up);
	flank: around the point farthest along +x at mid height."""
	if region == "all":
		return np.ones(len(Q), bool), np.ones(len(P), bool)
	if region == "ears":
		seed = Q[np.argmax(Q[:, 1])]
	else:
		mid = np.abs(Q[:, 1] - np.median(Q[:, 1])) < 0.1 * np.ptp(Q[:, 1])
		seed = Q[mid][np.argmax(Q[mid][:, 0])]
	return np.linalg.norm(Q - seed, axis=1) < radius, np.linalg.norm(P - seed, axis=1) < radius


def run_bunny(args, rng):
	data = Path(args.data)
	Q = voxel_downsample(load_bunny_run(data / "bunny_a"), args.voxel)   # target: run with seed 0, 6 cameras
	P = voxel_downsample(load_bunny_run(data / "bunny_b"), args.voxel)   # source: run with seed 1, 5 cameras
	in_Q, in_P = crop_region(Q, P, args.region, args.radius)
	size = np.linalg.norm(np.ptp(Q[in_Q], axis=0))
	print(f"bunny, region {args.region}: target {in_Q.sum()} points, source {in_P.sum()} points, "
	      f"voxel {args.voxel}, size (bbox diagonal) {size:.3f}")

	rows = []
	for method in methods_of(args.method):
		# Normals and spheres on the WHOLE Bunny, then cropped: on a patch the centroid lies near the surface and
		# the "away from the centroid" orientation flips at random, which breaks the spheres (u4 changes sign).
		target_data, prep_s = prepare_target(Q, method, fit_k=args.fit_k)
		target_data = None if target_data is None else target_data[in_Q]
		source_data, prep_p = prepare_source(P, method, fit_k=args.fit_k)       # same for the source (quadric2quadric)
		source_data = None if source_data is None else source_data[in_P]
		prep_s += prep_p
		Q_part, P_part = Q[in_Q], P[in_P]
		for angle in args.angles:
			translation = args.trans * angle / max(args.angles)          # translation grows with the angle
			for trial in range(args.trials):
				R0, t0 = perturbation(angle, translation, np.random.default_rng([args.seed, trial, int(angle * 100)]))
				P_moved = (P_part - t0) @ R0                               # row by row R0^T (p - t0): answer (R0, t0)
				P_spheres = None if source_data is None else rotate_spheres(source_data, R0.T)
				R, t, iters, icp_s = register(P_moved, Q_part, method, target_data, args.max_dist, P_spheres)
				rows.append(dict(dataset="bunny", region=args.region, method=method, level=angle, trial=trial,
				                 RE=rotation_error_deg(R, R0), TE=part_center_error(R, t, R0, t0, P_moved.mean(axis=0)),
				                 TE_origin=translation_error(t, t0),
				                 iters=iters, icp_s=icp_s, prep_s=prep_s))
	summary(rows, args.re_thr, args.te_thr if args.te_thr is not None else 0.01 * size)
	save_csv(rows, args.csv)


# ---------------------------------------------------------------- MaiCity
def run_maicity(args, rng):
	root = Path(args.data) / "mai_city" / "ply"
	poses = load_kitti_poses(root / "poses" / f"{args.sequence}.txt")
	scans = root / "sequences" / args.sequence / "velodyne"
	files = sorted(scans.glob("*.ply"))                                 # 02 names them 00000.ply, the others 000000.ply
	n_scans = min(len(poses), len(files))                              # 00 has 701 poses but 700 scans
	last = n_scans - 1 - args.step
	firsts = np.unique(np.linspace(0, last, min(args.pairs, last + 1)).astype(int))
	print(f"maicity {args.sequence}: {n_scans} scans, {len(firsts)} pairs (i, i+{args.step}), voxel {args.voxel}, "
	      f"max_dist {args.max_dist}, max step {args.max_step} deg, perturbation {args.angles} deg / {args.trans} m")

	rows = []
	for i in firsts:
		j = i + args.step
		Q = voxel_downsample(load_points(files[i]), args.voxel)               # target: scan i, its own frame
		P = voxel_downsample(load_points(files[j]), args.voxel)               # source: scan j, its own frame
		T_gt = np.linalg.inv(poses[i]) @ poses[j]                              # frame j -> frame i
		for method in methods_of(args.method):
			target_data, prep_s = prepare_target(Q, method, viewpoint=np.zeros(3), fit_k=args.fit_k)  # sensor at origin
			source_data, prep_p = prepare_source(P, method, viewpoint=np.zeros(3), fit_k=args.fit_k)
			prep_s += prep_p
			for angle in args.angles:
				translation = args.trans * angle / max(args.angles)
				dR, dt = perturbation(angle, translation, np.random.default_rng([args.seed, int(i), int(angle * 100)]))
				T_init = T_gt @ to_matrix(dR, dt)                              # ground truth plus perturbation
				P_init = apply_transform(P, T_init[:3, :3], T_init[:3, 3])
				P_spheres = None if source_data is None else rotate_spheres(source_data, T_init[:3, :3])
				R, t, iters, icp_s = register(P_init, Q, method, target_data, args.max_dist, P_spheres)
				T_est = to_matrix(R, t) @ T_init                               # ICP correction on top of the guess
				rows.append(dict(dataset=f"maicity{args.sequence}", pair=int(i), method=method, level=angle,
				                 RE=rotation_error_deg(T_est[:3, :3], T_gt[:3, :3]),
				                 TE=translation_error(T_est[:3, 3], T_gt[:3, 3]),
				                 RE_init=rotation_error_deg(T_init[:3, :3], T_gt[:3, :3]),
				                 TE_init=translation_error(T_init[:3, 3], T_gt[:3, 3]),
				                 iters=iters, icp_s=icp_s, prep_s=prep_s))
	summary(rows, args.re_thr, args.te_thr if args.te_thr is not None else 0.1)
	save_csv(rows, args.csv)


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("dataset", choices=["bunny", "maicity"])
	parser.add_argument("--data", default="../Spherical-ICP-data",
	                    help="folder with bunny_a/, bunny_b/ (mesh_to_dataset output) and mai_city/")
	parser.add_argument("--method", choices=["all", *ALIGNMENT_FUNCTIONS], default="all")
	parser.add_argument("--angles", type=float, nargs="+", default=None,
	                    help="initial rotation perturbations in degrees (one table row each)")
	parser.add_argument("--trans", type=float, default=None,
	                    help="translation perturbation at the largest angle (scaled linearly for the others)")
	parser.add_argument("--trials", type=int, default=20, help="bunny: trials per perturbation level")
	parser.add_argument("--voxel", type=float, default=None, help="voxel size for downsampling")
	parser.add_argument("--max-dist", type=float, default=None, help="discard associations longer than this")
	parser.add_argument("--fit-k", type=int, default=FIT_K)
	parser.add_argument("--max-step", type=float, default=icp_module.MAX_STEP_DEG,
	                    help="largest rotation of one Gauss-Newton step in degrees; 0 turns the limit off")
	parser.add_argument("--re-thr", type=float, default=1.0, help="success threshold on RE, degrees")
	parser.add_argument("--te-thr", type=float, default=None,
	                    help="success threshold on TE (default: 1%% of the Bunny size, 0.1 m on MaiCity)")
	parser.add_argument("--region", choices=["all", "ears", "flank"], default="all", help="bunny: part to register")
	parser.add_argument("--radius", type=float, default=0.04, help="bunny: radius of the ears/flank patch")
	parser.add_argument("--sequence", default="00", choices=["00", "01", "02"], help="maicity sequence")
	parser.add_argument("--pairs", type=int, default=30, help="maicity: number of scan pairs, spread over the sequence")
	parser.add_argument("--step", type=int, default=1, help="maicity: register scan i+step on scan i")
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--csv", default=None, help="save every trial in this CSV (for the plots)")
	args = parser.parse_args()
	icp_module.MAX_STEP_DEG = args.max_step

	# Defaults that depend on the scale of the data: the Bunny is ~0.2 m wide, a MaiCity scan ~150 m.
	bunny = args.dataset == "bunny"
	args.angles = args.angles or ([5, 10, 20, 30] if bunny else [2, 5, 10])
	args.trans = args.trans if args.trans is not None else (0.03 if bunny else 1.0)
	args.voxel = args.voxel or (0.002 if bunny else 0.25)
	args.max_dist = args.max_dist if args.max_dist is not None else (None if bunny else 2.0)

	rng = np.random.default_rng(args.seed)
	(run_bunny if bunny else run_maicity)(args, rng)


if __name__ == "__main__":
	main()
