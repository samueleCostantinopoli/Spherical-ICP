"""Experiments on all the methods: success against the initial perturbation, noise, outliers, edges against faces.

  python experiments.py synthetic   # cube and planes: perturbation, noise and outlier sweeps
  python experiments.py edges       # cube: error of the local model and of the pose, near the edges and on the faces
  python experiments.py bunny       # whole Bunny, flank and ears, on 10 independent pairs of clouds
  python experiments.py plots       # figures (figures/) and tables from the CSV files in results/experiments/

Every trial has its own seed, built from the settings, so all the methods see the same clouds and the same
perturbation and any trial can be repeated alone. Trials run in parallel: ICP times are NOT measured here (they
would be distorted), use benchmark.py for them.

Success thresholds: RE < 1 deg and TE < 1% of the size (synthetic: the side, 1; Bunny: diagonal of the part).
On the Bunny success uses TE_center, as benchmark.py; TE is kept to show why:
  TE         at the origin of the frame, ||t - t0||. The origin is about 17 cm from the ears, so a rotation error of
             0.5 deg alone moves it by 1.5 mm: with a small part far from the origin TE mostly repeats RE;
  TE_center  at the center of the registered part, ||(R c + t) - (R0 c + t0)||: how far the part itself ends up.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                       # one thread per process, set before numpy
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from main import (ALIGNMENT_FUNCTIONS, add_noise, add_outliers, create_cloud, estimate_normals, fit_algebraic_spheres,
                  icp, rotate_spheres, rotation_error_deg, spherical_distance_and_grad, translation_error)
from benchmark import crop_region, load_bunny_run, perturbation, voxel_downsample

METHODS = list(ALIGNMENT_FUNCTIONS)
OUT = Path("results/experiments")                                       # CSV files, not in git
FIGURES = Path("figures")                                               # in git, shown in the README
DATA = Path("../Spherical-ICP-data/bunny_pairs")

N_POINTS = 2000
SYNTHETIC_MAX_DIST = 0.3                                                 # as the default of main.py
EDGE_BAND, FACE_BAND = 0.1, 0.2                                          # edge zone: closer than; face zone: farther than


# ---------------------------------------------------------------- common
def run_trial(P, Q, R0, t0, method, Q_normals, Q_spheres, P_spheres, max_dist):
	"""P is given in the frame of Q (true pose = identity): move it by the inverse of (R0, t0), register it back.
	Returns RE, TE, TE_center, iterations. A failed run gives infinite errors, so it counts as a failure."""
	P_moved = (P - t0) @ R0
	target = {"point2point": None, "point2plane": Q_normals}.get(method, Q_spheres)
	source = rotate_spheres(P_spheres, R0.T) if method == "quadric2quadric" else None
	try:
		R, t, _, iters = icp(P_moved, Q, method, Q_normals=target, max_dist=max_dist, P_spheres=source)
	except (RuntimeError, np.linalg.LinAlgError):
		return dict(RE=np.inf, TE=np.inf, TE_center=np.inf, iters=-1)
	center = P.mean(axis=0)
	center_moved = (center - t0) @ R0
	return dict(RE=rotation_error_deg(R, R0), TE=translation_error(t, t0),
	            TE_center=np.linalg.norm(R @ center_moved + t - center), iters=iters)


def spheres_and_normals(points):
	normals = estimate_normals(points, k=20)
	return fit_algebraic_spheres(points, normals), normals


def save(rows, name):
	OUT.mkdir(parents=True, exist_ok=True)
	with open(OUT / f"{name}.csv", "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)
	print(f"{len(rows)} rows in {OUT / name}.csv")


def run_parallel(function, jobs, workers):
	with Pool(workers) as pool:
		return [row for rows in pool.imap_unordered(function, jobs, chunksize=1) for row in rows]


# ---------------------------------------------------------------- synthetic sweeps
def synthetic_job(job):
	"""One trial of one setting: new clouds, new noise, same data for the 4 methods."""
	sweep, shape, level, angle, sigma, outliers, trial = job
	rng = np.random.default_rng([trial, int(angle * 10), int(sigma * 1e4), int(outliers * 100), len(shape)])
	Q = create_cloud(shape, N_POINTS, rng=rng)
	P = add_noise(create_cloud(shape, N_POINTS, rng=rng), sigma, rng)
	if outliers:
		P = add_outliers(P, outliers, rng)
	R0, t0 = perturbation(angle, 0.2 * angle / 90, rng)
	Q_spheres, Q_normals = spheres_and_normals(Q)
	# Fitted in the frame of Q and then turned: PCA and fit do not depend on the pose.
	P_spheres, _ = spheres_and_normals(P)
	return [dict(sweep=sweep, shape=shape, method=m, level=level, trial=trial,
	             **run_trial(P, Q, R0, t0, m, Q_normals, Q_spheres, P_spheres, SYNTHETIC_MAX_DIST)) for m in METHODS]


def run_synthetic(args):
	jobs = []
	for shape in ("cube", "planes"):
		for trial in range(args.trials):
			jobs += [("angle", shape, a, a, 0.01, 0.0, trial) for a in (5, 10, 20, 30, 45, 60, 75, 90)]
			jobs += [("noise", shape, s, 10, s, 0.0, trial) for s in (0.0, 0.005, 0.01, 0.02, 0.04)]
			jobs += [("outliers", shape, o, 10, 0.01, o, trial) for o in (0.0, 0.05, 0.1, 0.2, 0.4)]
	save(run_parallel(synthetic_job, jobs, args.workers), "synthetic")


# ---------------------------------------------------------------- edges against faces
def edge_distance(points):
	"""Distance of the points of the unit cube from the closest edge: half minus the second largest |coordinate|."""
	return 0.5 - np.sort(np.abs(points), axis=1)[:, 1]


def edges_job(job):
	"""Model error: exact points of the cube against the local model of a target cloud. The true residual is 0, so
	what is left is the error of the model. Pose error: only the edge zone (or the face zone) of both clouds;
	normals and spheres are computed on the whole clouds and then cropped, as for the regions of the Bunny."""
	sigma, trial = job
	rng = np.random.default_rng([trial, int(sigma * 1e4), 77])
	Q_true, P_true = create_cloud("cube", N_POINTS, rng=rng), create_cloud("cube", N_POINTS, rng=rng)
	Q, P = add_noise(Q_true, sigma, rng), add_noise(P_true, sigma, rng)
	Q_spheres, Q_normals = spheres_and_normals(Q)
	P_spheres, _ = spheres_and_normals(P)

	x = create_cloud("cube", 5000, rng=rng)
	_, idx = cKDTree(Q).query(x)
	local = x - Q[idx]
	model = {"point2point": np.linalg.norm(local, axis=1),
	         "point2plane": np.abs(np.einsum("ni,ni->n", Q_normals[idx], local)),
	         "spherical": np.abs(spherical_distance_and_grad(local, Q_spheres[idx])[0])}
	bins = np.minimum((edge_distance(x) / 0.05).astype(int), 7)            # 0-5 cm, 5-10 cm, ..., 35 cm and more
	rows = [dict(kind="model", sigma=sigma, zone=round(0.05 * b, 2), method=m, trial=trial,
	             RE="", TE="", model_rms=np.sqrt(np.mean(d[bins == b] ** 2)))
	        for m, d in model.items() for b in range(8) if (bins == b).any()]

	R0, t0 = perturbation(5, 0.02, rng)
	for zone in ("edges", "faces"):
		in_zone = (lambda c: edge_distance(c) < EDGE_BAND) if zone == "edges" else (lambda c: edge_distance(c) > FACE_BAND)
		a, b = in_zone(Q_true), in_zone(P_true)
		for m in METHODS:
			res = run_trial(P[b], Q[a], R0, t0, m, Q_normals[a], Q_spheres[a], P_spheres[b], SYNTHETIC_MAX_DIST)
			rows.append(dict(kind="pose", sigma=sigma, zone=zone, method=m, trial=trial,
			                 RE=res["RE"], TE=res["TE"], model_rms=""))
	return rows


def run_edges(args):
	jobs = [(sigma, trial) for sigma in (0.0, 0.01) for trial in range(args.trials)]
	save(run_parallel(edges_job, jobs, args.workers), "edges")


# ---------------------------------------------------------------- Bunny
@lru_cache(maxsize=2)
def bunny_pair(pair):
	Q = voxel_downsample(load_bunny_run(DATA / f"a_{pair}"), 0.002)
	P = voxel_downsample(load_bunny_run(DATA / f"b_{pair}"), 0.002)
	return Q, P, *spheres_and_normals(Q), spheres_and_normals(P)[0]


def bunny_job(job):
	pair, region, angle, trial = job
	Q, P, Q_spheres, Q_normals, P_spheres = bunny_pair(pair)
	a, b = crop_region(Q, P, region, 0.04)
	size = np.linalg.norm(np.ptp(Q[a], axis=0))
	R0, t0 = perturbation(angle, 0.03 * angle / 90, np.random.default_rng([pair, trial, angle]))
	# The perturbation turns the part about its own center, so 20 deg are the same task for the ears and the flank:
	# about the origin the ears would also be carried several centimeters away.
	center = Q[a].mean(axis=0)
	t0 = center - R0 @ center + t0
	return [dict(region=region, method=m, level=angle, pair=pair, trial=trial, size=size,
	             **run_trial(P[b], Q[a], R0, t0, m, Q_normals[a], Q_spheres[a], P_spheres[b], None)) for m in METHODS]


def run_bunny(args):
	pairs = sorted(int(p.name[2:]) for p in DATA.glob("a_*"))
	if not pairs:
		raise SystemExit(f"No clouds in {DATA}: see the README")
	# Whole Bunny up to 45 deg: every start reaches the same pose of its pair, so one perturbation per pair is enough.
	jobs = [(pair, region, angle, trial) for pair in pairs for region in ("all", "flank", "ears")
	        for angle in (5, 10, 20, 30, 45, 60, 75, 90)
	        for trial in range(1 if region == "all" and angle <= 45 else args.bunny_trials)]
	save(run_parallel(bunny_job, jobs, args.workers), "bunny")


# ---------------------------------------------------------------- figures and tables
COLORS = dict(zip(METHODS, ("#257de0", "#f47230", "#00b894", "#6a4ce2")))
MARKERS = dict(zip(METHODS, "osD^"))
INK, INK_2, GRID = "#0b0b0b", "#5c5c5c", "#e7e7e7"


def load(name):
	with open(OUT / f"{name}.csv", newline="") as f:
		return list(csv.DictReader(f))


def column(rows, key):
	return np.array([float(r[key]) for r in rows])


def wilson(k, n, z=1.96):
	"""95% interval of a success rate of k out of n: unlike the normal one it is not empty at 0% and 100%."""
	p, d = k / n, 1 + z * z / n
	mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
	return mid - half, mid + half


def succeeded(rows, te_key="TE"):
	limit = 0.01 * (column(rows, "size") if "size" in rows[0] else 1.0)
	return (column(rows, "RE") < 1.0) & (column(rows, te_key) < limit)


def style(ax, title, xlabel, ylabel):
	ax.set_title(title, loc="left", fontsize=11, color=INK)
	ax.set_xlabel(xlabel, color=INK_2)
	ax.set_ylabel(ylabel, color=INK_2)
	ax.grid(axis="y", color=GRID, lw=0.8)
	ax.set_axisbelow(True)
	ax.tick_params(colors=INK_2, length=0)
	for side in ("top", "right", "left"):
		ax.spines[side].set_visible(False)
	ax.spines["bottom"].set_color("#c2c2c2")


def curves(ax, rows, value, methods=METHODS, band=None):
	"""One line per method; value(rows) gives the height, band(rows) an interval."""
	for m in methods:
		mine = [r for r in rows if r["method"] == m]
		levels = sorted({float(r["level"]) for r in mine})
		groups = [[r for r in mine if float(r["level"]) == v] for v in levels]
		if band is not None:
			ax.fill_between(levels, *zip(*(band(g) for g in groups)), color=COLORS[m], alpha=0.12, lw=0)
		ax.plot(levels, [value(g) for g in groups], color=COLORS[m], marker=MARKERS[m], ms=6, lw=2,
		        mec="white", mew=0.8, label=m)


def finish(fig, axes, name):
	handles, labels = axes[0].get_legend_handles_labels()
	fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
	fig.tight_layout(rect=(0, 0, 1, 0.92))
	FIGURES.mkdir(exist_ok=True)
	fig.savefig(FIGURES / f"{name}.png", dpi=170)
	print(FIGURES / f"{name}.png")


def success_panel(ax, rows, title, xlabel, te_key="TE"):
	rate = lambda g: 100 * succeeded(g, te_key).mean()
	curves(ax, rows, rate, band=lambda g: tuple(100 * v for v in wilson(succeeded(g, te_key).sum(), len(g))))
	style(ax, title, xlabel, "success (%)")
	ax.set_ylim(-3, 103)


def table(rows, te_key="TE"):
	print(f"  {'method':<16}{'level':>7}{'n':>5}{'success':>9}{'RE mean':>9}{'RE med':>8}{te_key + ' mean':>16}{te_key + ' med':>15}{'iter':>6}")
	for m in METHODS:
		for level in sorted({float(r["level"]) for r in rows}):
			g = [r for r in rows if r["method"] == m and float(r["level"]) == level]
			re, te = column(g, "RE"), column(g, te_key)
			print(f"  {m:<16}{level:>7g}{len(g):>5}{100 * succeeded(g, te_key).mean():>8.0f}%{re.mean():>9.3f}{np.median(re):>8.3f}"
			      f"{te.mean():>16.2e}{np.median(te):>15.2e}{np.median(column(g, 'iters')):>6.0f}")


def make_plots(args):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

	rows = load("synthetic")
	fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
	for ax, shape in zip(axes, ("cube", "planes")):
		sel = [r for r in rows if r["shape"] == shape and r["sweep"] == "angle"]
		success_panel(ax, sel, f"{shape}, noise 0.01", "initial rotation (deg)")
	finish(fig, axes, "success_synthetic")
	fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
	for ax, (sweep, shape) in zip(axes, [(s, f) for s in ("noise", "outliers") for f in ("cube", "planes")]):
		sel = [r for r in rows if r["shape"] == shape and r["sweep"] == sweep]
		curves(ax, sel, lambda g: np.median(column(g, "RE")))
		ax.set_ylim(bottom=0)
		style(ax, shape, "noise sigma" if sweep == "noise" else "outliers (fraction of the points)", "median RE (deg)")
	finish(fig, axes, "noise_outliers")
	for sweep in ("angle", "noise", "outliers"):
		for shape in ("cube", "planes"):
			print(f"\n{shape}, {sweep}")
			table([r for r in rows if r["shape"] == shape and r["sweep"] == sweep])

	rows = load("bunny")
	names = {"all": "whole Bunny", "flank": "flank", "ears": "ears"}
	fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
	panels = [("all", "TE_center"), ("flank", "TE_center"), ("ears", "TE_center"), ("ears", "TE")]
	for ax, (region, te_key) in zip(axes, panels):
		where = "part center" if te_key == "TE_center" else "frame origin"
		success_panel(ax, [r for r in rows if r["region"] == region], f"{names[region]}, TE at the {where}",
		              "initial rotation (deg)", te_key)
	finish(fig, axes, "success_bunny")
	for region in names:
		sel = [r for r in rows if r["region"] == region]
		for te_key in ("TE_center", "TE"):
			print(f"\nbunny {region}, {te_key}")
			table(sel, te_key)

	rows = load("edges")
	fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
	for ax, sigma in zip(axes, (0.0, 0.01)):
		sel = [dict(r, level=float(r["zone"]) + 0.025) for r in rows if r["kind"] == "model" and float(r["sigma"]) == sigma]
		curves(ax, sel, lambda g: np.median(column(g, "model_rms")), METHODS[1:3])
		style(ax, f"cube, target noise {sigma:g}", "distance from the closest edge", "error of the local model (RMS)")
		ax.set_ylim(0, 0.015)
	finish(fig, axes, "edges_model")
	for sigma in (0.0, 0.01):
		print(f"\ncube, noise {sigma:g}: model error RMS by distance from the edge")
		for m in METHODS[:3]:
			zones = sorted({float(r["zone"]) for r in rows if r["kind"] == "model"})
			values = [np.median(column([r for r in rows if r["kind"] == "model" and float(r["sigma"]) == sigma
			                            and r["method"] == m and float(r["zone"]) == z], "model_rms")) for z in zones]
			print(f"  {m:<16}" + "".join(f"{v:>10.2e}" for v in values))
		for zone in ("edges", "faces"):
			for m in METHODS:
				g = [r for r in rows if r["kind"] == "pose" and float(r["sigma"]) == sigma and r["zone"] == zone and r["method"] == m]
				print(f"  pose from {zone}: {m:<16} RE median {np.median(column(g, 'RE')):.3f} deg, "
				      f"mean {column(g, 'RE').mean():.3f}; TE median {np.median(column(g, 'TE')):.2e}")


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("experiment", choices=["synthetic", "edges", "bunny", "plots"])
	parser.add_argument("--trials", type=int, default=50, help="synthetic and edges: trials per setting")
	parser.add_argument("--bunny-trials", type=int, default=3, help="bunny: perturbations per pair of clouds and level")
	parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
	args = parser.parse_args()
	{"synthetic": run_synthetic, "edges": run_edges, "bunny": run_bunny, "plots": make_plots}[args.experiment](args)


if __name__ == "__main__":
	main()
