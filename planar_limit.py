"""Task 4a, planar limit: the spherical residual must stay stable while the sphere becomes a plane (u4 -> 0).

Three checks, with the radius R growing from 0.1 to 1e15 and then the plane itself (u4 = 0):
  1. Distance. Sphere tangent at the origin with outward normal n: s(x) = n^T x + u4 ||x||^2, u4 = 1/(2R) (Pratt
     normalized). Our distance d(x) = 2 s / (1 + sqrt(1 + 4 u4 s)) against the center-radius form ||x - c|| - r,
     both in float64, against the exact distance computed with 50 significant digits.
  2. Fit. Points and normals on a patch of that sphere, fit_algebraic_spheres: the estimated u4 must follow
     1/(2R) and go to 0 smoothly, with no NaN and no jump when the sphere stops being "real".
  3. Gauss-Newton step. On the 'planes' cloud, one spherical step with tangent spheres of radius R against one
     point2plane step on the same associations: the difference must shrink like 1/R and be 0 at u4 = 0, so
     spherical turns into point2plane with no special case in the code.

  python planar_limit.py            # prints the three tables
  python planar_limit.py --plot     # also saves results/planar_limit.png
"""
import argparse
from decimal import Decimal, getcontext

import numpy as np

from main import (align_point_to_plane, align_spherical, apply_transform, create_cloud, fit_algebraic_spheres,
                  random_transform, spherical_distance_and_grad, true_normals)

getcontext().prec = 50
RADII = [0.1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12, 1e15, np.inf]


def exact_distance(x, n, R):
	"""Signed distance of x from the sphere of radius R tangent at the origin (outward normal n), 50 digits.
	Outside positive, as d(x). The sphere has center c = -R n."""
	if np.isinf(R):
		return float(sum(Decimal(float(a)) * Decimal(float(b)) for a, b in zip(x, n)))
	c = [-Decimal(R) * Decimal(float(b)) for b in n]
	dist = sum((Decimal(float(a)) - ci) ** 2 for a, ci in zip(x, c)).sqrt()
	return float(dist - Decimal(R))


def check_distance(rng, n_points=200, extent=0.05):
	"""Points within extent of the tangent point (the size of an ICP residual on the unit shapes)."""
	n = np.array([0.0, 0.0, 1.0])
	x = rng.uniform(-extent, extent, size=(n_points, 3))
	print("\n1. Distance from the sphere, points within 0.05 of the surface (max abs error vs 50 digits)")
	print(f"   {'R':>8} {'u4':>10} {'ours d(x)':>11} {'||x-c|| - r':>12}")
	rows = []
	for R in RADII:
		u4 = 0.0 if np.isinf(R) else 1.0 / (2.0 * R)
		U = np.tile(np.concatenate(([0.0], n, [u4])), (n_points, 1))
		ours, _ = spherical_distance_and_grad(x, U)
		truth = np.array([exact_distance(p, n, R) for p in x])
		err_ours = np.max(np.abs(ours - truth))
		if np.isinf(R):
			err_naive = np.nan                                            # no center and no radius for a plane
		else:
			c = -n * R
			naive = np.linalg.norm(x - c, axis=1) - R
			err_naive = np.max(np.abs(naive - truth))
		rows.append((R, err_ours, err_naive))
		print(f"   {R:>8.0e} {u4:>10.1e} {err_ours:>11.1e} {err_naive:>12.1e}")
	return rows


def check_fit(rng, n_points=400, patch=0.2, k=20):
	"""Points of a patch of the sphere of radius R around the origin (half side 0.2, or R/2 on small spheres),
	with their exact normals."""
	print("\n2. Fit on a patch of the sphere (true normals, k = 20): estimated u4 against 1/(2R)")
	print(f"   {'R':>8} {'1/(2R)':>10} {'u4 median':>11} {'rel. error':>11} {'max |u4|':>10} {'NaN':>4}")
	rows = []
	for R in RADII:
		half = min(patch, 0.5 * R)                                        # the patch must fit on the sphere
		xy = rng.uniform(-half, half, size=(n_points, 2))
		rho2 = np.sum(xy ** 2, axis=1)
		if np.isinf(R):
			z = np.zeros(n_points)
			normals = np.tile([0.0, 0.0, 1.0], (n_points, 1))
		else:
			# Height below the tangent plane written without cancellation: R - sqrt(R^2 - rho^2) = rho^2 / (R + sqrt(...))
			z = -rho2 / (R + np.sqrt(np.maximum(R * R - rho2, 0.0)))
			center = np.array([0.0, 0.0, -R])
			normals = (np.column_stack((xy, z)) - center) / R
		points = np.column_stack((xy, z))
		U = fit_algebraic_spheres(points, normals, k=k)
		u4 = U[:, 4]
		expected = 0.0 if np.isinf(R) else 1.0 / (2.0 * R)
		med = np.median(u4)
		rel = np.nan if expected == 0 else abs(med - expected) / expected
		rows.append((R, expected, med, rel))
		print(f"   {R:>8.0e} {expected:>10.1e} {med:>11.3e} {rel:>11.1e} {np.max(np.abs(u4)):>10.1e} "
		      f"{int(np.isnan(U).any()):>4}")
	return rows


def check_step(rng, n_points=2000):
	"""Same associations (P near Q, from a known small transform), tangent spheres of radius R at every q."""
	print("\n3. One Gauss-Newton step on the 'planes' cloud: spherical with tangent spheres of radius R vs point2plane")
	print(f"   {'R':>8} {'||step_sph - step_plane||':>26} {'x R':>9}")
	Q = create_cloud("planes", n_points, rng=rng)
	normals = true_normals("planes", Q)
	R0, t0 = random_transform(max_angle_deg=2.0, max_translation=0.02, rng=rng)
	P = apply_transform(Q, R0, t0)                                        # associations: P[i] with Q[i]

	def step(R, t):
		return np.concatenate((t, np.rad2deg(Rotation_to_vec(R))))

	R_pl, t_pl = align_point_to_plane(P, Q, normals)
	ref = step(R_pl, t_pl)
	rows = []
	for R in RADII:
		u4 = 0.0 if np.isinf(R) else 1.0 / (2.0 * R)
		U = np.column_stack((np.zeros(n_points), normals, np.full(n_points, u4)))
		R_sp, t_sp = align_spherical(P, Q, U)
		diff = np.linalg.norm(step(R_sp, t_sp) - ref)
		rows.append((R, diff))
		scaled = "" if np.isinf(R) else f"{diff * R:9.2e}"
		print(f"   {R:>8.0e} {diff:>26.2e} {scaled:>9}")
	return rows


def Rotation_to_vec(R):
	from scipy.spatial.transform import Rotation
	return Rotation.from_matrix(R).as_rotvec()


def plot(dist_rows, fit_rows, step_rows, path):
	import matplotlib.pyplot as plt
	fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
	finite = [r for r in dist_rows if np.isfinite(r[0])]
	Rs = [r[0] for r in finite]
	axes[0].loglog(Rs, [max(r[1], 1e-18) for r in finite], "o-", label="ours: 2s / (1 + sqrt(1 + 4 u4 s))")
	axes[0].loglog(Rs, [max(r[2], 1e-18) for r in finite], "s--", label="||x - c|| - r")
	axes[0].set(xlabel="radius R", ylabel="max abs error of the distance", title="1. Distance")
	axes[0].legend()
	fin = [r for r in fit_rows if np.isfinite(r[0])]
	axes[1].loglog([r[0] for r in fin], [r[1] for r in fin], "k-", label="1 / (2R)")
	axes[1].loglog([r[0] for r in fin], [abs(r[2]) for r in fin], "o", label="fitted u4 (median)")
	axes[1].set(xlabel="radius R", ylabel="u4", title="2. Fit")
	axes[1].legend()
	fs = [r for r in step_rows if np.isfinite(r[0])]
	axes[2].loglog([r[0] for r in fs], [max(r[1], 1e-18) for r in fs], "o-")
	axes[2].set(xlabel="radius R", ylabel="||step spherical - step point2plane||",
	            title="3. Gauss-Newton step (0 at u4 = 0)")
	fig.tight_layout()
	fig.savefig(path, dpi=150)
	print(f"\nplot saved in {path}")


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--plot", action="store_true")
	args = parser.parse_args()
	rng = np.random.default_rng(args.seed)
	d = check_distance(rng)
	f = check_fit(rng)
	s = check_step(rng)
	if args.plot:
		from pathlib import Path
		Path("results").mkdir(exist_ok=True)
		plot(d, f, s, "results/planar_limit.png")


if __name__ == "__main__":
	main()
