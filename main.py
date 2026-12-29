import argparse

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------- synthetic clouds
def create_cloud(shape, n_points, radius=1.0, side_length=1.0, rng=None):
	"""Cloud (N,3) of random points on a sphere, plane, cube or 3 planes.

	Sphere, plane and cube are centered at the origin; the 3 planes meet at the origin and fill [0, side_length]^3.
	"""
	rng = np.random.default_rng() if rng is None else rng

	if shape == "sphere":
		points = rng.normal(size=(n_points, 3))
		return radius * points / np.linalg.norm(points, axis=1, keepdims=True)				# .norm calculate the norm of each point and normalize it to lie on the sphere of given radius

	if shape == "plane":
		xy = rng.uniform(-side_length / 2, side_length / 2, size=(n_points, 2))				# .uniform: generate random points in the range [-side_length/2, side_length/2] for x and y coordinates
		return np.column_stack((xy, np.zeros(n_points)))									# .column_stack: stack 2D array and 1D array to create a 3D array with z=0 for all points

	if shape == "cube":
		half = side_length / 2
		points = rng.uniform(-half, half, size=(n_points, 3))
		faces = rng.integers(0, 6, size=n_points)
		points[np.arange(n_points), faces // 2] = np.where(faces % 2 == 0, -half, half)		# arange: create an array of indices from 0 to n_points-1. faces//2 gives the axis (0=x, 1=y, 2=z) and faces%2 gives the sign (0=negative, 1=positive). This line sets the corresponding coordinate to -half or half based on the face index
		return points

	if shape == "planes":
		# Three orthogonal planes: xy, xz, yz. Each point is on one of the planes.
		points = rng.uniform(0, side_length, size=(n_points, 3))
		axis = rng.integers(0, 3, size=n_points)
		points[np.arange(n_points), axis] = 0.0
		return points

	raise ValueError("shape must be 'sphere', 'plane', 'cube' or 'planes'")


def random_transform(max_angle_deg=20.0, max_translation=0.2, rng=None):
	"""Rotation and translation. The rotation is random around a random axis, the translation is random in [-max_translation, max_translation]^3.

	ICP is local, so the initial misalignment must be small. The rotation is limited to max_angle_deg and the translation to max_translation.
	"""
	rng = np.random.default_rng() if rng is None else rng					# Generate a random axis of rotation by sampling from a normal distribution and normalizing it to have unit length. This ensures that the rotation is around a random direction in 3D space.
	axis = rng.normal(size=3)
	axis /= np.linalg.norm(axis)
	angle = np.deg2rad(rng.uniform(0, max_angle_deg))						# degree to radian conversion for the rotation angle. The angle is sampled uniformly from 0 to max_angle_deg, ensuring that the rotation is limited to a small range.
	rotation = Rotation.from_rotvec(angle * axis).as_matrix()
	translation = rng.uniform(-max_translation, max_translation, size=3)
	return rotation, translation


def apply_transform(points, rotation, translation):
	"""y = R x + t for each point x in points. R is a 3x3 rotation matrix, t is a 3D translation vector."""
	return points @ rotation.T + translation


# ---------------------------------------------------------------- disturbance (phase 3)
def add_noise(points, sigma, rng):
	return points + rng.normal(scale=sigma, size=points.shape)				# Add Gaussian noise to each point in the cloud.


def subsample(points, fraction, rng):
	keep = rng.choice(len(points), size=int(fraction * len(points)), replace=False)
	return points[keep]


def add_outliers(points, fraction, rng):
	n = int(fraction * len(points))
	lo, hi = points.min(axis=0), points.max(axis=0)
	pad = 0.5 * (hi - lo)
	return np.vstack((points, rng.uniform(lo - pad, hi + pad, size=(n, 3))))

# ---------------------------------------------------------------- normals estimation (Fase 0)
def estimate_normals(points, k=20, viewpoint=None):
	"""Estimate unit normals for each point via local PCA on k nearest neighbors.

	Orientation: away from the centroid (closed synthetic shapes, the Bunny) or, if viewpoint is given,
	towards the sensor (LiDAR scans: the centroid of a street scene says nothing about inside and outside).
	"""
	tree = cKDTree(points)
	_, idx = tree.query(points, k=k)
	neighbors = points[idx]  # (N, k, 3)

	centered = neighbors - neighbors.mean(axis=1, keepdims=True)
	cov = np.einsum("nki,nkj->nij", centered, centered) / k

	_, eigvecs = np.linalg.eigh(cov)
	normals = eigvecs[:, :, 0]

	if viewpoint is not None:
		ref_vectors = np.asarray(viewpoint) - points                     # normals face the sensor
	else:
		ref_vectors = points - points.mean(axis=0)                       # normals face away from the centroid
	norms = np.linalg.norm(ref_vectors, axis=1, keepdims=True)
	ref_vectors = np.where(norms > 1e-6, ref_vectors, np.array([0.0, 0.0, 1.0]))

	flip = np.einsum("ni,ni->n", normals, ref_vectors) < 0
	normals[flip] *= -1.0
	return normals
def true_normals(shape, points):
	"""Exact unit normals of the synthetic shapes of create_cloud, oriented like estimate_normals (away from the inside).

	Only for synthetic data: real scans have no true normals. On the cube edges the normal of the closest face is used.
	"""
	if shape == "sphere":
		return points / np.linalg.norm(points, axis=1, keepdims=True)
	if shape == "plane":
		return np.tile([0.0, 0.0, 1.0], (len(points), 1))
	normals = np.zeros_like(points)
	rows = np.arange(len(points))
	if shape == "cube":
		axis = np.argmax(np.abs(points), axis=1)                          # the face the point lies on
		normals[rows, axis] = np.sign(points[rows, axis])
		return normals
	if shape == "planes":
		axis = np.argmin(np.abs(points), axis=1)                          # the coordinate that is 0
		normals[rows, axis] = 1.0
		return normals
	raise ValueError("true normals exist only for 'sphere', 'plane', 'cube' and 'planes'")


# Neighbors of the sphere fit (--fit-k). The curvature u4 comes from how the normals change across the
# neighborhood, so PCA normal errors become radius errors (unit sphere: radius 0.99 +- 0.09 with k=20,
# +- 0.046 with k=40, exact with true normals). A wider k does not improve the registration, though:
# on the cube it smooths the edges more (15 trials, RE 0.148 deg with k=20, 0.168 deg with k=40).
FIT_K = 20


def fit_algebraic_spheres(points, normals, k=FIT_K, beta=1.0):
	"""Fit an algebraic sphere s(x) = u0 + u1:3^T x + u4 ||x||^2 in local coords around each target point.

	Uses Direct APSS closed-form (Guennebaud et al., EG 2008, Eq. 6) + Pratt normalization.
	Returns U of shape (N, 5) where columns are [u0, ux, uy, uz, u4].
	"""
	tree = cKDTree(points)
	dists, idx = tree.query(points, k=k)
	neighbors = points[idx]        # (N, k, 3)
	n_neighbors = normals[idx]     # (N, k, 3)

	# Local coordinates centered at each target point q_j (avoids large coordinate numerical issues)
	p_loc = neighbors - points[:, None, :]  # (N, k, 3)

	# Smooth compactly supported weights phi(d / h) = (1 - (d/h)^2)^4
	h = dists[:, -1:] * 1.05 + 1e-12
	w = (1.0 - (dists / h) ** 2) ** 4
	w_tilde = w / np.sum(w, axis=1, keepdims=True)

	# Weighted sums (Eq. 6 of Direct APSS, EG 2008)
	p_mean = np.einsum("nk,nki->ni", w_tilde, p_loc)                    # sum(w_tilde * p_i)
	n_mean = np.einsum("nk,nki->ni", w_tilde, n_neighbors)              # sum(w_tilde * n_i)
	p_sq = np.einsum("nki,nki->nk", p_loc, p_loc)                       # ||p_i||^2
	p_dot_n = np.einsum("nki,nki->nk", p_loc, n_neighbors)              # p_i^T n_i

	num = np.sum(w * p_dot_n, axis=1) - np.einsum("ni,ni->n", p_mean, np.sum(w[:, :, None] * n_neighbors, axis=1))
	den = np.sum(w * p_sq, axis=1) - np.einsum("ni,ni->n", p_mean, np.sum(w[:, :, None] * p_loc, axis=1))

	u4 = np.where(np.abs(den) > 1e-12, beta * 0.5 * (num / den), 0.0)
	u13 = n_mean - 2.0 * u4[:, None] * p_mean
	u0 = -np.einsum("ni,ni->n", u13, p_mean) - u4 * np.sum(w_tilde * p_sq, axis=1)

	# Pratt normalization: ||u1:3||^2 - 4 * u0 * u4 = 1
	pratt_sq = np.einsum("ni,ni->n", u13, u13) - 4.0 * u0 * u4
	valid = pratt_sq > 1e-12

	# Fallback to plane (u4 = 0) if Pratt radicand is non-positive
	u4 = np.where(valid, u4, 0.0)
	u13 = np.where(valid[:, None], u13, n_mean)
	u0 = np.where(valid, u0, -np.einsum("ni,ni->n", u13, p_mean))
	norm_factor = np.sqrt(np.where(valid, pratt_sq, np.einsum("ni,ni->n", u13, u13) + 1e-12))

	U = np.column_stack((u0, u13, u4)) / norm_factor[:, None]
	return U


def fit_algebraic_spheres_rimls(points, normals, k=FIT_K, beta=1.0, n_iters=3, sigma_r=0.5, sigma_n=0.75):
	"""Robust algebraic sphere fit combining Direct APSS (EG 2008, Eq. 6) with RIMLS IRLS weights (EG 2009, Eq. 7-9).

	Reweights neighbors at each iteration using Welsch weights on:
	  - residual distance r_i = s(p_i) scaled by (sigma_r * h)
	  - normal mismatch ||grad s(p_i) - n_i|| scaled by sigma_n
	sigma_n controls edge sharpness (typical range 0.5 - 1.5; smaller = sharper edges).
	"""
	tree = cKDTree(points)
	dists, idx = tree.query(points, k=k)
	neighbors = points[idx]        # (N, k, 3)
	n_neighbors = normals[idx]     # (N, k, 3)

	p_loc = neighbors - points[:, None, :]  # (N, k, 3)
	p_sq = np.einsum("nki,nki->nk", p_loc, p_loc)
	p_dot_n = np.einsum("nki,nki->nk", p_loc, n_neighbors)

	# Spatial compactly supported weights phi(d / h) = (1 - (d/h)^2)^4
	h = dists[:, -1:] * 1.05 + 1e-12
	w_spatial = (1.0 - (dists / h) ** 2) ** 4

	w_robust = np.ones_like(w_spatial)
	for it in range(n_iters + 1):
		w = w_spatial * w_robust
		w_sum = np.sum(w, axis=1, keepdims=True) + 1e-12
		w_tilde = w / w_sum

		p_mean = np.einsum("nk,nki->ni", w_tilde, p_loc)
		n_mean = np.einsum("nk,nki->ni", w_tilde, n_neighbors)

		num = np.sum(w * p_dot_n, axis=1) - np.einsum("ni,ni->n", p_mean, np.sum(w[:, :, None] * n_neighbors, axis=1))
		den = np.sum(w * p_sq, axis=1) - np.einsum("ni,ni->n", p_mean, np.sum(w[:, :, None] * p_loc, axis=1))

		u4 = np.where(np.abs(den) > 1e-12, beta * 0.5 * (num / den), 0.0)
		u13 = n_mean - 2.0 * u4[:, None] * p_mean
		u0 = -np.einsum("ni,ni->n", u13, p_mean) - u4 * np.sum(w_tilde * p_sq, axis=1)

		# Pratt normalization with planar fallback
		pratt_sq = np.einsum("ni,ni->n", u13, u13) - 4.0 * u0 * u4
		valid = pratt_sq > 1e-12
		u4 = np.where(valid, u4, 0.0)
		u13 = np.where(valid[:, None], u13, n_mean)
		u0 = np.where(valid, u0, -np.einsum("ni,ni->n", u13, p_mean))
		norm_factor = np.sqrt(np.where(valid, pratt_sq, np.einsum("ni,ni->n", u13, u13) + 1e-12))

		u0_n = u0 / norm_factor
		u13_n = u13 / norm_factor[:, None]
		u4_n = u4 / norm_factor

		if it == n_iters:
			break

		# Residual r_i = s(p_i) and gradient grad_s(p_i) = u1:3 + 2 u4 p_i on each neighbor
		s_val = u0_n[:, None] + np.einsum("ni,nki->nk", u13_n, p_loc) + u4_n[:, None] * p_sq
		grad_s = u13_n[:, None, :] + 2.0 * u4_n[:, None, None] * p_loc
		dn_sq = np.sum((grad_s - n_neighbors) ** 2, axis=2)

		w_r = np.exp(-((s_val / (sigma_r * h)) ** 2))
		w_n = np.exp(-(dn_sq / (sigma_n ** 2)))
		w_robust = w_r * w_n

	return np.column_stack((u0_n, u13_n, u4_n))


# ---------------------------------------------------------------- ICP
# Largest rotation of one Gauss-Newton step, in degrees (--max-step, 0 turns it off). The step is only valid where
# the linearization holds: on the Bunny at 90 deg an unlimited first step rotated the cloud by 126 deg and every
# later step made it worse (TE 0.16 -> 0.57 -> 6 -> 266 m). Same limit for point2plane and spherical, so the
# comparison stays fair; point2point is a closed-form SVD and is not limited.
MAX_STEP_DEG = 10.0


def limit_step(delta_xi, max_trans=None):
	"""Scale the whole step so that its rotation is at most MAX_STEP_DEG and its translation at most max_trans:
	the direction of the Gauss-Newton step is kept, only its length shrinks (by the stricter of the two limits).

	max_trans comes from icp: half of max_dist. A step longer than the association radius changes every
	association at the next round, so the linearization no longer holds. It matters where one translation is
	barely constrained (a small, nearly flat patch such as the Bunny ears): H has a tiny eigenvalue there and
	the step can be huge with almost no rotation, which the rotation cap alone does not stop."""
	scale = 1.0
	angle = np.linalg.norm(delta_xi[3:])
	max_angle = np.deg2rad(MAX_STEP_DEG)
	if MAX_STEP_DEG > 0 and angle > max_angle:
		scale = max_angle / angle
	shift = np.linalg.norm(delta_xi[:3])
	if max_trans is not None and shift > max_trans:
		scale = min(scale, max_trans / shift)
	return delta_xi * scale


def nearest_neighbors(tree, Q, P):
	"""For each point in P, find the nearest neighbor in Q. Return the matched points, distances and indices."""
	distances, indices = tree.query(P)
	return Q[indices], distances, indices



def align_point_to_point(p, q, q_normals=None, max_trans=None):
	"""Align p to q by minimizing sum ||R p_i + t - q_i||^2. q_normals is unused (point-to-point needs no normals)."""
	del q_normals, max_trans                                         # closed form: no step to limit
	p_mean, q_mean = p.mean(axis=0), q.mean(axis=0)
	H = (p - p_mean).T @ (q - q_mean)								# @ matrix multiplication line for column vectors. Using @ for sum of values. H is matrix of covariance between p and q
	U, _, Vt = np.linalg.svd(H)										# svd: write H like a product of 3 matrices. U and Vt are orthogonal matrices, _ (=S we not need) is singular values
	D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])  	# diag(a,b,c): creates a diagonal matrix with a,b,c on the diagonal. D is used to correct for reflection in case of negative determinant
	R = Vt.T @ D @ U.T												# R is the rotation matrix. T is the transpose of Vt and U for correct rotation
	t = q_mean - R @ p_mean
	return R, t

def align_point_to_plane(p, q, q_normals, max_trans=None):
	"""Align p to q by minimizing sum (n_i^T (R p_i + t - q_i))^2 via one Gauss-Newton step on SE(3)."""
	if q_normals is None:
		raise ValueError("point2plane requires target normals (Q_normals).")

	r = np.einsum("ni,ni->n", q_normals, p - q)
	J_rot = np.cross(p, q_normals)
	J = np.hstack((q_normals, J_rot))

	# Least squares on J delta = -r instead of solve(J^T J, -J^T r): on a plane (in-plane motion) or a sphere
	# (rotation about the center) some directions do not change the residual, J^T J is singular and solve crashes.
	# lstsq returns the smallest delta, so the unobservable directions are left untouched.
	delta_xi = limit_step(np.linalg.lstsq(J, -r, rcond=1e-6)[0], max_trans)

	R = Rotation.from_rotvec(delta_xi[3:]).as_matrix()
	t = delta_xi[:3]
	return R, t
def spherical_distance_and_grad(x_local, U):
	"""Signed distance d(x) and gradient grad_d(x) to algebraic spheres U=(u0, ux, uy, uz, u4).

	Stable in the planar limit u4 -> 0 (Spatial AI Project doc, p. 13).
	"""
	u0 = U[:, 0]
	u13 = U[:, 1:4]
	u4 = U[:, 4]

	x_sq = np.einsum("ni,ni->n", x_local, x_local)
	s = u0 + np.einsum("ni,ni->n", u13, x_local) + u4 * x_sq

	# Guard against points near the sphere center where 1 + 4 * u4 * s <= 0
	disc = np.maximum(1.0 + 4.0 * u4 * s, 1e-12)
	sqrt_disc = np.sqrt(disc)

	d = (2.0 * s) / (1.0 + sqrt_disc)
	grad_d = (u13 + 2.0 * u4[:, None] * x_local) / sqrt_disc[:, None]
	return d, grad_d


def align_spherical(p, q, q_spheres, max_trans=None):
	"""Align p to q by minimizing sum d_j(R p_i + t)^2 via one Gauss-Newton step on SE(3)."""
	if q_spheres is None:
		raise ValueError("spherical requires target algebraic spheres (Q_spheres).")

	x_local = p - q
	r, grad_d = spherical_distance_and_grad(x_local, q_spheres)

	J_rot = np.cross(p, grad_d)
	J = np.hstack((grad_d, J_rot))

	delta_xi = limit_step(np.linalg.lstsq(J, -r, rcond=1e-6)[0], max_trans)
	R = Rotation.from_rotvec(delta_xi[3:]).as_matrix()
	t = delta_xi[:3]
	return R, t


def rotate_spheres(U, R):
	"""Spheres of a cloud after the cloud is rotated by R (and moved by any t): in local coordinates around each
	point only the linear part u1:3 turns, u0 and u4 (the distance and the curvature) do not change."""
	U = U.copy()
	U[:, 1:4] = U[:, 1:4] @ R.T
	return U


def quadric_to_quadric_system(p, q, q_spheres, q_rev, p_rev, p_spheres_rev):
	"""Residuals and Jacobian (rows of [d rho, d theta]) of the symmetric quadric-to-quadric error:

	forward: d_Qj(R p_i + t)  each source point against the sphere of its nearest target point (as spherical);
	reverse: d_Pi(q_j)        each target point against the sphere of its nearest source point, a sphere that moves
	                          with the source. Moving the sphere by (dR, dt) is the same as moving q by the inverse:
	                          d(dR^T (q - dt) - p) ~ d(q - p - dt - dtheta x q), so J = -[grad_d, q x grad_d].
	Each half is divided by sqrt(its size): the two halves weigh the same even when one cloud is much denser."""
	r_f, g_f = spherical_distance_and_grad(p - q, q_spheres)
	J_f = np.hstack((g_f, np.cross(p, g_f)))
	r_r, g_r = spherical_distance_and_grad(q_rev - p_rev, p_spheres_rev)
	J_r = -np.hstack((g_r, np.cross(q_rev, g_r)))
	w_f, w_r = 1.0 / np.sqrt(len(r_f)), 1.0 / np.sqrt(len(r_r))
	return np.concatenate((w_f * r_f, w_r * r_r)), np.vstack((w_f * J_f, w_r * J_r))


def align_quadric_to_quadric(p, q, q_spheres, max_trans=None, reverse=None):
	"""Spheres on both clouds; one Gauss-Newton step on the symmetric error of quadric_to_quadric_system.
	reverse = (q_rev, p_rev, p_spheres_rev): the reverse associations, built by icp (target -> nearest source)."""
	if q_spheres is None or reverse is None:
		raise ValueError("quadric2quadric requires the spheres of both clouds.")
	r, J = quadric_to_quadric_system(p, q, q_spheres, *reverse)
	delta_xi = limit_step(np.linalg.lstsq(J, -r, rcond=1e-6)[0], max_trans)
	R = Rotation.from_rotvec(delta_xi[3:]).as_matrix()
	t = delta_xi[:3]
	return R, t


# Maps the --method string to an alignment function. Every function has signature (p, q, q_normals, max_trans) -> (R, t);
# quadric2quadric also takes reverse=, the reverse associations that icp builds for it.
ALIGNMENT_FUNCTIONS = {
	"point2point": align_point_to_point,
	"point2plane": align_point_to_plane,
	"spherical": align_spherical,
	"spherical_rimls": align_spherical,
	"quadric2quadric": align_quadric_to_quadric,
}



MAX_ITER = 50


def icp(P, Q, method, Q_normals=None, max_iter=MAX_ITER, tol=1e-6, max_dist=None, P_spheres=None):
	"""Register P to Q with the selected alignment method. Returns R, t (Q ≈ R P + t), errors, iterations.

	errors[k] is the RMSE of the nearest-neighbor distances before correction k; the last entry is the RMSE
	after the final correction, so errors[-1] is the error of the returned pose.
	max_dist: associations longer than this are discarded (step 6 of our algorithm). Needed when the two clouds
	overlap only in part, as two LiDAR scans: a point with no counterpart would pull the pose. None keeps all;
	with max_dist the RMSE is computed on the kept associations only.
	P_spheres (quadric2quadric only): spheres of P in the frame P is given in; None fits them here (PCA normals,
	oriented away from the centroid). They are fitted once and then only turned with the pose (rotate_spheres).
	"""
	align = ALIGNMENT_FUNCTIONS[method]
	symmetric = method == "quadric2quadric"
	if symmetric and P_spheres is None:
		P_spheres = fit_algebraic_spheres(P, estimate_normals(P, k=20))
	max_trans = None if max_dist is None else 0.5 * max_dist          # translation cap of one step (limit_step)
	tree = cKDTree(Q)
	R_tot, t_tot = np.eye(3), np.zeros(3)
	current = P.copy()
	errors = []

	iterations = 0
	for iterations in range(1, max_iter + 1):
		q, distances, indices = nearest_neighbors(tree, Q, current)        # 1. associate
		keep = np.ones(len(current), bool) if max_dist is None else distances < max_dist
		if keep.sum() < 6:                                                 # 6 unknowns: not enough associations
			raise RuntimeError(f"only {keep.sum()} associations within max_dist={max_dist}")
		errors.append(np.sqrt(np.mean(distances[keep] ** 2)))
		if len(errors) > 1 and abs(errors[-2] - errors[-1]) < tol:
			iterations -= 1                                                # no correction applied in this round
			break                                                          # 4. stop
		q_normals = None if Q_normals is None else Q_normals[indices[keep]]
		if symmetric:                                                      # 1b. associate target -> source too
			dist_r, idx_r = cKDTree(current).query(Q)
			keep_r = np.ones(len(Q), bool) if max_dist is None else dist_r < max_dist
			if keep_r.sum() < 6:
				raise RuntimeError(f"only {keep_r.sum()} reverse associations within max_dist={max_dist}")
			reverse = (Q[keep_r], current[idx_r[keep_r]], rotate_spheres(P_spheres[idx_r[keep_r]], R_tot))
			R, t = align(current[keep], q[keep], q_normals, max_trans, reverse=reverse)
		else:
			R, t = align(current[keep], q[keep], q_normals, max_trans)     # 2. correct
		current = apply_transform(current, R, t)                           # 3. move
		R_tot, t_tot = R @ R_tot, R @ t_tot + t
	else:
		distances, _ = tree.query(current)                                 # error of the last pose
		keep = np.ones(len(current), bool) if max_dist is None else distances < max_dist
		errors.append(np.sqrt(np.mean(distances[keep] ** 2)))
	return R_tot, t_tot, errors, iterations



# ---------------------------------------------------------------- metrics
def rotation_error_deg(R_est, R_true):
	cos = (np.trace(R_est.T @ R_true) - 1) / 2
	return np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))


def translation_error(t_est, t_true):
	return np.linalg.norm(t_est - t_true)


# ---------------------------------------------------------------- the 3 test cases
def run_case(name, P, Q, R_true, t_true, method, Q_normals=None, P_center=None, max_dist=None, P_spheres=None):
	"""P_center (sphere only): center of the sphere P is sampled from. A rotation about the center is unobservable
	and moves t too, so on the sphere only the center error ||R c_P + t|| (true center: origin) is meaningful.
	P_spheres: spheres of the source (quadric2quadric only)."""
	R, t, errors, iters = icp(P, Q, method, Q_normals=Q_normals, max_dist=max_dist, P_spheres=P_spheres)
	note = "  (not converged)" if iters == MAX_ITER else ""
	if P_center is not None:
		note = f"  center err {np.linalg.norm(R @ P_center + t):.2e}" + note
	print(f"  {name:<32} RE {rotation_error_deg(R, R_true):8.4f}°  TE {translation_error(t, t_true):.2e}"
	      f"  RMSE {errors[-1]:.2e}  iter {iters}{note}")



# ---------------------------------------------------------------- Fase 1 check
def check_sphere_fit(Q, Q_normals, shape, k=FIT_K):
	U = fit_algebraic_spheres(Q, Q_normals, k=k, beta=1.0)
	u4 = U[:, 4]
	pratt_norm = np.sum(U[:, 1:4] ** 2, axis=1) - 4.0 * U[:, 0] * u4
	print(f"  [Fase 1] Pratt check max err: {np.max(np.abs(pratt_norm - 1.0)):.2e}")
	if shape == "sphere":
		radii = 1.0 / (2.0 * np.abs(u4))
		print(f"  [Fase 1] Estimated radius (expected 1.0): mean = {np.mean(radii):.4f}, std = {np.std(radii):.4f}")
	elif shape == "plane":
		print(f"  [Fase 1] Curvature u4 (expected ~0.0): mean = {np.mean(u4):.2e}, max = {np.max(np.abs(u4)):.2e}")
# ---------------------------------------------------------------- Fase 2 check
def check_spherical_jacobian(p, q, U, eps=1e-7):
	"""Verify analytical Jacobian J = grad_d^T [I, -[p]_x] against central finite differences."""
	r0, grad_d = spherical_distance_and_grad(p - q, U)
	J_ana = np.hstack((grad_d, np.cross(p, grad_d)))

	J_num = np.zeros_like(J_ana)
	for col in range(6):
		d_xi = np.zeros(6)
		d_xi[col] = eps
		R_plus = Rotation.from_rotvec(d_xi[3:]).as_matrix()
		p_plus = apply_transform(p, R_plus, d_xi[:3])
		r_plus, _ = spherical_distance_and_grad(p_plus - q, U)

		R_minus = Rotation.from_rotvec(-d_xi[3:]).as_matrix()
		p_minus = apply_transform(p, R_minus, -d_xi[:3])
		r_minus, _ = spherical_distance_and_grad(p_minus - q, U)

		J_num[:, col] = (r_plus - r_minus) / (2.0 * eps)

	max_err = np.max(np.abs(J_ana - J_num))
	print(f"  [Fase 2] Jacobian finite-diff max err: {max_err:.2e}")


def check_q2q_jacobian(p, q, q_spheres, p_spheres, eps=1e-7):
	"""The Jacobian of quadric_to_quadric_system against central finite differences, moving the source
	points AND their spheres by the same small (dR, dt). Here p_i pairs with q_i in both directions."""
	_, J_ana = quadric_to_quadric_system(p, q, q_spheres, q, p, p_spheres)
	J_num = np.zeros_like(J_ana)
	for col in range(6):
		res = []
		for sign in (1.0, -1.0):
			d_xi = np.zeros(6)
			d_xi[col] = sign * eps
			dR = Rotation.from_rotvec(d_xi[3:]).as_matrix()
			p_moved = apply_transform(p, dR, d_xi[:3])
			res.append(quadric_to_quadric_system(p_moved, q, q_spheres, q, p_moved, rotate_spheres(p_spheres, dR))[0])
		J_num[:, col] = (res[0] - res[1]) / (2.0 * eps)
	print(f"  [q2q] quadric2quadric Jacobian finite-diff max err: {np.max(np.abs(J_ana - J_num)):.2e}")

def main():
	global MAX_STEP_DEG
	parser = argparse.ArgumentParser()
	parser.add_argument("--method", choices=ALIGNMENT_FUNCTIONS, default="point2point")
	parser.add_argument("--shape", choices=["sphere", "plane", "cube", "planes"], default="cube")
	parser.add_argument("--n", type=int, default=2000)
	parser.add_argument("--fit-k", type=int, default=FIT_K, help="neighbors for the algebraic sphere fit")
	parser.add_argument("--true-normals", action="store_true",
	                    help="use the exact normals of the synthetic shape instead of PCA, "
	                         "to separate the error of the method from the error of the normals")
	parser.add_argument("--max-dist", type=float, default=0.3,
	                    help="discard associations longer than this (shapes 1 wide, initial shift up to 0.2: 0.1 also drops inliers); "
	                         "0 keeps them all")
	parser.add_argument("--max-step", type=float, default=MAX_STEP_DEG,
	                    help="largest rotation of one Gauss-Newton step in degrees; 0 turns the limit off")
	parser.add_argument("--seed", type=int, default=None,
	                    help="Seed for reproducible data; omit it to randomize each run")
	args = parser.parse_args()
	MAX_STEP_DEG = args.max_step
	max_dist = args.max_dist or None

	# Without --seed draw one and print it, so a run that goes wrong can be repeated with --seed <value>.
	seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(2**31))
	rng = np.random.default_rng(seed)
	Q = create_cloud(args.shape, args.n, rng=rng)
	Q_normals = true_normals(args.shape, Q) if args.true_normals else estimate_normals(Q, k=20)
	print(f"{args.shape}, {args.method}, seed {seed}, normals {'true' if args.true_normals else 'PCA'}, fit k {args.fit_k}, "
	      f"max_dist {max_dist}, max step {MAX_STEP_DEG} deg")
	check_sphere_fit(Q, Q_normals, args.shape, k=args.fit_k)
	if args.method == "spherical_rimls":
		Q_spheres = fit_algebraic_spheres_rimls(Q, Q_normals, k=args.fit_k, beta=1.0)
		check_spherical_jacobian(Q + 0.02, Q, Q_spheres)
		target_data = Q_spheres
	elif args.method in ("spherical", "quadric2quadric"):
		Q_spheres = fit_algebraic_spheres(Q, Q_normals, k=args.fit_k, beta=1.0)
		check_spherical_jacobian(Q + 0.02, Q, Q_spheres)
		target_data = Q_spheres
	elif args.method == "point2plane":
		target_data = Q_normals
	else:
		target_data = None

	def source_spheres(P, R0=np.eye(3), t0=np.zeros(3)):
		"""quadric2quadric: spheres of the source P = R0^T (X - t0), with the same kind of normals as the target.
		True normals come from the canonical points X = R0 P + t0 and are turned like P."""
		if args.method != "quadric2quadric":
			return None
		if args.true_normals:
			normals = true_normals(args.shape, P @ R0.T + t0) @ R0
		else:
			normals = estimate_normals(P, k=20)
		return fit_algebraic_spheres(P, normals, k=args.fit_k, beta=1.0)

	if args.method == "quadric2quadric":
		check_q2q_jacobian(Q + 0.02, Q, Q_spheres, Q_spheres)

	if args.shape in ("sphere", "plane"):
		print("  note: symmetric shape, RE and TE include motions that leave the surface unchanged "
		      "(rotation about the center of the sphere, sliding and turning in the plane)")

	# 1. ground truth -> ground truth: the result should be R = I, t = 0
	sphere = args.shape == "sphere"
	run_case("1. Q su Q", Q.copy(), Q, np.eye(3), np.zeros(3), args.method, target_data,
	         P_center=np.zeros(3) if sphere else None, max_dist=max_dist, P_spheres=source_spheres(Q))

	# 2. known transformation without noise: P = R0^T (Q - t0), so the result should be (R0, t0)
	R0, t0 = random_transform(rng=rng)
	P = (Q - t0) @ R0          # row by row: R0^T (q - t0)
	c_P = -R0.T @ t0 if sphere else None   # where the center of the sphere (origin) goes in the frame of P
	run_case("2. known transformation", P, Q, R0, t0, args.method, target_data, P_center=c_P, max_dist=max_dist,
	         P_spheres=source_spheres(P, R0, t0))

	# 3. noise, subsampling, outliers (on P: Q remains the reference).
	# P is a NEW sample of the same shape, not a copy of Q: no exact point correspondences exist,
	# as with two real scans (and as the README asks for the Bunny). A copy would favour point-to-point.
	P_new = (create_cloud(args.shape, args.n, rng=rng) - t0) @ R0
	P_noisy = add_noise(P_new, sigma=0.01, rng=rng)
	P_sub = subsample(P_noisy, 0.3, rng)
	P_out = add_outliers(subsample(P_noisy, 0.3, rng), 0.1, rng)
	for name, P_case in (("3a. new sample + noise 0.01", P_noisy), ("3b. + keep 30% of the points", P_sub),
	                     ("3c. + outliers 10%", P_out)):
		run_case(name, P_case, Q, R0, t0, args.method, target_data, P_center=c_P, max_dist=max_dist,
		         P_spheres=source_spheres(P_case, R0, t0))

if __name__ == "__main__":
	main()