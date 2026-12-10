"""Task 1: point-to-point ICP da zero (vicino più vicino + SVD in forma chiusa)."""
import argparse

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------- synthetic clouds
def create_cloud(shape, n_points, radius=1.0, side_length=1.0, rng=None):
	"""Cloud (N,3) of random points on a sphere, plane, cube or 3 planes. The cloud is centered at the origin."""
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
def estimate_normals(points, k=20):
	"""Estimate unit normals for each point via local PCA on k nearest neighbors."""
	tree = cKDTree(points)
	_, idx = tree.query(points, k=k)
	neighbors = points[idx]  # (N, k, 3)

	centered = neighbors - neighbors.mean(axis=1, keepdims=True)
	cov = np.einsum("nki,nkj->nij", centered, centered) / k

	_, eigvecs = np.linalg.eigh(cov)
	normals = eigvecs[:, :, 0]

	centroid = points.mean(axis=0)
	ref_vectors = points - centroid
	norms = np.linalg.norm(ref_vectors, axis=1, keepdims=True)
	ref_vectors = np.where(norms > 1e-6, ref_vectors, np.array([0.0, 0.0, 1.0]))

	flip = np.einsum("ni,ni->n", normals, ref_vectors) < 0
	normals[flip] *= -1.0
	return normals
# ---------------------------------------------------------------- ICP
def nearest_neighbors(tree, Q, P):
	"""For each point in P, find the nearest neighbor in Q. Return the matched points, distances and indices."""
	distances, indices = tree.query(P)
	return Q[indices], distances, indices



def align_point_to_point(p, q, q_normals=None):
	"""Align p to q by minimizing sum ||R p_i + t - q_i||^2. q_normals is unused (point-to-point needs no normals)."""
	p_mean, q_mean = p.mean(axis=0), q.mean(axis=0)
	H = (p - p_mean).T @ (q - q_mean)								# @ matrix multiplication line for column vectors. Using @ for sum of values. H is matrix of covariance between p and q
	U, _, Vt = np.linalg.svd(H)										# svd: write H like a product of 3 matrices. U and Vt are orthogonal matrices, _ (=S we not need) is singular values
	D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])  	# diag(a,b,c): creates a diagonal matrix with a,b,c on the diagonal. D is used to correct for reflection in case of negative determinant
	R = Vt.T @ D @ U.T												# R is the rotation matrix. T is the transpose of Vt and U for correct rotation
	t = q_mean - R @ p_mean
	return R, t

def align_point_to_plane(p, q, q_normals):
	"""Align p to q by minimizing sum (n_i^T (R p_i + t - q_i))^2 via one Gauss-Newton step on SE(3)."""
	if q_normals is None:
		raise ValueError("point2plane requires target normals (Q_normals).")

	r = np.einsum("ni,ni->n", q_normals, p - q)
	J_rot = np.cross(p, q_normals)
	J = np.hstack((q_normals, J_rot))

	H = J.T @ J
	b = J.T @ r
	delta_xi = np.linalg.solve(H, -b)

	R = Rotation.from_rotvec(delta_xi[3:]).as_matrix()
	t = delta_xi[:3]
	return R, t

# Maps the --method string to an alignment function. Every function has signature (p, q, q_normals) -> (R, t).
ERROR_FUNCTIONS = {
	"point2point": align_point_to_point,
	"point2plane": align_point_to_plane,
	
}



def icp(P, Q, align, Q_normals=None, max_iter=50, tol=1e-8):
	"""Register P to Q with the given alignment function. Returns R, t (Q ≈ R P + t), errors per iteration, iterations."""
	tree = cKDTree(Q)
	R_tot, t_tot = np.eye(3), np.zeros(3)
	current = P.copy()
	errors = []

	for _ in range(max_iter):
		q, distances, indices = nearest_neighbors(tree, Q, current)        # 1. associate
		q_normals = None if Q_normals is None else Q_normals[indices]
		R, t = align(current, q, q_normals)                                # 2. correct
		current = apply_transform(current, R, t)                           # 3. move
		R_tot, t_tot = R @ R_tot, R @ t_tot + t
		errors.append(np.sqrt(np.mean(distances ** 2)))
		if len(errors) > 1 and abs(errors[-2] - errors[-1]) < tol:
			break                                                          # 4. stop
	return R_tot, t_tot, errors, len(errors)



# ---------------------------------------------------------------- metrics
def rotation_error_deg(R_est, R_true):
	cos = (np.trace(R_est.T @ R_true) - 1) / 2
	return np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))


def translation_error(t_est, t_true):
	return np.linalg.norm(t_est - t_true)


# ---------------------------------------------------------------- the 3 test cases
def run_case(name, P, Q, R_true, t_true, align, Q_normals=None):
	R, t, errors, iters = icp(P, Q, align, Q_normals=Q_normals)
	print(f"  {name:<32} RE {rotation_error_deg(R, R_true):8.4f}°  TE {translation_error(t, t_true):.2e}"
	      f"  RMSE {errors[-1]:.2e}  iter {iters}")




def main():
	...  # parser invariato
	align = ERROR_FUNCTIONS[args.method]      # the only place where the method is chosen
	...
	run_case("1. Q su Q", Q.copy(), Q, np.eye(3), np.zeros(3), align)
	# e così negli altri run_case: align al posto di args.method

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--method", choices=ERROR_FUNCTIONS, default="point2point")
	parser.add_argument("--shape", choices=["sphere", "plane", "cube", "planes"], default="cube")
	parser.add_argument("--n", type=int, default=2000)
	parser.add_argument("--seed", type=int, default=0)
	args = parser.parse_args()


	align = ERROR_FUNCTIONS[args.method]      # we only place where the method is chosen. ERROR_FUNCTIONS is a dictionary that maps method names to their corresponding alignment functions
	rng = np.random.default_rng(args.seed)
	Q = create_cloud(args.shape, args.n, rng=rng)
	Q_normals = estimate_normals(Q, k=20) if args.method == "point2plane" else None
	print(f"{args.shape}, {args.method}")

	# 1. ground truth -> ground truth: the result should be R = I, t = 0
	run_case("1. Q su Q", Q.copy(), Q, np.eye(3), np.zeros(3), align, Q_normals)

	# 2. known transformation without noise: P = R0^T (Q - t0), so the result should be (R0, t0)
	R0, t0 = random_transform(rng=rng)
	P = (Q - t0) @ R0          # row by row: R0^T (q - t0)
	run_case("2. known transformation", P, Q, R0, t0, align, Q_normals)

	# 3. noise, subsampling, outliers (on P: Q remains the reference)
	P_noisy = add_noise(P, sigma=0.01, rng=rng)
	run_case("3a. noise 0.01", P_noisy, Q, R0, t0, align, Q_normals)
	run_case("3b. + subsampling 30%", subsample(P_noisy, 0.3, rng), Q, R0, t0, align, Q_normals)
	run_case("3c. + outliers 10%", add_outliers(subsample(P_noisy, 0.3, rng), 0.1, rng), Q, R0, t0, align, Q_normals)


if __name__ == "__main__":
	main()