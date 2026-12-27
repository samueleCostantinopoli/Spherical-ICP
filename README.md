# Spherical ICP

Project 8 of the Spatial AI course, Sapienza University of Rome.

ICP registration of two 3D point clouds where the residual is the distance of a source point from an **algebraic
sphere** fitted to the target around its nearest neighbor (as in APSS), instead of the distance from a point or from a
plane. The sphere follows the curvature of the surface and becomes a plane, with no special case, where the surface is
flat. Everything is written from scratch in Python; SciPy gives the kd-tree, Open3D reads and downsamples the clouds.

| method | residual |
|---|---|
| `point2point` | distance from the nearest target point (closed-form SVD) |
| `point2plane` | distance from the tangent plane, normals from PCA |
| `spherical` | distance from the algebraic sphere of the nearest target point (point-to-quadric) |
| `quadric2quadric` | spheres on both clouds, symmetric error |

The last three take Gauss-Newton steps on SE(3).

## Results

### Success against the initial perturbation
![Success rate on the Bunny](figures/success_bunny.png)

Bunny: two clouds sampled independently from the mesh, with noise, so no exact correspondences exist; 10 pairs of
clouds. Success means RE < 1 deg and TE < 1% of the size of the registered part, with TE measured at the center of the
part. The bands are 95% intervals. The start is also shifted, by an amount that grows with the angle, up to 3 cm at
90 deg. The last panel measures the same poses at the origin of the frame, about 17 cm from
the ears, where TE mostly repeats the rotation error: this is why we do not use it.

Success with large perturbations (60, 75 and 90 deg together, 90 trials per method):

| part | point2point | point2plane | spherical | quadric2quadric |
|---|---|---|---|---|
| whole Bunny | 30% | 69% | 69% | **79%** |
| flank | 0% | 51% | 74% | **79%** |
| ears | 10% | 79% | 77% | **88%** |

Up to 45 deg the last three methods succeed in 97-100% of the trials on every part.

Errors on the Bunny, mean / median over all the trials, failures included:

| part, perturbation | | point2point | point2plane | spherical | quadric2quadric |
|---|---|---|---|---|---|
| whole, 5-45 deg | RE (deg) | 0.037 / 0.020 | 0.014 / 0.012 | 0.015 / 0.013 | **0.013 / 0.011** |
| | TE (mm) | 0.299 / 0.255 | 0.059 / 0.060 | 0.021 / 0.021 | **0.019 / 0.019** |
| flank, 5-45 deg | RE (deg) | 4.130 / 4.157 | **0.134 / 0.139** | 0.184 / 0.169 | 0.162 / 0.159 |
| | TE (mm) | 1.166 / 1.123 | 0.073 / 0.087 | 0.050 / 0.045 | **0.045 / 0.042** |
| ears, 5-45 deg | RE (deg) | 1.872 / 1.532 | **0.272 / 0.188** | 0.356 / 0.227 | 0.299 / 0.212 |
| | TE (mm) | 1.195 / 1.059 | 0.119 / 0.115 | 0.155 / 0.143 | **0.068 / 0.054** |
| whole, 60-90 deg | RE (deg) | 39.1 / 7.207 | 37.7 / 0.014 | 38.5 / 0.019 | 35.1 / 0.013 |
| | TE (mm) | 6.411 / 1.807 | 5.668 / 0.068 | 5.463 / 0.025 | 0.975 / 0.024 |

With large perturbations the mean is dominated by the failures, which end tens of degrees away, while the median shows
the trials that converge.

Cost on the whole Bunny (about 25 000 points per cloud, 10 deg, `benchmark.py`):

| | point2point | point2plane | spherical | quadric2quadric |
|---|---|---|---|---|
| iterations (median) | 20 | 7 | 5 | 6 |
| ICP (ms) | 559 | 223 | 196 | 556 |
| normals and spheres (ms) | 0 | 151 | 300 | 772 |

![Success rate on the synthetic shapes](figures/success_synthetic.png)

Shapes of side 1 (the sphere has radius 1), noise 0.01, 30 trials per point. The shift grows with the angle, up to
0.2 at 90 deg. On the cube, many failures beyond 45 deg
are poses turned by 90 deg, equivalent by symmetry. The sphere and the plane do not constrain the whole pose, so only
what can be observed counts: the position of the center for the sphere, the tilt and the offset along the normal for
the plane. There every method succeeds almost always, even from 90 deg.

### Edges against faces
![Error of the local model near the edges](figures/edges_model.png)

Error of the plane and of the sphere on exact points of the cube. Without noise the sphere is worse near an edge,
because it rounds it. With noise the two are close at the edge, while on the faces the sphere halves the error: the fit
averages the noise of the neighbors, while the plane passes through a single noisy point.

### Noise, outliers and subsampling
![Median error against noise, outliers and subsampling](figures/noise_outliers_density.png)

- **Outliers:** with 40% of outliers `quadric2quadric` has about half the error of `point2plane` and `spherical` on the
  cube, on the 3 planes and on the sphere. On the 3 planes it still succeeds in 97% of the trials, against 23-27%.
- **Noise:** with strong noise (0.04) this advantage disappears.
- **Subsampling:** with 30% of the source points or more, the three methods with normals always succeed. Below that
  `quadric2quadric` is the first to degrade (with 5% of the points, 100 in all, 20% of successes on the cube against 83%
  of `point2plane` and 97% of `spherical`), because it also needs spheres on the source, and those of a sparse cloud
  are poor.
- **Plane:** `spherical` and `point2plane` give the same errors, as expected from the planar limit.

### MaiCity
![Success rate on MaiCity](figures/success_maicity.png)

Consecutive LiDAR scans, 30 pairs per sequence, starting from the true pose plus a perturbation up to 60 deg and 6 m.
Success: RE < 1 deg and TE < 0.1 m. Up to 20 deg the methods with normals barely depend on the start, then they
decrease, down to 40-70% at 60 deg. `point2point` often stops far from the true pose even with small perturbations.

Errors, iterations and times with perturbations of 2, 5 and 10 deg (`benchmark.py`, errors as mean / median):

| sequence | method | success | RE (deg) | TE (m) | iterations | ICP (ms) | normals and spheres (ms) |
|---|---|---|---|---|---|---|---|
| 00 | point2point | 11% | 0.061 / 0.052 | 0.362 / 0.321 | 23 | 171 | 0 |
| | point2plane | **80%** | 0.078 / 0.070 | **0.067 / 0.063** | 8 | 65 | 48 |
| | spherical | 63% | 0.102 / 0.068 | 0.082 / 0.082 | 7 | 75 | 101 |
| | quadric2quadric | 70% | 0.082 / 0.052 | 0.082 / 0.081 | 7 | 169 | 247 |
| 01 | point2point | 22% | 0.116 / 0.063 | 0.263 / 0.274 | 19 | 164 | 0 |
| | point2plane | 87% | 0.189 / 0.057 | **0.050 / 0.048** | 8 | 73 | 54 |
| | spherical | **90%** | 0.213 / 0.091 | 0.061 / 0.062 | 7 | 80 | 111 |
| | quadric2quadric | **90%** | 0.113 / 0.064 | 0.059 / 0.066 | 7 | 245 | 276 |
| 02 | point2point | 49% | 0.096 / 0.047 | 0.143 / 0.103 | 13 | 192 | 0 |
| | point2plane | 97% | 0.173 / 0.046 | 0.037 / 0.033 | 9 | 128 | 79 |
| | spherical | 97% | 0.200 / 0.070 | 0.039 / 0.036 | 8 | 128 | 159 |
| | quadric2quadric | **100%** | 0.122 / 0.064 | **0.036 / 0.032** | 8 | 297 | 398 |

Streets and facades are almost flat, so the sphere has little to add. The 0.25 m voxel limits the accuracy to a few
centimeters, close to the threshold: on sequence 00 the gap between the methods comes from there, not from
convergence. With TE < 0.15 m the three methods with normals all reach 97% up to 10 deg.

### Planar limit
![Stability of the residual when the radius grows](figures/planar_limit.png)

Radius from 0.1 to 1e15. Our distance `2s / (1 + sqrt(1 + 4 u4 s))` stays exact to about 1e-17, while center and radius
lose digits as the radius grows (5 cm of error at 1e15). The Gauss-Newton step tends to the point-to-plane one and is
identical to it on a plane (`u4 = 0`).

## Files

| file | content |
|---|---|
| `main.py` | the methods, ICP, metrics and the tests on synthetic shapes |
| `benchmark.py` | Bunny and MaiCity: success, errors, iterations and times |
| `experiments.py` | sweeps on all the methods, figures and tables |
| `planar_limit.py` | stability check of the planar limit |
| `mesh_to_dataset.zip` | tool and mesh to generate the Bunny clouds |
| `figures/` | the figures of this page |

## Setup
Open3D needs Python 3.10-3.12:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe numpy scipy open3d matplotlib
```

(`.venv/bin/python` on Linux and macOS.) Then activate the environment.

## Usage

### Synthetic shapes
No data needed. Shapes: `sphere`, `plane`, `cube`, `planes`.

```sh
python main.py --shape cube --method spherical --seed 0
python main.py --shape cube --method quadric2quadric --seed 0
python main.py --shape sphere --method spherical --true-normals
```

Three tests: ground truth in input, a known transform without noise, then a new sample with noise, subsampling and
outliers. The script also checks the Jacobians against finite differences.

- `--max-dist 0.3` drops associations longer than 0.3 (0.1 also drops inliers, the initial shift is up to 0.2).
- `--max-step 10` caps the rotation of a Gauss-Newton step, in degrees. When `max_dist` is set, the translation is also
  capped, at `max_dist / 2`. `point2point` is a closed form and has no cap.
- `0` turns either off.

### Planar limit
```sh
python planar_limit.py --plot
```

### Data for Bunny and MaiCity
The data stays outside the repository:

```
Spherical-ICP-data/           next to this repository
  bunny_a/, bunny_b/          one pair of clouds, for benchmark.py
  bunny_pairs/a_0, b_0, ...   10 pairs of clouds, for experiments.py
  mai_city/ply/               from mai_city.tar.gz (only the ply folder is needed)
```

**Bunny.** Extract `mesh_to_dataset.zip` (in this repository) into `Spherical-ICP-data/`. It is the tool given with the
project, by Lorenzo De Rebotti and Ignacio Vizzo (MIT license), with the mesh of the Stanford 3D Scanning Repository.
From the extracted `mesh_to_dataset/` folder:

```sh
python mesh_to_dataset.py bunny.ply --scan-count 6 --scan-resolution 512 --noise-std 0.0005 --seed 0 --out ../bunny_a
python mesh_to_dataset.py bunny.ply --scan-count 5 --scan-resolution 512 --noise-std 0.0005 --seed 1 --out ../bunny_b

mkdir -p ../bunny_pairs
for i in 0 1 2 3 4 5 6 7 8 9; do
  python mesh_to_dataset.py bunny.ply --scan-count $((6+i%5)) --scan-resolution 512 --noise-std 0.0005 --seed $((100+2*i)) --out ../bunny_pairs/a_$i
  python mesh_to_dataset.py bunny.ply --scan-count $((5+(i*3)%5)) --scan-resolution 512 --noise-std 0.0005 --seed $((101+2*i)) --out ../bunny_pairs/b_$i
done
```

With a single pair every converged trial ends in the same pose, so the accuracy would rest on one sample of the noise.

**MaiCity.** Download `mai_city.tar.gz` (3.7 GB) from https://www.ipb.uni-bonn.de/data/mai-city-dataset/ and extract
`mai_city/ply` into the data folder.

### Bunny and MaiCity
```sh
python benchmark.py bunny --angles 5 10 20 30 --csv results/bunny_all.csv
python benchmark.py bunny --region ears        # or flank
python benchmark.py maicity --sequence 00 --pairs 30 --csv results/maicity00.csv
```

Each line of the output gives success rate, mean and median RE and TE, iterations and times. `--re-thr` and `--te-thr`
change the thresholds. The CSV also keeps `TE_origin`, the translation error at the origin of the frame.

### All the experiments
```sh
python experiments.py synthetic --trials 30
python experiments.py edges
python experiments.py bunny                   # about 4 minutes on 6 processes
python experiments.py maicity
python experiments.py plots                   # figures/ and the tables
```

Trials run in parallel, so times are measured only by `benchmark.py`.

## References
- Besl, McKay. *A Method for Registration of 3-D Shapes*. IEEE TPAMI, 1992.
- Guennebaud, Gross. *Algebraic Point Set Surfaces*. ACM SIGGRAPH, 2007.
- Guennebaud, Germann, Gross. *Dynamic Sampling and Rendering of Algebraic Point Set Surfaces*. Eurographics, 2008.
