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
part. The bands are 95% intervals. The last panel measures the same poses at the origin of the frame, about 17 cm from
the ears, where TE mostly repeats the rotation error: this is why we do not use it.

Success with large perturbations (60, 75 and 90 deg together, 90 trials per method):

| part | point2point | point2plane | spherical | quadric2quadric |
|---|---|---|---|---|
| whole Bunny | 30% | 69% | 69% | **79%** |
| flank | 0% | 51% | 74% | **79%** |
| ears | 10% | 79% | 77% | **88%** |

Up to 45 deg the last three methods succeed in 97-100% of the trials on every part.

Accuracy and cost on the whole Bunny (about 25 000 points per cloud):

| | point2point | point2plane | spherical | quadric2quadric |
|---|---|---|---|---|
| median TE (mm) | 0.290 | 0.061 | 0.021 | **0.019** |
| median RE (deg) | 0.022 | 0.011 | 0.012 | 0.011 |
| iterations | 20 | 7 | 5 | 6 |
| ICP (ms) | 559 | 223 | 196 | 556 |
| normals and spheres (ms) | 0 | 151 | 300 | 772 |

Accuracy: median over the 10 pairs, perturbations of 5 and 10 deg. Iterations and times: `benchmark.py`, 10 deg, one pair.

![Success rate on the synthetic shapes](figures/success_synthetic.png)

On the cube, many failures beyond 45 deg are poses turned by 90 deg, equivalent by symmetry.

### Edges against faces
![Error of the local model near the edges](figures/edges_model.png)

Error of the plane and of the sphere on exact points of the cube. Without noise the sphere is worse near an edge,
because it rounds it. With noise the two are close at the edge, while on the faces the sphere halves the error: the fit
averages the noise of the neighbors, while the plane passes through a single noisy point.

### Noise and outliers
![Median rotation error against noise and outliers](figures/noise_outliers.png)

With 40% of outliers `quadric2quadric` has about half the rotation error of the other methods with normals. With strong
noise (0.04 on shapes of side 1) this advantage disappears.

### MaiCity
Consecutive LiDAR scans, 30 pairs per sequence, starting from the true pose plus a perturbation up to 10 deg and 1 m.
Success: RE < 1 deg and TE < 0.1 m.

| sequence | point2point | point2plane | spherical | quadric2quadric |
|---|---|---|---|---|
| 00 | 10-13% | **80%** | 63% | 70% |
| 01 | 20-23% | 87% | **90%** | **90%** |
| 02 | 40-53% | 97% | 97% | **100%** |

Streets and facades are almost flat, so the sphere has little to add. The 0.25 m voxel limits the accuracy to a few
centimeters.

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
python experiments.py plots                   # figures/ and the tables
```

Trials run in parallel, so times are measured only by `benchmark.py`.

## References
- Besl, McKay. *A Method for Registration of 3-D Shapes*. IEEE TPAMI, 1992.
- Guennebaud, Gross. *Algebraic Point Set Surfaces*. ACM SIGGRAPH, 2007.
- Guennebaud, Germann, Gross. *Dynamic Sampling and Rendering of Algebraic Point Set Surfaces*. Eurographics, 2008.
