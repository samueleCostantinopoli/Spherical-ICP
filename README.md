# Spherical-ICP
Project for Spatial AI

## Setup
Open3D needs Python 3.10-3.12:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe numpy scipy open3d matplotlib
```

## Synthetic clouds
```sh
python main.py --shape cube --method spherical --seed 0
python main.py --shape sphere --method spherical --true-normals
```

Defaults: `--max-dist 0.3` drops associations longer than 0.3 (the outliers; 0.1 is too tight, it also drops inliers
while the initial shift is up to 0.2), `--max-step 10` caps the rotation of each Gauss-Newton step (point2plane and
spherical) at 10 degrees. `0` turns either off. `task3.py` takes `--max-step` too. When `max_dist` is set, the
translation of each step is also capped at `max_dist / 2` (on the Bunny `max_dist` is off by default, so give it, e.g.
`--max-dist 0.04` on the ears).

## Planar limit
```sh
python planar_limit.py --plot    # tables + results/planar_limit.png
```
Radius from 0.1 to 1e15, then the plane: (1) our distance against ||x - c|| - r, both against 50 exact digits;
(2) the fitted u4 against 1/(2R); (3) one spherical Gauss-Newton step against one point2plane step on the same
associations (the difference shrinks like 1/R and is 0 at u4 = 0).

## Quadric-to-quadric
```sh
python main.py --shape cube --method quadric2quadric --seed 0
```
Spheres on both clouds. The source spheres are fitted once, in the frame of the source, and then only turned with
the pose (u0 and u4 do not change, u1:3 rotates). The error is symmetric: each source point against the sphere of its
nearest target point (as spherical) plus each target point against the sphere of its nearest source point. Each half
is divided by the square root of its size, so the two weigh the same. The planar limit holds as for spherical, since
both halves use the same stable distance. `main.py` also checks the Jacobian of the reverse half against finite
differences. In `task3.py` the source spheres are fitted like the target ones (whole Bunny, then cropped; MaiCity
with the sensor as viewpoint).

## Bunny and MaiCity
The data stays outside the repository, in `../Spherical-ICP-data/`:

```
Spherical-ICP-data/
  bunny_a/   mesh_to_dataset run with seed 0, 6 cameras (target)
  bunny_b/   mesh_to_dataset run with seed 1, 5 cameras (source)
  mai_city/ply/   from mai_city.tar.gz (only the ply folder is needed)
```

Bunny, from the `mesh_to_dataset` folder of the professor's zip: two independent noisy runs, so no exact
correspondences exist between the two clouds.

```sh
python mesh_to_dataset.py bunny.ply --scan-count 6 --scan-resolution 512 --noise-std 0.0005 --seed 0 --out ../bunny_a
python mesh_to_dataset.py bunny.ply --scan-count 5 --scan-resolution 512 --noise-std 0.0005 --seed 1 --out ../bunny_b
```

MaiCity: download `mai_city.tar.gz` (3.7 GB) from https://www.ipb.uni-bonn.de/data/mai-city-dataset/ and extract
`mai_city/ply` into the data folder.

Run (each line prints success rate, mean and median RE and TE, iterations and times per method and perturbation):

```sh
python task3.py bunny --angles 5 10 20 30 --csv results/bunny_all.csv
python task3.py bunny --region ears        # or flank: the professor's hint, the flank should be easier
python task3.py maicity --sequence 00 --pairs 30 --csv results/maicity00.csv
```

Success thresholds: RE < 1 deg and TE < 1% of the Bunny size (of the part, with `--region`), or TE < 0.1 m on MaiCity
(`--re-thr`, `--te-thr`). On the Bunny TE is the shift of the center of the registered part: the origin of the frame is
about 17 cm from the ears, so there TE would mostly repeat the rotation error (still in the CSV as `TE_origin`).

## Experiments
All the methods on the same clouds and the same perturbations, with several trials in parallel:

```sh
python experiments.py synthetic --trials 30   # cube and planes: perturbation, noise, outliers
python experiments.py edges                   # cube: model and pose error near the edges and on the faces
python experiments.py bunny                   # whole Bunny, flank, ears (about 4 minutes)
python experiments.py plots                   # figures (results/experiments/*.png) and tables
```

The Bunny part uses 10 independent pairs of clouds in `../Spherical-ICP-data/bunny_pairs/`. With a single pair every
converged trial ends in the same pose, so the accuracy would rest on one sample of the noise. From the
`mesh_to_dataset` folder (bash):

```sh
for i in 0 1 2 3 4 5 6 7 8 9; do
  python mesh_to_dataset.py bunny.ply --scan-count $((6+i%5)) --scan-resolution 512 --noise-std 0.0005 --seed $((100+2*i)) --out ../bunny_pairs/a_$i
  python mesh_to_dataset.py bunny.ply --scan-count $((5+(i*3)%5)) --scan-resolution 512 --noise-std 0.0005 --seed $((101+2*i)) --out ../bunny_pairs/b_$i
done
```

Success: RE < 1 deg and TE < 1% of the size, with TE at the center of the registered part on the Bunny (`TE_center`).
