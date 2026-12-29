# ScanICP Core

[![Tests](https://github.com/whosails/ScanICP-Core/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/whosails/ScanICP-Core/actions/workflows/tests.yml)

Registration and comparison of 3D scans, as meshes or point clouds: robust point-to-plane ICP, global alignment of many overlapping scans, automatic coarse alignment (no initial guess), point-pair alignment and per-point deviation. Plain C++17 with a C API, no dependencies beyond the standard library.

ScanICP Core is the alignment core of ScanView, a 3D scan viewing and inspection application, released on its own under the [Mozilla Public License 2.0](LICENSE) so that others can use it and improve it. Inside ScanView it is called ScanAlign, which is why the header is `scanalign.h` and every function starts with `sa_`.

## What it does

| Function | Purpose |
|---|---|
| `sa_icp`, `sa_icp_indexed` | Fine alignment. Robust point-to-plane ICP (default) or classic trimmed ICP. Meshes and [point clouds](#point-clouds) on either side; the indexed variant aligns against several pre-indexed references at once. |
| `sa_global_align` | Global alignment of many overlapping scans at once, meshes and point clouds in any mix: finds the pairs that really overlap, aligns every pair with robust ICP in parallel, and solves all poses together as a pose graph. |
| `sa_coarse_align` | Automatic coarse alignment without an initial pose: voxel downsampling, FPFH features, RANSAC, candidate refinement and scoring. |
| `sa_align_point_pairs` | Alignment from three or more picked point pairs (Horn's closed form), optionally with uniform scale. |
| `sa_distances` | Per-point distance from one surface to another (signed for meshes), for deviation maps. |
| `sa_mate` | Fit an open boundary edge of one part onto another part's surface (parts that only meet along a seam). |
| `sa_thickness` | Wall thickness by casting a ray inward from each vertex. |
| `sa_stability` | How well the overlapping surface constrains each of the six degrees of freedom at the current pose. |

All functions can run on background threads; the long-running ones report progress and can be cancelled. Vertices with NaN or infinite coordinates, which many scanners write where they measured nothing, are left out everywhere.

## The robust point-to-plane ICP

Each iteration:

1. **Closest points with normals.** Every sample point looks up the closest point on the reference surface (triangle BVH for meshes, k-d tree for point clouds) and the normal there: that of the triangle, or for a point cloud that of the [surface estimated from its neighbours](#point-clouds).
2. **Reject pairs that should not match.**
   - If the offset to the closest point is not along the face normal, the closest point lies on the reference's boundary: the sample is outside the reference and is dropped.
   - Pairs whose normals differ by more than 60° are dropped, so the two sides of a thin panel, or a skin and the structure behind it, never pair up.
   - Only pairs within a distance gate are used; the gate tightens each iteration towards about 7σ.
3. **Robust weights with an automatic noise estimate.** σ is the lower quartile of the absolute normal residuals divided by 0.3186 (the 90th percentile divided by 1.645 for noise-free CAD data). Pairs are weighted with Tukey's biweight; residuals beyond 4.685σ get zero weight. Deformation, missing regions and clutter drop out by themselves — there is no overlap ratio to guess. From one iteration to the next σ shrinks by at most 30% (unless you fix the number of iterations): far from the goal most samples soon lie on some part of the surface, and only a few still show which way to go. If σ followed at once, those few would count as outliers and the alignment would stop halfway.
4. **Point-to-plane step.** Points move towards the reference's tangent planes instead of the closest points, so flat regions can slide; the small-angle linearisation gives a 6×6 system, solved by Cholesky and turned into an exact rotation with Rodrigues' formula. Directions the surface cannot constrain get light damping so they stay put.
5. **Convergence.** Stops when the farthest point moves less than 0.002σ in two consecutive iterations once the gate and σ have settled, or when the pose only jitters in place: it has moved less than 0.02σ compared with eight iterations earlier, or it is back at an earlier pose, from which the same iterations would repeat forever (points keep hopping between neighbouring triangles or neighbours).
6. **Several starting gates.** The whole run is repeated from four initial gates (8%, 2.5%, 0.8% and 0.25% of the object radius); the result with the most samples within 3σ of the reference wins. Large gates get pulled by non-overlapping parts, small gates can miss the true overlap — trying all of them removes the guesswork.

### Measured results

Two independent scans of the same car (a 2 M-vertex partial scan against a 16 M-triangle full scan), auto-aligned and then refined with each method; distances measured over all 2 M vertices:

| | Classic ICP | Robust point-to-plane ICP |
|---|---|---|
| Median deviation | 0.218 mm | 0.194 mm |
| Vertices within 0.1 mm | 25.3% | 28.4% |
| Vertices within 0.2 mm | 45.7% | 50.1% |
| Spread of final poses from starts 0.5° / 2 mm apart | 0.47 mm | 0.002 mm |
| Spread of final poses from starts 3° / 10 mm apart | 0.48 mm | 0.004 mm |
| Iterations | 90–230 | 8–37 |
| Time | 0.6–2.9 s | 0.1–0.6 s |

The spread rows show whether the method actually converges: classic ICP stops in a different place every time. (Measured before σ was limited to shrinking by 30% per iteration. That takes about a tenth more iterations; on other real car scans with a clear overlap the final poses stayed the same.)

On synthetic cases with known ground truth, cut from the [Artec 3D Transmission scan](https://www.artec3d.com/3d-models/transmission-point) (9.1 M triangles, "Transmission by Artec 3D", CC BY; Gaussian noise σ = 0.03 mm added). The result depends a little on which points are sampled, so each case was run with several random choices; these are the largest errors:

| Case | Error after alignment |
|---|---|
| ICP, two pieces overlapping 70% | 0.0007°, 0.005 mm |
| ICP, two pieces overlapping 15% | 0.0034°, 0.026 mm |
| ICP, starting 10° / 20 mm away | 0.0012°, 0.007 mm |
| Coarse alignment from a random orientation, then ICP | 0.0007°, 0.005 mm |
| Coarse + ICP, each of 12 pieces against the full model | 0.0007°, 0.005 mm |

How far off the start may be depends on the shape. On the pieces above, all 24 runs from 10° / 20 mm away ended in the right place, each with a different random choice of sample points. On the smooth, rounded body that the [tests](#tests) generate, all 120 runs from up to 9° / 11 mm away did, each in a different direction as well, 70 of 72 from 14° / 18 mm, and 40 of 48 from 20° / 25 mm. A run that fails does not end nearby but millimeters or centimeters off, here 4 to 85 mm. If the start may be that far off, use `sa_coarse_align` first.

### Point clouds

A point cloud has no faces, and the distance to its closest *point* is a poor measure: it depends on where the points happen to lie, so point-to-point ICP stops up to a few point spacings away from the right pose. The robust ICP therefore works with the surface the points were taken from:

- **Local planes.** The normal at a point comes from its 16 nearest neighbours. Scans made of dense lines a long way apart get more of them, until they spread out in two directions.
- **Noise.** If the noise is not small compared to the point spacing, which is measured on the data, 48 neighbours are used, and a paraboloid fitted to them says how far the point itself is off the surface. That averages the noise out without flattening curved surfaces.
- **Both sides.** The same is done for the points of a moving cloud. No parameters to set.

Results on pieces of the same Transmission scan as above, each replaced by random points of its surface, drawn independently so that no two pieces share a point. 150,000 points per piece are about 0.5 mm apart, 20,000 about 1.4 mm. The worst of five draws:

| Points per cloud | Noise added | Overlapping 70% | Overlapping 15% | Starting 10° / 20 mm away |
|---|---|---|---|---|
| 150,000 | – | 0.0012°, 0.009 mm | 0.0092°, 0.074 mm | 0.0013°, 0.010 mm |
| 150,000 | 0.1 mm | 0.0026°, 0.029 mm | 0.0122°, 0.145 mm | 0.0047°, 0.045 mm |
| 150,000 | 0.3 mm | 0.0107°, 0.097 mm | 0.0424°, 0.398 mm | 0.0073°, 0.088 mm |
| 20,000 | – | 0.0034°, 0.025 mm | 0.0154°, 0.099 mm | 0.0038°, 0.026 mm |

[Global alignment](#global-alignment), 150,000 points per cloud. The points were drawn 3 to 6 times; this is the worst piece of all runs:

| Pieces | Error after alignment |
|---|---|
| 12 clouds | 0.0070°, 0.053 mm |
| 12 clouds, 0.1 mm noise added | 0.036°, 0.26 mm |
| 6 clouds and 6 meshes | 0.0034°, 0.025 mm |
| 36 clouds | 0.0117°, 0.047 mm |

What to keep in mind:

- A cloud does not tell which side of its surface is outside. If you have a mesh, pass it as one: only then are the two faces of a thin wall told apart.
- Some scanners write 0, 0, 0 instead of NaN for missing points. Those are valid coordinates to the library; remove them beforehand.
- Noise and gaps between the points matter most where scans overlap little, as the table shows. More overlap helps more than more points.
- `sa_distances` measures to the closest point of a cloud, not to the estimated surface.

## Global alignment

Aligning scans one after another lets errors pile up: each scan is placed on a neighbour that is itself slightly off, and the chain drifts. `sa_global_align` treats all scans together. Each round:

1. **Which pairs really overlap.** Bounding boxes give candidates; a coarse voxel grid that also records which way the surface faces then estimates how much of the surfaces actually overlap. Boxes that intersect while the surfaces do not touch are dropped before any ICP runs, and each scan keeps its 10 best neighbours.
2. **Pairwise ICP, in parallel.** Robust point-to-plane ICP on every pair, one thread per pair, large overlaps first. Between a mesh and a point cloud, the mesh is the reference. A watchdog stops pairs that take far longer than the rest (surfaces that barely touch keep widening their search and never settle).
3. **Pose graph.** Every usable pair says where one scan should sit relative to the other; a few virtual points in each overlap must coincide, and all free poses are solved together by Gauss-Newton least squares. The error is shared across all overlaps instead of accumulating along a chain.
4. **Reject wrong matches.** A pair that moved its scan far more than the others, or whose residual after the joint solve stays far above the median, is a wrong match. They are removed worst first and the graph is solved again, so a single bad pair cannot drag good constraints out with it.

Rounds repeat until the poses change by less than a quarter of the typical pairwise RMS. Scans with no usable overlap stay where they are, and groups that overlap each other but not a fixed scan are aligned among themselves.

Every scan should already be roughly in place (a few degrees and millimetres to centimetres; use `sa_coarse_align` first for scans with no initial pose). If they are already aligned to about noise level, pass the typical RMS as `prealigned_rms` to skip the wide initial search.

### Measured results

Synthetic cases with known ground truth: each model is cut into overlapping pieces as a scanner would see them, Gaussian noise (σ = 0.03 mm) is added, and every piece is moved by up to 2° and 3 mm about its own centre. One piece stays fixed; the error is each piece's remaining rotation and the largest displacement of its bounding-box corners.

| Model | Pieces | Triangles | Worst error | Time |
|---|---|---|---|---|
| Transmission | 12 | 6.1 M | 0.0028°, 0.019 mm | 4.7 s |
| Transmission | 36 | 8.3 M | 0.0049°, 0.030 mm | 9.1 s |
| Transmission | 70 | 8.9 M | 0.037°, 0.049 mm | 20.5 s |
| Lucy | 12 | 29.2 M | 0.0006°, 0.010 mm | 11.9 s |
| Lucy | 36 | 51.0 M | 0.0012°, 0.022 mm | 17.2 s |
| Lucy | 72 | 70.9 M | 0.0021°, 0.023 mm | 29.6 s |

Every piece of every case ends within 0.05° and 0.1 mm of its true pose. Times are on an Apple M4 Max (16 cores) that was also running other work, taken before σ was limited to shrinking by 30% per iteration; that adds 5 to 15%. The worst Transmission-70 piece is a sliver of 3,849 triangles. Models: "Transmission by Artec 3D" ([CC BY](https://www.artec3d.com/3d-models/transmission-point)); Lucy from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), Stanford Computer Graphics Laboratory.

## Building

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

This builds the static library `scanicp_core` (CMake target `ScanICP::core`), the [tests](#tests), and the example `scanicp_align`. Turn the last two off with `-DSCANICP_BUILD_TESTS=OFF` and `-DSCANICP_BUILD_EXAMPLES=OFF`. To use it from another CMake project:

```cmake
add_subdirectory(ScanICP-Core)
target_link_libraries(your_target PRIVATE ScanICP::core)
# #include "scanalign.h"
```

It only needs a C++17 compiler and threads. Every change is built and tested on Windows (x64 and arm64, Visual Studio), Linux (GCC and Clang) and macOS (arm64, Apple Clang).

## Example

[`examples/align.cpp`](examples/align.cpp) aligns one binary STL onto another with no initial guess: coarse alignment, then robust ICP from the coarse pose.

```bash
build/scanicp_align moving.stl reference.stl
```

The core of it:

```c
SACoarseResult coarse;
sa_coarse_align(moving_points, moving_normals, moving_count,
                ref_points, ref_normals, ref_count,
                0 /* all cores */, 0 /* fixed seed */, NULL, NULL, &coarse);

SAICPParams params = sa_icp_default_params();   /* robust point-to-plane */
SAResult fine;
sa_icp(moving_xyz, moving_vertex_count, 12, coarse.matrix,  /* start from the coarse pose */
       moving_indices, moving_index_count,
       ref_xyz, ref_vertex_count, 12, identity,
       ref_indices, ref_index_count,
       &params, NULL, NULL, NULL, &fine);
/* moving -> reference = fine.matrix × coarse.matrix (column-major 4×4) */
```

Notes:

- Matrices are 4×4, column-major. Each input carries a matrix from its own storage coordinates into a shared "common" frame; keep the common frame near the data (the reference index is single precision).
- Coarse alignment relies on vertex normals. Meshes stored without shared vertices (STL) should be welded first, as the example does; otherwise the normals are per-face and coarse alignment becomes much less reliable.
- `SACoarseResult.fit` tells whether a pose can be trusted: correct poses typically score 0.6–0.9, wrong ones below 0.3.

## Tests

```bash
ctest --test-dir build -C Release --output-on-failure
```

Needs no files and takes about a minute: the test program generates a body with known shape, scans it from several sides as meshes and as point clouds (sparse, noisy, in lines, with invalid points), aligns the scans and compares the result with the truth. It covers every function of the library. Run it before and after a change: `build/scanicp_self_test` prints the errors themselves, so you can see whether accuracy got better or worse; add a group name such as `pairs` or `global` to run only that part. GitHub runs the same tests for every push and pull request, and the log of the "Test" step lists the errors measured on each platform.

Two more tools work on your own files:

```bash
build/scanicp_test mesh.stl
```

Moves a mesh by a known rotation and translation, aligns it back with ICP and checks that the residual is close to zero.

```bash
build/scanicp_global_check path/to/case
```

Runs `sa_global_align` on a folder of pieces with known ground truth and reports each piece's remaining error. A case folder holds binary little-endian PLY files and a `truth.json` that gives, for every file, the transform back to the original model and names the reference piece (kept fixed); see [`test/global_check.cpp`](test/global_check.cpp) for the format. Set `SCANICP_GLOBAL_TRACE=1` to print every pair and every rejected constraint.

## References

1. P. J. Besl, N. D. McKay. A method for registration of 3-D shapes. *IEEE TPAMI* 14(2), 1992.
2. Y. Chen, G. Medioni. Object modelling by registration of multiple range images. *Image and Vision Computing* 10(3), 1992.
3. B. K. P. Horn. Closed-form solution of absolute orientation using unit quaternions. *JOSA A* 4(4), 1987.
4. D. Chetverikov, D. Svirko, D. Stepanov, P. Krsek. The trimmed iterative closest point algorithm. *ICPR* 2002.
5. K.-L. Low. Linear least-squares optimization for point-to-plane ICP surface registration. Tech. report TR04-004, UNC Chapel Hill, 2004.
6. A. E. Beaton, J. W. Tukey. The fitting of power series, meaning polynomials, illustrated on band-spectroscopic data. *Technometrics* 16(2), 1974.
7. P. W. Holland, R. E. Welsch. Robust regression using iteratively reweighted least-squares. *Communications in Statistics – Theory and Methods* 6(9), 1977.
8. R. B. Rusu, N. Blodow, M. Beetz. Fast point feature histograms (FPFH) for 3D registration. *ICRA* 2009.
9. C. Ericson. *Real-Time Collision Detection*. Morgan Kaufmann, 2004, §5.1.5.
10. R. Osada, T. Funkhouser, B. Chazelle, D. Dobkin. Shape distributions. *ACM TOG* 21(4), 2002.
11. M. A. Fischler, R. C. Bolles. Random sample consensus. *Communications of the ACM* 24(6), 1981.
12. H. Hoppe, T. DeRose, T. Duchamp, J. McDonald, W. Stuetzle. Surface reconstruction from unorganized points. *SIGGRAPH* 1992.
13. F. Cazals, M. Pouget. Estimating differential quantities using polynomial fitting of osculating jets. *Computer Aided Geometric Design* 22(2), 2005.
14. A. Blake, A. Zisserman. *Visual Reconstruction*. MIT Press, 1987 (graduated non-convexity).

Every method is implemented independently from the publications above; no third-party code is included.

## License and contributing

ScanICP Core is licensed under the [Mozilla Public License 2.0](LICENSE). You can use it in open or closed, free or commercial software. If you distribute a modified version of one of its files, that file must stay under the MPL and its source must be made available — so improvements to the library itself come back to everyone.

Issues and pull requests are welcome. If you change an algorithm, please include the errors `scanicp_self_test` prints before and after; if you fix a case it does not cover, add that case. By contributing you agree that your contribution is licensed under the MPL 2.0.

