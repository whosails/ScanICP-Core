// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// ScanAlign (published as ScanICP Core): registration (ICP, point pairs, automatic coarse alignment) and per-point
// deviation. An independent implementation that depends only on the C++ standard library.
// The interface uses plain C types only. Every function may be called from a background thread.
//
// Invalid points: many scanners write NaN or infinite coordinates where they measured nothing. Every function leaves out
// such points and the triangles that use them. (Some write 0, 0, 0 instead. Those are valid coordinates: remove them
// beforehand if they are far from the object.)
#ifndef SCANALIGN_H
#define SCANALIGN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// ICP parameters; see sa_icp_default_params for the defaults.
typedef struct {
    /// 0: stop when the RMS decrease falls below min_rms_decrease; 1: stop after max_iterations iterations.
    int32_t convergence_type;
    double min_rms_decrease;
    uint32_t max_iterations;
    /// Upper limit for random sampling (number of points).
    uint32_t sampling_limit;
    /// Final overlap ratio, 0.1-1.0.
    double final_overlap_ratio;
    /// Whether scaling is allowed.
    int32_t adjust_scale;
    /// Whether to filter out the farthest points.
    int32_t filter_out_farthest_points;
    /// Number of threads; 0 means automatic.
    int32_t max_thread_count;
    /// 0: classic ICP (point to nearest point, hard trimming by overlap ratio).
    /// 1: robust point-to-plane ICP (default): pairs with large residuals are down-weighted automatically, points that
    ///    fall outside the boundary of the reference surface are excluded, and iteration continues until the step is
    ///    negligible. Works for meshes and for point clouds, whose surface is estimated from neighboring points. When
    ///    scaling is allowed, 0 is used instead.
    int32_t method;
    /// Robust ICP only: if > 0, run a single pass starting from this pair-distance gate (a length in the common frame)
    /// instead of one pass from each of several relative gates.
    /// Intended for re-aligning data that is already nearly aligned, off only by noise-level amounts (global alignment
    /// from the second round on). 0 disables it.
    double initial_gate;
    /// Robust ICP only, for batch pairwise alignment such as global alignment, where pairs that do not fit are dropped:
    /// if > 0, the pass is abandoned (returning SA_FAILED) when fewer than this many points still take part after 12
    /// iterations; it is also abandoned when the gate has to widen beyond 0.1 x radius, when the gate is still above
    /// 1/4 of its starting value after 24 iterations from a large starting gate, or when it has not converged after 60
    /// iterations. The caller discards these results anyway, so there is no point waiting for them to drift slowly.
    /// With initial_gate, a pass that after 60 iterations only wanders about within the noise is kept: it is aligned.
    /// 0 disables all of these checks.
    uint32_t min_point_count;
} SAICPParams;

typedef enum {
    SA_OK = 0,
    /// Already aligned; there is no transform to apply (matrix is the identity).
    SA_NOTHING_TO_DO = 1,
    SA_CANCELLED = 2,
    SA_INVALID_INPUT = 3,
    SA_NOT_ENOUGH_MEMORY = 4,
    SA_FAILED = 5,
} SAStatus;

typedef struct {
    /// 4x4 transform matrix, column-major (same layout as simd_double4x4). Applies to the moving object in the common
    /// frame.
    double matrix[16];
    double scale;
    double rms;
    /// Number of points actually used in the computation.
    uint32_t point_count;
    int32_t status;
} SAResult;

/// Progress callback (0-100). Return nonzero to request cancellation. Called frequently, so it must be very cheap.
typedef int32_t (*SAProgress)(void *context, float percent);

/// Called once per completed iteration with the iteration number (starting at 0) and the RMS at the start of that
/// iteration.
typedef void (*SAIteration)(void *context, uint32_t iteration, double rms);

SAICPParams sa_icp_default_params(void);

/// ICP fine registration: computes the transform that aligns data onto reference.
///
/// Each vertex starts with Float32 x/y/z; vertices are spaced stride bytes apart. Each vertex set comes with a 4x4
/// double-precision matrix (column-major) that maps it from its own storage coordinates into a shared common frame
/// (keep the values small: the reference index is single-precision).
/// indices are triangle indices (3 per face) and may be NULL, which means a point cloud:
///   - if reference has indices, distances are measured to the surface of the mesh. For a cloud, the robust method
///     measures them to the surface the points were taken from: a plane fitted to the neighbors of the nearest point,
///     which also averages out noise. Classic ICP uses the nearest point itself. The reference is indexed only once,
///     and each iteration only runs nearest-point queries;
///   - if data has indices, 50,000 points are first sampled uniformly by area over the mesh surface; otherwise the
///     vertices are used (by the robust method, after moving each onto the surface around it in the same way).
/// A cloud does not tell which side of its surface is outside. If you have a mesh, pass it as one: only then are the two
/// faces of a thin wall told apart.
SAStatus sa_icp(const void *data_vertices, size_t data_count, size_t data_stride, const double data_to_common[16],
                const uint32_t *data_indices, size_t data_index_count,
                const void *ref_vertices, size_t ref_count, size_t ref_stride, const double ref_to_common[16],
                const uint32_t *ref_indices, size_t ref_index_count,
                const SAICPParams *params, SAProgress progress, SAIteration iteration, void *context, SAResult *result);

/// Nearest-point index for one reference (mesh: triangle BVH; point cloud: k-d tree), built in its own storage
/// coordinates and reusable. It may be used concurrently by multiple threads and multiple sa_icp_indexed calls.
/// Vertices are copied; indices are not, and must remain valid until the index is freed.
/// Returns NULL if there is not a single valid vertex, or not enough memory.
typedef struct SAIndex SAIndex;
SAIndex *sa_index_create(const void *vertices, size_t count, size_t stride, const uint32_t *indices, size_t index_count,
                         int32_t max_thread_count);
void sa_index_free(SAIndex *index);

/// Same as sa_icp, but the reference is a set of prebuilt indices, and the nearest surface among them is used (for
/// global alignment). ref_to_common holds reference_count 4x4 matrices back to back (16 doubles each, column-major):
/// storage coordinates -> common frame; they may contain only rotation, translation and uniform scale.
SAStatus sa_icp_indexed(const void *data_vertices, size_t data_count, size_t data_stride, const double data_to_common[16],
                        const uint32_t *data_indices, size_t data_index_count,
                        const SAIndex *const *references, const double *ref_to_common, size_t reference_count,
                        const SAICPParams *params, SAProgress progress, SAIteration iteration, void *context,
                        SAResult *result);

/// Coarse alignment from picked point pairs (Horn's method). The two point sets correspond one-to-one, with at least 3
/// pairs; coordinates are x/y/z double triples in the common frame. A pair with an invalid point is left out.
SAStatus sa_align_point_pairs(const double *data_points, const double *ref_points, size_t pair_count,
                              int32_t fixed_scale, SAResult *result);

/// Per-point deviation (for inspecting how well surfaces coincide): the nearest distance from each vertex of compared
/// to the reference surface.
///
/// If reference has triangle indices, point-to-mesh distances are computed and may be signed (positive on the side the
/// reference surface normal points to); without indices, point-to-point distances are computed (always non-negative).
/// Results are written to out_distances (length compared_count), in the same units as the coordinates.
/// Coordinate and matrix conventions are the same as for sa_icp.
/// If max_search_distance > 0, distances beyond it are not computed (those points get a result no smaller than that
/// value), which makes regions far from the reference surface much faster.
/// Invalid vertices of compared get NaN.
SAStatus sa_distances(const void *compared_vertices, size_t compared_count, size_t compared_stride,
                      const double compared_to_common[16],
                      const void *ref_vertices, size_t ref_count, size_t ref_stride, const double ref_to_common[16],
                      const uint32_t *ref_indices, size_t ref_index_count,
                      int32_t signed_distances, double max_search_distance, int32_t max_thread_count,
                      SAProgress progress, void *context, float *out_distances);

// ---------------------------------------------------------------------------------------------
// Seam mating: for two parts that share no common surface and only meet along an edge.
// ---------------------------------------------------------------------------------------------

/// The open boundary of a mesh (seam candidates): points sampled at equal spacing along the boundary, each with a
/// normal fitted from the nearby surface and a direction pointing toward the inside of the mesh.
/// Built in the part's storage coordinates; read-only and reusable.
typedef struct SASeam SASeam;

/// spacing: sample spacing; 0 means automatic (about 1/4000 of the total boundary length, and at least 2.5 times the
/// mesh edge length). Returns NULL if the mesh has no open boundary (closed solid), has no triangles, or its boundary
/// is too fragmented.
SASeam *sa_seam_create(const void *vertices, size_t count, size_t stride, const uint32_t *indices, size_t index_count,
                       double spacing);
void sa_seam_free(SASeam *seam);
uint32_t sa_seam_point_count(const SASeam *seam);
/// Sample point coordinates (packed x/y/z Float32, storage coordinates), for drawing the seam.
const float *sa_seam_points(const SASeam *seam);
/// Sample spacing (in storage-coordinate length units).
double sa_seam_spacing(const SASeam *seam);

typedef struct {
    /// Capture distance: only boundary points closer than this to the reference surface take part. 0 means automatic
    /// (2% of the seam extent, and at least 8 sample spacings).
    double capture_distance;
    /// 0: only make the edge lie on the surface; 1: also require the surfaces on both sides to have the same tilt
    /// (with target_normals NULL, this means "smooth continuation").
    int32_t match_tilt;
    /// Maximum number of iterations; 0 means the default (60).
    uint32_t max_iterations;
    /// Maximum number of boundary points used; 0 means all (while dragging, pass a small number so that each solve
    /// takes only a few milliseconds).
    uint32_t max_points;
    int32_t max_thread_count;
} SAMateParams;

typedef struct {
    /// 4x4 transform matrix, column-major, applied to the moving object in the common frame.
    double matrix[16];
    /// Number of engaged boundary points and the corresponding boundary length (in common-frame length units).
    uint32_t engaged_points;
    double engaged_length;
    /// Distance from the engaged part of the boundary to the reference surface: RMS and maximum.
    double gap_rms, gap_max;
    /// Mean angle between the surface normals on the two sides (degrees); with target_normals, the deviation from
    /// those normals. 0 when tilt is not matched.
    double tilt_mean;
    /// Fraction (0-1) of the engaged boundary where the inner side of the mesh pokes through to the back of the
    /// reference surface. Always 0 on point clouds, which do not tell front from back.
    double penetration;
    /// Number of degrees of freedom pinned down by these constraints (0-6). The remaining degrees of freedom are held
    /// fixed during the solve and left for the user to decide.
    int32_t constrained_dof;
    /// Capture distance at the end of the solve; while dragging, use it as a reference for the next capture_distance.
    double capture_distance;
    int32_t status;
} SAMateResult;

/// Seam mating: near the current pose, fits the boundary of seam onto the reference surface, moving only the degrees
/// of freedom that the fit can pin down and leaving the rest unchanged.
///
/// seam_to_common: seam storage coordinates -> common frame (including the current pose). Reference conventions are
/// the same as for sa_icp_indexed.
/// target_normals: may be NULL. Otherwise one direction per boundary point (storage coordinates, x/y/z Float32); with
///   match_tilt, the reference surface normal is made to agree with it (used to "keep the current tilt"); a point
///   whose three components are all 0 does not constrain tilt.
/// out_gaps: may be NULL. Signed distance from each boundary point to the reference surface (to a point cloud: never
///   negative); NaN for points that are not engaged.
/// out_ref_normals: may be NULL. Reference surface normal at each boundary point, expressed in the seam's storage
///   coordinates (at the solved pose); 0 for points that are not engaged.
/// Returns SA_NOTHING_TO_DO, with matrix set to the identity, if no boundary point is within the capture distance.
SAStatus sa_mate(const SASeam *seam, const double seam_to_common[16],
                 const SAIndex *const *references, const double *ref_to_common, size_t reference_count,
                 const SAMateParams *params, const float *target_normals,
                 float *out_gaps, float *out_ref_normals, SAMateResult *result);

// ---------------------------------------------------------------------------------------------
// Wall thickness: cast a ray inward from each vertex, opposite to its normal, and measure the distance to the surface
// layer on the other side.
// ---------------------------------------------------------------------------------------------

/// index is this mesh's own index (built by sa_index_create, in storage coordinates). vertices is the same vertex data;
/// normals are Int8x3 (normalized to +/-127), located normal_offset bytes into each vertex record. Results are written
/// to out_thickness (length count, in storage-coordinate length units); vertices whose ray reaches max_thickness
/// without hitting a surface (open thin shells, outward-facing sides) get NaN, and so do invalid vertices.
SAStatus sa_thickness(const SAIndex *index, const void *vertices, size_t count, size_t stride, size_t normal_offset,
                      double max_thickness, int32_t max_thread_count, float *out_thickness);

// ---------------------------------------------------------------------------------------------
// Alignment quality diagnostics: at the current pose, how firmly the fitted part of the surface pins down each of the
// 6 degrees of freedom.
// ---------------------------------------------------------------------------------------------

typedef struct {
    /// The 6 eigenvalues of the information matrix (J^T J of the point-to-plane constraints divided by the pair count),
    /// in ascending order. Units are normalized (rotation is converted to length using the size of the fitted region);
    /// directions that are not constrained at all are close to 0, and the most firmly constrained ones lie in 0.3-1.
    double eigenvalues[6];
    /// The 6 corresponding directions, 6 numbers each: the first 3 are the rotation axis (about pivot), the last 3 the
    /// translation direction.
    double eigenvectors[36];
    /// Center of the fitted region (common frame) and its size (RMS distance of the points from the center).
    double pivot[3];
    double extent;
    /// Number of pairs used, and the point-to-plane RMS distance of those pairs.
    uint32_t pairs;
    double rms;
    int32_t status;
} SAStabilityResult;

/// Finds nearest points on the reference surface for the data vertices (sampling at most max_points of them); pairs
/// farther apart than max_distance are ignored. Reference conventions are the same as for sa_icp_indexed, including the
/// estimated surface of point clouds.
/// Returns SA_NOTHING_TO_DO if there are not enough pairs (fewer than 12).
SAStatus sa_stability(const void *data_vertices, size_t data_count, size_t data_stride, const double data_to_common[16],
                      const SAIndex *const *references, const double *ref_to_common, size_t reference_count,
                      double max_distance, uint32_t max_points, int32_t max_thread_count, SAStabilityResult *result);

typedef struct {
    /// 4x4 transform matrix, column-major, applied to the moving object in the common frame.
    double matrix[16];
    /// Fraction (0-1) of the (downsampled) moving object that lies near the reference surface. A very low value means
    /// no trustworthy pose was found.
    double overlap;
    /// Fit fraction under a strict criterion (small distance to the reference surface's tangent plane, consistent
    /// normals), used to judge whether the pose is trustworthy.
    double fit;
    /// RMS distance from these points to the reference points (a rough value on the downsampled point clouds).
    double rms;
    /// Voxel edge length used for downsampling.
    double voxel;
    uint32_t data_points;
    uint32_t ref_points;
    /// Number of feature correspondences used for RANSAC.
    uint32_t correspondences;
    int32_t status;
} SACoarseResult;

/// Marker-free automatic coarse alignment: needs no initial pose; computes a rigid transform that roughly aligns data
/// onto reference (follow it with ICP fine registration).
/// Points and normals are x/y/z double triples in the common frame; normals may be NULL (point clouds), in which case
/// they are estimated from local neighborhoods.
/// If seed is 0, a fixed seed is used, so the same input gives reproducible results.
SAStatus sa_coarse_align(const double *data_points, const double *data_normals, size_t data_count,
                         const double *ref_points, const double *ref_normals, size_t ref_count,
                         int32_t max_thread_count, uint32_t seed, SAProgress progress, void *context,
                         SACoarseResult *result);

// ---------------------------------------------------------------------------------------------
// Global alignment: register many overlapping scans together.
// ---------------------------------------------------------------------------------------------

/// One object taking part in a global alignment. Vertices and indices follow the same conventions as sa_icp
/// (Float32 x/y/z at the start of each record, `stride` bytes apart; indices may be NULL for a point cloud).
typedef struct {
    const void *vertices;
    size_t vertex_count;
    size_t stride;
    const uint32_t *indices;
    size_t index_count;
    /// Current pose: storage coordinates -> common frame (4x4, column-major). Rotation, translation and uniform scale
    /// only. As with sa_icp, keep the common frame near the data.
    double to_common[16];
    /// Non-zero: this object does not move. At least one object should be fixed; if none is, the one with the most
    /// triangles (points for clouds) is held in place.
    int32_t fixed;
} SAGlobalObject;

typedef struct {
    /// Maximum number of rounds (pairwise ICP + joint solve). Stops earlier once the poses stop changing. 0: default (3).
    uint32_t max_rounds;
    /// > 0 when every object is already aligned to roughly noise level (for example right after placing each scan with
    /// sa_coarse_align + sa_icp): the typical pairwise ICP RMS. The first round then starts each pairwise ICP from a
    /// gate of 10x this value in a single pass, which is much faster. 0: unknown, start from scratch.
    double prealigned_rms;
    /// Sample limit for each pairwise ICP. 0: default (20,000; more samples only make it slower).
    uint32_t sampling_limit;
    /// Number of pairs aligned in parallel (each pairwise ICP uses one thread). 0: all cores.
    int32_t max_thread_count;
} SAGlobalParams;

SAGlobalParams sa_global_default_params(void);

/// Per-object outcome of sa_global_align.
typedef enum {
    SA_GLOBAL_FIXED = 0,
    /// Aligned and connected (through overlapping objects) to a fixed object.
    SA_GLOBAL_ALIGNED = 1,
    /// Overlaps other objects but none of them connects to a fixed object: aligned within its group, and the group as
    /// a whole stays where it was (the member with the most triangles is held in place).
    SA_GLOBAL_FLOATING = 2,
    /// No usable overlap with any other object: left unchanged.
    SA_GLOBAL_UNCONNECTED = 3,
} SAGlobalState;

typedef struct {
    uint32_t rounds;
    /// Pairs used as constraints in the last round, and pairs tried but not used (too few matched points, RMS or
    /// motion far above the others, or rejected by the joint solve's residual check).
    uint32_t pairs_used;
    uint32_t pairs_dropped;
    /// Median pairwise ICP RMS in the last round (roughly the scan noise).
    double median_rms;
    int32_t status;
} SAGlobalResult;

/// Global alignment of `count` overlapping objects: meshes, point clouds, or some of each.
///
/// Each round: find pairs whose surfaces really overlap (bounding boxes, then a coarse voxel grid with rough normal
/// directions), run robust point-to-plane ICP on every such pair in parallel, and solve all poses together as a pose
/// graph (least squares over the pairwise relative poses, so the error is shared instead of accumulating along a
/// chain). Pairs whose result moved much more than the others, or whose residual after the joint solve stays far above
/// the median, are treated as wrong matches and dropped before solving again. Repeats until the poses stop changing.
///
/// Every object should already be roughly in place (within a few times the gate the ICP can capture; place each scan
/// with sa_coarse_align first if needed).
///
/// out_to_common: 16 x count doubles, the new pose of every object (column-major), same convention as to_common.
/// out_states and out_rms may be NULL: per-object SAGlobalState, and the mean pairwise RMS of the pairs used by that
/// object (0 if none). The progress callback may be called from any thread.
SAStatus sa_global_align(const SAGlobalObject *objects, size_t count, const SAGlobalParams *params,
                         SAProgress progress, void *context, double *out_to_common, int32_t *out_states,
                         double *out_rms, SAGlobalResult *result);

#ifdef __cplusplus
}
#endif

#endif
