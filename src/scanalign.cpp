// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// ScanAlign: registration and deviation computation. All original implementations, depending only on the C++
// standard library (k-d tree in kdtree.h).
//
// All algorithms are implemented independently from the published literature:
//   - Rigid (optionally uniformly scaled) fit: Horn, "Closed-form solution of absolute orientation using unit quaternions",
//     J. Opt. Soc. Am. A 4(4), 1987.
//   - ICP: Besl & McKay, "A method for registration of 3-D shapes", IEEE PAMI 14(2), 1992;
//     overlap-ratio trimming per Chetverikov et al., "The Trimmed Iterative Closest Point algorithm", ICPR 2002.
//   - Closest point on a triangle: Ericson, "Real-Time Collision Detection", 5.1.5.
//   - Uniform mesh surface sampling: area-weighted triangle selection, uniformly distributed barycentric coordinates
//     within each triangle (Osada et al., "Shape Distributions", 2002).
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS // Visual Studio can treat std::getenv as an error
#endif

#include "scanalign.h"

#include "kdtree.h"
#include "local_planes.h"
#include "points.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {

using scanalign::isFinite;
using scanalign::kPi;

// Number of points sampled on the surface when the moving object is a mesh.
const unsigned kSampledPointsOnDataMesh = 50000;

class Progress final {
public:
    Progress(SAProgress callback, void *context) : m_callback(callback), m_context(context) {}

    void update(float percent) {
        m_percent = percent;
        poll();
    }
    bool isCancelRequested() {
        poll();
        return m_cancelled;
    }
    bool cancelled() const { return m_cancelled; }

private:
    void poll() {
        if (m_callback && m_callback(m_context, m_percent) != 0) m_cancelled = true;
    }
    SAProgress m_callback;
    void *m_context;
    float m_percent = 0;
    bool m_cancelled = false;
};

void setIdentity(SAResult *r) {
    std::memset(r, 0, sizeof(*r));
    r->matrix[0] = r->matrix[5] = r->matrix[10] = r->matrix[15] = 1.0;
    r->scale = 1.0;
}

// ---------------------------------------------------------------------------------------------
// Rigid fit (Horn's closed-form quaternion solution): find s, R, T minimizing sum |s R from + T - to|^2.
// Double precision throughout.
// ---------------------------------------------------------------------------------------------

struct Fit {
    double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double T[3] = {0, 0, 0};
    double s = 1;
};

// Eigendecomposition of a 4x4 real symmetric matrix (cyclic Jacobi rotations). Returns the unit eigenvector of the
// largest eigenvalue.
bool largestEigenvector4(double a[4][4], double out[4]) {
    double v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0, diag = 0;
        for (int i = 0; i < 4; ++i) {
            diag += a[i][i] * a[i][i];
            for (int j = i + 1; j < 4; ++j) off += a[i][j] * a[i][j];
        }
        if (!(off > 1e-30 * (diag + off))) break;
        for (int p = 0; p < 3; ++p)
            for (int q = p + 1; q < 4; ++q) {
                if (a[p][q] == 0) continue;
                const double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), sn = t * c;
                for (int k = 0; k < 4; ++k) { // A = A J
                    const double akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - sn * akq;
                    a[k][q] = sn * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) { // A = J^T A
                    const double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - sn * aqk;
                    a[q][k] = sn * apk + c * aqk;
                }
                for (int k = 0; k < 4; ++k) {
                    const double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - sn * vkq;
                    v[k][q] = sn * vkp + c * vkq;
                }
            }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i) if (a[i][i] > a[best][best]) best = i;
    double norm = 0;
    for (int k = 0; k < 4; ++k) { out[k] = v[k][best]; norm += out[k] * out[k]; }
    if (!(norm > 0) || !std::isfinite(norm)) return false;
    norm = std::sqrt(norm);
    for (int k = 0; k < 4; ++k) out[k] /= norm;
    return true;
}

/// from, to: count xyz triples each, in one-to-one correspondence. When fixedScale is true, s = 1.
bool fitRigid(const double *from, const double *to, size_t count, bool fixedScale, Fit &fit) {
    if (count < 3) return false;
    double cf[3] = {0, 0, 0}, ct[3] = {0, 0, 0};
    for (size_t i = 0; i < count; ++i)
        for (int k = 0; k < 3; ++k) { cf[k] += from[i * 3 + k]; ct[k] += to[i * 3 + k]; }
    for (int k = 0; k < 3; ++k) { cf[k] /= count; ct[k] /= count; }

    // Cross-covariance S[a][b] = sum of from'_a to'_b, plus the spread of from.
    double S[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, spread = 0;
    for (size_t i = 0; i < count; ++i) {
        const double f[3] = {from[i * 3] - cf[0], from[i * 3 + 1] - cf[1], from[i * 3 + 2] - cf[2]};
        const double t[3] = {to[i * 3] - ct[0], to[i * 3 + 1] - ct[1], to[i * 3 + 2] - ct[2]};
        for (int a = 0; a < 3; ++a) {
            spread += f[a] * f[a];
            for (int b = 0; b < 3; ++b) S[a][b] += f[a] * t[b];
        }
    }
    if (!(spread > 0)) return false;

    double N[4][4] = {
        {S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
        {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
        {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
        {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
    double q[4];
    if (!largestEigenvector4(N, q)) return false;
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    fit.R[0][0] = w * w + x * x - y * y - z * z; fit.R[0][1] = 2 * (x * y - w * z); fit.R[0][2] = 2 * (x * z + w * y);
    fit.R[1][0] = 2 * (x * y + w * z); fit.R[1][1] = w * w - x * x + y * y - z * z; fit.R[1][2] = 2 * (y * z - w * x);
    fit.R[2][0] = 2 * (x * z - w * y); fit.R[2][1] = 2 * (y * z + w * x); fit.R[2][2] = w * w - x * x - y * y + z * z;

    fit.s = 1;
    if (!fixedScale) {
        // Scale minimizing the residual: sum of to' . (R from') / sum of |from'|^2.
        double numerator = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) numerator += fit.R[b][a] * S[a][b];
        const double s = numerator / spread;
        if (s > 0 && std::isfinite(s)) fit.s = s;
    }
    for (int r = 0; r < 3; ++r)
        fit.T[r] = ct[r] - fit.s * (fit.R[r][0] * cf[0] + fit.R[r][1] * cf[1] + fit.R[r][2] * cf[2]);
    for (int r = 0; r < 3; ++r)
        if (!std::isfinite(fit.T[r])) return false;
    return true;
}

void store(const Fit &fit, SAResult *r) {
    setIdentity(r);
    r->scale = fit.s;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) r->matrix[col * 4 + row] = fit.s * fit.R[row][col];
        r->matrix[12 + row] = fit.T[row];
    }
}

// ---------------------------------------------------------------------------------------------
// Uniform mesh surface sampling: triangles are drawn weighted by area, points uniformly within each. Output is xyz in
// the common frame.
// Areas are computed in storage coordinates (the transform is only rotation, translation and uniform scale, so area
// ratios are preserved). Fixed seed, reproducible results.
// ---------------------------------------------------------------------------------------------

std::vector<double> sampleMeshSurface(const void *vertices, size_t count, size_t stride, const double m[16],
                                      const uint32_t *indices, size_t indexCount, size_t samples,
                                      std::vector<double> *normals = nullptr) {
    const auto *base = static_cast<const unsigned char *>(vertices);
    auto vertex = [&](uint32_t i, double out[3]) {
        float p[3];
        std::memcpy(p, base + static_cast<size_t>(i) * stride, sizeof(p));
        out[0] = p[0]; out[1] = p[1]; out[2] = p[2];
    };
    const size_t triangles = indexCount / 3;
    std::vector<double> cumulative(triangles);
    double total = 0;
    size_t last = 0; // the last triangle that counts
    for (size_t t = 0; t < triangles; ++t) {
        const uint32_t *v = indices + t * 3;
        if (v[0] < count && v[1] < count && v[2] < count) {
            double a[3], b[3], c[3];
            vertex(v[0], a); vertex(v[1], b); vertex(v[2], c);
            const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            const double nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
            const double area = 0.5 * std::sqrt(nx * nx + ny * ny + nz * nz);
            if (std::isfinite(area) && area > 0) { total += area; last = t; }
        }
        cumulative[t] = total;
    }
    std::vector<double> out;
    if (!(total > 0)) return out;
    out.reserve(samples * 3);
    std::mt19937_64 rng(0x5CA9A116ull);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (size_t k = 0; k < samples; ++k) {
        const double target = unit(rng) * total;
        size_t t = static_cast<size_t>(std::upper_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin());
        if (t >= triangles) t = last;
        const uint32_t *v = indices + t * 3;
        double a[3], b[3], c[3];
        vertex(v[0], a); vertex(v[1], b); vertex(v[2], c);
        // Uniform barycentric coordinates: (1 - sqrt(r1), sqrt(r1) (1 - r2), sqrt(r1) r2).
        const double root = std::sqrt(unit(rng)), r2 = unit(rng);
        const double wa = 1 - root, wb = root * (1 - r2), wc = root * r2;
        const double x = wa * a[0] + wb * b[0] + wc * c[0], y = wa * a[1] + wb * b[1] + wc * c[1],
                     z = wa * a[2] + wb * b[2] + wc * c[2];
        out.push_back(m[0] * x + m[4] * y + m[8] * z + m[12]);
        out.push_back(m[1] * x + m[5] * y + m[9] * z + m[13]);
        out.push_back(m[2] * x + m[6] * y + m[10] * z + m[14]);
        if (normals) {
            // Normal of the containing triangle (by vertex winding), transformed to the common frame and normalized.
            const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            const double nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
            double w[3] = {m[0] * nx + m[4] * ny + m[8] * nz, m[1] * nx + m[5] * ny + m[9] * nz, m[2] * nx + m[6] * ny + m[10] * nz};
            const double l = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            for (int k = 0; k < 3; ++k) normals->push_back(l > 0 ? w[k] / l : 0.0);
        }
    }
    return out;
}

} // namespace

extern "C" SAICPParams sa_icp_default_params(void) {
    // Defaults: converge on RMS change, threshold 1e-5, at most 50,000 samples, 100% overlap.
    SAICPParams p;
    p.convergence_type = 0;
    p.min_rms_decrease = 1.0e-5;
    p.max_iterations = 20;
    p.sampling_limit = 50000;
    p.final_overlap_ratio = 1.0;
    p.adjust_scale = 0;
    p.filter_out_farthest_points = 0;
    p.max_thread_count = 0;
    p.method = 1;
    p.initial_gate = 0;
    p.min_point_count = 0;
    return p;
}

// ---------------------------------------------------------------------------------------------
// ICP.
//
// The reference is indexed once (mesh: triangle BVH; point cloud: vertex k-d tree), and each iteration only queries
// closest points. Pairs are trimmed by overlap ratio, a rigid transform is fitted with Horn's method, and iteration
// stops once RMS no longer drops noticeably.
// ---------------------------------------------------------------------------------------------

namespace {

using RefTree = scanalign::KDTree3<float>;

struct V3 { double x, y, z; };
inline bool isFinite(V3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }
inline V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 mul(V3 a, double k) { return {a.x * k, a.y * k, a.z * k}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Closest point on a triangle (Ericson, "Real-Time Collision Detection", 5.1.5).
V3 closestOnTriangle(V3 p, V3 a, V3 b, V3 c) {
    const V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const V3 bp = sub(p, b);
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return add(a, mul(ab, d1 / (d1 - d3)));
    const V3 cp = sub(p, c);
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return add(a, mul(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    const double denom = va + vb + vc;
    if (!(std::abs(denom) > 0)) return a; // degenerate triangle
    return add(a, add(mul(ab, vb / denom), mul(ac, vc / denom)));
}

/// Closest-point index of the reference object: built once, safe to query from multiple threads afterwards.
/// Mesh: BVH over triangles, queries return the true closest point on the surface.
/// Point cloud: k-d tree of the vertices. Queries that ask for a normal get the closest point on the surface the
/// vertices were sampled from, as far as it can be told from their neighbours; other queries get the closest vertex.
struct ReferenceIndex {
    struct Node {
        float lo[3], hi[3];
        uint32_t first; // leaf: start index into triangles; internal node: left child (right child = first + 1)
        uint32_t count; // number of triangles in a leaf; 0 means internal node
    };
    static constexpr uint32_t kLeafSize = 8;

    std::vector<float> points;       // common frame, xyz
    bool allFinite = true;           // no invalid points among them (see isFinite)
    const uint32_t *indices = nullptr;
    size_t triangleCount = 0;
    std::vector<uint32_t> triangles; // triangle indices in BVH leaves
    std::vector<Node> nodes;
    std::atomic<uint32_t> nodeCount{0};
    std::unique_ptr<RefTree> tree;

    /// Point cloud: the surface around a vertex (see LocalPlane). reach = 0: there is none (single points, points in a
    /// row).
    struct Plane { float normal[3], offset, reach; };
    size_t neighbours = scanalign::kNeighbours; // to fit them from
    double maxReach = 0;
    // An alignment comes back to the same vertices in every iteration, so the planes are kept once they are fitted. Each
    // vertex has a slot for that; in large clouds several of them share one, which belongs to whichever comes first.
    struct Slot {
        std::atomic<uint64_t> owner; // vertex index + 1; 0: free
        Plane plane;
    };
    static constexpr uint64_t kBeingWritten = ~uint64_t(0);
    static constexpr int kMostSlotsLog2 = 20;
    std::unique_ptr<Slot[]> slots;
    bool sharedSlots = false;

    bool isCloud() const { return triangles.empty(); }

    Plane planeAt(uint32_t i) const {
        Slot &slot = slots[sharedSlots ? (i * 2654435769u) >> (32 - kMostSlotsLog2) : i];
        const uint64_t owner = slot.owner.load(std::memory_order_acquire);
        if (owner == uint64_t(i) + 1) return slot.plane; // never changes again
        Plane plane{};
        scanalign::LocalPlane fit;
        if (scanalign::fitLocalPlane(*tree, points.data(), &points[static_cast<size_t>(i) * 3], neighbours, fit)) {
            for (int k = 0; k < 3; ++k) plane.normal[k] = static_cast<float>(fit.normal[k]);
            plane.offset = static_cast<float>(fit.offset);
            plane.reach = static_cast<float>(fit.reach);
        }
        uint64_t expected = 0;
        if (owner == 0 && slot.owner.compare_exchange_strong(expected, kBeingWritten, std::memory_order_relaxed)) {
            slot.plane = plane;
            slot.owner.store(uint64_t(i) + 1, std::memory_order_release);
        }
        return plane;
    }

    V3 point(uint32_t i) const { return {points[i * 3], points[i * 3 + 1], points[i * 3 + 2]}; }
    float centroid(uint32_t t, int axis) const {
        const uint32_t *v = indices + static_cast<size_t>(t) * 3;
        return points[v[0] * 3 + axis] + points[v[1] * 3 + axis] + points[v[2] * 3 + axis];
    }

    void buildNode(uint32_t node, uint32_t begin, uint32_t end, int parallelDepth) {
        Node &n = nodes[node];
        for (int a = 0; a < 3; ++a) { n.lo[a] = std::numeric_limits<float>::max(); n.hi[a] = std::numeric_limits<float>::lowest(); }
        float clo[3] = {n.lo[0], n.lo[1], n.lo[2]}, chi[3] = {n.hi[0], n.hi[1], n.hi[2]};
        for (uint32_t k = begin; k < end; ++k) {
            const uint32_t *v = indices + static_cast<size_t>(triangles[k]) * 3;
            for (int c = 0; c < 3; ++c)
                for (int a = 0; a < 3; ++a) {
                    const float x = points[v[c] * 3 + a];
                    n.lo[a] = std::min(n.lo[a], x);
                    n.hi[a] = std::max(n.hi[a], x);
                }
            for (int a = 0; a < 3; ++a) {
                const float x = centroid(triangles[k], a);
                clo[a] = std::min(clo[a], x);
                chi[a] = std::max(chi[a], x);
            }
        }
        if (end - begin <= kLeafSize) { n.first = begin; n.count = end - begin; return; }
        int axis = 0;
        for (int a = 1; a < 3; ++a) if (chi[a] - clo[a] > chi[axis] - clo[axis]) axis = a;
        const uint32_t mid = begin + (end - begin) / 2;
        std::nth_element(triangles.begin() + begin, triangles.begin() + mid, triangles.begin() + end,
                         [&](uint32_t a, uint32_t b) { return centroid(a, axis) < centroid(b, axis); });
        const uint32_t left = nodeCount.fetch_add(2);
        n.first = left;
        n.count = 0;
        if (parallelDepth > 0 && end - begin > 100000) {
            std::thread other([&, left, begin, mid] { buildNode(left, begin, mid, parallelDepth - 1); });
            buildNode(left + 1, mid, end, parallelDepth - 1);
            other.join();
        } else {
            buildNode(left, begin, mid, 0);
            buildNode(left + 1, mid, end, 0);
        }
    }

    /// surface: whether queries will ask for normals (only matters for point clouds).
    /// Returns false if there is nothing to index: not a single valid triangle or vertex.
    bool build(unsigned threads, bool surface = true) {
        size_t n = points.size() / 3;
        if (indices && triangleCount > 0) {
            // Skip triangles with out-of-range indices or invalid vertices.
            auto usable = [&](uint32_t i) { return i < n && (allFinite || isFinite(&points[static_cast<size_t>(i) * 3])); };
            triangles.reserve(triangleCount);
            for (size_t t = 0; t < triangleCount; ++t) {
                const uint32_t *v = indices + t * 3;
                if (usable(v[0]) && usable(v[1]) && usable(v[2])) triangles.push_back(static_cast<uint32_t>(t));
            }
        }
        if (!triangles.empty()) {
            // Median split, at most 8 triangles per leaf: node count stays within half the triangle count (plus some margin).
            nodes.resize(triangles.size() / 2 + 64);
            nodeCount = 1;
            int depth = 0;
            while ((1u << depth) < threads) ++depth;
            buildNode(0, 0, static_cast<uint32_t>(triangles.size()), depth);
            return true;
        }
        if (!allFinite) {
            size_t kept = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!isFinite(&points[i * 3])) continue;
                for (int a = 0; a < 3; ++a) points[kept * 3 + a] = points[i * 3 + a];
                ++kept;
            }
            points.resize(kept * 3);
            n = kept;
        }
        if (n == 0) return false;
        const float *source = points.data();
        tree.reset(new RefTree(n, [source](size_t i, size_t d) { return source[i * 3 + d]; }, 16, threads));
        if (!surface) return true;
        sharedSlots = n > (size_t(1) << kMostSlotsLog2);
        slots.reset(new Slot[sharedSlots ? size_t(1) << kMostSlotsLog2 : n]());
        neighbours = scanalign::neighboursForNoise(*tree, source, n);
        // Upper limit for the reach, from a few hundred vertices all over the cloud. Queries have to look that much
        // farther than the distance they are interested in, so stray points far from everything must not set it.
        std::vector<double> reaches;
        for (size_t k = 0, probes = std::min<size_t>(n, 512); k < probes; ++k) {
            const Plane plane = planeAt(static_cast<uint32_t>(k * (n / probes)));
            if (plane.reach > 0) reaches.push_back(plane.reach);
        }
        if (!reaches.empty()) {
            const size_t high = reaches.size() * 9 / 10;
            std::nth_element(reaches.begin(), reaches.begin() + high, reaches.end());
            maxReach = 2 * reaches[high];
        }
        return true;
    }

    static double boxDistance(const Node &n, V3 p) {
        const double q[3] = {p.x, p.y, p.z};
        double d = 0;
        for (int a = 0; a < 3; ++a) {
            const double e = q[a] < n.lo[a] ? n.lo[a] - q[a] : (q[a] > n.hi[a] ? q[a] - n.hi[a] : 0.0);
            d += e * e;
        }
        return d;
    }

    /// Closest point and its squared distance.
    /// limit: only look for squared distances below it (if none is found, squareDistance stays at limit).
    /// side: if non-null, reports which side of the closest triangle p lies on (+1 normal side, -1 back). When the closest
    /// point lies on an edge or vertex and several faces are equally close, the face whose normal best agrees with the
    /// direction "closest point -> p" decides, so the sign does not flicker along edges.
    /// normal: if non-null, receives the unit normal there (zero if there is none). A point cloud does not know its
    /// outside, so its normals point to either side: see isCloud().
    V3 closest(V3 p, double &squareDistance, double limit = std::numeric_limits<double>::max(), int *side = nullptr,
               V3 *normal = nullptr) const {
        if (normal) *normal = V3{0, 0, 0};
        if (isCloud()) {
            if (side) *side = 1;
            const bool onSurface = normal && slots;
            uint32_t nearest = 0;
            float d2 = 0;
            const float query[3] = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
            // The surface may be within the limit where the closest vertex is not: look farther by the spacing of the points.
            const double bound = onSurface ? limit + maxReach * maxReach : limit;
            const float farthest = std::numeric_limits<float>::max();
            if (!tree->nearestWithin(query, bound < farthest ? static_cast<float>(bound) : farthest, nearest, d2)) {
                squareDistance = limit;
                return p;
            }
            const V3 q = point(nearest), offset = sub(p, q);
            const double direct = dot(offset, offset);
            const Plane plane = onSurface ? planeAt(nearest) : Plane{};
            if (plane.reach > 0) {
                const V3 n{plane.normal[0], plane.normal[1], plane.normal[2]};
                const double height = dot(n, offset), along = height - plane.offset;
                const double reach = std::min<double>(plane.reach, maxReach);
                *normal = n;
                if (direct - height * height <= reach * reach) {
                    squareDistance = std::min(limit, along * along);
                    return sub(p, mul(n, along));
                }
            }
            squareDistance = std::min(limit, direct);
            return q;
        }
        V3 best = p;
        double bestD = limit;
        uint32_t bestTriangle = 0xFFFFFFFFu;
        double bestFacing = -1; // |n . (p - q)|^2 / |n|^2, only used when side is non-null
        double facingSign = 1;
        struct Entry { uint32_t node; double distance; };
        Entry stack[96];
        int top = 0;
        stack[top++] = {0, boxDistance(nodes[0], p)};
        while (top > 0) {
            const Entry e = stack[--top];
            if (e.distance > bestD || (!side && e.distance >= bestD)) continue;
            const Node &n = nodes[e.node];
            if (n.count > 0) {
                for (uint32_t k = n.first; k < n.first + n.count; ++k) {
                    const uint32_t *v = indices + static_cast<size_t>(triangles[k]) * 3;
                    const V3 pa = point(v[0]), pb = point(v[1]), pc = point(v[2]);
                    const V3 q = closestOnTriangle(p, pa, pb, pc);
                    const double d = dot(sub(q, p), sub(q, p));
                    if (!side) {
                        if (d < bestD) { bestD = d; best = q; bestTriangle = triangles[k]; }
                        continue;
                    }
                    const double tolerance = bestD * 1e-6 + 1e-12;
                    if (d > bestD + tolerance) continue;
                    const V3 e1 = sub(pb, pa), e2 = sub(pc, pa);
                    const V3 normal{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
                    const double nn = dot(normal, normal);
                    if (!(nn > 0)) continue; // degenerate faces don't take part
                    const double along = dot(normal, sub(p, q));
                    const double facing = along * along / nn;
                    if (d < bestD - tolerance || facing > bestFacing) {
                        bestFacing = facing;
                        facingSign = along < 0 ? -1 : 1;
                    }
                    if (d < bestD) { bestD = d; best = q; bestTriangle = triangles[k]; }
                }
                continue;
            }
            const double dl = boxDistance(nodes[n.first], p), dr = boxDistance(nodes[n.first + 1], p);
            // Push the nearer child last so it is processed first.
            if (dl < dr) {
                if (dr <= bestD && top < 95) stack[top++] = {n.first + 1, dr};
                if (dl <= bestD && top < 95) stack[top++] = {n.first, dl};
            } else {
                if (dl <= bestD && top < 95) stack[top++] = {n.first, dl};
                if (dr <= bestD && top < 95) stack[top++] = {n.first + 1, dr};
            }
        }
        squareDistance = bestD;
        if (normal && bestTriangle != 0xFFFFFFFFu) {
            const uint32_t *v = indices + static_cast<size_t>(bestTriangle) * 3;
            const V3 pa = point(v[0]), e1 = sub(point(v[1]), pa), e2 = sub(point(v[2]), pa);
            const V3 n{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
            const double length = std::sqrt(dot(n, n));
            if (length > 0) *normal = mul(n, 1 / length);
        }
        if (side) *side = facingSign < 0 ? -1 : 1;
        return best;
    }
};

template <class F> void parallelChunks(size_t count, unsigned threads, F body) {
    threads = std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>((count + 4095) / 4096)));
    if (threads == 1) { body(0, count); return; }
    std::vector<std::thread> pool;
    const size_t step = (count + threads - 1) / threads;
    for (unsigned t = 0; t < threads; ++t) {
        const size_t lo = t * step, hi = std::min(count, lo + step);
        if (lo >= hi) break;
        pool.emplace_back([=] { body(lo, hi); });
    }
    for (auto &th : pool) th.join();
}

// Column-major 4x4: out = a * b
void multiply4(const double a[16], const double b[16], double out[16]) {
    double r[16];
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            double v = 0;
            for (int k = 0; k < 4; ++k) v += a[k * 4 + row] * b[c * 4 + k];
            r[c * 4 + row] = v;
        }
    std::memcpy(out, r, sizeof(r));
}

} // namespace


namespace {

// 6x6 symmetric positive definite system (Cholesky). Returns false on failure.
bool solve6(double A[6][6], const double b[6], double x[6]) {
    double L[6][6] = {};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j <= i; ++j) {
            double sum = A[i][j];
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(sum > 0)) return false;
                L[i][i] = std::sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
        y[i] = sum / L[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < 6; ++k) sum -= L[k][i] * x[k];
        x[i] = sum / L[i][i];
    }
    return true;
}

/// Closest point on the reference: (p, squared distance: in: search limit, out: distance, normal, oriented). normal and
/// oriented may be null together; oriented becomes false if the normal may point to either side (point clouds).
using ClosestPoint = std::function<V3(V3, double &, V3 *, bool *)>;

/// Where the moving object's sample points come from: normals of a mesh point to its outside, those of a point cloud to
/// either side, and may be missing (zero).
enum class Sampled { mesh, cloud, cloudWithoutNormals };

/// Do the two surfaces of a pair face the same way (within 60 degrees)? As far as that is known.
inline bool sameFacing(V3 moving, Sampled sampled, V3 reference, bool referenceOriented) {
    const double c = dot(moving, reference);
    if (sampled == Sampled::mesh) return (referenceOriented ? c : std::abs(c)) > 0.5;
    return std::abs(c) > 0.5 || dot(moving, moving) < 0.5;
}

/// Robust point-to-plane ICP (method = 1).
///
/// Each iteration: closest points -> drop pairs beyond the reference surface boundary (large angle between the
/// closest-point direction and the face normal) -> trim by overlap ratio ->
/// estimate the noise level from the small residuals, lowering it only gradually, and weight each pair with Tukey's
/// biweight (large residuals are automatically down-weighted to 0) ->
/// solve the linearized point-to-plane least squares (Chen & Medioni 1992; small-angle linearization per Low 2004)
/// for one rigid-transform step.
/// Stops when the step becomes negligible. Pairs without a reference normal (points of a cloud that do not lie on a
/// surface) are treated as point-to-point.
SAStatus icpRobustRun(const std::vector<double> &source, const std::vector<double> &sourceNormals, Sampled sampled, unsigned threads,
                      const SAICPParams *in, Progress &callback,
                      SAIteration iteration_callback, void *context,
                      const ClosestPoint &closestPoint, SAResult *result,
                      double gateFraction, double *finalSigma) {
    const size_t count = source.size() / 3;
    const bool byIterations = in->convergence_type == 1;
    const unsigned maxIterations = byIterations ? std::max<unsigned>(in->max_iterations, 1) : 300;
    const bool haveSourceNormals = sampled != Sampled::cloudWithoutNormals;
    const double overlap = std::min(std::max(in->final_overlap_ratio, 0.01), 1.0);

    // Object size: converts "how much it rotated" into "how far the farthest point moved".
    V3 centre{0, 0, 0};
    for (size_t i = 0; i < count; ++i) centre = add(centre, V3{source[i * 3], source[i * 3 + 1], source[i * 3 + 2]});
    centre = mul(centre, 1.0 / count);
    double radius = 0;
    for (size_t i = 0; i < count; ++i) {
        const V3 d = sub(V3{source[i * 3], source[i * 3 + 1], source[i * 3 + 2]}, centre);
        radius = std::max(radius, dot(d, d));
    }
    radius = std::sqrt(radius);
    if (!(radius > 0)) return SA_INVALID_INPUT;

    double transform[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::vector<double> current(count * 3), closest(count * 3), normals(count * 3), squareDistances(count), residual(count);
    std::vector<uint8_t> usable(count);
    std::vector<uint32_t> kept;
    std::vector<double> sorted;
    std::atomic<bool> failed{false};
    double finalRMS = 0;
    size_t finalCount = 0;
    unsigned smallSteps = 0;
    double previousSigma = 0;
    // Pair distance gate: only points this close to the reference surface take part; tightened each iteration toward a
    // few times the noise level.
    double gate = in->initial_gate > 0 ? in->initial_gate : radius * gateFraction;
    std::vector<std::array<double, 16>> history; // poses of the previous iterations, to detect "jittering in place"
    double wander = std::numeric_limits<double>::infinity(); // how far the farthest point is from where it was 8 iterations ago
    const double gateFloor = radius * 1e-7;
    const double startGate = gate;

    // Debug: if the environment variable SCANALIGN_TRACE is set, print one line at the end of each pass (iterations, gate
    // widenings, time, final gate / noise / point count).
    static const bool trace = std::getenv("SCANALIGN_TRACE") != nullptr;
    const auto traceStart = std::chrono::steady_clock::now();
    unsigned traceIterations = 0, traceWidenings = 0;
    double traceSigma = 0, traceQuery = 0;
    struct TraceLine {
        bool on; void *context; double fraction; const double &radius, &gate, &sigma, &query; const unsigned &iterations, &widenings;
        const size_t &used; std::chrono::steady_clock::time_point start;
        ~TraceLine() {
            if (!on) return;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::fprintf(stderr, "ICPTRACE %p gate ratio %.4f radius %.2f: %u iterations, widened %u times, %.2f s (query %.2f), gate %.4f, sigma %.4f, points %zu\n",
                         context, fraction, radius, iterations, widenings, s, query, gate, sigma, used);
        }
    } traceLine{trace, context, gateFraction, radius, gate, traceSigma, traceQuery, traceIterations, traceWidenings, finalCount, traceStart};

    for (unsigned iteration = 0;; ++iteration) {
        traceIterations = iteration;
        if (callback.isCancelRequested()) return SA_CANCELLED;
        const double *m = transform;
        // Only close pairs count: the closest-point query only searches within the gate. If too few pairs fall within the
        // gate (the objects start fairly far apart), widen the gate and search again.
        const size_t minimumPairs = std::max<size_t>(12, count / 500);
        for (;;) {
            const double limit2 = gate * gate;
            const auto queryStart = std::chrono::steady_clock::now();
            parallelChunks(count, threads, [&](size_t lo, size_t hi) {
                try {
                    for (size_t i = lo; i < hi; ++i) {
                        const double x = source[i * 3], y = source[i * 3 + 1], z = source[i * 3 + 2];
                        const V3 p{m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
                                   m[2] * x + m[6] * y + m[10] * z + m[14]};
                        V3 n{0, 0, 0};
                        bool oriented = true;
                        squareDistances[i] = limit2;
                        const V3 q = closestPoint(p, squareDistances[i], &n, &oriented);
                        current[i * 3] = p.x; current[i * 3 + 1] = p.y; current[i * 3 + 2] = p.z;
                        closest[i * 3] = q.x; closest[i * 3 + 1] = q.y; closest[i * 3 + 2] = q.z;
                        normals[i * 3] = n.x; normals[i * 3 + 1] = n.y; normals[i * 3 + 2] = n.z;
                        const V3 offset = sub(p, q);
                        const bool hasNormal = dot(n, n) > 0.5;
                        const double along = hasNormal ? dot(n, offset) : std::sqrt(squareDistances[i]);
                        residual[i] = along;
                        // When the closest point is inside a face, the direction "point -> closest point" is the face normal. A large
                        // deviation means the closest point lies on the edge of the reference surface,
                        // i.e. the point is actually outside the reference surface and should not take part.
                        bool ok = !hasNormal || along * along >= 0.25 * squareDistances[i];
                        if (ok && hasNormal && haveSourceNormals) {
                            // Both faces must face the same way (within 60 degrees): the two sides of a thin plate, or a shell and the structure
                            // behind it, must not be paired.
                            const double a = sourceNormals[i * 3], b = sourceNormals[i * 3 + 1], c = sourceNormals[i * 3 + 2];
                            const V3 s{m[0] * a + m[4] * b + m[8] * c, m[1] * a + m[5] * b + m[9] * c, m[2] * a + m[6] * b + m[10] * c};
                            ok = sameFacing(s, sampled, n, oriented);
                        }
                        usable[i] = ok;
                    }
                } catch (...) { failed = true; }
            });
            if (failed) return SA_FAILED;
            traceQuery += std::chrono::duration<double>(std::chrono::steady_clock::now() - queryStart).count();
            kept.clear();
            for (size_t i = 0; i < count; ++i) if (usable[i] && squareDistances[i] < limit2) kept.push_back(static_cast<uint32_t>(i));
            if (kept.size() >= minimumPairs || gate > 4 * radius) break;
            gate *= 2;
            ++traceWidenings;
            // In global alignment (min_point_count > 0): the largest starting gate is 0.08 x radius; if there are still not
            // enough pairs within it, the two surfaces simply don't touch.
            // Widening further makes each iteration's closest-point query ever more expensive (on Lucy, one such pass takes
            // 0.7 s per iteration, and a single pair drags the whole round past the 15 s watchdog).
            if (in->min_point_count > 0 && gate > 0.1 * radius) return SA_FAILED;
        }
        if (kept.size() < 6) return SA_FAILED;
        if (overlap < 1.0) {
            const size_t keep = std::max<size_t>(6, static_cast<size_t>(count * overlap));
            if (keep < kept.size()) {
                std::nth_element(kept.begin(), kept.begin() + keep, kept.end(),
                                 [&](uint32_t a, uint32_t b) { return squareDistances[a] < squareDistances[b]; });
                kept.resize(keep);
            }
        }

        // Noise level: lower quartile of |residual| / 0.3186 (equals the standard deviation for a normal distribution).
        // The lower quartile is used instead of the median
        // because pairs outside the overlap region are still mixed in within the gate; their large residuals would pull the
        // median up.
        sorted.resize(kept.size());
        for (size_t k = 0; k < kept.size(); ++k) sorted[k] = std::abs(residual[kept[k]]);
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 4, sorted.end());
        double sigma = std::max(sorted[sorted.size() / 4] / 0.3186, radius * 1e-9);
        if (sigma < radius * 1e-6) {
            // Noise-free data (CAD vs. CAD): most points already fit exactly, the lower quartile is 0, and the remaining points
            // not yet in place would all be discarded as outliers.
            // In that case use the 90th percentile instead (/ 1.645 equals the standard deviation for a normal distribution).
            const size_t k = std::min(sorted.size() - 1, sorted.size() * 9 / 10);
            std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end());
            sigma = std::max(sorted[k] / 1.645, radius * 1e-9);
        }
        // Far from the goal, most points soon lie on some part of the surface and show small residuals, while only a few
        // still show which way to go. An estimate that followed at once would discard those few as outliers, and the
        // alignment would stop halfway. So it shrinks by at most 30% per iteration, slightly more than the gate does.
        // A fixed number of iterations may be too small for that; there it follows at once.
        const bool sigmaSettled = byIterations || sigma >= 0.7 * previousSigma;
        if (!sigmaSettled) sigma = 0.7 * previousSigma;
        previousSigma = sigma;
        traceSigma = sigma;
        const double cutoff = 4.685 * sigma; // common Tukey biweight constant (95% efficiency under normal noise)

        double A[6][6] = {}, g[6] = {};
        double sumSquares = 0;
        size_t used = 0;
        for (uint32_t i : kept) {
            const double r = residual[i];
            if (std::abs(r) >= cutoff) continue;
            const double u = r / cutoff, w = (1 - u * u) * (1 - u * u);
            const V3 p = sub(V3{current[i * 3], current[i * 3 + 1], current[i * 3 + 2]}, centre);
            const V3 n{normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]};
            sumSquares += squareDistances[i];
            ++used;
            if (dot(n, n) > 0.5) {
                // residual r + omega . (p x n) + t . n
                const double a[6] = {p.y * n.z - p.z * n.y, p.z * n.x - p.x * n.z, p.x * n.y - p.y * n.x, n.x, n.y, n.z};
                for (int row = 0; row < 6; ++row) {
                    g[row] -= w * a[row] * r;
                    for (int col = 0; col <= row; ++col) A[row][col] += w * a[row] * a[col];
                }
            } else {
                // Point-to-point: one row per axis. Residual (p - q)_k + (omega x p)_k + t_k
                const V3 q = sub(V3{closest[i * 3], closest[i * 3 + 1], closest[i * 3 + 2]}, centre);
                const double d[3] = {p.x - q.x, p.y - q.y, p.z - q.z};
                const double rows[3][6] = {{0, p.z, -p.y, 1, 0, 0}, {-p.z, 0, p.x, 0, 1, 0}, {p.y, -p.x, 0, 0, 0, 1}};
                for (int k = 0; k < 3; ++k)
                    for (int row = 0; row < 6; ++row) {
                        g[row] -= w * rows[k][row] * d[k];
                        for (int col = 0; col <= row; ++col) A[row][col] += w * rows[k][row] * rows[k][col];
                    }
            }
        }
        if (used < 6) return SA_FAILED;
        // Pairs whose surfaces barely overlap: once the gate tightens, few points ever fit; the caller will discard them
        // anyway, so stop computing (such pairs often run for hundreds of iterations).
        if (in->min_point_count > 0 && iteration >= 12 && used < in->min_point_count) return SA_FAILED;
        // Likewise only in global alignment (min_point_count > 0): in a pass where the two surfaces cannot fit at all, the
        // noise estimate stays at tens of mm and the gate never comes down,
        // so it wobbles in place for up to 300 iterations (5-15 s per pass on Lucy), and the result is discarded for its
        // large RMS anyway.
        // (1) A pass starting from a large gate (>= 0.05 x radius): if it converges, the gate shrinks 25% per iteration and
        //    reaches a few times the noise within 20 iterations (50 mm -> 0.2 mm on Lucy);
        //    give up if after 24 iterations it is still above 1/4 of its starting value. Passes starting from a small gate
        //    skip this check (their starting value is already close to a few times the noise).
        // (2) Any pass gives up if not converged after 60 iterations (passes that converge on Lucy take at most 34).
        //    The exception is a pair that started almost aligned and only wanders about within the noise, as noisy point
        //    clouds do: it fits, and dropping it would lose a good constraint.
        const bool outOfPatience = in->min_point_count > 0 && iteration >= 60;
        if (in->min_point_count > 0 && startGate >= 0.05 * radius && iteration >= 24 && gate > 0.25 * startGate) return SA_FAILED;
        if (outOfPatience && !(in->initial_gate > 0 && wander < 0.5 * sigma)) return SA_FAILED;
        finalRMS = std::sqrt(sumSquares / used);
        finalCount = used;
        if (iteration_callback) iteration_callback(context, iteration, finalRMS);
        callback.update(std::min(99.0f, 100.0f * (iteration + 1) / std::min<unsigned>(maxIterations, 40)));
        if (iteration >= maxIterations || outOfPatience) break;

        // Unconstrained directions (e.g. a whole plane can slide freely) get a little damping to keep them in place.
        // The three rotation terms have units of length^2, translation 1; damping is scaled to each one's magnitude.
        double trace = 0;
        for (int k = 3; k < 6; ++k) trace += A[k][k];
        for (int row = 0; row < 6; ++row)
            for (int col = row + 1; col < 6; ++col) A[row][col] = A[col][row];
        for (int k = 0; k < 3; ++k) A[k][k] += 1e-9 * trace * radius * radius;
        for (int k = 3; k < 6; ++k) A[k][k] += 1e-9 * trace;
        double x[6];
        if (!solve6(A, g, x)) return SA_FAILED;

        // Small rotation vector -> exact rotation matrix (Rodrigues).
        const double angle = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        if (angle > 1e-15) {
            const double kx = x[0] / angle, ky = x[1] / angle, kz = x[2] / angle;
            const double c = std::cos(angle), s = std::sin(angle), t = 1 - c;
            R[0][0] = t * kx * kx + c;      R[0][1] = t * kx * ky - s * kz; R[0][2] = t * kx * kz + s * ky;
            R[1][0] = t * kx * ky + s * kz; R[1][1] = t * ky * ky + c;      R[1][2] = t * ky * kz - s * kx;
            R[2][0] = t * kx * kz - s * ky; R[2][1] = t * ky * kz + s * kx; R[2][2] = t * kz * kz + c;
        }
        // This step rotates about centre, then translates: p -> R (p - centre) + centre + t
        double step[16] = {R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, 0, 0, 0, 1};
        const double c0[3] = {centre.x, centre.y, centre.z};
        for (int r = 0; r < 3; ++r) step[12 + r] = c0[r] + x[3 + r] - (R[r][0] * c0[0] + R[r][1] * c0[1] + R[r][2] * c0[2]);
        multiply4(step, transform, transform);
        // The rotation centre moves with the object.
        centre = V3{centre.x + x[3], centre.y + x[4], centre.z + x[5]};

        // Roughly how far the farthest point moved in this step. Stop after two consecutive negligible steps.
        const double moved = angle * radius + std::sqrt(x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);
        // Threshold is 0.2% of the noise level: below that it is only jitter from pairs hopping between adjacent triangles.
        const double tolerance = std::max(radius * 1e-8, sigma * 2e-3);
        smallSteps = moved < tolerance ? smallSteps + 1 : 0;
        // The gate tightens with the noise level (at most 25% per iteration, never widening): 7 sigma is slightly wider than
        // Tukey's cutoff (4.685 sigma).
        const double nextGate = std::max(gateFloor, std::min(gate, std::max(0.75 * gate, 7.0 * sigma)));
        const bool settled = sigmaSettled && nextGate > 0.98 * gate;
        gate = nextGate;
        if (finalSigma) *finalSigma = sigma;
        if (!byIterations && smallSteps >= 2 && settled) {
            // Recomputing RMS at the final position is pointless (the change is far below display precision); just finish.
            break;
        }
        // Where points hop between neighbouring triangles or neighbouring points, no step gets small, yet the pose only
        // jitters in place. Stop if the farthest point is less than 2% of the noise level from where it was 8 iterations
        // ago, or if the pose is back at an earlier one: from there on the same iterations would repeat forever.
        std::array<double, 16> now;
        std::memcpy(now.data(), transform, sizeof(transform));
        if (!byIterations && settled) {
            bool inPlace = false;
            for (size_t back = 1; back <= history.size() && !inPlace; ++back) {
                const std::array<double, 16> &old = history[history.size() - back];
                double rotation = 0, shift = 0;
                for (int k = 0; k < 12; ++k) if (k % 4 != 3) rotation += (now[k] - old[k]) * (now[k] - old[k]);
                // displacement of the object centre + farthest-point displacement from rotation
                const double c[3] = {centre.x, centre.y, centre.z};
                for (int r = 0; r < 3; ++r) {
                    double d = now[12 + r] - old[12 + r];
                    for (int k = 0; k < 3; ++k) d += (now[k * 4 + r] - old[k * 4 + r]) * c[k];
                    shift += d * d;
                }
                const double distance = std::sqrt(shift) + radius * std::sqrt(rotation);
                if (back == 8) wander = distance;
                inPlace = distance < (back == 8 ? 0.02 : 1e-5) * sigma;
            }
            if (inPlace) break;
        }
        history.push_back(now);
    }

    double difference = 0;
    for (int k = 0; k < 16; ++k) difference = std::max(difference, std::abs(transform[k] - (k % 5 == 0 ? 1.0 : 0.0)));
    std::memcpy(result->matrix, transform, sizeof(transform));
    result->scale = 1.0;
    result->rms = finalRMS;
    result->point_count = static_cast<uint32_t>(finalCount);
    callback.update(100);
    return difference < 1e-12 ? SA_NOTHING_TO_DO : SA_OK;
}

} // namespace

namespace {

/// Robust ICP entry point: run one pass from each of several initial pair-distance gates and keep the result with
/// "the most tightly fitting points".
///
/// With only partial overlap, a large gate gets pulled off by the non-overlapping parts, while a small gate may miss
/// the true overlap region, and there is no telling in advance
/// which one is right. So try them all and measure with the same ruler: the number of samples within tau (3 x the
/// smallest noise level) of the reference surface with consistent face orientation.
/// At the truly aligned pose almost every point in the overlap is within tau; at a misaligned pose only the few points
/// where the two surfaces intersect are.
SAStatus icpRobust(const std::vector<double> &source, const std::vector<double> &sourceNormals, Sampled sampled, unsigned threads,
                   const SAICPParams *in, Progress &callback,
                   SAIteration iteration_callback, void *context,
                   const ClosestPoint &closestPoint, SAResult *result) {
    const size_t count = source.size() / 3;
    const bool haveNormals = sampled != Sampled::cloudWithoutNormals;
    std::vector<double> fractions = {0.08, 0.025, 0.008, 0.0025};
    if (in->convergence_type == 1) fractions = {0.025}; // with a fixed iteration count, run only one pass
    if (in->initial_gate > 0) fractions = {0};          // absolute gate given (already roughly aligned): one pass only; see icpRobustRun for the gate

    struct Run { SAResult result; double sigma; SAStatus status; size_t score; };
    std::vector<Run> runs;
    for (double fraction : fractions) {
        Run run{};
        setIdentity(&run.result);
        run.sigma = 0;
        run.status = icpRobustRun(source, sourceNormals, sampled, threads, in, callback, iteration_callback, context, closestPoint,
                                  &run.result, fraction, &run.sigma);
        if (run.status == SA_CANCELLED) return SA_CANCELLED;
        if (run.status == SA_OK || run.status == SA_NOTHING_TO_DO) runs.push_back(run);
    }
    if (runs.empty()) return SA_FAILED;
    if (runs.size() > 1) {
        double tau = std::numeric_limits<double>::max();
        for (const Run &run : runs) if (run.sigma > 0) tau = std::min(tau, 3 * run.sigma);
        std::vector<uint8_t> hit(count);
        for (Run &run : runs) {
            const double *m = run.result.matrix;
            const double limit2 = 9 * tau * tau;
            parallelChunks(count, threads, [&](size_t lo, size_t hi) {
                for (size_t i = lo; i < hi; ++i) {
                    const double x = source[i * 3], y = source[i * 3 + 1], z = source[i * 3 + 2];
                    const V3 p{m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
                               m[2] * x + m[6] * y + m[10] * z + m[14]};
                    V3 n{0, 0, 0};
                    bool oriented = true;
                    double d2 = limit2;
                    const V3 q = closestPoint(p, d2, &n, &oriented);
                    bool ok = d2 < limit2;
                    if (ok && dot(n, n) > 0.5) {
                        const double along = dot(n, sub(p, q));
                        ok = std::abs(along) < tau && along * along >= 0.25 * d2;
                        if (ok && haveNormals) {
                            const double a = sourceNormals[i * 3], b = sourceNormals[i * 3 + 1], c = sourceNormals[i * 3 + 2];
                            const V3 s{m[0] * a + m[4] * b + m[8] * c, m[1] * a + m[5] * b + m[9] * c, m[2] * a + m[6] * b + m[10] * c};
                            ok = sameFacing(s, sampled, n, oriented);
                        }
                    } else if (ok) {
                        ok = d2 < tau * tau;
                    }
                    hit[i] = ok;
                }
            });
            run.score = 0;
            for (size_t i = 0; i < count; ++i) run.score += hit[i];
        }
    }
    const Run *best = &runs[0];
    for (const Run &run : runs) if (run.score > best->score) best = &run;
    *result = best->result;
    callback.update(100);
    return best->status;
}

/// Narrows `candidates` down to a random selection of `limit` of them (without replacement, fixed seed); no change if
/// there are at most that many. If `total` is larger than `limit`, up to that many are kept, `limit` random ones first.
void selectPoints(std::vector<uint32_t> &candidates, size_t limit, size_t total = 0) {
    const size_t count = candidates.size();
    if (count <= limit) return;
    const size_t size = std::min(count, std::max(limit, total));
    std::mt19937 rng(20240229u);
    for (size_t i = 0; i < size; ++i) { // the first steps of Fisher-Yates
        std::uniform_int_distribution<size_t> pick(i, count - 1);
        std::swap(candidates[i], candidates[pick(rng)]);
    }
    candidates.resize(size);
}

/// Sample points of a moving point cloud, xyz in the common frame: up to `limit` of its vertices (valid ones, see
/// isFinite).
/// With normals, each vertex is replaced by the point of the surface it belongs to (the same as what
/// ReferenceIndex::closest does on the other side), and its normal is stored: to either side, zero where there is none.
void sampleCloud(const void *vertices, size_t count, size_t stride, const double m[16], size_t limit, unsigned threads,
                 std::vector<double> &points, std::vector<double> *normals) {
    // The surface is estimated from ten times as many vertices as are needed, not from all of them: that is dense enough,
    // and a cloud of many million points takes no longer than a small one.
    const auto *base = static_cast<const unsigned char *>(vertices);
    std::vector<uint32_t> order;
    order.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        float p[3];
        std::memcpy(p, base + i * stride, sizeof(p));
        if (isFinite(p)) order.push_back(static_cast<uint32_t>(i));
    }
    selectPoints(order, limit, normals ? 10 * limit : 0);
    const size_t wanted = std::min(order.size(), limit);
    std::vector<float> local(order.size() * 3);
    for (size_t i = 0; i < order.size(); ++i) std::memcpy(&local[i * 3], base + static_cast<size_t>(order[i]) * stride, 3 * sizeof(float));
    points.resize(wanted * 3);
    auto place = [&](size_t i, double x, double y, double z) {
        for (int r = 0; r < 3; ++r) points[i * 3 + r] = m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r];
    };
    if (!normals) {
        for (size_t i = 0; i < wanted; ++i) place(i, local[i * 3], local[i * 3 + 1], local[i * 3 + 2]);
        return;
    }
    normals->assign(wanted * 3, 0);
    const RefTree tree(order.size(), [&](size_t i, size_t d) { return local[i * 3 + d]; }, 16, threads);
    const size_t neighbours = scanalign::neighboursForNoise(tree, local.data(), order.size());
    parallelChunks(wanted, threads, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
            const float *p = &local[i * 3];
            scanalign::LocalPlane plane;
            if (!scanalign::fitLocalPlane(tree, local.data(), p, neighbours, plane)) { place(i, p[0], p[1], p[2]); continue; }
            const double *n = plane.normal;
            place(i, p[0] + n[0] * plane.offset, p[1] + n[1] * plane.offset, p[2] + n[2] * plane.offset);
            double w[3], length = 0;
            for (int r = 0; r < 3; ++r) { w[r] = m[r] * n[0] + m[4 + r] * n[1] + m[8 + r] * n[2]; length += w[r] * w[r]; }
            length = std::sqrt(length);
            if (length > 0) for (int r = 0; r < 3; ++r) (*normals)[i * 3 + r] = w[r] / length;
        }
    });
}

/// ICP main loop. The caller prepares the reference: prepare is called once after sampling (builds the index; returns
/// false if there is nothing to index),
/// closestPoint returns the closest point to a point in the common frame and its squared distance; it is called from
/// multiple threads concurrently.
SAStatus icpImpl(const void *data_vertices, size_t data_count, size_t data_stride,
                 const double data_to_common[16], const uint32_t *data_indices, size_t data_index_count,
                 const SAICPParams *in, SAProgress progress, SAIteration iteration_callback, void *context,
                 SAResult *result, const std::function<bool(unsigned)> &prepare,
                 const ClosestPoint &closestPoint) {
    if (!result) return SA_INVALID_INPUT;
    setIdentity(result);
    auto finish = [&](SAStatus s) { result->status = s; return s; };
    if (!data_vertices || !in || data_count < 3 || data_stride < 12 || !data_to_common || data_count > 0xFFFFFFFFull) {
        return finish(SA_INVALID_INPUT);
    }

    try {
        Progress callback(progress, context);
        const unsigned threads = in->max_thread_count > 0 ? static_cast<unsigned>(in->max_thread_count)
                                                          : std::max(1u, std::thread::hardware_concurrency());

        // Moving object: sample points on its surface.
        const bool robust = in->method == 1 && in->adjust_scale == 0;
        const size_t limit = std::max<size_t>(in->sampling_limit, 1000);
        std::vector<double> source; // xyz, common frame
        std::vector<double> sourceNormals; // one-to-one with source; empty when a point cloud has no normals
        Sampled sampled = Sampled::mesh;
        if (data_indices && data_index_count >= 3) {
            std::vector<double> all, allNormals;
            all = sampleMeshSurface(data_vertices, data_count, data_stride, data_to_common, data_indices, data_index_count,
                                    kSampledPointsOnDataMesh, &allNormals);
            if (callback.isCancelRequested()) return finish(SA_CANCELLED);
            std::vector<uint32_t> order(all.size() / 3);
            for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
            selectPoints(order, limit);
            source.reserve(order.size() * 3);
            sourceNormals.reserve(order.size() * 3);
            for (uint32_t i : order)
                for (int k = 0; k < 3; ++k) {
                    source.push_back(all[static_cast<size_t>(i) * 3 + k]);
                    sourceNormals.push_back(allNormals[static_cast<size_t>(i) * 3 + k]);
                }
        }
        if (source.empty()) {
            // Point cloud, or a mesh without a single valid face: use the vertices.
            sampled = robust ? Sampled::cloud : Sampled::cloudWithoutNormals;
            sampleCloud(data_vertices, data_count, data_stride, data_to_common, limit, threads, source, robust ? &sourceNormals : nullptr);
        }
        const size_t count = source.size() / 3;
        if (count < 3) return finish(SA_INVALID_INPUT);

        // Index of the reference object.
        callback.update(0);
        if (callback.cancelled()) return finish(SA_CANCELLED);
        if (!prepare(threads)) return finish(SA_INVALID_INPUT);
        if (callback.isCancelRequested()) return finish(SA_CANCELLED);

        if (robust) {
            return finish(icpRobust(source, sourceNormals, sampled, threads, in, callback, iteration_callback, context, closestPoint, result));
        }

        const bool byIterations = in->convergence_type == 1;
        const unsigned maxIterations = std::max<unsigned>(in->max_iterations, 1);
        // When converging on RMS, the iteration setting is ignored, but a safety cap keeps data whose RMS oscillates from
        // running forever.
        const unsigned hardCap = byIterations ? maxIterations : std::max<unsigned>(maxIterations, 1000);
        const double overlap = std::min(std::max(in->final_overlap_ratio, 0.01), 1.0);

        double transform[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        double previous[16];
        std::memcpy(previous, transform, sizeof(transform));
        double scale = 1.0, previousScale = 1.0;
        std::vector<double> current(count * 3), closest(count * 3), squareDistances(count);
        std::vector<uint32_t> kept;
        std::vector<double> fitFrom, fitTo;
        double lastRMS = -1, initialDelta = -1, finalRMS = 0;
        size_t finalCount = 0;
        std::atomic<bool> failed{false};

        for (unsigned iteration = 0;; ++iteration) {
            if (callback.isCancelRequested()) return finish(SA_CANCELLED);
            const double *m = transform;
            parallelChunks(count, threads, [&](size_t lo, size_t hi) {
                try {
                    for (size_t i = lo; i < hi; ++i) {
                        const double x = source[i * 3], y = source[i * 3 + 1], z = source[i * 3 + 2];
                        const V3 p{m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
                                   m[2] * x + m[6] * y + m[10] * z + m[14]};
                        squareDistances[i] = std::numeric_limits<double>::max();
                        const V3 q = closestPoint(p, squareDistances[i], nullptr, nullptr);
                        current[i * 3] = p.x; current[i * 3 + 1] = p.y; current[i * 3 + 2] = p.z;
                        closest[i * 3] = q.x; closest[i * 3 + 1] = q.y; closest[i * 3 + 2] = q.z;
                    }
                } catch (...) { failed = true; }
            });
            if (failed) return finish(SA_FAILED);

            // Points used this iteration: keep the closest share according to the overlap ratio, then (optionally) reject the
            // farthest outliers.
            kept.resize(count);
            for (size_t i = 0; i < count; ++i) kept[i] = static_cast<uint32_t>(i);
            if (overlap < 1.0) {
                const size_t keep = std::max<size_t>(3, static_cast<size_t>(count * overlap));
                if (keep < count) {
                    std::nth_element(kept.begin(), kept.begin() + keep, kept.end(),
                                     [&](uint32_t a, uint32_t b) { return squareDistances[a] < squareDistances[b]; });
                    kept.resize(keep);
                }
            }
            if (in->filter_out_farthest_points != 0 && kept.size() > 3) {
                double sum = 0, sum2 = 0;
                for (uint32_t i : kept) { const double d = std::sqrt(squareDistances[i]); sum += d; sum2 += d * d; }
                const double mean = sum / kept.size();
                const double sigma = std::sqrt(std::max(0.0, sum2 / kept.size() - mean * mean));
                const double limit = mean + 2.5 * sigma;
                std::vector<uint32_t> inliers;
                inliers.reserve(kept.size());
                for (uint32_t i : kept) if (std::sqrt(squareDistances[i]) <= limit) inliers.push_back(i);
                if (inliers.size() >= 3) kept.swap(inliers);
            }
            double sumSquares = 0;
            for (uint32_t i : kept) sumSquares += squareDistances[i];
            const double rms = std::sqrt(sumSquares / kept.size());
            if (iteration_callback) iteration_callback(context, iteration, rms);

            bool stop = false;
            if (iteration > 0) {
                const double delta = lastRMS - rms;
                if (delta < 0) {
                    // This step made things worse: revert to the previous result.
                    std::memcpy(transform, previous, sizeof(transform));
                    scale = previousScale;
                    break;
                }
                if (!byIterations && delta < in->min_rms_decrease) stop = true;
                if (iteration >= hardCap) stop = true;
                if (initialDelta < 0) initialDelta = delta;
                float percent = byIterations ? 100.0f * iteration / maxIterations
                    : (initialDelta > in->min_rms_decrease
                           ? static_cast<float>((initialDelta - delta) / (initialDelta - in->min_rms_decrease) * 100.0) : 100.0f);
                callback.update(std::min(std::max(percent, 0.0f), 100.0f));
            }
            finalRMS = rms;
            finalCount = kept.size();
            lastRMS = rms;
            if (stop) break;

            // Rigid (optionally scaled) fit: current positions -> closest points.
            fitFrom.resize(kept.size() * 3);
            fitTo.resize(kept.size() * 3);
            for (size_t k = 0; k < kept.size(); ++k) {
                const size_t i = kept[k];
                for (int a = 0; a < 3; ++a) { fitFrom[k * 3 + a] = current[i * 3 + a]; fitTo[k * 3 + a] = closest[i * 3 + a]; }
            }
            Fit step;
            if (!fitRigid(fitFrom.data(), fitTo.data(), kept.size(), in->adjust_scale == 0, step)) return finish(SA_FAILED);
            SAResult stepMatrix;
            store(step, &stepMatrix);
            const double *local = stepMatrix.matrix;
            std::memcpy(previous, transform, sizeof(transform));
            previousScale = scale;
            multiply4(local, transform, transform);
            scale *= step.s;
        }

        double difference = 0;
        for (int k = 0; k < 16; ++k) difference = std::max(difference, std::abs(transform[k] - (k % 5 == 0 ? 1.0 : 0.0)));
        std::memcpy(result->matrix, transform, sizeof(transform));
        result->scale = scale;
        result->rms = finalRMS;
        result->point_count = static_cast<uint32_t>(finalCount);
        callback.update(100);
        return finish(difference < 1e-12 ? SA_NOTHING_TO_DO : SA_OK);
    } catch (const std::bad_alloc &) {
        return finish(SA_NOT_ENOUGH_MEMORY);
    } catch (...) {
        return finish(SA_FAILED);
    }
}

} // namespace

namespace {
/// Copies the vertices (transformed by m, unless that is null) and builds the index. Returns false if there is nothing
/// to index.
bool fillReference(ReferenceIndex &reference, const void *vertices, size_t count, size_t stride, const double *m,
                   const uint32_t *indices, size_t indexCount, unsigned threads, bool surface = true) {
    reference.points.resize(count * 3);
    const auto *base = static_cast<const unsigned char *>(vertices);
    float *points = reference.points.data();
    std::atomic<bool> allFinite{true};
    parallelChunks(count, threads, [=, &allFinite](size_t lo, size_t hi) {
        bool good = true;
        for (size_t i = lo; i < hi; ++i) {
            float p[3], *out = points + i * 3;
            std::memcpy(p, base + i * stride, sizeof(p));
            for (int r = 0; r < 3; ++r)
                out[r] = m ? static_cast<float>(m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]) : p[r];
            good = good && isFinite(out);
        }
        if (!good) allFinite = false;
    });
    reference.allFinite = allFinite;
    if (indices && indexCount >= 3) {
        reference.indices = indices;
        reference.triangleCount = indexCount / 3;
    }
    return reference.build(threads, surface);
}

// Inverse of a column-major 4x4 affine matrix (rotation + uniform scale + translation).
void invertAffine(const double m[16], double out[16]) {
    const double s2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) out[c * 4 + r] = m[r * 4 + c] / s2; // inverse of s R = R^T / s
    for (int r = 0; r < 3; ++r) out[12 + r] = -(out[r] * m[12] + out[4 + r] * m[13] + out[8 + r] * m[14]);
    out[3] = out[7] = out[11] = 0;
    out[15] = 1;
}
inline V3 apply(const double m[16], V3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}
} // namespace

extern "C" SAStatus sa_icp(const void *data_vertices, size_t data_count, size_t data_stride,
                           const double data_to_common[16], const uint32_t *data_indices, size_t data_index_count,
                           const void *ref_vertices, size_t ref_count, size_t ref_stride,
                           const double ref_to_common[16], const uint32_t *ref_indices, size_t ref_index_count,
                           const SAICPParams *in, SAProgress progress, SAIteration iteration_callback, void *context,
                           SAResult *result) {
    if (!ref_vertices || ref_count < 3 || ref_stride < 12 || !ref_to_common || ref_count > 0xFFFFFFFFull) {
        if (result) { setIdentity(result); result->status = SA_INVALID_INPUT; }
        return SA_INVALID_INPUT;
    }
    ReferenceIndex reference;
    return icpImpl(data_vertices, data_count, data_stride, data_to_common, data_indices, data_index_count, in, progress,
                   iteration_callback, context, result,
                   [&](unsigned threads) {
                       return fillReference(reference, ref_vertices, ref_count, ref_stride, ref_to_common, ref_indices,
                                            ref_index_count, threads);
                   },
                   [&](V3 p, double &d2, V3 *normal, bool *oriented) {
                       // d2 comes in as the search limit (squared distance); it stays unchanged if nothing closer is found.
                       const double limit = d2;
                       if (oriented) *oriented = !reference.isCloud();
                       return reference.closest(p, d2, limit, nullptr, normal);
                   });
}

extern "C" SAIndex *sa_index_create(const void *vertices, size_t count, size_t stride, const uint32_t *indices,
                                    size_t index_count, int32_t max_thread_count) {
    if (!vertices || count < 3 || stride < 12 || count > 0xFFFFFFFFull) return nullptr;
    try {
        const unsigned threads = max_thread_count > 0 ? static_cast<unsigned>(max_thread_count)
                                                      : std::max(1u, std::thread::hardware_concurrency());
        auto index = std::make_unique<ReferenceIndex>();
        if (!fillReference(*index, vertices, count, stride, nullptr, indices, index_count, threads)) return nullptr;
        return reinterpret_cast<SAIndex *>(index.release());
    } catch (...) {
        return nullptr;
    }
}

extern "C" void sa_index_free(SAIndex *index) { delete reinterpret_cast<ReferenceIndex *>(index); }

extern "C" SAStatus sa_icp_indexed(const void *data_vertices, size_t data_count, size_t data_stride,
                                   const double data_to_common[16], const uint32_t *data_indices, size_t data_index_count,
                                   const SAIndex *const *references, const double *ref_to_common, size_t reference_count,
                                   const SAICPParams *in, SAProgress progress, SAIteration iteration_callback,
                                   void *context, SAResult *result) {
    if (!references || !ref_to_common || reference_count < 1) {
        if (result) { setIdentity(result); result->status = SA_INVALID_INPUT; }
        return SA_INVALID_INPUT;
    }
    // For each reference object: common coordinates -> its own storage coordinates (the index is built in storage
    // coordinates), plus the squared scale factor.
    struct Ref { const ReferenceIndex *index; double toLocal[16]; const double *toCommon; double scale2; };
    std::vector<Ref> refs(reference_count);
    for (size_t r = 0; r < reference_count; ++r) {
        if (!references[r]) { if (result) { setIdentity(result); result->status = SA_INVALID_INPUT; } return SA_INVALID_INPUT; }
        refs[r].index = reinterpret_cast<const ReferenceIndex *>(references[r]);
        refs[r].toCommon = ref_to_common + r * 16;
        invertAffine(refs[r].toCommon, refs[r].toLocal);
        const double *m = refs[r].toCommon;
        refs[r].scale2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    }
    return icpImpl(data_vertices, data_count, data_stride, data_to_common, data_indices, data_index_count, in, progress,
                   iteration_callback, context, result, [](unsigned) { return true; },
                   [&](V3 p, double &d2, V3 *normal, bool *oriented) {
                       if (normal) *normal = V3{0, 0, 0};
                       // Take the closest over all reference objects; the best distance so far is the search limit for the rest.
                       V3 best = p;
                       double bestD = d2; // the search limit is passed in
                       for (const Ref &ref : refs) {
                           const V3 local = apply(ref.toLocal, p);
                           const double limit = bestD == std::numeric_limits<double>::max() ? bestD : bestD / ref.scale2;
                           double localD = limit;
                           V3 localNormal{0, 0, 0};
                           const V3 q = ref.index->closest(local, localD, limit, nullptr, normal ? &localNormal : nullptr);
                           if (localD < limit) {
                               bestD = localD * ref.scale2;
                               best = apply(ref.toCommon, q);
                               if (oriented) *oriented = !ref.index->isCloud();
                               if (normal) {
                                   // Normals are only rotated (the matrix is rotation x uniform scale; normalize afterwards).
                                   const double *m = ref.toCommon;
                                   const V3 n{m[0] * localNormal.x + m[4] * localNormal.y + m[8] * localNormal.z,
                                              m[1] * localNormal.x + m[5] * localNormal.y + m[9] * localNormal.z,
                                              m[2] * localNormal.x + m[6] * localNormal.y + m[10] * localNormal.z};
                                   const double length = std::sqrt(dot(n, n));
                                   *normal = length > 0 ? mul(n, 1 / length) : V3{0, 0, 0};
                               }
                           }
                       }
                       d2 = bestD;
                       return best;
                   });
}

extern "C" SAStatus sa_align_point_pairs(const double *data_points, const double *ref_points, size_t pair_count,
                                         int32_t fixed_scale, SAResult *result) {
    if (!result) return SA_INVALID_INPUT;
    setIdentity(result);
    auto finish = [&](SAStatus s) { result->status = s; return s; };
    if (!data_points || !ref_points) return finish(SA_INVALID_INPUT);
    try {
        std::vector<double> from, to;
        for (size_t i = 0; i < pair_count; ++i) {
            const double *p = data_points + i * 3, *q = ref_points + i * 3;
            if (!isFinite(p) || !isFinite(q)) continue;
            from.insert(from.end(), p, p + 3);
            to.insert(to.end(), q, q + 3);
        }
        const size_t count = from.size() / 3;
        if (count < 3) return finish(SA_INVALID_INPUT);
        Fit fit;
        if (!fitRigid(from.data(), to.data(), count, fixed_scale != 0, fit)) return finish(SA_FAILED);
        store(fit, result);
        double sum = 0;
        for (size_t i = 0; i < count; ++i) {
            const double *p = &from[i * 3], *q = &to[i * 3];
            for (int r = 0; r < 3; ++r) {
                const double d = fit.s * (fit.R[r][0] * p[0] + fit.R[r][1] * p[1] + fit.R[r][2] * p[2]) + fit.T[r] - q[r];
                sum += d * d;
            }
        }
        result->rms = std::sqrt(sum / count);
        result->point_count = static_cast<uint32_t>(count);
        return finish(SA_OK);
    } catch (const std::bad_alloc &) {
        return finish(SA_NOT_ENOUGH_MEMORY);
    } catch (...) {
        return finish(SA_FAILED);
    }
}

extern "C" SAStatus sa_distances(const void *compared_vertices, size_t compared_count, size_t compared_stride,
                                 const double compared_to_common[16],
                                 const void *ref_vertices, size_t ref_count, size_t ref_stride,
                                 const double ref_to_common[16], const uint32_t *ref_indices, size_t ref_index_count,
                                 int32_t signed_distances, double max_search_distance, int32_t max_thread_count,
                                 SAProgress progress, void *context, float *out_distances) {
    if (!compared_vertices || !ref_vertices || !out_distances || !compared_to_common || !ref_to_common ||
        compared_count < 1 || ref_count < 1 || compared_stride < 12 || ref_stride < 12 ||
        compared_count > 0xFFFFFFFFull || ref_count > 0xFFFFFFFFull) {
        return SA_INVALID_INPUT;
    }
    try {
        // Shares the same index as ICP: one BVH for the reference mesh, one closest-point query per vertex of the compared
        // object, all threads in parallel.
        Progress callback(progress, context);
        const unsigned threads = max_thread_count > 0 ? static_cast<unsigned>(max_thread_count)
                                                      : std::max(1u, std::thread::hardware_concurrency());
        callback.update(0);
        if (callback.cancelled()) return SA_CANCELLED;
        ReferenceIndex reference;
        if (!fillReference(reference, ref_vertices, ref_count, ref_stride, ref_to_common, ref_indices, ref_index_count, threads, false))
            return SA_INVALID_INPUT;
        if (callback.isCancelRequested()) return SA_CANCELLED;

        const bool isMesh = !reference.triangles.empty();
        const bool wantSign = isMesh && signed_distances != 0;
        const double limit = max_search_distance > 0 ? max_search_distance * max_search_distance
                                                     : std::numeric_limits<double>::max();
        const auto *base = static_cast<const unsigned char *>(compared_vertices);
        const double *m = compared_to_common;
        const size_t block = 8192;
        std::atomic<size_t> next{0}, done{0};
        std::atomic<bool> cancel{false}, failed{false};
        auto work = [&](bool reporter) {
            try {
                for (;;) {
                    const size_t lo = next.fetch_add(block);
                    if (lo >= compared_count || cancel) return;
                    const size_t hi = std::min(compared_count, lo + block);
                    for (size_t i = lo; i < hi; ++i) {
                        float v[3];
                        std::memcpy(v, base + i * compared_stride, sizeof(v));
                        if (!isFinite(v)) { out_distances[i] = std::numeric_limits<float>::quiet_NaN(); continue; }
                        const double x = v[0], y = v[1], z = v[2];
                        const V3 p{m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
                                   m[2] * x + m[6] * y + m[10] * z + m[14]};
                        double d2 = 0;
                        int side = 1;
                        reference.closest(p, d2, limit, wantSign ? &side : nullptr);
                        // Points beyond the search limit get the limit value (the caller treats them as "no overlap").
                        out_distances[i] = static_cast<float>(std::sqrt(d2) * side);
                    }
                    done += hi - lo;
                    if (reporter) {
                        callback.update(100.0f * done / compared_count);
                        if (callback.cancelled()) cancel = true;
                    }
                }
            } catch (...) { failed = true; }
        };
        const unsigned workers = static_cast<unsigned>(std::min<size_t>(threads, compared_count / block + 1));
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < workers; ++t) pool.emplace_back(work, false);
        work(true);
        for (auto &th : pool) th.join();
        if (failed) return SA_FAILED;
        if (cancel || callback.isCancelRequested()) return SA_CANCELLED;
        callback.update(100);
        return SA_OK;
    } catch (const std::bad_alloc &) {
        return SA_NOT_ENOUGH_MEMORY;
    } catch (...) {
        return SA_FAILED;
    }
}

// ---------------------------------------------------------------------------------------------
// Seam mating: when two objects share no common surface and only meet along an edge, snap the open boundary of the
// moving object onto the reference surface.
//
// There are only two kinds of constraints: boundary points lie at distance 0 from the reference surface; (optionally)
// the surface tilt on both sides of the boundary agrees. They generally do not pin down all 6 degrees of freedom
// (e.g. a straight edge on a plane can still slide along the plane and rotate about its normal), so each iteration
// eigendecomposes the normal equations
// and moves only along directions that are actually constrained; the others stay put, left for the user to drag.
// ---------------------------------------------------------------------------------------------

#include <unordered_map>
#include <unordered_set>

namespace {

inline V3 mCross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double mLength(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 mUnit(V3 a) { const double l = mLength(a); return l > 0 ? mul(a, 1 / l) : V3{0, 0, 0}; }

using scanalign::symmetricEigen;

// Plane fit to a set of points (given as accumulators: count, coordinate sum, second moments). Returns the normal;
// planarity gives the middle eigenvalue (how spread out the points are).
bool fitPlane(double n, const double sum[3], const double second[6], V3 &normal, double &spread) {
    if (n < 3) return false;
    const double mx = sum[0] / n, my = sum[1] / n, mz = sum[2] / n;
    double a[3][3] = {{second[0] / n - mx * mx, second[1] / n - mx * my, second[2] / n - mx * mz},
                      {0, second[3] / n - my * my, second[4] / n - my * mz},
                      {0, 0, second[5] / n - mz * mz}};
    a[1][0] = a[0][1]; a[2][0] = a[0][2]; a[2][1] = a[1][2];
    double w[3], v[3][3];
    symmetricEigen<3>(a, w, v);
    int lo = 0;
    for (int i = 1; i < 3; ++i) if (w[i] < w[lo]) lo = i;
    int mid = -1;
    for (int i = 0; i < 3; ++i) if (i != lo && (mid < 0 || w[i] < w[mid])) mid = i;
    normal = mUnit(V3{v[0][lo], v[1][lo], v[2][lo]});
    spread = w[mid];
    return dot(normal, normal) > 0;
}

struct Seam {
    std::vector<float> points, normals, inward; // x/y/z per sample, storage coordinates
    double spacing = 0;
    double band = 0; // neighbourhood radius used to estimate normals
};

struct MateReferences {
    struct Ref { const ReferenceIndex *index; double toLocal[16]; const double *toCommon; double scale2; };
    std::vector<Ref> refs;

    /// d2 passes in the search limit (squared distance) and returns the closest squared distance; returns false if
    /// nothing is closer than the limit. oriented: whether the normal points to the outside, or to either side (point
    /// clouds).
    bool closest(V3 p, double &d2, V3 &q, V3 *normal, bool *oriented = nullptr) const {
        bool found = false;
        double bestD = d2;
        for (const Ref &ref : refs) {
            const V3 local = apply(ref.toLocal, p);
            const double limit = bestD / ref.scale2;
            double localD = limit;
            V3 localNormal{0, 0, 0};
            const V3 hit = ref.index->closest(local, localD, limit, nullptr, normal ? &localNormal : nullptr);
            if (!(localD < limit)) continue;
            found = true;
            bestD = localD * ref.scale2;
            q = apply(ref.toCommon, hit);
            if (oriented) *oriented = !ref.index->isCloud();
            if (normal) {
                const double *m = ref.toCommon;
                *normal = mUnit(V3{m[0] * localNormal.x + m[4] * localNormal.y + m[8] * localNormal.z,
                                   m[1] * localNormal.x + m[5] * localNormal.y + m[9] * localNormal.z,
                                   m[2] * localNormal.x + m[6] * localNormal.y + m[10] * localNormal.z});
            }
        }
        d2 = bestD;
        return found;
    }
};

template <class F> void parallelSmall(size_t count, unsigned threads, F body) {
    threads = std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>((count + 63) / 64)));
    if (threads == 1) { body(0, count); return; }
    std::vector<std::thread> pool;
    const size_t step = (count + threads - 1) / threads;
    for (unsigned t = 1; t < threads; ++t) {
        const size_t lo = t * step, hi = std::min(count, lo + step);
        if (lo >= hi) break;
        pool.emplace_back([=] { body(lo, hi); });
    }
    body(0, std::min(count, step));
    for (auto &th : pool) th.join();
}

inline double tukeyWeight(double residual, double cutoff) {
    const double u = residual / cutoff;
    if (!(std::abs(u) < 1)) return 0;
    const double k = 1 - u * u;
    return k * k;
}

double medianOf(std::vector<double> &values) {
    if (values.empty()) return 0;
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    return values[mid];
}

} // namespace

extern "C" SASeam *sa_seam_create(const void *vertices, size_t count, size_t stride, const uint32_t *indices,
                                  size_t index_count, double spacing) {
    if (!vertices || !indices || count < 3 || index_count < 3 || stride < 12 || count > 0xFFFFFFFEull) return nullptr;
    try {
        const auto *base = static_cast<const unsigned char *>(vertices);
        auto point = [&](uint32_t i) {
            float p[3];
            std::memcpy(p, base + static_cast<size_t>(i) * stride, sizeof(p));
            return V3{p[0], p[1], p[2]};
        };
        const size_t faces = index_count / 3;
        bool allFinite = true;
        for (size_t i = 0; i < count && allFinite; ++i) allFinite = isFinite(point(static_cast<uint32_t>(i)));
        auto usable = [&](const uint32_t *f) {
            if (f[0] >= count || f[1] >= count || f[2] >= count || f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) return false;
            return allFinite || (isFinite(point(f[0])) && isFinite(point(f[1])) && isFinite(point(f[2])));
        };
        // 1. Find the boundary vertices. Each half-edge u -> v XORs each endpoint with the other's index: interior edges
        //    appear twice and cancel out;
        //    edges belonging to only one face leave a trace. This avoids sorting all edges.
        std::vector<uint32_t> mark(count, 0);
        for (size_t t = 0; t < faces; ++t) {
            const uint32_t *f = indices + t * 3;
            if (!usable(f)) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t u = f[k], v = f[(k + 1) % 3];
                mark[u] ^= v + 1;
                mark[v] ^= u + 1;
            }
        }
        // 2. Collect only half-edges whose endpoints are both on the boundary, sort them and pick those occurring once:
        //    these are the boundary edges (keeping their direction within the face).
        struct HalfEdge { uint32_t a, b, face; };
        std::vector<HalfEdge> candidates;
        for (size_t t = 0; t < faces; ++t) {
            const uint32_t *f = indices + t * 3;
            if (!usable(f)) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t u = f[k], v = f[(k + 1) % 3];
                if (mark[u] && mark[v]) candidates.push_back({u, v, static_cast<uint32_t>(t)});
            }
        }
        std::vector<uint32_t>().swap(mark);
        auto key = [](const HalfEdge &e) { return (static_cast<uint64_t>(std::min(e.a, e.b)) << 32) | std::max(e.a, e.b); };
        std::sort(candidates.begin(), candidates.end(), [&](const HalfEdge &x, const HalfEdge &y) { return key(x) < key(y); });
        std::vector<HalfEdge> boundary;
        for (size_t i = 0; i < candidates.size();) {
            size_t j = i + 1;
            while (j < candidates.size() && key(candidates[j]) == key(candidates[i])) ++j;
            if (j - i == 1) boundary.push_back(candidates[i]);
            i = j;
        }
        std::vector<HalfEdge>().swap(candidates);
        // Triangles sharing no vertices (every edge is a "boundary") are not the kind of open boundary we want.
        if (boundary.size() < 8 || boundary.size() > faces / 2 + 16) return nullptr;

        // 3. Chain boundary edges end to end into polylines.
        std::sort(boundary.begin(), boundary.end(), [](const HalfEdge &x, const HalfEdge &y) { return x.a < y.a; });
        std::vector<uint32_t> ends(boundary.size());
        for (size_t i = 0; i < boundary.size(); ++i) ends[i] = boundary[i].b;
        std::sort(ends.begin(), ends.end());
        std::vector<char> used(boundary.size(), 0);
        auto nextEdge = [&](uint32_t vertex) -> long {
            auto it = std::lower_bound(boundary.begin(), boundary.end(), vertex,
                                       [](const HalfEdge &e, uint32_t v) { return e.a < v; });
            for (; it != boundary.end() && it->a == vertex; ++it)
                if (!used[it - boundary.begin()]) return it - boundary.begin();
            return -1;
        };
        struct Polyline { std::vector<uint32_t> vertices, faces; double length = 0; };
        std::vector<Polyline> lines;
        auto trace = [&](size_t start) {
            Polyline line;
            line.vertices.push_back(boundary[start].a);
            long e = static_cast<long>(start);
            while (e >= 0) {
                used[e] = 1;
                line.faces.push_back(boundary[e].face);
                line.length += mLength(sub(point(boundary[e].b), point(boundary[e].a)));
                line.vertices.push_back(boundary[e].b);
                e = nextEdge(boundary[e].b);
            }
            lines.push_back(std::move(line));
        };
        // Start from edges without a predecessor (open chains) first; whatever remains are closed loops.
        for (size_t i = 0; i < boundary.size(); ++i)
            if (!used[i] && !std::binary_search(ends.begin(), ends.end(), boundary[i].a)) trace(i);
        for (size_t i = 0; i < boundary.size(); ++i)
            if (!used[i]) trace(i);

        double total = 0;
        for (const Polyline &l : lines) total += l.length;
        if (!(total > 0)) return nullptr;
        const double meanEdge = total / boundary.size();
        if (!(spacing > 0)) spacing = std::max(2.5 * meanEdge, total / 4000);

        // 4. Sample points at equal spacing along each polyline (short boundary fragments are dropped).
        struct Sample { V3 p; V3 hint; };
        std::vector<Sample> samples;
        for (const Polyline &l : lines) {
            if (l.length < 12 * spacing) continue;
            double walked = 0, next = spacing / 2;
            for (size_t k = 0; k + 1 < l.vertices.size(); ++k) {
                const V3 a = point(l.vertices[k]), b = point(l.vertices[k + 1]);
                const double len = mLength(sub(b, a));
                if (!(len > 0)) continue;
                while (next <= walked + len) {
                    const double f = (next - walked) / len;
                    const uint32_t *face = indices + static_cast<size_t>(l.faces[k]) * 3;
                    const V3 fa = point(face[0]);
                    samples.push_back({add(a, mul(sub(b, a), f)), mUnit(mCross(sub(point(face[1]), fa), sub(point(face[2]), fa)))});
                    next += spacing;
                }
                walked += len;
            }
        }
        if (samples.size() < 8) return nullptr;

        // 5. Fit a plane to the mesh vertices near each sample (radius band): its normal is used, and "inward" points
        //    toward the centroid of those vertices.
        //    Boundary triangles are often fragmented and skewed; fitting a neighbourhood is far more stable than using the
        //    boundary face normal directly.
        const double band = 5 * spacing;
        V3 lo = samples[0].p, hi = samples[0].p;
        for (const Sample &s : samples) {
            lo = {std::min(lo.x, s.p.x), std::min(lo.y, s.p.y), std::min(lo.z, s.p.z)};
            hi = {std::max(hi.x, s.p.x), std::max(hi.y, s.p.y), std::max(hi.z, s.p.z)};
        }
        lo = sub(lo, V3{band, band, band});
        hi = add(hi, V3{band, band, band});
        auto cellOf = [&](V3 p, int64_t c[3]) {
            c[0] = static_cast<int64_t>(std::floor((p.x - lo.x) / band)) + 1;
            c[1] = static_cast<int64_t>(std::floor((p.y - lo.y) / band)) + 1;
            c[2] = static_cast<int64_t>(std::floor((p.z - lo.z) / band)) + 1;
        };
        auto cellKey = [](int64_t x, int64_t y, int64_t z) {
            return (static_cast<uint64_t>(x) << 42) | (static_cast<uint64_t>(y) << 21) | static_cast<uint64_t>(z);
        };
        std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
        std::unordered_set<uint64_t> nearby;
        for (size_t i = 0; i < samples.size(); ++i) {
            int64_t c[3];
            cellOf(samples[i].p, c);
            cells[cellKey(c[0], c[1], c[2])].push_back(static_cast<uint32_t>(i));
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) nearby.insert(cellKey(c[0] + dx, c[1] + dy, c[2] + dz));
        }
        struct Moments { double n = 0, sum[3] = {0, 0, 0}, second[6] = {0, 0, 0, 0, 0, 0}; };
        std::vector<Moments> moments(samples.size());
        const double band2 = band * band;
        // Normals of vertices near the boundary (area-weighted): the neighbourhood only takes vertices facing roughly the
        // same way as the sample,
        // so the other side of a thin wall or of a crease does not leak in and skew the plane fit.
        std::vector<char> isNear(count, 0);
        for (size_t i = 0; i < count; ++i) {
            const V3 p = point(static_cast<uint32_t>(i));
            if (!(p.x >= lo.x && p.y >= lo.y && p.z >= lo.z && p.x <= hi.x && p.y <= hi.y && p.z <= hi.z)) continue;
            int64_t c[3];
            cellOf(p, c);
            isNear[i] = nearby.count(cellKey(c[0], c[1], c[2])) ? 1 : 0;
        }
        std::vector<float> vertexNormals(count * 3, 0.0f);
        for (size_t t = 0; t < faces; ++t) {
            const uint32_t *f = indices + t * 3;
            if (!usable(f)) continue;
            if (!isNear[f[0]] && !isNear[f[1]] && !isNear[f[2]]) continue;
            const V3 a = point(f[0]);
            const V3 normal = mCross(sub(point(f[1]), a), sub(point(f[2]), a));
            for (int k = 0; k < 3; ++k) {
                vertexNormals[f[k] * 3] += static_cast<float>(normal.x);
                vertexNormals[f[k] * 3 + 1] += static_cast<float>(normal.y);
                vertexNormals[f[k] * 3 + 2] += static_cast<float>(normal.z);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (!isNear[i]) continue;
            const V3 p = point(static_cast<uint32_t>(i));
            const V3 own = mUnit(V3{vertexNormals[i * 3], vertexNormals[i * 3 + 1], vertexNormals[i * 3 + 2]});
            int64_t c[3];
            cellOf(p, c);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        const auto it = cells.find(cellKey(c[0] + dx, c[1] + dy, c[2] + dz));
                        if (it == cells.end()) continue;
                        for (uint32_t s : it->second) {
                            const V3 d = sub(p, samples[s].p); // accumulate relative to the sample itself, numerically more stable
                            if (dot(d, d) > band2 || dot(own, samples[s].hint) < 0.5) continue;
                            Moments &m = moments[s];
                            m.n += 1;
                            m.sum[0] += d.x; m.sum[1] += d.y; m.sum[2] += d.z;
                            m.second[0] += d.x * d.x; m.second[1] += d.x * d.y; m.second[2] += d.x * d.z;
                            m.second[3] += d.y * d.y; m.second[4] += d.y * d.z; m.second[5] += d.z * d.z;
                        }
                    }
        }
        auto *seam = new Seam;
        seam->spacing = spacing;
        seam->band = band;
        for (size_t i = 0; i < samples.size(); ++i) {
            const Moments &m = moments[i];
            V3 normal;
            double spread = 0;
            if (m.n < 8 || !fitPlane(m.n, m.sum, m.second, normal, spread)) continue;
            if (spread < 0.01 * band2) continue; // points in the neighbourhood are nearly collinear, no plane can be determined
            if (dot(normal, samples[i].hint) < 0) normal = mul(normal, -1);
            V3 inward{m.sum[0] / m.n, m.sum[1] / m.n, m.sum[2] / m.n};
            inward = mUnit(sub(inward, mul(normal, dot(inward, normal))));
            if (!(dot(inward, inward) > 0)) continue;
            const V3 p = samples[i].p;
            seam->points.insert(seam->points.end(), {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)});
            seam->normals.insert(seam->normals.end(), {static_cast<float>(normal.x), static_cast<float>(normal.y), static_cast<float>(normal.z)});
            seam->inward.insert(seam->inward.end(), {static_cast<float>(inward.x), static_cast<float>(inward.y), static_cast<float>(inward.z)});
        }
        if (seam->points.size() < 8 * 3) { delete seam; return nullptr; }
        return reinterpret_cast<SASeam *>(seam);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void sa_seam_free(SASeam *seam) { delete reinterpret_cast<Seam *>(seam); }
extern "C" uint32_t sa_seam_point_count(const SASeam *seam) {
    return seam ? static_cast<uint32_t>(reinterpret_cast<const Seam *>(seam)->points.size() / 3) : 0;
}
extern "C" const float *sa_seam_points(const SASeam *seam) {
    return seam ? reinterpret_cast<const Seam *>(seam)->points.data() : nullptr;
}
extern "C" double sa_seam_spacing(const SASeam *seam) { return seam ? reinterpret_cast<const Seam *>(seam)->spacing : 0; }

extern "C" SAStatus sa_mate(const SASeam *seam_handle, const double seam_to_common[16],
                            const SAIndex *const *references, const double *ref_to_common, size_t reference_count,
                            const SAMateParams *params, const float *target_normals,
                            float *out_gaps, float *out_ref_normals, SAMateResult *result) {
    if (!result) return SA_INVALID_INPUT;
    *result = SAMateResult{};
    for (int i = 0; i < 4; ++i) result->matrix[i * 5] = 1;
    auto finish = [&](SAStatus s) { result->status = s; return s; };
    if (!seam_handle || !seam_to_common || !references || !ref_to_common || reference_count < 1 || !params)
        return finish(SA_INVALID_INPUT);
    try {
        const Seam &seam = *reinterpret_cast<const Seam *>(seam_handle);
        const size_t n = seam.points.size() / 3;
        MateReferences refs;
        refs.refs.resize(reference_count);
        for (size_t r = 0; r < reference_count; ++r) {
            if (!references[r]) return finish(SA_INVALID_INPUT);
            auto &ref = refs.refs[r];
            ref.index = reinterpret_cast<const ReferenceIndex *>(references[r]);
            ref.toCommon = ref_to_common + r * 16;
            invertAffine(ref.toCommon, ref.toLocal);
            ref.scale2 = ref.toCommon[0] * ref.toCommon[0] + ref.toCommon[1] * ref.toCommon[1] + ref.toCommon[2] * ref.toCommon[2];
        }
        const unsigned threads = params->max_thread_count > 0 ? static_cast<unsigned>(params->max_thread_count)
                                                              : std::max(1u, std::thread::hardware_concurrency());
        const double *M = seam_to_common;
        const double scale = std::sqrt(M[0] * M[0] + M[1] * M[1] + M[2] * M[2]);
        if (!(scale > 0)) return finish(SA_INVALID_INPUT);
        auto rotate = [](const double m[16], V3 v) {
            return V3{m[0] * v.x + m[4] * v.y + m[8] * v.z, m[1] * v.x + m[5] * v.y + m[9] * v.z, m[2] * v.x + m[6] * v.y + m[10] * v.z};
        };
        const double spacing = seam.spacing * scale, band = seam.band * scale;
        const bool matchTilt = params->match_tilt != 0;

        // Boundary points, surface normals, inward directions and tilt target directions in the common frame (updated with
        // the pose).
        std::vector<V3> P(n), N(n), C(n), T(n);
        V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (size_t i = 0; i < n; ++i) {
            const float *p = &seam.points[i * 3], *nn = &seam.normals[i * 3], *cc = &seam.inward[i * 3];
            P[i] = apply(M, V3{p[0], p[1], p[2]});
            N[i] = mUnit(rotate(M, V3{nn[0], nn[1], nn[2]}));
            C[i] = mUnit(rotate(M, V3{cc[0], cc[1], cc[2]}));
            if (target_normals) {
                const float *t = target_normals + i * 3;
                T[i] = mUnit(rotate(M, V3{t[0], t[1], t[2]}));
            } else {
                T[i] = N[i];
            }
            lo = {std::min(lo.x, P[i].x), std::min(lo.y, P[i].y), std::min(lo.z, P[i].z)};
            hi = {std::max(hi.x, P[i].x), std::max(hi.y, P[i].y), std::max(hi.z, P[i].z)};
        }
        const double rho = std::max(0.5 * mLength(sub(hi, lo)), 10 * spacing); // object scale: converts rotation angles to lengths
        double gate = params->capture_distance > 0 ? params->capture_distance : std::max(0.04 * rho, 8 * spacing);
        const double gateFloor = std::min(gate, 3 * spacing);
        const double kGapFloor = 0.1; // floor of the gap noise, in units of sample spacing
        const unsigned maxIterations = params->max_iterations > 0 ? params->max_iterations : 60;

        struct Match {
            V3 q, m;          // closest point on the reference surface and the normal there
            double r = 0;     // signed gap
            V3 e;             // tilt deviation (T x m)
            bool ok = false, tilt = false;
            double wg = 0, wa = 0;
        };
        std::vector<uint32_t> active(n);
        for (size_t i = 0; i < n; ++i) active[i] = static_cast<uint32_t>(i);
        std::vector<Match> matches;

        // Match once at the current pose: the closest point plus the closest points of a ring around it fit the tangent
        // plane of the reference surface (more stable than a single triangle's normal).
        auto match = [&](double g) {
            matches.assign(active.size(), Match{});
            const double g2 = g * g, ring2 = (1.5 * band) * (1.5 * band);
            parallelSmall(active.size(), threads, [&](size_t from, size_t to) {
                for (size_t k = from; k < to; ++k) {
                    const uint32_t i = active[k];
                    Match &mt = matches[k];
                    double d2 = g2;
                    V3 q{0, 0, 0}, face{0, 0, 0};
                    bool oriented = true;
                    if (!refs.closest(P[i], d2, q, &face, &oriented)) continue;
                    const V3 axis = dot(face, face) > 0 ? face : N[i];
                    const V3 helper = std::abs(axis.x) < 0.8 ? V3{1, 0, 0} : V3{0, 1, 0};
                    const V3 u = mUnit(mCross(axis, helper)), v = mCross(axis, u);
                    double count = 1, sum[3] = {0, 0, 0}, second[6] = {0, 0, 0, 0, 0, 0};
                    for (int a = 0; a < 6; ++a) {
                        const double angle = a * (kPi / 3);
                        const V3 probe = add(q, add(mul(u, band * std::cos(angle)), mul(v, band * std::sin(angle))));
                        double pd2 = ring2;
                        V3 hit{0, 0, 0}, hitNormal{0, 0, 0};
                        bool hitOriented = true;
                        if (!refs.closest(probe, pd2, hit, &hitNormal, &hitOriented)) continue;
                        const double agreement = dot(hitNormal, face);
                        // Went around an edge, or hit the other side of a thin wall.
                        if (dot(face, face) > 0 && (oriented && hitOriented ? agreement : std::abs(agreement)) < 0.5) continue;
                        const V3 d = sub(hit, q);
                        count += 1;
                        sum[0] += d.x; sum[1] += d.y; sum[2] += d.z;
                        second[0] += d.x * d.x; second[1] += d.x * d.y; second[2] += d.x * d.z;
                        second[3] += d.y * d.y; second[4] += d.y * d.z; second[5] += d.z * d.z;
                    }
                    V3 normal = axis;
                    double spread = 0;
                    V3 fitted;
                    // Trust the fitted plane only if the surrounding points are spread out (use the face normal where the reference
                    // surface is just an edge).
                    if (count >= 4 && fitPlane(count, sum, second, fitted, spread) && spread > 0.02 * band * band)
                        normal = dot(fitted, axis) < 0 ? mul(fitted, -1) : fitted;
                    // A point cloud does not know its outside: count the gap from the side the boundary point is on.
                    if (!oriented && dot(normal, sub(P[i], q)) < 0) normal = mul(normal, -1);
                    mt.q = q;
                    mt.m = normal;
                    mt.r = dot(normal, sub(P[i], q));
                    mt.ok = true;
                    if (dot(T[i], T[i]) > 0) {
                        const V3 target = dot(T[i], normal) < 0 ? mul(normal, -1) : normal;
                        mt.e = mCross(T[i], target);
                        mt.tilt = true;
                    }
                }
            });
        };

        // Robust weights. Two scales must be kept apart:
        //   - "how badly it fits" (median residual) decides which points are outliers and how tight the snap distance is;
        //     it is large while the pose is still off;
        //   - "measurement noise" (median of residual differences between adjacent samples; overall offset and slow
        //     variation are differenced away) decides each term's weight
        //     and whether a direction counts as constrained. Using the former in place of the latter would, when far off,
        //     wrongly conclude that nothing is constrained and not move.
        double sigmaGap = 0, sigmaTilt = 0, fitGap = 0;
        auto weigh = [&]() -> size_t {
            std::vector<double> gaps, gapSteps, tiltSteps, ex, ey, ez;
            long previous = -1;
            for (size_t k = 0; k < matches.size(); ++k) {
                const Match &mt = matches[k];
                if (!mt.ok) { previous = -1; continue; }
                gaps.push_back(std::abs(mt.r));
                if (mt.tilt) { ex.push_back(mt.e.x); ey.push_back(mt.e.y); ez.push_back(mt.e.z); }
                if (previous >= 0) {
                    gapSteps.push_back(std::abs(mt.r - matches[previous].r));
                    if (mt.tilt && matches[previous].tilt) tiltSteps.push_back(mLength(sub(mt.e, matches[previous].e)));
                }
                previous = static_cast<long>(k);
            }
            if (gaps.empty()) return 0;
            fitGap = 1.4826 * medianOf(gaps);
            sigmaGap = std::max(gapSteps.size() >= 8 ? 1.4826 * medianOf(gapSteps) / std::sqrt(2.0) : fitGap, kGapFloor * spacing);
            const V3 center{medianOf(ex), medianOf(ey), medianOf(ez)};
            std::vector<double> deviations;
            for (const Match &mt : matches) if (mt.ok && mt.tilt) deviations.push_back(mLength(sub(mt.e, center)));
            const double fitTilt = std::max(1.4826 * medianOf(deviations), 0.0175);
            // Tilt "noise" is the spread of each point around the common deviation: normals are fitted from a one-sided
            // neighbourhood and carry
            // a few degrees of systematic error at creases and curvature, which differences between neighbours cannot see. The
            // overall angular error is absorbed by the subtracted common deviation and does not inflate it.
            sigmaTilt = fitTilt;
            (void)tiltSteps;
            const double gapCutoff = 4.685 * std::max(fitGap, sigmaGap);
            size_t engaged = 0;
            for (Match &mt : matches) {
                if (!mt.ok) continue;
                const double w = tukeyWeight(mt.r, gapCutoff);
                mt.wg = w;
                // Tilt: drop points too far from the common deviation of most points (bad normal estimates).
                mt.wa = mt.tilt && w > 0 ? tukeyWeight(mLength(sub(mt.e, center)), 4.685 * fitTilt) : 0;
                if (w > 0) ++engaged;
            }
            return engaged;
        };

        double total[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        int dof = 0;
        bool any = false;
        for (unsigned iteration = 0; iteration < maxIterations; ++iteration) {
            match(gate);
            if (iteration == 0 && params->max_points > 0) {
                // While dragging: keep only points within snap range, thin them uniformly to the cap, and use only those afterwards.
                std::vector<uint32_t> kept;
                for (size_t k = 0; k < active.size(); ++k) if (matches[k].ok) kept.push_back(active[k]);
                if (kept.size() > params->max_points) {
                    std::vector<uint32_t> thinned;
                    const double step = static_cast<double>(kept.size()) / params->max_points;
                    for (uint32_t k = 0; k < params->max_points; ++k) thinned.push_back(kept[static_cast<size_t>(k * step)]);
                    kept.swap(thinned);
                }
                active.swap(kept);
                match(gate);
            }
            const size_t engaged = weigh();
            if (engaged < 3) break;
            any = true;

            V3 pivot{0, 0, 0};
            double weightSum = 0;
            for (size_t k = 0; k < active.size(); ++k)
                if (matches[k].wg > 0) { pivot = add(pivot, mul(P[active[k]], matches[k].wg)); weightSum += matches[k].wg; }
            pivot = mul(pivot, 1 / weightSum);

            // Unknowns x = (rho omega, t): small rotation about pivot (converted to length) and translation.
            double H[6][6] = {}, g[6] = {};
            auto addRow = [&](const double J[6], double residual, double w) {
                for (int a = 0; a < 6; ++a) {
                    g[a] += w * J[a] * residual;
                    for (int b = 0; b < 6; ++b) H[a][b] += w * J[a] * J[b];
                }
            };
            // Gap noise level: first do an unrestricted 6-DOF fit using only the gaps, and see what remains after the fit.
            // This is unaffected by "still far off overall", yet includes errors that undulate slowly along the seam (the two
            // datasets do not have exactly the same shape);
            // looking only at differences between neighbours underestimates it, and the result slides along those undulations,
            // drifting further off as it fits.
            {
                double Hg[6][6] = {}, gg[6] = {};
                for (size_t k = 0; k < active.size(); ++k) {
                    const Match &mt = matches[k];
                    if (!(mt.wg > 0)) continue;
                    const V3 arm = mCross(sub(P[active[k]], pivot), mt.m);
                    const double J[6] = {arm.x / rho, arm.y / rho, arm.z / rho, mt.m.x, mt.m.y, mt.m.z};
                    for (int a = 0; a < 6; ++a) {
                        gg[a] += mt.wg * J[a] * mt.r;
                        for (int c = 0; c < 6; ++c) Hg[a][c] += mt.wg * J[a] * J[c];
                    }
                }
                double wv[6], Vg[6][6], xg[6] = {0, 0, 0, 0, 0, 0};
                symmetricEigen<6>(Hg, wv, Vg);
                double largest = 0;
                for (double value : wv) largest = std::max(largest, value);
                for (int k = 0; k < 6; ++k) {
                    if (!(wv[k] > 1e-9 * largest)) continue;
                    double projection = 0;
                    for (int a = 0; a < 6; ++a) projection += Vg[a][k] * gg[a];
                    for (int a = 0; a < 6; ++a) xg[a] -= projection / wv[k] * Vg[a][k];
                }
                std::vector<double> left;
                for (size_t k = 0; k < active.size(); ++k) {
                    const Match &mt = matches[k];
                    if (!(mt.wg > 0)) continue;
                    const V3 arm = mCross(sub(P[active[k]], pivot), mt.m);
                    left.push_back(std::abs(mt.r + (arm.x * xg[0] + arm.y * xg[1] + arm.z * xg[2]) / rho
                                            + mt.m.x * xg[3] + mt.m.y * xg[4] + mt.m.z * xg[5]));
                }
                sigmaGap = std::max(sigmaGap, 1.4826 * medianOf(left));
            }
            const double wGap = 1 / (sigmaGap * sigmaGap), wTilt = 1 / (sigmaTilt * sigmaTilt);
            for (size_t k = 0; k < active.size(); ++k) {
                const Match &mt = matches[k];
                if (!(mt.wg > 0)) continue;
                const V3 arm = mCross(sub(P[active[k]], pivot), mt.m);
                const double J[6] = {arm.x / rho, arm.y / rho, arm.z / rho, mt.m.x, mt.m.y, mt.m.z};
                addRow(J, mt.r, mt.wg * wGap);
                if (!matchTilt || !(mt.wa > 0)) continue;
                const V3 t = T[active[k]];
                const V3 target = dot(t, mt.m) < 0 ? mul(mt.m, -1) : mt.m;
                const double along = dot(t, target);
                const double tv[3] = {t.x, t.y, t.z}, sv[3] = {target.x, target.y, target.z}, ev[3] = {mt.e.x, mt.e.y, mt.e.z};
                for (int row = 0; row < 3; ++row) {
                    double Jt[6] = {0, 0, 0, 0, 0, 0};
                    for (int col = 0; col < 3; ++col) Jt[col] = (tv[row] * sv[col] - (row == col ? along : 0)) / rho;
                    addRow(Jt, ev[row], mt.wa * wTilt);
                }
            }
            double w[6], V[6][6], Hc[6][6];
            std::memcpy(Hc, H, sizeof(H));
            symmetricEigen<6>(Hc, w, V);
            // Whether a direction counts as "constrained": moving 4% of the object scale along it must change residuals by
            // more than one noise level on average.
            // Judge by the per-point average change rather than the sum, so systematic normal-estimation error is not mistaken
            // for real constraint as the point count grows.
            const double reach = 0.04 * rho;
            const double threshold = weightSum / (reach * reach);
            double x[6] = {0, 0, 0, 0, 0, 0};
            dof = 0;
            for (int k = 0; k < 6; ++k) {
                if (!(w[k] > threshold)) continue;
                ++dof;
                double projection = 0;
                for (int a = 0; a < 6; ++a) projection += V[a][k] * g[a];
                for (int a = 0; a < 6; ++a) x[a] -= projection / w[k] * V[a][k];
            }
            double motion = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);
            if (motion > 1.5 * gate) { // a single step never leaves the snap range
                for (double &value : x) value *= 1.5 * gate / motion;
                motion = 1.5 * gate;
            }
            const V3 omega{x[0] / rho, x[1] / rho, x[2] / rho};
            const double angle = mLength(omega);
            double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            if (angle > 1e-14) {
                const V3 a = mul(omega, 1 / angle);
                const double c = std::cos(angle), s = std::sin(angle), t = 1 - c;
                const double r[3][3] = {{t * a.x * a.x + c, t * a.x * a.y - s * a.z, t * a.x * a.z + s * a.y},
                                        {t * a.x * a.y + s * a.z, t * a.y * a.y + c, t * a.y * a.z - s * a.x},
                                        {t * a.x * a.z - s * a.y, t * a.y * a.z + s * a.x, t * a.z * a.z + c}};
                std::memcpy(R, r, sizeof(R));
            }
            double D[16] = {R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, 0, 0, 0, 1};
            const V3 rotatedPivot = rotate(D, pivot);
            D[12] = pivot.x - rotatedPivot.x + x[3];
            D[13] = pivot.y - rotatedPivot.y + x[4];
            D[14] = pivot.z - rotatedPivot.z + x[5];
            for (size_t i = 0; i < n; ++i) {
                P[i] = apply(D, P[i]);
                N[i] = rotate(D, N[i]);
                C[i] = rotate(D, C[i]);
                T[i] = rotate(D, T[i]);
            }
            multiply4(D, total, total);

            // The snap distance tightens with the noise level (at most 40% per iteration); finish once it bottoms out and the
            // step is negligible.
            const double wanted = std::max(gateFloor, 8 * std::max(fitGap, sigmaGap));
            const bool settled = gate <= wanted * 1.0001;
            if (!settled) gate = std::max(wanted, 0.6 * gate);
            if (settled && motion < 0.002 * spacing) break;
        }
        if (!any) return finish(SA_NOTHING_TO_DO);

        // Result statistics: match once more at the final pose.
        match(gate);
        weigh();
        double sumSquares = 0, worst = 0, tiltSum = 0;
        size_t engaged = 0, tilted = 0, piercing = 0;
        if (out_gaps) for (size_t i = 0; i < n; ++i) out_gaps[i] = std::numeric_limits<float>::quiet_NaN();
        if (out_ref_normals) std::fill(out_ref_normals, out_ref_normals + n * 3, 0.0f);
        double toStorage[16], finalMatrix[16];
        multiply4(total, M, finalMatrix);
        invertAffine(finalMatrix, toStorage);
        for (size_t k = 0; k < active.size(); ++k) {
            const Match &mt = matches[k];
            if (!(mt.wg > 0)) continue;
            const uint32_t i = active[k];
            ++engaged;
            sumSquares += mt.r * mt.r;
            worst = std::max(worst, std::abs(mt.r));
            if (mt.tilt) { tiltSum += std::asin(std::min(1.0, mLength(mt.e))); ++tilted; }
            if (out_gaps) out_gaps[i] = static_cast<float>(mt.r);
            if (out_ref_normals) {
                const V3 local = mUnit(rotate(toStorage, mt.m));
                out_ref_normals[i * 3] = static_cast<float>(local.x);
                out_ref_normals[i * 3 + 1] = static_cast<float>(local.y);
                out_ref_normals[i * 3 + 2] = static_cast<float>(local.z);
            }
            // Step one band toward the mesh interior: if that lands behind the reference surface, the two objects interpenetrate.
            const V3 inner = add(P[i], mul(C[i], band));
            double d2 = band * band;
            V3 q{0, 0, 0}, face{0, 0, 0};
            bool oriented = true;
            if (refs.closest(inner, d2, q, &face, &oriented) && oriented && dot(face, face) > 0) {
                const V3 offset = sub(inner, q);
                const double depth = dot(face, offset);
                const double sideways = mLength(sub(offset, mul(face, depth)));
                if (depth < -spacing && sideways < 0.25 * band) ++piercing;
            }
        }
        if (engaged < 3) return finish(SA_NOTHING_TO_DO);
        std::memcpy(result->matrix, total, sizeof(total));
        result->engaged_points = static_cast<uint32_t>(engaged);
        result->engaged_length = engaged * spacing;
        result->gap_rms = std::sqrt(sumSquares / engaged);
        result->gap_max = worst;
        result->tilt_mean = tilted ? tiltSum / tilted * 180 / kPi : 0;
        result->penetration = static_cast<double>(piercing) / engaged;
        result->constrained_dof = dof;
        result->capture_distance = gate;
        return finish(SA_OK);
    } catch (const std::bad_alloc &) {
        return finish(SA_NOT_ENOUGH_MEMORY);
    } catch (...) {
        return finish(SA_FAILED);
    }
}

// ---------------------------------------------------------------------------------------------
// Alignment quality diagnostics
// ---------------------------------------------------------------------------------------------

extern "C" SAStatus sa_stability(const void *data_vertices, size_t data_count, size_t data_stride, const double data_to_common[16],
                                 const SAIndex *const *references, const double *ref_to_common, size_t reference_count,
                                 double max_distance, uint32_t max_points, int32_t max_thread_count, SAStabilityResult *result) {
    if (!result) return SA_INVALID_INPUT;
    *result = SAStabilityResult{};
    auto finish = [&](SAStatus s) { result->status = s; return s; };
    if (!data_vertices || data_count < 3 || data_stride < 12 || !data_to_common || !references || !ref_to_common ||
        reference_count < 1 || !(max_distance > 0))
        return finish(SA_INVALID_INPUT);
    try {
        MateReferences refs;
        refs.refs.resize(reference_count);
        for (size_t r = 0; r < reference_count; ++r) {
            if (!references[r]) return finish(SA_INVALID_INPUT);
            auto &ref = refs.refs[r];
            ref.index = reinterpret_cast<const ReferenceIndex *>(references[r]);
            ref.toCommon = ref_to_common + r * 16;
            invertAffine(ref.toCommon, ref.toLocal);
            ref.scale2 = ref.toCommon[0] * ref.toCommon[0] + ref.toCommon[1] * ref.toCommon[1] + ref.toCommon[2] * ref.toCommon[2];
        }
        const unsigned threads = max_thread_count > 0 ? static_cast<unsigned>(max_thread_count)
                                                      : std::max(1u, std::thread::hardware_concurrency());
        const size_t step = std::max<size_t>(1, data_count / std::max<uint32_t>(max_points ? max_points : 20000, 1));
        const size_t n = (data_count + step - 1) / step;
        std::vector<V3> P(n), Q(n), N(n);
        std::vector<uint8_t> ok(n, 0);
        const auto *bytes = static_cast<const uint8_t *>(data_vertices);
        parallelSmall(n, threads, [&](size_t lo, size_t hi) {
            for (size_t i = lo; i < hi; ++i) {
                float f[3];
                std::memcpy(f, bytes + (i * step) * data_stride, sizeof f);
                if (!isFinite(f)) continue;
                P[i] = apply(data_to_common, V3{f[0], f[1], f[2]});
                double d2 = max_distance * max_distance;
                V3 q{0, 0, 0}, normal{0, 0, 0};
                if (!refs.closest(P[i], d2, q, &normal)) continue;
                if (!(mLength(normal) > 0.5)) {
                    // Points of a cloud that do not lie on a surface: use the connecting direction instead (point-to-point
                    // constraint).
                    normal = mUnit(sub(P[i], q));
                    if (!(mLength(normal) > 0.5)) continue;
                }
                Q[i] = q; N[i] = normal; ok[i] = 1;
            }
        });
        V3 c{0, 0, 0};
        size_t pairs = 0;
        for (size_t i = 0; i < n; ++i) if (ok[i]) { c = add(c, P[i]); ++pairs; }
        if (pairs < 12) return finish(SA_NOTHING_TO_DO);
        c = mul(c, 1.0 / static_cast<double>(pairs));
        double r2 = 0;
        for (size_t i = 0; i < n; ++i) if (ok[i]) { const V3 d = sub(P[i], c); r2 += d.x * d.x + d.y * d.y + d.z * d.z; }
        const double rho = std::sqrt(r2 / static_cast<double>(pairs));
        if (!(rho > 0)) return finish(SA_NOTHING_TO_DO);
        double A[6][6] = {}, w[6], v[6][6];
        double sq = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!ok[i]) continue;
            const V3 arm = mul(mCross(sub(P[i], c), N[i]), 1 / rho);
            const double J[6] = {arm.x, arm.y, arm.z, N[i].x, N[i].y, N[i].z};
            for (int a = 0; a < 6; ++a) for (int b = 0; b < 6; ++b) A[a][b] += J[a] * J[b];
            const V3 d = sub(P[i], Q[i]);
            const double e = d.x * N[i].x + d.y * N[i].y + d.z * N[i].z;
            sq += e * e;
        }
        for (auto &row : A) for (double &x : row) x /= static_cast<double>(pairs);
        symmetricEigen<6>(A, w, v);
        int order[6] = {0, 1, 2, 3, 4, 5};
        std::sort(order, order + 6, [&](int a, int b) { return w[a] < w[b]; });
        for (int k = 0; k < 6; ++k) {
            result->eigenvalues[k] = w[order[k]];
            for (int a = 0; a < 6; ++a) result->eigenvectors[k * 6 + a] = v[a][order[k]];
        }
        result->pivot[0] = c.x; result->pivot[1] = c.y; result->pivot[2] = c.z;
        result->extent = rho;
        result->pairs = static_cast<uint32_t>(pairs);
        result->rms = std::sqrt(sq / static_cast<double>(pairs));
        return finish(SA_OK);
    } catch (const std::bad_alloc &) {
        return finish(SA_NOT_ENOUGH_MEMORY);
    } catch (...) {
        return finish(SA_FAILED);
    }
}

// ---------------------------------------------------------------------------------------------
// Wall thickness
// ---------------------------------------------------------------------------------------------

namespace {

/// Ray vs. bounding box: returns the entry distance; negative if no intersection or beyond tmax.
inline double rayBox(const ReferenceIndex::Node &n, const double o[3], const double inv[3], double tmax) {
    double t0 = 0, t1 = tmax;
    for (int a = 0; a < 3; ++a) {
        double near = (n.lo[a] - o[a]) * inv[a], far = (n.hi[a] - o[a]) * inv[a];
        if (near > far) std::swap(near, far);
        // The bounding box is single precision; leave a little margin.
        t0 = std::max(t0, near - 1e-6 * std::abs(near));
        t1 = std::min(t1, far + 1e-6 * std::abs(far));
        if (t0 > t1) return -1;
    }
    return t0;
}

/// Closest ray-triangle intersection (t in (tmin, tmax)); negative if none.
double rayCast(const ReferenceIndex &index, V3 origin, V3 dir, double tmin, double tmax) {
    if (index.triangles.empty() || index.nodes.empty()) return -1;
    const double o[3] = {origin.x, origin.y, origin.z};
    const double d[3] = {dir.x, dir.y, dir.z};
    double inv[3];
    for (int a = 0; a < 3; ++a) inv[a] = std::abs(d[a]) > 1e-300 ? 1 / d[a] : (d[a] < 0 ? -1e300 : 1e300);
    double best = tmax;
    uint32_t stack[128];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const ReferenceIndex::Node &n = index.nodes[stack[--top]];
        const double entry = rayBox(n, o, inv, best);
        if (entry < 0) continue;
        if (n.count > 0) {
            for (uint32_t k = n.first; k < n.first + n.count; ++k) {
                const uint32_t *v = index.indices + static_cast<size_t>(index.triangles[k]) * 3;
                const V3 a = index.point(v[0]), e1 = sub(index.point(v[1]), a), e2 = sub(index.point(v[2]), a);
                const V3 p = mCross(dir, e2);
                const double det = e1.x * p.x + e1.y * p.y + e1.z * p.z;
                if (std::abs(det) < 1e-300) continue;
                const double f = 1 / det;
                const V3 s = sub(origin, a);
                const double u = f * (s.x * p.x + s.y * p.y + s.z * p.z);
                if (u < -1e-9 || u > 1 + 1e-9) continue;
                const V3 q = mCross(s, e1);
                const double w = f * (dir.x * q.x + dir.y * q.y + dir.z * q.z);
                if (w < -1e-9 || u + w > 1 + 1e-9) continue;
                const double t = f * (e2.x * q.x + e2.y * q.y + e2.z * q.z);
                if (t > tmin && t < best) best = t;
            }
            continue;
        }
        if (top < 126) { stack[top++] = n.first; stack[top++] = n.first + 1; }
    }
    return best < tmax ? best : -1;
}

} // namespace

extern "C" SAStatus sa_thickness(const SAIndex *index_handle, const void *vertices, size_t count, size_t stride,
                                 size_t normal_offset, double max_thickness, int32_t max_thread_count, float *out) {
    if (!index_handle || !vertices || !out || stride < 12 || normal_offset + 3 > stride || !(max_thickness > 0))
        return SA_INVALID_INPUT;
    try {
        const ReferenceIndex &index = *reinterpret_cast<const ReferenceIndex *>(index_handle);
        if (index.triangles.empty()) return SA_INVALID_INPUT;
        const unsigned threads = max_thread_count > 0 ? static_cast<unsigned>(max_thread_count)
                                                      : std::max(1u, std::thread::hardware_concurrency());
        const auto *bytes = static_cast<const uint8_t *>(vertices);
        // Move the origin inward slightly to avoid the faces the vertex itself belongs to.
        const double skip = max_thickness * 1e-5;
        parallelSmall(count, threads, [&](size_t lo, size_t hi) {
            for (size_t i = lo; i < hi; ++i) {
                float f[3];
                std::memcpy(f, bytes + i * stride, sizeof f);
                const auto *nb = reinterpret_cast<const int8_t *>(bytes + i * stride + normal_offset);
                const V3 n = mUnit(V3{static_cast<double>(nb[0]), static_cast<double>(nb[1]), static_cast<double>(nb[2])});
                if (!isFinite(f) || !(mLength(n) > 0.5)) { out[i] = std::numeric_limits<float>::quiet_NaN(); continue; }
                const V3 dir = mul(n, -1);
                const double t = rayCast(index, V3{f[0], f[1], f[2]}, dir, skip, max_thickness);
                out[i] = t > 0 ? static_cast<float>(t) : std::numeric_limits<float>::quiet_NaN();
            }
        });
        return SA_OK;
    } catch (...) {
        return SA_FAILED;
    }
}
