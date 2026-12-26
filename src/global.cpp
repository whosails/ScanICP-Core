// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Global alignment of many overlapping scans (sa_global_align).
//
// Each round:
//   1. Candidate pairs: bounding boxes (grown by 5%) that overlap; then a coarse voxel grid with a rough normal
//      direction per cell estimates how much the surfaces really overlap. Only real overlaps are kept, at most the
//      10 best neighbours per object.
//   2. Pairwise robust point-to-plane ICP on every pair, in parallel (one thread per pair). A watchdog stops pairs
//      that take far longer than the others: they are almost always surfaces that do not really touch.
//   3. Pose graph: each usable pair says "object j should sit at T_i * rel". A few virtual points in the overlap
//      region of every pair must coincide; all free poses are solved together by Gauss-Newton (small rotation +
//      translation per object), so the error is shared instead of being passed along a chain.
//   4. Constraints whose residual after the solve stays far above the median are dropped and the solve is repeated.
// Rounds repeat until the poses change by less than a quarter of the pairwise RMS.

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
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct V3 {
    double x = 0, y = 0, z = 0;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double length(V3 a) { return std::sqrt(dot(a, a)); }
inline bool isFinite(V3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }
inline V3 vmin(V3 a, V3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3 vmax(V3 a, V3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

/// 4x4 matrix, column-major (m[col * 4 + row]), like the public API.
using M4 = std::array<double, 16>;

M4 identity() { return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }

M4 multiply(const M4 &a, const M4 &b) {
    M4 c{};
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + row] * b[col * 4 + k];
            c[col * 4 + row] = s;
        }
    return c;
}

V3 transformPoint(const M4 &m, V3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}

V3 rotate(const M4 &m, V3 v) {
    return {m[0] * v.x + m[4] * v.y + m[8] * v.z, m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z};
}

/// Inverse of an affine matrix (general 3x3 part, so uniform scale is fine).
M4 inverse(const M4 &m) {
    const double a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
    const double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    const double s = det != 0 ? 1 / det : 0;
    M4 r = identity();
    r[0] = A * s;                 r[4] = -(b * i - c * h) * s; r[8] = (b * f - c * e) * s;
    r[1] = B * s;                 r[5] = (a * i - c * g) * s;  r[9] = -(a * f - c * d) * s;
    r[2] = C * s;                 r[6] = -(a * h - b * g) * s; r[10] = (a * e - b * d) * s;
    const V3 t{m[12], m[13], m[14]};
    const V3 u = rotate(r, t);
    r[12] = -u.x; r[13] = -u.y; r[14] = -u.z;
    return r;
}

/// Rotate by the rotation vector omega (radians) about `center`, then translate by t.
M4 step(V3 omega, V3 t, V3 center) {
    M4 r = identity();
    const double angle = length(omega);
    if (angle > 1e-15) {
        const double kx = omega.x / angle, ky = omega.y / angle, kz = omega.z / angle;
        const double c = std::cos(angle), s = std::sin(angle), v = 1 - c;
        // Rodrigues, written column-major.
        r[0] = v * kx * kx + c;      r[4] = v * kx * ky - s * kz; r[8] = v * kx * kz + s * ky;
        r[1] = v * kx * ky + s * kz; r[5] = v * ky * ky + c;      r[9] = v * ky * kz - s * kx;
        r[2] = v * kx * kz - s * ky; r[6] = v * ky * kz + s * kx; r[10] = v * kz * kz + c;
    }
    const V3 shift = center + t - rotate(r, center);
    r[12] = shift.x; r[13] = shift.y; r[14] = shift.z;
    return r;
}

struct Box {
    V3 lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity()};
    V3 hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()};
    void add(V3 p) { lo = vmin(lo, p); hi = vmax(hi, p); }
    V3 center() const { return (lo + hi) * 0.5; }
    V3 size() const { return hi - lo; }
    double diagonal() const { return length(size()); }
    double radius() const { return diagonal() * 0.5; }
    /// The 8 corners and the centre.
    std::array<V3, 9> points() const {
        std::array<V3, 9> out;
        for (int i = 0; i < 8; ++i)
            out[i] = {i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z};
        out[8] = center();
        return out;
    }
    Box transformed(const M4 &m) const {
        Box b;
        const auto p = points();
        for (int i = 0; i < 8; ++i) b.add(transformPoint(m, p[i]));
        return b;
    }
};

/// Intersection of two boxes; if they do not intersect, a small box between their centres.
Box intersection(const Box &a, const Box &b) {
    Box r;
    r.lo = vmax(a.lo, b.lo);
    r.hi = vmin(a.hi, b.hi);
    if (r.hi.x > r.lo.x && r.hi.y > r.lo.y && r.hi.z > r.lo.z) return r;
    const V3 c = (a.center() + b.center()) * 0.5;
    const double pad = std::min(a.radius(), b.radius()) * 0.1;
    r.lo = c - V3{pad, pad, pad};
    r.hi = c + V3{pad, pad, pad};
    return r;
}

double volume(const Box &b) {
    const V3 s = b.size();
    return std::max(s.x * s.y * s.z, 1e-12);
}

// ---------------------------------------------------------------------------------------------
// Overlap estimate: coarse voxel cells with a rough normal direction.
//
// Bounding boxes alone accept many pairs whose boxes intersect but whose surfaces do not touch (on the Lucy global-12
// case only 24 of 65 box pairs really overlap), and those are the most expensive ICP runs. Each object's sampled
// vertices go into coarse cells keyed by position and by which of the six axis directions the normal points to; the
// share of the smaller object's cells that the other object also has (within one cell) estimates the overlap. Cells
// are larger than the misalignment, so a few centimetres off still counts. The normals of point clouds are estimated
// and may point to either side, so there it is one of three axes.
// ---------------------------------------------------------------------------------------------

struct Samples {
    std::vector<V3> points;  // storage coordinates
    std::vector<V3> normals; // storage coordinates, zero where there is none
    bool oriented = true;    // false for point clouds: the normals may point to either side

    void leaveOutInvalid() {
        size_t kept = 0;
        for (size_t i = 0; i < points.size(); ++i) {
            if (!isFinite(points[i])) continue;
            points[kept] = points[i];
            normals[kept++] = normals[i];
        }
        points.resize(kept);
        normals.resize(kept);
    }
};

bool isMesh(const SAGlobalObject &o) { return o.indices && o.index_count >= 3; }

Samples sampleObject(const SAGlobalObject &o, size_t maxSamples = 40000) {
    Samples s;
    const size_t count = o.vertex_count;
    if (count == 0) return s;
    const size_t step = std::max<size_t>(1, count / maxSamples);
    const size_t n = (count + step - 1) / step;
    s.points.resize(n);
    s.normals.assign(n, V3{});
    const auto *base = static_cast<const unsigned char *>(o.vertices);
    auto vertex = [&](size_t i) {
        float p[3];
        std::memcpy(p, base + i * o.stride, sizeof p);
        return V3{p[0], p[1], p[2]};
    };
    for (size_t k = 0; k < n; ++k) s.points[k] = vertex(k * step);
    if (isMesh(o)) {
        // Area-weighted normals, accumulated only at the sampled vertices.
        for (size_t t = 0; t + 2 < o.index_count; t += 3) {
            const uint32_t ia = o.indices[t], ib = o.indices[t + 1], ic = o.indices[t + 2];
            if (ia >= count || ib >= count || ic >= count) continue;
            if (ia % step && ib % step && ic % step) continue;
            const V3 a = vertex(ia), b = vertex(ib), c = vertex(ic);
            const V3 u = b - a, v = c - a;
            const V3 w{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
            if (!isFinite(w)) continue;
            for (uint32_t i : {ia, ib, ic})
                if (i % step == 0) s.normals[i / step] = s.normals[i / step] + w;
        }
        s.leaveOutInvalid();
    } else {
        s.oriented = false;
        s.leaveOutInvalid();
        const size_t valid = s.points.size();
        std::vector<float> points(valid * 3);
        for (size_t k = 0; k < valid; ++k) {
            points[k * 3] = float(s.points[k].x); points[k * 3 + 1] = float(s.points[k].y); points[k * 3 + 2] = float(s.points[k].z);
        }
        const scanalign::KDTree3<float> tree(valid, [&](size_t i, size_t d) { return points[i * 3 + d]; }, 16);
        const size_t neighbours = scanalign::neighboursForNoise(tree, points.data(), valid);
        for (size_t k = 0; k < valid; ++k) {
            scanalign::LocalPlane plane;
            if (scanalign::fitLocalPlane(tree, points.data(), &points[k * 3], neighbours, plane))
                s.normals[k] = {plane.normal[0], plane.normal[1], plane.normal[2]};
        }
    }
    return s;
}

/// Normal directions: 0 ... 5 = +x, -x, +y, -y, +z, -z; 6 ... 8 = along x, y or z, to either side; 9 = unknown.
/// kSameDirection lists which of them agree with each (-1: end of the list).
const int kSameDirection[10][3] = {{0, 6, -1}, {1, 6, -1}, {2, 7, -1}, {3, 7, -1}, {4, 8, -1},
                                   {5, 8, -1}, {6, 0, 1},  {7, 2, 3},  {8, 4, 5},  {9, -1, -1}};

inline uint64_t cellKey(int64_t x, int64_t y, int64_t z, int direction) {
    // 20 bits per coordinate (+/- 524,288 cells), 4 bits for the normal direction.
    return ((uint64_t(x) & 0xFFFFF) << 44) | ((uint64_t(y) & 0xFFFFF) << 24) | ((uint64_t(z) & 0xFFFFF) << 4) | uint64_t(direction);
}
inline int64_t signExtend20(uint64_t v) { return v >= 0x80000 ? int64_t(v) - 0x100000 : int64_t(v); }

std::unordered_set<uint64_t> cells(const Samples &s, const M4 &pose, double cell) {
    std::unordered_set<uint64_t> keys;
    keys.reserve(s.points.size() / 4 + 16);
    for (size_t i = 0; i < s.points.size(); ++i) {
        const V3 w = transformPoint(pose, s.points[i]);
        int direction = 9;
        const V3 n = rotate(pose, s.normals[i]);
        if (dot(n, n) > 0) {
            const double ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
            const int axis = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
            direction = s.oriented ? 2 * axis + ((axis == 0 ? n.x : axis == 1 ? n.y : n.z) >= 0 ? 0 : 1) : 6 + axis;
        }
        keys.insert(cellKey(int64_t(std::floor(w.x / cell)), int64_t(std::floor(w.y / cell)),
                            int64_t(std::floor(w.z / cell)), direction));
    }
    return keys;
}

/// Share of the smaller set's cells that have a cell of the same direction in the other set within one cell.
double overlapRatio(const std::unordered_set<uint64_t> &a, const std::unordered_set<uint64_t> &b) {
    const auto &small = a.size() <= b.size() ? a : b;
    const auto &large = a.size() <= b.size() ? b : a;
    if (small.empty()) return 0;
    size_t hit = 0;
    for (uint64_t k : small) {
        const int64_t z = signExtend20((k >> 4) & 0xFFFFF), y = signExtend20((k >> 24) & 0xFFFFF),
                      x = signExtend20((k >> 44) & 0xFFFFF);
        bool found = false;
        for (int direction : kSameDirection[k & 15]) {
            if (direction < 0) break;
            for (int dx = -1; dx <= 1 && !found; ++dx)
                for (int dy = -1; dy <= 1 && !found; ++dy)
                    for (int dz = -1; dz <= 1 && !found; ++dz)
                        found = large.count(cellKey(x + dx, y + dy, z + dz, direction)) != 0;
        }
        hit += found;
    }
    return double(hit) / double(small.size());
}

/// Pairs whose boxes (grown by 5% of their diagonal) overlap by more than 2% of the smaller box's volume; each
/// object keeps its `perObject` best neighbours.
std::vector<std::pair<int, int>> boxPairs(const std::vector<Box> &boxes, size_t perObject) {
    const size_t n = boxes.size();
    std::vector<Box> grown(n);
    for (size_t k = 0; k < n; ++k) {
        const double pad = boxes[k].diagonal() * 0.05;
        grown[k].lo = boxes[k].lo - V3{pad, pad, pad};
        grown[k].hi = boxes[k].hi + V3{pad, pad, pad};
    }
    std::vector<std::vector<std::pair<int, double>>> candidates(n);
    for (size_t a = 0; a < n; ++a)
        for (size_t b = a + 1; b < n; ++b) {
            const V3 lo = vmax(grown[a].lo, grown[b].lo), hi = vmin(grown[a].hi, grown[b].hi);
            if (!(hi.x > lo.x && hi.y > lo.y && hi.z > lo.z)) continue;
            const double ratio = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z) / std::min(volume(grown[a]), volume(grown[b]));
            if (ratio <= 0.02) continue;
            candidates[a].push_back({int(b), ratio});
            candidates[b].push_back({int(a), ratio});
        }
    std::unordered_set<int64_t> seen;
    std::vector<std::pair<int, int>> pairs;
    for (size_t a = 0; a < n; ++a) {
        auto &list = candidates[a];
        std::stable_sort(list.begin(), list.end(), [](const auto &x, const auto &y) { return x.second > y.second; });
        for (size_t k = 0; k < list.size() && k < perObject; ++k) {
            const int lo = std::min(int(a), list[k].first), hi = std::max(int(a), list[k].first);
            if (seen.insert(int64_t(lo) * int64_t(n) + hi).second) pairs.push_back({lo, hi});
        }
    }
    return pairs;
}

// ---------------------------------------------------------------------------------------------
// Pose graph.
// ---------------------------------------------------------------------------------------------

struct Constraint {
    int i, j;
    /// Pose of j relative to i: T_j should equal T_i * rel.
    M4 rel;
    /// Virtual points in the overlap region, in j's storage coordinates.
    std::array<V3, 9> points;
    double weight;
};

struct Solution {
    std::vector<M4> poses;
    std::vector<double> residuals; // RMS distance of each constraint's virtual points after the solve
    std::vector<char> unconnected; // no constraint reaches a held object: pose unchanged
    std::vector<char> floating;    // connected to each other but not to a fixed object
};

/// Symmetric positive definite solve (row-major m x m). Returns false if not positive definite.
bool choleskySolve(std::vector<double> a, const std::vector<double> &b, size_t m, std::vector<double> &x) {
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double s = a[i * m + j];
            for (size_t k = 0; k < j; ++k) s -= a[i * m + k] * a[j * m + k];
            if (i == j) {
                if (!(s > 0)) return false;
                a[i * m + i] = std::sqrt(s);
            } else {
                a[i * m + j] = s / a[j * m + j];
            }
        }
    std::vector<double> y(m);
    for (size_t i = 0; i < m; ++i) {
        double s = b[i];
        for (size_t k = 0; k < i; ++k) s -= a[i * m + k] * y[k];
        y[i] = s / a[i * m + i];
    }
    x.assign(m, 0);
    for (size_t i = m; i-- > 0;) {
        double s = y[i];
        for (size_t k = i + 1; k < m; ++k) s -= a[k * m + i] * x[k];
        x[i] = s / a[i * m + i];
    }
    return true;
}

/// fixed: objects that do not move. priority: within a group that overlaps but does not connect to a fixed object,
/// the member with the highest priority is held and the others are solved against it.
Solution solvePoseGraph(const std::vector<M4> &start, const std::vector<char> &fixed,
                        const std::vector<Constraint> &constraints, V3 center, const std::vector<double> &priority,
                        int iterations = 30) {
    const size_t n = start.size();
    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    for (const auto &c : constraints) parent[find(c.i)] = find(c.j);
    std::vector<char> anchored(n, 0);
    for (size_t k = 0; k < n; ++k) if (fixed[k]) anchored[find(int(k))] = 1;

    Solution s;
    s.poses = start;
    s.unconnected.assign(n, 0);
    s.floating.assign(n, 0);
    std::vector<char> held = fixed;
    std::unordered_map<int, std::vector<int>> groups;
    for (size_t k = 0; k < n; ++k) if (!anchored[find(int(k))]) groups[find(int(k))].push_back(int(k));
    for (auto &entry : groups) {
        auto &group = entry.second;
        if (group.size() < 2) continue;
        const int best = *std::max_element(group.begin(), group.end(), [&](int a, int b) { return priority[a] < priority[b]; });
        held[best] = 1;
        for (int k : group) s.floating[k] = 1;
    }
    std::vector<int> unknown(n, -1), free;
    for (size_t k = 0; k < n; ++k) {
        if (held[k]) continue;
        if (anchored[find(int(k))] || s.floating[k]) { unknown[k] = int(free.size()); free.push_back(int(k)); }
        else s.unconnected[k] = 1;
    }

    const size_t m = free.size() * 6;
    if (m > 0) {
        std::vector<double> h, g, x;
        for (int it = 0; it < iterations; ++it) {
            h.assign(m * m, 0);
            g.assign(m, 0);
            for (const auto &c : constraints) {
                const int ui = unknown[c.i], uj = unknown[c.j];
                if (ui < 0 && uj < 0) continue;
                const double w = c.weight / double(c.points.size());
                const M4 ti = multiply(s.poses[c.i], c.rel);
                for (const V3 &p : c.points) {
                    const V3 a = transformPoint(ti, p), b = transformPoint(s.poses[c.j], p);
                    const V3 r = a - b;
                    // Jacobian (3x6): for i it is [ -[a-c]x | I ], for j it is [ [b-c]x | -I ].
                    double J[2][3][6];
                    int offset[2], blocks = 0;
                    auto fill = [&](double (&jac)[3][6], V3 v, double sg) {
                        const double row0[6] = {0, sg * v.z, -sg * v.y, sg, 0, 0};
                        const double row1[6] = {-sg * v.z, 0, sg * v.x, 0, sg, 0};
                        const double row2[6] = {sg * v.y, -sg * v.x, 0, 0, 0, sg};
                        std::memcpy(jac[0], row0, sizeof row0);
                        std::memcpy(jac[1], row1, sizeof row1);
                        std::memcpy(jac[2], row2, sizeof row2);
                    };
                    if (ui >= 0) { fill(J[blocks], a - center, 1); offset[blocks++] = ui * 6; }
                    if (uj >= 0) { fill(J[blocks], b - center, -1); offset[blocks++] = uj * 6; }
                    const double rr[3] = {r.x, r.y, r.z};
                    for (int A = 0; A < blocks; ++A) {
                        for (int col = 0; col < 6; ++col) {
                            double sum = 0;
                            for (int k = 0; k < 3; ++k) sum += J[A][k][col] * rr[k];
                            g[offset[A] + col] -= w * sum;
                        }
                        for (int B = 0; B < blocks; ++B)
                            for (int row = 0; row < 6; ++row)
                                for (int col = 0; col < 6; ++col) {
                                    double sum = 0;
                                    for (int k = 0; k < 3; ++k) sum += J[A][k][row] * J[B][k][col];
                                    h[(offset[A] + row) * m + offset[B] + col] += w * sum;
                                }
                    }
                }
            }
            // A little damping keeps weakly constrained directions (a narrow strip of overlap) from running off. When
            // the matrix is numerically not positive definite, increase the damping and try again rather than taking
            // no step (which would look like convergence).
            double trace = 0;
            for (size_t k = 0; k < m; ++k) trace += h[k * m + k];
            double damping = std::max(trace / double(m), 1e-12) * 1e-9;
            bool solved = false;
            for (int attempt = 0; attempt < 12 && !solved; ++attempt) {
                std::vector<double> damped = h;
                for (size_t k = 0; k < m; ++k) damped[k * m + k] += damping;
                solved = choleskySolve(std::move(damped), g, m, x);
                damping *= 10;
            }
            if (!solved) break;
            double biggest = 0;
            for (size_t u = 0; u < free.size(); ++u) {
                const V3 omega{x[u * 6], x[u * 6 + 1], x[u * 6 + 2]}, t{x[u * 6 + 3], x[u * 6 + 4], x[u * 6 + 5]};
                s.poses[free[u]] = multiply(step(omega, t, center), s.poses[free[u]]);
                biggest = std::max(biggest, length(omega) * 1000 + length(t));
            }
            if (biggest < 1e-9) break;
        }
    }
    s.residuals.reserve(constraints.size());
    for (const auto &c : constraints) {
        const M4 ti = multiply(s.poses[c.i], c.rel);
        double sum = 0;
        for (const V3 &p : c.points) {
            const V3 d = transformPoint(ti, p) - transformPoint(s.poses[c.j], p);
            sum += dot(d, d);
        }
        s.residuals.push_back(std::sqrt(sum / double(c.points.size())));
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// Pairwise ICP with cancellation (global cancel + per-pair watchdog).
// ---------------------------------------------------------------------------------------------

struct PairCancel {
    std::atomic<bool> cancel{false};
    const std::atomic<bool> *global = nullptr;
};

int32_t pairProgress(void *context, float) {
    const auto *c = static_cast<const PairCancel *>(context);
    return (c->cancel.load(std::memory_order_relaxed) || c->global->load(std::memory_order_relaxed)) ? 1 : 0;
}

struct PairResult {
    bool ok = false;
    M4 delta = identity();
    double rms = 0;
    uint32_t points = 0;
};

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

extern "C" SAGlobalParams sa_global_default_params(void) {
    SAGlobalParams p;
    p.max_rounds = 3;
    p.prealigned_rms = 0;
    p.sampling_limit = 20000;
    p.max_thread_count = 0;
    return p;
}

extern "C" SAStatus sa_global_align(const SAGlobalObject *objects, size_t count, const SAGlobalParams *params_in,
                                    SAProgress progress, void *context, double *out_to_common, int32_t *out_states,
                                    double *out_rms, SAGlobalResult *result) {
    SAGlobalResult local{};
    if (!result) result = &local;
    std::memset(result, 0, sizeof(*result));
    auto finish = [&](SAStatus s) {
        result->status = s;
        return s;
    };
    if (!objects || count < 2 || !out_to_common) return finish(SA_INVALID_INPUT);
    for (size_t k = 0; k < count; ++k)
        if (!objects[k].vertices || objects[k].vertex_count < 3 || objects[k].stride < 12) return finish(SA_INVALID_INPUT);
    const SAGlobalParams params = params_in ? *params_in : sa_global_default_params();
    const unsigned rounds = params.max_rounds ? params.max_rounds : 3;
    const unsigned threads = params.max_thread_count > 0 ? unsigned(params.max_thread_count)
                                                         : std::max(1u, std::thread::hardware_concurrency());
    const size_t n = count;

    try {
        std::atomic<bool> cancelled{false};
        std::mutex progressLock;
        auto report = [&](float percent) {
            if (!progress) return cancelled.load();
            std::lock_guard<std::mutex> lock(progressLock);
            if (progress(context, percent) != 0) cancelled = true;
            return cancelled.load();
        };

        std::vector<M4> poses(n);
        std::vector<char> fixed(n, 0);
        std::vector<double> primitives(n);
        std::vector<Box> localBoxes(n);
        bool anyFixed = false;
        for (size_t k = 0; k < n; ++k) {
            std::copy(objects[k].to_common, objects[k].to_common + 16, poses[k].begin());
            fixed[k] = objects[k].fixed != 0;
            anyFixed |= fixed[k] != 0;
            primitives[k] = isMesh(objects[k]) ? double(objects[k].index_count / 3) : double(objects[k].vertex_count);
            const auto *base = static_cast<const unsigned char *>(objects[k].vertices);
            size_t valid = 0;
            for (size_t i = 0; i < objects[k].vertex_count; ++i) {
                float p[3];
                std::memcpy(p, base + i * objects[k].stride, sizeof p);
                if (!scanalign::isFinite(p)) continue;
                localBoxes[k].add({p[0], p[1], p[2]});
                ++valid;
            }
            if (valid < 3) return finish(SA_INVALID_INPUT);
        }
        if (!anyFixed) fixed[std::max_element(primitives.begin(), primitives.end()) - primitives.begin()] = 1;
        const std::vector<M4> start = poses;
        Box all;
        for (size_t k = 0; k < n; ++k) {
            const Box b = localBoxes[k].transformed(poses[k]);
            all.add(b.lo);
            all.add(b.hi);
        }
        const V3 center = all.center();
        if (report(1)) return finish(SA_CANCELLED);

        // Samples for the overlap estimate, once per object.
        std::vector<Samples> samples(n);
        {
            std::atomic<size_t> next{0};
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < std::min<unsigned>(threads, unsigned(n)); ++t)
                pool.emplace_back([&] {
                    for (size_t k; (k = next.fetch_add(1)) < n;) samples[k] = sampleObject(objects[k]);
                });
            for (auto &t : pool) t.join();
        }

        // Closest-point indexes of the objects that act as references, built once and reused every round.
        std::vector<std::unique_ptr<SAIndex, void (*)(SAIndex *)>> indexes;
        indexes.reserve(n);
        for (size_t k = 0; k < n; ++k) indexes.emplace_back(nullptr, sa_index_free);

        SAICPParams icp = sa_icp_default_params();
        icp.method = 1;
        icp.max_thread_count = 1; // parallel over pairs; each ICP uses one thread
        icp.sampling_limit = params.sampling_limit ? params.sampling_limit : 20000;
        // Pairs that still have fewer matched points than this after 12 iterations are dropped anyway: give up early.
        icp.min_point_count = 1000;

        std::unordered_set<int64_t> failedKeys; // pairs tried in a previous round but not used
        std::vector<char> lastUnconnected(n, 0), lastFloating(n, 0);
        double previousMedian = params.prealigned_rms > 0 ? params.prealigned_rms : 0;
        std::vector<std::vector<double>> objectRMS(n);
        std::vector<char> unconnected(n, 0), floating(n, 0);

        for (unsigned round = 0; round < rounds; ++round) {
            result->rounds = round + 1;
            const float roundStart = 2 + 96.0f * float(round) / float(rounds), roundSpan = 96.0f / float(rounds);
            std::vector<Box> boxes(n);
            for (size_t k = 0; k < n; ++k) boxes[k] = localBoxes[k].transformed(poses[k]);

            // 1. Candidate pairs: boxes, then the cell-based overlap estimate.
            const auto candidates = boxPairs(boxes, 40);
            std::vector<double> diagonals(n);
            for (size_t k = 0; k < n; ++k) diagonals[k] = boxes[k].diagonal();
            const double cell = std::max(median(diagonals) * 0.02, 1e-9);
            std::vector<std::unordered_set<uint64_t>> cellSets(n);
            {
                std::atomic<size_t> next{0};
                std::vector<std::thread> pool;
                for (unsigned t = 0; t < std::min<unsigned>(threads, unsigned(n)); ++t)
                    pool.emplace_back([&] {
                        for (size_t k; (k = next.fetch_add(1)) < n;) cellSets[k] = cells(samples[k], poses[k], cell);
                    });
                for (auto &t : pool) t.join();
            }
            std::vector<std::vector<std::pair<int, double>>> neighbours(n);
            for (const auto &c : candidates) {
                const double r = overlapRatio(cellSets[c.first], cellSets[c.second]);
                if (r < 0.03) continue;
                neighbours[c.first].push_back({c.second, r});
                neighbours[c.second].push_back({c.first, r});
            }
            struct Ranked { int a, b; double ratio; };
            std::vector<Ranked> ranked;
            std::unordered_set<int64_t> seen;
            for (size_t a = 0; a < n; ++a) {
                auto &list = neighbours[a];
                std::stable_sort(list.begin(), list.end(), [](const auto &x, const auto &y) { return x.second > y.second; });
                for (size_t k = 0; k < list.size() && k < 10; ++k) {
                    const int lo = std::min(int(a), list[k].first), hi = std::max(int(a), list[k].first);
                    if (seen.insert(int64_t(lo) * int64_t(n) + hi).second) ranked.push_back({lo, hi, list[k].second});
                }
            }
            // Large overlaps first: they are quick, and finishing first they tell the watchdog what "normal" is.
            std::stable_sort(ranked.begin(), ranked.end(), [](const Ranked &x, const Ranked &y) { return x.ratio > y.ratio; });
            // From the second round on, pairs tried before without being used are not recomputed (mostly surfaces that
            // do not really overlap, and waiting for them to time out is the most expensive part) - unless one of the
            // two is not yet connected to a fixed object.
            std::vector<Ranked> pairs;
            for (const auto &r : ranked) {
                const int64_t key = int64_t(r.a) * int64_t(n) + r.b;
                const bool connected = !lastUnconnected[r.a] && !lastFloating[r.a] && !lastUnconnected[r.b] && !lastFloating[r.b];
                if (!(failedKeys.count(key) && connected)) pairs.push_back(r);
            }
            if (report(roundStart + roundSpan * 0.05f)) return finish(SA_CANCELLED);

            // 2. Pairwise ICP. The object with fewer triangles (points, for clouds) moves onto the other; a cloud always
            // moves onto a mesh, whose surface is known better.
            icp.initial_gate = previousMedian > 0 ? 10 * previousMedian : 0;
            std::vector<int> refOf(pairs.size()), movOf(pairs.size());
            std::vector<char> neededIndex(n, 0);
            for (size_t k = 0; k < pairs.size(); ++k) {
                const int a = pairs[k].a, b = pairs[k].b;
                refOf[k] = isMesh(objects[a]) != isMesh(objects[b]) ? (isMesh(objects[a]) ? a : b)
                           : primitives[a] >= primitives[b] ? a : b;
                movOf[k] = refOf[k] == a ? b : a;
                if (!indexes[refOf[k]]) neededIndex[refOf[k]] = 1;
            }
            {
                std::vector<int> needed;
                for (size_t k = 0; k < n; ++k) if (neededIndex[k]) needed.push_back(int(k));
                std::atomic<size_t> next{0};
                std::atomic<bool> outOfMemory{false};
                std::vector<std::thread> pool;
                for (unsigned t = 0; t < std::min<unsigned>(threads, unsigned(needed.size())); ++t)
                    pool.emplace_back([&] {
                        for (size_t i; (i = next.fetch_add(1)) < needed.size();) {
                            const SAGlobalObject &o = objects[needed[i]];
                            SAIndex *index = sa_index_create(o.vertices, o.vertex_count, o.stride, o.indices, o.index_count, 1);
                            if (!index) outOfMemory = true;
                            indexes[needed[i]].reset(index);
                        }
                    });
                for (auto &t : pool) t.join();
                if (outOfMemory) return finish(SA_NOT_ENOUGH_MEMORY);
            }

            std::vector<PairResult> results(pairs.size());
            std::vector<PairCancel> cancels(pairs.size());
            for (auto &c : cancels) c.global = &cancelled;
            // Watchdog: a pair whose surfaces barely touch finds few matches, keeps widening its gate and can run for a
            // minute or two while normal pairs take seconds; its result would be dropped anyway. A pair running more
            // than 4x the median duration of the finished pairs (at least 15 s) is stopped and counted as not
            // aligned - except pairs with a voxel overlap of 0.8 or more, which certainly overlap and are only slow
            // because one side is large (for example a full reference model), and are the most useful constraints.
            using Clock = std::chrono::steady_clock;
            std::vector<Clock::time_point> began(pairs.size());
            std::vector<std::atomic<int>> running(pairs.size());
            for (auto &r : running) r = 0;
            std::vector<double> durations;
            std::mutex durationLock;
            std::atomic<size_t> next{0}, done{0};
            std::atomic<bool> watching{true};
            std::thread watchdog([&] {
                while (watching.load()) {
                    std::vector<double> finished;
                    {
                        std::lock_guard<std::mutex> lock(durationLock);
                        finished = durations;
                    }
                    const double budget = finished.size() >= 3 ? std::max(15.0, median(finished) * 4)
                                                               : std::numeric_limits<double>::infinity();
                    const auto now = Clock::now();
                    for (size_t k = 0; k < pairs.size(); ++k) {
                        if (running[k].load() != 1 || pairs[k].ratio >= 0.8) continue;
                        if (std::chrono::duration<double>(now - began[k]).count() > budget) cancels[k].cancel = true;
                    }
                    report(roundStart + roundSpan * (0.1f + 0.8f * float(done.load()) / float(std::max<size_t>(pairs.size(), 1))));
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
            });
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < std::min<unsigned>(threads, unsigned(std::max<size_t>(pairs.size(), 1))); ++t)
                pool.emplace_back([&] {
                    for (size_t k; (k = next.fetch_add(1)) < pairs.size();) {
                        if (cancelled.load()) break;
                        began[k] = Clock::now();
                        running[k] = 1;
                        const SAGlobalObject &mov = objects[movOf[k]];
                        const SAIndex *ref = indexes[refOf[k]].get();
                        SAResult r{};
                        const SAStatus status = sa_icp_indexed(mov.vertices, mov.vertex_count, mov.stride, poses[movOf[k]].data(),
                                                               mov.indices, mov.index_count, &ref, poses[refOf[k]].data(), 1,
                                                               &icp, pairProgress, nullptr, &cancels[k], &r);
                        running[k] = 2;
                        {
                            std::lock_guard<std::mutex> lock(durationLock);
                            durations.push_back(std::chrono::duration<double>(Clock::now() - began[k]).count());
                        }
                        if (status == SA_OK || status == SA_NOTHING_TO_DO) {
                            results[k].ok = true;
                            std::copy(r.matrix, r.matrix + 16, results[k].delta.begin());
                            results[k].rms = r.rms;
                            results[k].points = r.point_count;
                        }
                        done.fetch_add(1);
                    }
                });
            for (auto &t : pool) t.join();
            watching = false;
            watchdog.join();
            if (cancelled.load()) return finish(SA_CANCELLED);

            // 3. Constraints: only pairs with enough matched points and an RMS that is not far off.
            std::vector<double> rmsList;
            for (const auto &r : results) if (r.ok && r.points >= 1000) rmsList.push_back(r.rms);
            const double medianRMS = median(rmsList);
            // How far each pair moved its moving object (largest displacement of its box corners). Global alignment only
            // fine-tunes: a pair that moves its object far more than most pairs is almost always wrong (on a real scan
            // one pair moved a piece by 120 mm). If a piece hangs on that single pair there is no redundancy for the
            // residual check below to catch it, so it is stopped here.
            std::vector<double> motions(pairs.size(), std::numeric_limits<double>::infinity());
            std::vector<double> typical;
            for (size_t k = 0; k < pairs.size(); ++k) {
                if (!results[k].ok) continue;
                double worst = 0;
                for (const V3 &p : boxes[movOf[k]].points()) worst = std::max(worst, length(transformPoint(results[k].delta, p) - p));
                motions[k] = worst;
                typical.push_back(worst);
            }
            const double motionLimit = typical.empty() ? std::numeric_limits<double>::infinity()
                                                       : std::max(4 * median(typical), 20 * std::max(medianRMS, 1e-9));
            std::vector<Constraint> constraints;
            struct Used { int ref, mov; double rms; size_t pair; };
            std::vector<Used> used;
            for (size_t k = 0; k < pairs.size(); ++k) {
                const PairResult &r = results[k];
                if (!r.ok || r.points < 1000 || r.rms > 4 * std::max(medianRMS, 1e-9)) continue;
                if (motions[k] > motionLimit) continue;
                const int ref = refOf[k], mov = movOf[k];
                Constraint c;
                c.i = ref;
                c.j = mov;
                c.rel = multiply(inverse(poses[ref]), multiply(r.delta, poses[mov]));
                // Virtual points: the 8 corners and the centre of the two boxes' intersection, in mov's storage coordinates.
                const M4 toStorage = inverse(poses[mov]);
                const auto corners = intersection(boxes[ref], boxes[mov]).points();
                for (int q = 0; q < 9; ++q) c.points[q] = transformPoint(toStorage, corners[q]);
                const double sigma = std::max({r.rms, medianRMS * 0.25, 1e-9});
                c.weight = double(std::min<uint32_t>(r.points, 20000)) / (sigma * sigma);
                constraints.push_back(c);
                used.push_back({ref, mov, r.rms, k});
            }
            // Debugging: SCANICP_GLOBAL_TRACE prints every pair of the round and what happened to it.
            static const bool trace = std::getenv("SCANICP_GLOBAL_TRACE") != nullptr;
            if (trace) {
                std::vector<char> isUsed(pairs.size(), 0);
                for (const auto &u : used) isUsed[u.pair] = 1;
                for (size_t k = 0; k < pairs.size(); ++k) {
                    const PairResult &r = results[k];
                    const char *why = isUsed[k] ? "used" : !r.ok ? (cancels[k].cancel ? "timed out" : "ICP failed")
                                      : r.points < 1000 ? "too few points" : r.rms > 4 * std::max(medianRMS, 1e-9) ? "RMS too high"
                                      : "moved too far";
                    std::fprintf(stderr, "GLOBALTRACE round %u pair %d-%d overlap %.3f: %s, points %u, RMS %.4f, motion %.3f (limit %.3f)\n",
                                 round + 1, refOf[k], movOf[k], pairs[k].ratio, why, r.points, r.rms, motions[k], motionLimit);
                }
            }
            if (report(roundStart + roundSpan * 0.92f)) return finish(SA_CANCELLED);

            // 4. Solve; drop constraints whose residual stays far above the median (wrong matches) and solve again.
            // Only the worst offenders go in each pass: those above the limit that are also at least half the largest
            // residual. A single wrong pair distorts the poses of the objects it touches, so their good constraints are
            // briefly above the limit too; dropping everything above the limit at once would cut those objects loose
            // (on the Transmission global-72 case one wrong pair with a 4.6 mm residual took two pieces with it).
            Solution solution = solvePoseGraph(poses, fixed, constraints, center, primitives);
            for (int pass = 0; pass < 10 && !solution.residuals.empty(); ++pass) {
                const double limit = std::max(5 * median(solution.residuals), 3 * medianRMS);
                const double worst = *std::max_element(solution.residuals.begin(), solution.residuals.end());
                if (worst <= limit) break;
                const double cut = std::max(limit, 0.5 * worst);
                std::vector<Constraint> keptConstraints;
                std::vector<Used> keptUsed;
                for (size_t k = 0; k < constraints.size(); ++k)
                    if (solution.residuals[k] < cut) { keptConstraints.push_back(constraints[k]); keptUsed.push_back(used[k]); }
                if (trace)
                    std::fprintf(stderr, "GLOBALTRACE round %u pass %d: limit %.4f, worst %.4f, dropping %zu\n", round + 1, pass,
                                 limit, worst, constraints.size() - keptConstraints.size());
                constraints = std::move(keptConstraints);
                used = std::move(keptUsed);
                solution = solvePoseGraph(poses, fixed, constraints, center, primitives);
            }
            if (trace) {
                size_t loose = 0;
                for (size_t k = 0; k < n; ++k) loose += solution.unconnected[k] || solution.floating[k];
                std::fprintf(stderr, "GLOBALTRACE round %u solve: %zu constraints kept, median residual %.4f, %zu objects not connected to a fixed one\n",
                             round + 1, constraints.size(), median(solution.residuals), loose);
            }
            result->pairs_used = uint32_t(constraints.size());
            result->pairs_dropped = uint32_t(pairs.size() - constraints.size());
            result->median_rms = medianRMS;
            unconnected = solution.unconnected;
            floating = solution.floating;
            lastUnconnected = unconnected;
            lastFloating = floating;
            std::unordered_set<int64_t> usedKeys;
            for (const auto &u : used) usedKeys.insert(int64_t(pairs[u.pair].a) * int64_t(n) + pairs[u.pair].b);
            for (const auto &p : pairs) {
                const int64_t key = int64_t(p.a) * int64_t(n) + p.b;
                if (usedKeys.count(key)) failedKeys.erase(key);
                else failedKeys.insert(key);
            }
            previousMedian = medianRMS;
            for (auto &list : objectRMS) list.clear();
            for (const auto &u : used) { objectRMS[u.ref].push_back(u.rms); objectRMS[u.mov].push_back(u.rms); }

            // Stop once this round moved things by less than a quarter of the pairwise RMS (about the noise): the
            // pairwise ICPs started almost aligned, so another round would change things by an order of magnitude less.
            double change = 0;
            for (size_t k = 0; k < n; ++k) {
                const M4 delta = multiply(solution.poses[k], inverse(poses[k]));
                for (const V3 &p : boxes[k].points()) change = std::max(change, length(transformPoint(delta, p) - p));
            }
            poses = solution.poses;
            if (change < std::max(medianRMS * 0.25, 1e-6)) break;
        }

        for (size_t k = 0; k < n; ++k) {
            std::copy(poses[k].begin(), poses[k].end(), out_to_common + 16 * k);
            if (out_states)
                out_states[k] = fixed[k] ? SA_GLOBAL_FIXED
                                : unconnected[k] ? SA_GLOBAL_UNCONNECTED
                                : floating[k] ? SA_GLOBAL_FLOATING : SA_GLOBAL_ALIGNED;
            if (out_rms)
                out_rms[k] = objectRMS[k].empty() ? 0
                             : std::accumulate(objectRMS[k].begin(), objectRMS[k].end(), 0.0) / double(objectRMS[k].size());
        }
        report(100);
        return finish(SA_OK);
    } catch (const std::bad_alloc &) {
        return finish(SA_NOT_ENOUGH_MEMORY);
    } catch (...) {
        return finish(SA_FAILED);
    }
}
