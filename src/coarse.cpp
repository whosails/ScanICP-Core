// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Markerless automatic coarse registration: voxel downsampling -> FPFH features -> feature matching -> RANSAC candidate
// poses -> each candidate is tightened by trimmed ICP on the downsampled clouds and scored; the one with the highest
// overlap fraction wins. Nearest-neighbor queries use our own k-d tree (kdtree.h). All coordinates are doubles in the
// common frame.
#include "scanalign.h"

#include "kdtree.h"
#include "points.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct P3 {
    double x = 0, y = 0, z = 0;
    P3 operator+(const P3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    P3 operator-(const P3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    P3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
inline double dot(const P3 &a, const P3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline P3 cross(const P3 &a, const P3 &b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double norm2(const P3 &a) { return dot(a, a); }
inline P3 normalized(const P3 &a) {
    double l = std::sqrt(norm2(a));
    return l > 1e-300 ? a * (1 / l) : P3{0, 0, 0};
}

/// Rigid transform: p' = R p + t (R stored row-major).
struct Rigid {
    double r[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    P3 t;
    P3 rotate(const P3 &p) const {
        return {r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z, r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z,
                r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z};
    }
    P3 apply(const P3 &p) const { return rotate(p) + t; }
};

/// Apply a first, then b.
Rigid compose(const Rigid &b, const Rigid &a) {
    Rigid out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.r[i][j] = b.r[i][0] * a.r[0][j] + b.r[i][1] * a.r[1][j] + b.r[i][2] * a.r[2][j];
    out.t = b.apply(a.t);
    return out;
}

/// Jacobi eigendecomposition of a symmetric matrix (n <= 4). Eigenvectors are stored as the columns of v.
template <int N> void jacobi(double a[N][N], double w[N], double v[N][N]) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) v[i][j] = i == j ? 1 : 0;
    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0;
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) off += a[i][j] * a[i][j];
        if (off < 1e-26) break;
        for (int p = 0; p < N; ++p)
            for (int q = p + 1; q < N; ++q) {
                if (std::fabs(a[p][q]) < 1e-300) continue;
                double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < N; ++k) {
                    double akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < N; ++k) {
                    double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < N; ++k) {
                    double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
    }
    for (int i = 0; i < N; ++i) w[i] = a[i][i];
}

/// Horn's quaternion method: the rigid transform that maps a onto b (one-to-one correspondences).
Rigid fitRigid(const P3 *a, const P3 *b, size_t n) {
    P3 ca, cb;
    for (size_t i = 0; i < n; ++i) {
        ca = ca + a[i];
        cb = cb + b[i];
    }
    ca = ca * (1.0 / n);
    cb = cb * (1.0 / n);
    double S[3][3] = {};
    for (size_t i = 0; i < n; ++i) {
        P3 p = a[i] - ca, q = b[i] - cb;
        double pv[3] = {p.x, p.y, p.z}, qv[3] = {q.x, q.y, q.z};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) S[r][c] += pv[r] * qv[c];
    }
    double Nm[4][4] = {
        {S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
        {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
        {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
        {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
    double w[4], v[4][4];
    jacobi<4>(Nm, w, v);
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (w[i] > w[best]) best = i;
    double q0 = v[0][best], qx = v[1][best], qy = v[2][best], qz = v[3][best];
    double l = std::sqrt(q0 * q0 + qx * qx + qy * qy + qz * qz);
    if (l < 1e-300) return Rigid();
    q0 /= l, qx /= l, qy /= l, qz /= l;
    Rigid out;
    out.r[0][0] = q0 * q0 + qx * qx - qy * qy - qz * qz;
    out.r[0][1] = 2 * (qx * qy - q0 * qz);
    out.r[0][2] = 2 * (qx * qz + q0 * qy);
    out.r[1][0] = 2 * (qy * qx + q0 * qz);
    out.r[1][1] = q0 * q0 - qx * qx + qy * qy - qz * qz;
    out.r[1][2] = 2 * (qy * qz - q0 * qx);
    out.r[2][0] = 2 * (qz * qx - q0 * qy);
    out.r[2][1] = 2 * (qz * qy + q0 * qx);
    out.r[2][2] = q0 * q0 - qx * qx - qy * qy + qz * qz;
    out.t = cb - out.rotate(ca);
    return out;
}

template <class F> void parallelRanges(size_t count, unsigned threads, F body) {
    threads = std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>(std::max<size_t>(count / 64, 1))));
    if (threads == 1) {
        body(size_t(0), count, 0u);
        return;
    }
    std::vector<std::thread> pool;
    size_t chunk = (count + threads - 1) / threads;
    for (unsigned t = 0; t < threads; ++t) {
        size_t begin = std::min(count, t * chunk), end = std::min(count, begin + chunk);
        pool.emplace_back([=, &body] { body(begin, end, t); });
    }
    for (auto &th : pool) th.join();
}

struct Cloud {
    std::vector<P3> points, normals;
    /// Whether the input came with usable normals (otherwise they were fitted from neighborhoods and only point roughly
    /// outward).
    bool reliableNormals = true;
};
using Tree = scanalign::KDTree3<double>;
Tree makeTree(const Cloud &cloud) {
    const std::vector<P3> &pts = cloud.points;
    return Tree(pts.size(), [&](size_t i, size_t d) { return d == 0 ? pts[i].x : (d == 1 ? pts[i].y : pts[i].z); }, 12);
}

struct Bounds {
    P3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    void add(const P3 &p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    double diagonal() const { return std::sqrt(norm2(hi - lo)); }
};

Bounds boundsOf(const double *p, size_t n) {
    Bounds b;
    for (size_t i = 0; i < n; ++i) b.add({p[3 * i], p[3 * i + 1], p[3 * i + 2]});
    return b;
}

/// The input without invalid points (see isFinite); normals that are not finite become zero, which means missing.
/// Copies only if there is something to leave out.
struct ValidPoints {
    std::vector<double> points, normals;
    bool changed = false;

    ValidPoints(const double *p, const double *nrm, size_t n) {
        for (size_t i = 0; i < n && !changed; ++i)
            changed = !scanalign::isFinite(p + 3 * i) || (nrm && !scanalign::isFinite(nrm + 3 * i));
        if (!changed) return;
        for (size_t i = 0; i < n; ++i) {
            if (!scanalign::isFinite(p + 3 * i)) continue;
            points.insert(points.end(), p + 3 * i, p + 3 * i + 3);
            if (!nrm) continue;
            const bool good = scanalign::isFinite(nrm + 3 * i);
            for (int d = 0; d < 3; ++d) normals.push_back(good ? nrm[3 * i + d] : 0.0);
        }
    }
    void apply(const double *&p, const double *&nrm, size_t &n) const {
        if (!changed) return;
        p = points.data();
        if (nrm) nrm = normals.data();
        n = points.size() / 3;
    }
};

/// Voxel downsampling: each voxel keeps its centroid and mean normal.
Cloud downsample(const double *p, const double *nrm, size_t n, const Bounds &b, double voxel) {
    struct Cell {
        P3 sum, normal;
        uint32_t count = 0;
    };
    std::unordered_map<uint64_t, Cell> cells;
    cells.reserve(n / 4 + 16);
    for (size_t i = 0; i < n; ++i) {
        P3 q{p[3 * i], p[3 * i + 1], p[3 * i + 2]};
        uint64_t ix = static_cast<uint64_t>((q.x - b.lo.x) / voxel), iy = static_cast<uint64_t>((q.y - b.lo.y) / voxel),
                 iz = static_cast<uint64_t>((q.z - b.lo.z) / voxel);
        Cell &c = cells[(ix & 0x1FFFFF) | ((iy & 0x1FFFFF) << 21) | ((iz & 0x1FFFFF) << 42)];
        c.sum = c.sum + q;
        if (nrm) c.normal = c.normal + P3{nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]};
        ++c.count;
    }
    Cloud out;
    out.points.reserve(cells.size());
    out.normals.reserve(cells.size());
    size_t valid = 0;
    for (auto &kv : cells) {
        out.points.push_back(kv.second.sum * (1.0 / kv.second.count));
        P3 m = kv.second.normal;
        if (norm2(m) > 1e-12) ++valid;
        out.normals.push_back(normalized(m));
    }
    out.reliableNormals = nrm && valid * 10 >= out.points.size() * 9;
    return out;
}

/// Points without normals (point clouds) or with missing normals: fit a plane to the neighborhood to get the normal,
/// oriented away from the cloud center.
void estimateNormals(Cloud &cloud, const Tree &tree, unsigned threads) {
    if (cloud.reliableNormals) {
        bool missing = false;
        for (auto &m : cloud.normals)
            if (norm2(m) < 0.5) missing = true;
        if (!missing) return;
    }
    P3 center;
    for (auto &p : cloud.points) center = center + p;
    center = center * (1.0 / std::max<size_t>(cloud.points.size(), 1));
    const size_t k = std::min<size_t>(16, cloud.points.size());
    bool all = !cloud.reliableNormals;
    parallelRanges(cloud.points.size(), threads, [&](size_t begin, size_t end, unsigned) {
        std::vector<uint32_t> idx(k);
        std::vector<double> d(k);
        for (size_t i = begin; i < end; ++i) {
            if (!all && norm2(cloud.normals[i]) >= 0.5) continue;
            double q[3] = {cloud.points[i].x, cloud.points[i].y, cloud.points[i].z};
            size_t found = tree.knnSearch(q, k, idx.data(), d.data());
            P3 c;
            for (size_t j = 0; j < found; ++j) c = c + cloud.points[idx[j]];
            c = c * (1.0 / std::max<size_t>(found, 1));
            double C[3][3] = {};
            for (size_t j = 0; j < found; ++j) {
                P3 e = cloud.points[idx[j]] - c;
                double ev[3] = {e.x, e.y, e.z};
                for (int r = 0; r < 3; ++r)
                    for (int s = 0; s < 3; ++s) C[r][s] += ev[r] * ev[s];
            }
            double w[3], v[3][3];
            jacobi<3>(C, w, v);
            int m = 0;
            for (int a = 1; a < 3; ++a)
                if (w[a] < w[m]) m = a;
            P3 nrm = normalized({v[0][m], v[1][m], v[2][m]});
            if (dot(nrm, cloud.points[i] - center) < 0) nrm = nrm * -1;
            cloud.normals[i] = nrm;
        }
    });
}

constexpr int kBins = 11;
constexpr int kFeature = 3 * kBins;
using Feature = std::array<float, kFeature>;

/// FPFH (Rusu 2009): a histogram of three angles between normals in each point's neighborhood, then blended with the
/// neighbors' histograms by weight.
std::vector<Feature> computeFPFH(const Cloud &cloud, const Tree &tree, double radius, unsigned threads) {
    const size_t n = cloud.points.size();
    const size_t k = std::min<size_t>(64, n);
    std::vector<Feature> spfh(n), out(n);
    std::vector<uint32_t> neighbors(n * k);
    std::vector<float> distances(n * k);
    std::vector<uint32_t> counts(n);
    const double r2 = radius * radius;
    parallelRanges(n, threads, [&](size_t begin, size_t end, unsigned) {
        std::vector<uint32_t> idx(k);
        std::vector<double> d(k);
        for (size_t i = begin; i < end; ++i) {
            double q[3] = {cloud.points[i].x, cloud.points[i].y, cloud.points[i].z};
            size_t found = tree.knnSearch(q, k, idx.data(), d.data());
            Feature &h = spfh[i];
            h.fill(0);
            uint32_t used = 0;
            for (size_t j = 0; j < found; ++j) {
                if (idx[j] == i || d[j] > r2 || d[j] < 1e-24) continue;
                neighbors[i * k + used] = idx[j];
                distances[i * k + used] = static_cast<float>(std::sqrt(d[j]));
                ++used;
                P3 ps = cloud.points[i], pt = cloud.points[idx[j]], ns = cloud.normals[i], nt = cloud.normals[idx[j]];
                P3 dir = normalized(pt - ps);
                // Take the point whose normal makes the smaller angle with the connecting line as the "source", so the
                // result does not depend on the order of the two points.
                if (std::fabs(dot(ns, dir)) < std::fabs(dot(nt, dir))) {
                    std::swap(ps, pt);
                    std::swap(ns, nt);
                    dir = dir * -1;
                }
                P3 u = ns, v = normalized(cross(dir, u));
                if (norm2(v) < 0.5) continue;
                P3 w = cross(u, v);
                double alpha = dot(v, nt), phi = dot(u, dir), theta = std::atan2(dot(w, nt), dot(u, nt));
                auto bin = [](double value, double lo, double hi) {
                    int b = static_cast<int>((value - lo) / (hi - lo) * kBins);
                    return std::max(0, std::min(kBins - 1, b));
                };
                h[bin(alpha, -1, 1)] += 1;
                h[kBins + bin(phi, -1, 1)] += 1;
                h[2 * kBins + bin(theta, -scanalign::kPi, scanalign::kPi)] += 1;
            }
            counts[i] = used;
            if (used)
                for (auto &x : h) x *= 100.0f / used;
        }
    });
    parallelRanges(n, threads, [&](size_t begin, size_t end, unsigned) {
        for (size_t i = begin; i < end; ++i) {
            Feature f = spfh[i];
            if (counts[i]) {
                Feature acc;
                acc.fill(0);
                for (uint32_t j = 0; j < counts[i]; ++j) {
                    float wgt = 1.0f / distances[i * k + j];
                    const Feature &o = spfh[neighbors[i * k + j]];
                    for (int b = 0; b < kFeature; ++b) acc[b] += wgt * o[b];
                }
                // Normalize the weights so the result does not depend on the length unit.
                float wsum = 0;
                for (uint32_t j = 0; j < counts[i]; ++j) wsum += 1.0f / distances[i * k + j];
                for (int b = 0; b < kFeature; ++b) f[b] += acc[b] / wsum;
            }
            for (int part = 0; part < 3; ++part) {
                float sum = 0;
                for (int b = 0; b < kBins; ++b) sum += f[part * kBins + b];
                if (sum > 0)
                    for (int b = 0; b < kBins; ++b) f[part * kBins + b] *= 100.0f / sum;
            }
            out[i] = f;
        }
    });
    return out;
}

/// For each feature in a, the most similar one in b.
std::vector<uint32_t> nearestFeatures(const std::vector<Feature> &a, const std::vector<Feature> &b, unsigned threads) {
    std::vector<uint32_t> out(a.size(), 0);
    parallelRanges(a.size(), threads, [&](size_t begin, size_t end, unsigned) {
        for (size_t i = begin; i < end; ++i) {
            float best = 1e30f;
            for (size_t j = 0; j < b.size(); ++j) {
                float d = 0;
                for (int k = 0; k < kFeature; ++k) {
                    float e = a[i][k] - b[j][k];
                    d += e * e;
                }
                if (d < best) {
                    best = d;
                    out[i] = static_cast<uint32_t>(j);
                }
            }
        }
    });
    return out;
}

struct Candidate {
    Rigid transform;
    double score = 0;
    double rms = 0;
};

struct Scorer {
    const Cloud &data, &ref;
    const Tree &refTree;
    double voxel;
    bool useNormals;

    /// Fraction of points that lie near the reference surface (with consistent normal direction), and the RMS of those
    /// points.
    void evaluate(const Rigid &t, double threshold, unsigned threads, double &fraction, double &rms, bool strict = true) const {
        std::atomic<size_t> inliers{0};
        std::vector<double> sums(std::max(threads, 1u), 0.0);
        const double t2 = threshold * threshold, planeTolerance = strict ? voxel * 0.3 : threshold;
        parallelRanges(data.points.size(), threads, [&](size_t begin, size_t end, unsigned thread) {
            size_t local = 0;
            double sum = 0;
            for (size_t i = begin; i < end; ++i) {
                P3 p = t.apply(data.points[i]);
                double q[3] = {p.x, p.y, p.z};
                uint32_t idx = 0;
                double d = 0;
                if (!refTree.knnSearch(q, 1, &idx, &d) || d > t2) continue;
                if (useNormals && dot(t.rotate(data.normals[i]), ref.normals[idx]) < (strict ? 0.7 : 0.5)) continue;
                // After downsampling, points on the two sides never coincide exactly, so measure the distance to the
                // reference point's tangent plane: on a truly coincident surface this distance is near zero, while a
                // surface that merely "passes through" fails this test.
                double plane = dot(p - ref.points[idx], ref.normals[idx]);
                if (std::fabs(plane) > planeTolerance) continue;
                ++local;
                sum += plane * plane;
            }
            inliers += local;
            sums[thread] += sum;
        });
        double total = 0;
        for (double s : sums) total += s;
        size_t n = inliers.load();
        fraction = data.points.empty() ? 0 : static_cast<double>(n) / data.points.size();
        rms = n ? std::sqrt(total / n) : 0;
    }

    /// Trimmed ICP: fit only on point pairs within a distance threshold, tightening the threshold step by step.
    Rigid refine(Rigid t, int iterations, unsigned threads) const {
        std::vector<P3> a, b;
        std::vector<std::vector<P3>> la(std::max(threads, 1u)), lb(std::max(threads, 1u));
        for (int it = 0; it < iterations; ++it) {
            double threshold = voxel * (it < iterations / 2 ? 4.0 : 2.0);
            double t2 = threshold * threshold;
            for (auto &v : la) v.clear();
            for (auto &v : lb) v.clear();
            parallelRanges(data.points.size(), threads, [&](size_t begin, size_t end, unsigned thread) {
                for (size_t i = begin; i < end; ++i) {
                    P3 p = t.apply(data.points[i]);
                    double q[3] = {p.x, p.y, p.z};
                    uint32_t idx = 0;
                    double d = 0;
                    if (!refTree.knnSearch(q, 1, &idx, &d) || d > t2) continue;
                    if (useNormals && dot(t.rotate(data.normals[i]), ref.normals[idx]) < 0.3) continue;
                    la[thread].push_back(p);
                    // Point-to-plane: replace the corresponding point with the projection of p onto the reference
                    // point's tangent plane; flat regions can slide along the surface, so convergence is much faster.
                    P3 r = ref.points[idx], n = ref.normals[idx];
                    lb[thread].push_back(norm2(n) > 0.5 ? p - n * dot(p - r, n) : r);
                }
            });
            a.clear();
            b.clear();
            for (auto &v : la) a.insert(a.end(), v.begin(), v.end());
            for (auto &v : lb) b.insert(b.end(), v.begin(), v.end());
            if (a.size() < 6) break;
            t = compose(fitRigid(a.data(), b.data(), a.size()), t);
        }
        return t;
    }
};

/// Principal-axis-aligned candidates: the centroids of the two clouds coincide and their principal axes are matched
/// pairwise (4 sign combinations without reflection).
void addPCACandidates(const Cloud &data, const Cloud &ref, std::vector<Candidate> &out) {
    auto frame = [](const Cloud &c, P3 &center, P3 axes[3]) {
        center = P3();
        for (auto &p : c.points) center = center + p;
        center = center * (1.0 / std::max<size_t>(c.points.size(), 1));
        double C[3][3] = {};
        for (auto &p : c.points) {
            P3 e = p - center;
            double ev[3] = {e.x, e.y, e.z};
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) C[r][s] += ev[r] * ev[s];
        }
        double w[3], v[3][3];
        jacobi<3>(C, w, v);
        int order[3] = {0, 1, 2};
        std::sort(order, order + 3, [&](int a, int b) { return w[a] > w[b]; });
        for (int k = 0; k < 2; ++k) axes[k] = normalized({v[0][order[k]], v[1][order[k]], v[2][order[k]]});
        axes[2] = cross(axes[0], axes[1]);
    };
    P3 cd, cr, ad[3], ar[3];
    frame(data, cd, ad);
    frame(ref, cr, ar);
    const double signs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (auto &s : signs) {
        P3 bd[3] = {ad[0] * s[0], ad[1] * s[1], cross(ad[0] * s[0], ad[1] * s[1])};
        Candidate c;
        // R = sum_k ar_k * bd_k^T
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double v = 0;
                for (int k = 0; k < 3; ++k) {
                    double rk[3] = {ar[k].x, ar[k].y, ar[k].z}, dk[3] = {bd[k].x, bd[k].y, bd[k].z};
                    v += rk[i] * dk[j];
                }
                c.transform.r[i][j] = v;
            }
        c.transform.t = cr - c.transform.rotate(cd);
        out.push_back(c);
    }
}

} // namespace

extern "C" SAStatus sa_coarse_align(const double *data_points, const double *data_normals, size_t data_count,
                                    const double *ref_points, const double *ref_normals, size_t ref_count,
                                    int32_t max_thread_count, uint32_t seed, SAProgress progress, void *context,
                                    SACoarseResult *result) {
    if (!result) return SA_INVALID_INPUT;
    std::memset(result, 0, sizeof(*result));
    for (int i = 0; i < 4; ++i) result->matrix[i * 5] = 1;
    if (!data_points || !ref_points) {
        result->status = SA_INVALID_INPUT;
        return SA_INVALID_INPUT;
    }
    unsigned threads = max_thread_count > 0 ? static_cast<unsigned>(max_thread_count) : std::max(1u, std::thread::hardware_concurrency());
    std::atomic<bool> cancelled{false};
    auto report = [&](float percent) {
        if (progress && progress(context, percent)) cancelled = true;
        return cancelled.load();
    };
    auto finish = [&](SAStatus s) {
        result->status = s;
        return s;
    };
    try {
        const ValidPoints validData(data_points, data_normals, data_count), validRef(ref_points, ref_normals, ref_count);
        validData.apply(data_points, data_normals, data_count);
        validRef.apply(ref_points, ref_normals, ref_count);
        if (data_count < 30 || ref_count < 30) return finish(SA_INVALID_INPUT);
        if (report(1)) return finish(SA_CANCELLED);
        // 1. Downsample both clouds with the same voxel size.
        Bounds bd = boundsOf(data_points, data_count), br = boundsOf(ref_points, ref_count);
        double diagonal = std::max(bd.diagonal(), br.diagonal());
        if (!(diagonal > 0)) return finish(SA_INVALID_INPUT);
        // The voxel size is set by the smaller object (around 3000 points left, so the features are fine enough), but
        // the larger one gets at most 40,000 points.
        double voxel = std::min(bd.diagonal(), br.diagonal()) / 40;
        if (!(voxel > 0)) voxel = diagonal / 40;
        Cloud data, ref;
        for (int pass = 0; pass < 10; ++pass) {
            data = downsample(data_points, data_normals, data_count, bd, voxel);
            ref = downsample(ref_points, ref_normals, ref_count, br, voxel);
            size_t small = std::min(data.points.size(), ref.points.size()), big = std::max(data.points.size(), ref.points.size());
            size_t smallInput = data.points.size() <= ref.points.size() ? data_count : ref_count;
            if (big > 40000) voxel *= std::sqrt(big / 30000.0);
            else if (small > 4500) voxel *= std::sqrt(small / 3000.0);
            else if (small < 2000 && small * 10 < smallInput * 6 && big < 20000) voxel *= std::max(0.5, std::sqrt(small / 3000.0));
            else break;
        }
        if (data.points.size() < 20 || ref.points.size() < 20) return finish(SA_INVALID_INPUT);
        result->voxel = voxel;
        result->data_points = static_cast<uint32_t>(data.points.size());
        result->ref_points = static_cast<uint32_t>(ref.points.size());
        if (report(8)) return finish(SA_CANCELLED);

        const Tree dataTree = makeTree(data), refTree = makeTree(ref);
        estimateNormals(data, dataTree, threads);
        estimateNormals(ref, refTree, threads);
        bool useNormals = data.reliableNormals && ref.reliableNormals;

        // 2. Features and matching.
        double radius = voxel * 5;
        std::vector<Feature> fd = computeFPFH(data, dataTree, radius, threads);
        if (report(20)) return finish(SA_CANCELLED);
        std::vector<Feature> fr = computeFPFH(ref, refTree, radius, threads);
        if (report(32)) return finish(SA_CANCELLED);
        std::vector<uint32_t> d2r = nearestFeatures(fd, fr, threads), r2d = nearestFeatures(fr, fd, threads);
        std::vector<std::pair<uint32_t, uint32_t>> matches;
        for (uint32_t i = 0; i < d2r.size(); ++i)
            if (r2d[d2r[i]] == i) matches.emplace_back(i, d2r[i]);
        if (matches.size() < 40) {
            // Too few mutual nearest neighbors: use matches from both directions.
            matches.clear();
            for (uint32_t i = 0; i < d2r.size(); ++i) matches.emplace_back(i, d2r[i]);
            for (uint32_t j = 0; j < r2d.size(); ++j) matches.emplace_back(r2d[j], j);
        }
        result->correspondences = static_cast<uint32_t>(matches.size());
        if (report(40)) return finish(SA_CANCELLED);

        // 3. RANSAC: randomly pick 3 matched pairs -> rigid transform -> count how many of a small sample of points
        // fall near the reference surface.
        // 4. Tighten each candidate with trimmed ICP, then score it on all downsampled points.
        // On surfaces with repetitive features (the ribs and bolt bosses of a transmission housing), RANSAC with one
        // seed may not yield a single correct candidate (about 1/3 of seeds in the Transmission batch-ref case),
        // whereas the scores separate clearly: 0.7-0.9 for correct candidates, 0.05-0.3 for wrong ones. So when the
        // best candidate fits below 0.5, retry with another seed (downsampling and features are not recomputed, about
        // 0.2 s per try), up to 6 times, and keep the best fit. The seed sequence is fixed, so results stay
        // reproducible.
        Scorer scorer{data, ref, refTree, voxel, useNormals};
        Candidate bestCandidate;
        bestCandidate.score = -1;
        const uint32_t firstSeed = seed ? seed : 20240611u;
        const int attempts = 6;
        for (int attempt = 0; attempt < attempts; ++attempt) {
            const uint32_t attemptSeed = firstSeed + 104729u * static_cast<uint32_t>(attempt);
            auto stage = [&](float from, float to, float fraction) { return report(40 + (from + (to - from) * fraction + 60.0f * attempt) / attempts); };
            std::mt19937 pick(attemptSeed);
            std::vector<uint32_t> probe(std::min<size_t>(300, data.points.size()));
            for (auto &p : probe) p = static_cast<uint32_t>(pick() % data.points.size());
            const size_t iterations = 400000;
            const size_t keep = 24;
            const double minEdge = voxel * 6, inlier2 = voxel * 1.5 * voxel * 1.5;
            std::vector<std::vector<Candidate>> perThread(threads);
            std::atomic<size_t> done{0};
            parallelRanges(iterations, threads, [&](size_t begin, size_t end, unsigned thread) {
                std::mt19937 rng(attemptSeed + 7919u * (thread + 1));
                std::vector<Candidate> &best = perThread[thread];
                double worst = 0;
                for (size_t it = begin; it < end; ++it) {
                    if ((it & 1023) == 0) {
                        size_t total = done.fetch_add(1024) + 1024;
                        if (thread == 0 && stage(0, 40, std::min<float>(1, static_cast<float>(total) / iterations))) return;
                        if (cancelled.load()) return;
                    }
                    uint32_t m[3] = {static_cast<uint32_t>(rng() % matches.size()), static_cast<uint32_t>(rng() % matches.size()),
                                     static_cast<uint32_t>(rng() % matches.size())};
                    if (m[0] == m[1] || m[1] == m[2] || m[0] == m[2]) continue;
                    P3 a[3], b[3];
                    for (int k = 0; k < 3; ++k) {
                        a[k] = data.points[matches[m[k]].first];
                        b[k] = ref.points[matches[m[k]].second];
                    }
                    bool ok = true;
                    for (int k = 0; k < 3 && ok; ++k) {
                        double ea = std::sqrt(norm2(a[k] - a[(k + 1) % 3])), eb = std::sqrt(norm2(b[k] - b[(k + 1) % 3]));
                        if (ea < minEdge || eb < minEdge || std::fabs(ea - eb) > std::max(voxel * 2, 0.08 * std::max(ea, eb))) ok = false;
                    }
                    if (!ok) continue;
                    // The three points must not be nearly collinear.
                    if (norm2(cross(a[1] - a[0], a[2] - a[0])) < minEdge * minEdge * minEdge * minEdge * 0.05) continue;
                    Rigid t = fitRigid(a, b, 3);
                    if (useNormals) {
                        for (int k = 0; k < 3 && ok; ++k)
                            if (dot(t.rotate(data.normals[matches[m[k]].first]), ref.normals[matches[m[k]].second]) < 0.5) ok = false;
                        if (!ok) continue;
                    }
                    size_t count = 0;
                    for (size_t s = 0; s < probe.size(); ++s) {
                        P3 p = t.apply(data.points[probe[s]]);
                        double q[3] = {p.x, p.y, p.z};
                        uint32_t idx = 0;
                        double d = 0;
                        if (refTree.knnSearch(q, 1, &idx, &d) && d <= inlier2 &&
                            (!useNormals || dot(t.rotate(data.normals[probe[s]]), ref.normals[idx]) > 0.5))
                            ++count;
                        // Even if every remaining point hits, it cannot make the top few: give up early.
                        if (count + (probe.size() - s - 1) <= worst) break;
                    }
                    if (best.size() < keep || count > worst) {
                        Candidate c;
                        c.transform = t;
                        c.score = static_cast<double>(count);
                        best.push_back(c);
                        std::sort(best.begin(), best.end(), [](const Candidate &x, const Candidate &y) { return x.score > y.score; });
                        if (best.size() > keep) best.resize(keep);
                        worst = best.size() == keep ? best.back().score : 0;
                    }
                }
            });
            if (cancelled.load()) return finish(SA_CANCELLED);
            std::vector<Candidate> candidates;
            for (auto &v : perThread) candidates.insert(candidates.end(), v.begin(), v.end());
            std::sort(candidates.begin(), candidates.end(), [](const Candidate &x, const Candidate &y) { return x.score > y.score; });
            // Remove near-duplicate candidates: check whether a few corners of the bounding box land together after
            // transformation.
            P3 corners[4] = {bd.lo, {bd.hi.x, bd.lo.y, bd.lo.z}, {bd.lo.x, bd.hi.y, bd.lo.z}, {bd.lo.x, bd.lo.y, bd.hi.z}};
            std::vector<Candidate> unique;
            for (auto &c : candidates) {
                bool duplicate = false;
                for (auto &u : unique) {
                    double worstCorner = 0;
                    for (auto &corner : corners) worstCorner = std::max(worstCorner, norm2(c.transform.apply(corner) - u.transform.apply(corner)));
                    if (worstCorner < voxel * 4 * voxel * 4) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) unique.push_back(c);
                if (unique.size() >= 20) break;
            }
            // Fallback candidates: principal-axis alignment, and the current pose (for inputs that are already roughly
            // aligned).
            addPCACandidates(data, ref, unique);
            unique.push_back(Candidate());

            for (size_t i = 0; i < unique.size(); ++i) {
                if (stage(40, 59, static_cast<float>(i) / unique.size())) return finish(SA_CANCELLED);
                Candidate c = unique[i];
                // 60 iterations: point-to-plane projection does not converge quickly; at 24 iterations, candidates a
                // few degrees off the correct pose often had not been pulled in yet and lost the scoring to wrong
                // candidates.
                c.transform = scorer.refine(c.transform, 60, threads);
                scorer.evaluate(c.transform, voxel * 1.5, threads, c.score, c.rms);
                bool better = c.score > bestCandidate.score * 1.03 ||
                              (c.score > bestCandidate.score * 0.97 && c.rms < bestCandidate.rms);
                if (bestCandidate.score < 0 || better) bestCandidate = c;
            }
            if (bestCandidate.score >= 0.5) break;
        }
        const Rigid &t = bestCandidate.transform;
        double *m = result->matrix;
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r) m[c * 4 + r] = t.r[r][c];
        m[3] = m[7] = m[11] = 0;
        m[12] = t.t.x, m[13] = t.t.y, m[14] = t.t.z, m[15] = 1;
        result->fit = std::max(0.0, bestCandidate.score);
        result->rms = bestCandidate.rms;
        // The overlap fraction reported to the caller uses the loose criterion (near the surface, normals roughly
        // consistent); the ICP overlap ratio is set from it.
        double looseRMS = 0;
        scorer.evaluate(t, voxel * 1.5, threads, result->overlap, looseRMS, false);
        report(100);
        return finish(SA_OK);
    } catch (const std::bad_alloc &) {
        return finish(SA_NOT_ENOUGH_MEMORY);
    } catch (...) {
        return finish(SA_FAILED);
    }
}
