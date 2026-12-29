// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Self-contained regression tests: every shape is generated, so no files are needed. Run them with CTest, or directly:
//   scanicp_self_test [group ...]      (all groups if none is given)
//
// The test object is a closed body of about 200 x 140 x 100 mm. A "scan" of it is a part of its surface seen from one
// side, either as a mesh or as a point cloud. Every scan has vertices of its own, as real scans do: two scans that
// share vertices would align perfectly no matter how good the algorithm is.
// Which points the library samples differs between compilers, and may change with the library. The limits leave room for
// that: they are about twice the largest error seen with a dozen different samplings.
#include "scanalign.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------------------------

int failures = 0;

void check(const std::string &what, double value, double limit, const char *unit = "mm") {
    const bool ok = value <= limit; // false for NaN
    failures += !ok;
    std::printf("  %s  %-66s %10.4f %-3s (limit %g)\n", ok ? "ok  " : "FAIL", what.c_str(), value, unit, limit);
    std::fflush(stdout);
}

void require(const std::string &what, bool ok) {
    failures += !ok;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------

const double kPi = 3.14159265358979323846;

struct V3 { double x, y, z; };
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double length(V3 a) { return std::sqrt(dot(a, a)); }
V3 unit(V3 a) { return a * (1 / length(a)); }

using M4 = std::array<double, 16>; // column-major, like the library
const M4 kIdentity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

M4 operator*(const M4 &a, const M4 &b) {
    M4 c{};
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k) c[col * 4 + row] += a[k * 4 + row] * b[col * 4 + k];
    return c;
}
V3 operator*(const M4 &m, V3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}
M4 fromArray(const double m[16]) {
    M4 r;
    std::copy(m, m + 16, r.begin());
    return r;
}
M4 scaling(double s) { return {s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1}; }

/// Random numbers that are the same everywhere; the distributions of the standard library differ between compilers.
struct Random {
    std::mt19937 engine;
    explicit Random(unsigned seed) : engine(seed) {}
    double uniform() { return (engine() + 0.5) / 4294967296.0; } // between 0 and 1
    double normal() {
        const double radius = std::sqrt(-2 * std::log(uniform())), angle = 2 * kPi * uniform();
        return radius * std::cos(angle);
    }
};

/// Rotation about an axis through the origin, then translation.
M4 motion(V3 axis, double degrees, V3 shift) {
    const V3 a = unit(axis);
    const double c = std::cos(degrees * kPi / 180), s = std::sin(degrees * kPi / 180), t = 1 - c;
    return {t * a.x * a.x + c, t * a.x * a.y + s * a.z, t * a.x * a.z - s * a.y, 0,
            t * a.x * a.y - s * a.z, t * a.y * a.y + c, t * a.y * a.z + s * a.x, 0,
            t * a.x * a.z + s * a.y, t * a.y * a.z - s * a.x, t * a.z * a.z + c, 0,
            shift.x, shift.y, shift.z, 1};
}

// ---------------------------------------------------------------------------------------------
// The test object and its scans
// ---------------------------------------------------------------------------------------------

/// The point of the surface in direction u, seen from the center: an ellipsoid with bosses, dents and two faces cut
/// flat, without any symmetry.
V3 surface(V3 u) {
    struct Bump { V3 direction; double height, width; };
    static const std::vector<Bump> bumps = [] {
        Random rng(7);
        std::vector<Bump> b(24);
        for (Bump &k : b) {
            const double x = rng.normal(), y = rng.normal(), z = rng.normal(), h = rng.uniform(), w = rng.uniform();
            k = {unit({x, y, z}), h < 0.35 ? -0.03 - 0.2 * h : 0.03 + 0.12 * h, 0.006 + 0.05 * w * w};
        }
        return b;
    }();
    double r = 1;
    for (const Bump &b : bumps) r += b.height * std::exp((dot(u, b.direction) - 1) / b.width);
    V3 p{100 * r * u.x, 70 * r * u.y, 50 * r * u.z};
    const V3 cuts[2] = {unit({0.3, 0.2, 1}), unit({-0.2, 1, -0.4})};
    const double depths[2] = {46, 58};
    for (int k = 0; k < 2; ++k) {
        const double h = dot(p, cuts[k]);
        if (h > depths[k]) p = p * (depths[k] / h);
    }
    return p;
}

struct Scan {
    std::vector<float> xyz;
    std::vector<uint32_t> indices; // empty: point cloud

    size_t count() const { return xyz.size() / 3; }
    const uint32_t *triangles() const { return indices.empty() ? nullptr : indices.data(); }
    V3 point(size_t i) const { return {xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]}; }
    void add(V3 p) { for (double c : {p.x, p.y, p.z}) xyz.push_back(static_cast<float>(c)); }
    /// The same scan in other coordinates.
    Scan moved(const M4 &m) const {
        Scan s;
        s.indices = indices;
        for (size_t i = 0; i < count(); ++i) s.add(m * point(i));
        return s;
    }
};

struct Frame { // view direction and two directions across it
    V3 z, x, y;
    Frame(V3 view, double twist) : z(unit(view)) {
        const V3 a = unit(cross(z, std::fabs(z.x) < 0.8 ? V3{1, 0, 0} : V3{0, 1, 0})), b = cross(z, a);
        x = a * std::cos(twist) + b * std::sin(twist);
        y = cross(z, x);
    }
    V3 direction(double angle, double around) const {
        return z * std::cos(angle) + (x * std::cos(around) + y * std::sin(around)) * std::sin(angle);
    }
};

V3 jitter(Random &rng, double noise) {
    const double x = rng.normal(), y = rng.normal(), z = rng.normal();
    return V3{x, y, z} * noise;
}

/// What a scanner looking along -view sees of the object, up to `degrees` from that direction, as a mesh with about
/// `spacing` mm between vertices. A different seed gives different vertices on the same surface.
Scan meshScan(V3 view, double degrees, double spacing, unsigned seed, double noise = 0.03) {
    Random rng(seed);
    const Frame frame(view, 2 * kPi * rng.uniform());
    const double step = spacing / 75, limit = degrees * kPi / 180, sx = rng.uniform(), sy = rng.uniform();
    const int half = static_cast<int>(limit / step) + 2, width = 2 * half + 1;
    std::vector<uint32_t> id(static_cast<size_t>(width) * width, ~0u);
    Scan s;
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < width; ++j) {
            const double a = (i - half + sx) * step, b = (j - half + sy) * step, angle = std::hypot(a, b);
            if (angle > limit) continue;
            id[static_cast<size_t>(i) * width + j] = static_cast<uint32_t>(s.count());
            s.add(surface(frame.direction(angle, std::atan2(b, a))) + jitter(rng, noise));
        }
    for (int i = 0; i + 1 < width; ++i)
        for (int j = 0; j + 1 < width; ++j) {
            const size_t k = static_cast<size_t>(i) * width + j;
            const uint32_t a = id[k], b = id[k + width], c = id[k + width + 1], d = id[k + 1];
            if (a == ~0u || b == ~0u || c == ~0u || d == ~0u) continue;
            for (uint32_t v : {a, b, c, a, c, d}) s.indices.push_back(v);
        }
    return s;
}

/// The same as a point cloud: `count` random points.
Scan cloudScan(V3 view, double degrees, size_t count, unsigned seed, double noise = 0.03) {
    Random rng(seed);
    const Frame frame(view, 0);
    const double lowest = std::cos(degrees * kPi / 180);
    Scan s;
    for (size_t i = 0; i < count; ++i) {
        const double angle = std::acos(1 - rng.uniform() * (1 - lowest)), around = 2 * kPi * rng.uniform();
        s.add(surface(frame.direction(angle, around)) + jitter(rng, noise));
    }
    return s;
}

/// A cloud as line scanners produce it: points close together along lines that are far apart.
Scan lineScan(V3 view, double degrees, double along, double across, unsigned seed) {
    Random rng(seed);
    const Frame frame(view, 2 * kPi * rng.uniform());
    const double limit = degrees * kPi / 180;
    Scan s;
    for (double a = -limit + across / 75 * rng.uniform(); a < limit; a += across / 75)
        for (double b = -limit; b < limit; b += along / 75)
            if (std::hypot(a, b) < limit) s.add(surface(frame.direction(std::hypot(a, b), std::atan2(b, a))) + jitter(rng, 0.03));
    return s;
}

/// Makes every n-th vertex invalid: NaN in one coordinate, or infinite.
Scan damaged(Scan s, size_t n) {
    const float nan = std::numeric_limits<float>::quiet_NaN(), infinity = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < s.count(); i += n) s.xyz[i * 3 + (i / n) % 3] = (i / n) % 4 == 3 ? -infinity : nan;
    return s;
}

/// Largest distance between where a pose puts the points of a scan and where they belong.
double worstError(const Scan &scan, const M4 &pose, const M4 &truth = kIdentity) {
    double worst = 0;
    for (size_t i = 0; i < scan.count(); ++i) worst = std::max(worst, length(pose * scan.point(i) - truth * scan.point(i)));
    return worst;
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

const V3 kFront{0.5, -0.4, 0.8}, kSide{1, 0.1, 0.5}, kFarSide{1, 0.6, -0.3};
const M4 kNear = motion({1, 2, -1}, 2.5, {2, -1.5, 1});

struct Outcome { SAStatus status; M4 pose; SAResult result; };

/// Aligns data, displaced by `start`, onto reference. Returns the pose data ends up in.
Outcome align(const Scan &data, const Scan &reference, const M4 &start, SAICPParams params = sa_icp_default_params()) {
    Outcome o{};
    o.status = sa_icp(data.xyz.data(), data.count(), 12, start.data(), data.triangles(), data.indices.size(),
                      reference.xyz.data(), reference.count(), 12, kIdentity.data(), reference.triangles(),
                      reference.indices.size(), &params, nullptr, nullptr, nullptr, &o.result);
    o.pose = fromArray(o.result.matrix) * start;
    return o;
}

void testPairs() {
    const Scan meshA = meshScan(kFront, 60, 0.6, 1), meshB = meshScan(kSide, 60, 0.6, 2);
    const Scan cloudA = cloudScan(kFront, 60, 60000, 3), cloudB = cloudScan(kSide, 60, 60000, 4);
    check("mesh onto mesh", worstError(meshB, align(meshB, meshA, kNear).pose), 0.02);
    check("cloud onto mesh", worstError(cloudB, align(cloudB, meshA, kNear).pose), 0.02);
    check("mesh onto cloud", worstError(meshB, align(meshB, cloudA, kNear).pose), 0.02);
    check("cloud onto cloud", worstError(cloudB, align(cloudB, cloudA, kNear).pose), 0.02);

    // From far away the alignment must not stop halfway. On this smooth body that is easy to get wrong: a noise estimate
    // that drops too fast fails from here, though not with every choice of sample points. Hence several directions.
    double farMesh = 0, farCloud = 0;
    for (const V3 axis : {V3{-1, 1, 2}, V3{2, 1, -1}, V3{0, 1, 0}, V3{1, -2, 1}}) {
        const M4 far = motion(axis, 9, {8, 6, -5}); // 9 degrees and 11 mm, the farthest point about 25 mm off
        farMesh = std::max(farMesh, worstError(meshB, align(meshB, meshA, far).pose));
        farCloud = std::max(farCloud, worstError(cloudB, align(cloudB, cloudA, far).pose));
    }
    check("far starts, mesh onto mesh (worst of 4)", farMesh, 0.02);
    check("far starts, cloud onto cloud (worst of 4)", farCloud, 0.02);

    const Scan meshC = meshScan(kFarSide, 50, 0.6, 5), cloudC = cloudScan(kFarSide, 50, 60000, 6);
    check("little overlap, mesh onto mesh", worstError(meshC, align(meshC, meshA, kNear).pose), 0.25);
    check("little overlap, cloud onto cloud", worstError(cloudC, align(cloudC, cloudA, kNear).pose), 0.25);

    SAICPParams classic = sa_icp_default_params();
    classic.method = 0;
    classic.final_overlap_ratio = 0.6;
    check("classic ICP, mesh onto mesh", worstError(meshB, align(meshB, meshA, kNear, classic).pose), 0.5);
    check("classic ICP, cloud onto cloud", worstError(cloudB, align(cloudB, cloudA, kNear, classic).pose), 1);
    classic.final_overlap_ratio = 1; // this scan lies on the reference completely
    classic.adjust_scale = 1;
    const Scan whole = meshScan(kFront, 179, 1.2, 7), smaller = meshScan(kFront, 60, 0.6, 8).moved(scaling(0.9));
    const Outcome scaled = align(smaller, whole, motion({0, 0, 1}, 0.5, {0.5, 0, 0}), classic);
    check("classic ICP finds a scale", std::fabs(scaled.result.scale * 0.9 - 1) * 100, 0.3, "%");
}

void testClouds() {
    // Coarse and noisy clouds: the noise is as large as the spacing between the points, or larger.
    const Scan sparseA = cloudScan(kFront, 60, 8000, 11), sparseB = cloudScan(kSide, 60, 8000, 12);
    check("sparse clouds (2 mm between points)", worstError(sparseB, align(sparseB, sparseA, kNear).pose), 0.1);
    const Scan noisyA = cloudScan(kFront, 60, 60000, 13, 0.5), noisyB = cloudScan(kSide, 60, 60000, 14, 0.5);
    check("noisy clouds (0.5 mm noise, 0.7 mm between points)", worstError(noisyB, align(noisyB, noisyA, kNear).pose), 0.4);
    const Scan linesA = lineScan(kFront, 60, 0.15, 2, 15), linesB = lineScan(kSide, 60, 0.15, 2, 16);
    check("line scans (0.15 mm along, 2 mm across)", worstError(linesB, align(linesB, linesA, kNear).pose), 0.1);

    // In the later rounds of a global alignment, pairs start almost aligned and get 60 iterations. With noise and little
    // overlap the pose may never come to rest: it goes round in circles or wanders about within the noise. Such pairs
    // are aligned and must not be given up.
    int givenUp = 0;
    for (unsigned k = 0; k < 8; ++k) {
        const Scan reference = cloudScan(kFront, 55, 40000, 71 + 10 * k, 0.1), moving = cloudScan(kFarSide, 55, 40000, 73 + 10 * k, 0.1);
        SAICPParams later = sa_icp_default_params();
        later.sampling_limit = 20000;
        later.min_point_count = 1000;
        later.initial_gate = 1.6;
        givenUp += align(moving, reference, motion({1, 2, -1}, 0.02, {0.03, -0.02, 0.01}), later).status != SA_OK;
    }
    check("noisy clouds that never come to rest are given up (of 8)", givenUp, 0, "");

    // Clouds in meters with a common frame in millimeters, several references at once.
    const M4 toMeters = scaling(0.001), toMillimeters = scaling(1000);
    const Scan a = cloudScan(kFront, 60, 60000, 17).moved(toMeters), b = cloudScan({-1, 0.2, 0.3}, 60, 60000, 18).moved(toMeters),
               data = cloudScan({-0.2, -0.3, 1}, 60, 60000, 19).moved(toMeters);
    SAIndex *indexes[2] = {sa_index_create(a.xyz.data(), a.count(), 12, nullptr, 0, 0), sa_index_create(b.xyz.data(), b.count(), 12, nullptr, 0, 0)};
    double poses[32];
    std::copy(toMillimeters.begin(), toMillimeters.end(), poses);
    std::copy(toMillimeters.begin(), toMillimeters.end(), poses + 16);
    const M4 start = kNear * toMillimeters;
    const SAICPParams params = sa_icp_default_params();
    SAResult result;
    sa_icp_indexed(data.xyz.data(), data.count(), 12, start.data(), nullptr, 0, indexes, poses, 2, &params, nullptr, nullptr, nullptr, &result);
    check("two references in other units", worstError(data, fromArray(result.matrix) * start, toMillimeters), 0.03);

    // The same input must give the same result to the last digit, whatever the number of threads.
    SAICPParams one = params, many = params;
    one.max_thread_count = 1;
    many.max_thread_count = 7;
    const Outcome x = align(sparseB, sparseA, kNear, one), y = align(sparseB, sparseA, kNear, many);
    require("the number of threads makes no difference", x.pose == y.pose && x.result.rms == y.result.rms);
    for (SAIndex *index : indexes) sa_index_free(index);
}

void testCoarse() {
    const M4 anywhere = motion({0.3, -1, 0.6}, 140, {90, -60, 40});
    for (bool cloud : {false, true}) {
        const Scan a = cloud ? cloudScan(kFront, 75, 60000, 21) : meshScan(kFront, 75, 0.8, 21);
        const Scan b = cloud ? cloudScan(kSide, 75, 60000, 22) : meshScan(kSide, 75, 0.8, 22);
        auto doubles = [](const Scan &s, const M4 &m) {
            std::vector<double> out;
            for (size_t i = 0; i < s.count(); ++i) { const V3 p = m * s.point(i); out.insert(out.end(), {p.x, p.y, p.z}); }
            return out;
        };
        auto normals = [](const Scan &s, const M4 &m) { // area-weighted, at the vertices
            std::vector<V3> sum(s.count(), V3{0, 0, 0});
            for (size_t t = 0; t < s.indices.size(); t += 3) {
                const V3 p = m * s.point(s.indices[t]), q = m * s.point(s.indices[t + 1]), r = m * s.point(s.indices[t + 2]);
                for (int k = 0; k < 3; ++k) sum[s.indices[t + k]] = sum[s.indices[t + k]] + cross(q - p, r - p);
            }
            std::vector<double> out;
            for (V3 n : sum) { const double l = length(n); out.insert(out.end(), {l > 0 ? n.x / l : 0, l > 0 ? n.y / l : 0, l > 0 ? n.z / l : 0}); }
            return out;
        };
        const std::vector<double> pa = doubles(a, kIdentity), pb = doubles(b, anywhere), na = normals(a, kIdentity), nb = normals(b, anywhere);
        SACoarseResult r;
        sa_coarse_align(pb.data(), cloud ? nullptr : nb.data(), b.count(), pa.data(), cloud ? nullptr : na.data(), a.count(), 0, 0, nullptr, nullptr, &r);
        const M4 pose = fromArray(r.matrix) * anywhere;
        const std::string kind = cloud ? "clouds" : "meshes";
        check("coarse alignment of " + kind + " from any pose", worstError(b, pose), 8);
        check("... then ICP", worstError(b, align(b, a, pose).pose), 0.02);
    }
}

void testGlobal() {
    Random rng(31);
    std::vector<V3> views;
    std::vector<M4> starts;
    for (int k = 0; k < 10; ++k) { // evenly spread directions
        const double z = 1 - (2 * k + 1) / 10.0, around = k * 2.39996;
        views.push_back({std::sqrt(1 - z * z) * std::cos(around), std::sqrt(1 - z * z) * std::sin(around), z});
        const V3 axis = jitter(rng, 1), shift = jitter(rng, 1.2);
        starts.push_back(k == 0 ? kIdentity : motion(axis, 1.2, shift));
    }
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<Scan> scans;
        for (int k = 0; k < 10; ++k) {
            const bool cloud = kind == 1 || (kind == 2 && k % 2);
            scans.push_back(cloud ? cloudScan(views[k], 62, 40000, 40 + k) : meshScan(views[k], 62, 0.8, 40 + k));
        }
        scans.push_back(kind == 1 ? cloudScan(kFront, 30, 5000, 60) : meshScan(kFront, 30, 1, 60)); // far away from the others
        std::vector<SAGlobalObject> objects(scans.size());
        for (size_t k = 0; k < scans.size(); ++k) {
            SAGlobalObject &o = objects[k];
            o = SAGlobalObject{};
            o.vertices = scans[k].xyz.data();
            o.vertex_count = scans[k].count();
            o.stride = 12;
            o.indices = scans[k].triangles();
            o.index_count = scans[k].indices.size();
            const M4 start = k < 10 ? starts[k] : motion({0, 0, 1}, 0, {0, 900, 0});
            std::copy(start.begin(), start.end(), o.to_common);
            o.fixed = k == 0;
        }
        std::vector<double> poses(16 * scans.size());
        std::vector<int32_t> states(scans.size());
        SAGlobalResult result;
        const SAStatus status = sa_global_align(objects.data(), objects.size(), nullptr, nullptr, nullptr, poses.data(), states.data(), nullptr, &result);
        double worst = 0;
        bool aligned = status == SA_OK;
        for (size_t k = 0; k < 10; ++k) {
            worst = std::max(worst, worstError(scans[k], fromArray(&poses[16 * k])));
            aligned = aligned && states[k] == (k == 0 ? SA_GLOBAL_FIXED : SA_GLOBAL_ALIGNED);
        }
        const std::string name = kind == 0 ? "10 meshes" : kind == 1 ? "10 clouds" : "5 meshes and 5 clouds";
        check(name + " aligned together", worst, 0.05);
        require("... all connected; the one far away is left alone", aligned && states[10] == SA_GLOBAL_UNCONNECTED);
    }
}

void testInvalidPoints() {
    // Every 7th vertex has no valid coordinates.
    const Scan meshA = meshScan(kFront, 60, 0.6, 1), meshB = meshScan(kSide, 60, 0.6, 2);
    const Scan cloudA = cloudScan(kFront, 60, 60000, 3), cloudB = cloudScan(kSide, 60, 60000, 4);
    const Scan badMeshA = damaged(meshA, 97), badMeshB = damaged(meshB, 97), badCloudA = damaged(cloudA, 7), badCloudB = damaged(cloudB, 7);
    check("ICP, mesh onto mesh", worstError(meshB, align(badMeshB, badMeshA, kNear).pose), 0.02);
    check("ICP, cloud onto cloud", worstError(cloudB, align(badCloudB, badCloudA, kNear).pose), 0.02);
    SAICPParams classic = sa_icp_default_params();
    classic.method = 0;
    classic.final_overlap_ratio = 0.6;
    check("classic ICP, cloud onto cloud", worstError(cloudB, align(badCloudB, badCloudA, kNear, classic).pose), 1);
    Scan nothing = cloudA;
    std::fill(nothing.xyz.begin(), nothing.xyz.end(), std::numeric_limits<float>::quiet_NaN());
    require("ICP with no valid point at all is refused",
            align(nothing, cloudA, kNear).status == SA_INVALID_INPUT && align(cloudB, nothing, kNear).status == SA_INVALID_INPUT &&
            !sa_index_create(nothing.xyz.data(), nothing.count(), 12, nullptr, 0, 0));

    // Distances: valid vertices as if the others did not exist, NaN for the others.
    const Scan whole = meshScan(kFront, 179, 1.2, 7);
    std::vector<float> d(badCloudB.count());
    sa_distances(badCloudB.xyz.data(), badCloudB.count(), 12, kIdentity.data(), whole.xyz.data(), whole.count(), 12, kIdentity.data(),
                 whole.triangles(), whole.indices.size(), 1, 0, 0, nullptr, nullptr, d.data());
    double worst = 0;
    bool right = true;
    for (size_t i = 0; i < d.size(); ++i) {
        if (i % 7 == 0) right = right && std::isnan(d[i]);
        else worst = std::max(worst, std::fabs(double(d[i])));
    }
    require("distances of invalid vertices are NaN", right);
    check("distances of the others", worst, 0.6);

    std::vector<double> from, to;
    const M4 pose = motion({1, 1, 0}, 30, {5, 6, 7});
    for (size_t i = 0; i < 8; ++i) {
        const V3 p = cloudA.point(i * 100), q = pose * p;
        from.insert(from.end(), {p.x, p.y, p.z});
        to.insert(to.end(), {q.x, q.y, q.z});
    }
    from[4] = std::numeric_limits<double>::quiet_NaN();
    to[17] = std::numeric_limits<double>::infinity();
    SAResult pairs;
    sa_align_point_pairs(from.data(), to.data(), 8, 1, &pairs);
    check("point pairs", worstError(cloudA, fromArray(pairs.matrix), pose), 1e-3);
    require("... of which 6 are used", pairs.point_count == 6);

    std::vector<double> pa, pb;
    for (size_t i = 0; i < badCloudA.count(); ++i) { const V3 p = badCloudA.point(i); pa.insert(pa.end(), {p.x, p.y, p.z}); }
    const M4 anywhere = motion({0.3, -1, 0.6}, 140, {90, -60, 40});
    for (size_t i = 0; i < badCloudB.count(); ++i) { const V3 p = anywhere * badCloudB.point(i); pb.insert(pb.end(), {p.x, p.y, p.z}); }
    SACoarseResult coarse;
    sa_coarse_align(pb.data(), nullptr, pb.size() / 3, pa.data(), nullptr, pa.size() / 3, 0, 0, nullptr, nullptr, &coarse);
    check("coarse alignment", worstError(cloudB, fromArray(coarse.matrix) * anywhere), 8);

    std::vector<SAGlobalObject> objects(3);
    const Scan *scans[3] = {&badCloudA, &badMeshB, &badCloudB}, *clean[3] = {&cloudA, &meshB, &cloudB};
    for (int k = 0; k < 3; ++k) {
        objects[k] = SAGlobalObject{};
        objects[k].vertices = scans[k]->xyz.data();
        objects[k].vertex_count = scans[k]->count();
        objects[k].stride = 12;
        objects[k].indices = scans[k]->triangles();
        objects[k].index_count = scans[k]->indices.size();
        const M4 start = k == 0 ? kIdentity : kNear;
        std::copy(start.begin(), start.end(), objects[k].to_common);
        objects[k].fixed = k == 0;
    }
    double poses[48];
    sa_global_align(objects.data(), 3, nullptr, nullptr, nullptr, poses, nullptr, nullptr, nullptr);
    worst = 0;
    for (int k = 0; k < 3; ++k) worst = std::max(worst, worstError(*clean[k], fromArray(poses + 16 * k)));
    check("global alignment", worst, 0.03);
}

/// A patch of a surface given by a function of two parameters, as a mesh of n x m cells.
Scan patch(int n, int m, const std::function<V3(double, double)> &at) {
    Scan s;
    for (int i = 0; i <= n; ++i)
        for (int j = 0; j <= m; ++j) s.add(at(double(i) / n, double(j) / m));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) {
            const uint32_t a = static_cast<uint32_t>(i * (m + 1) + j), b = a + static_cast<uint32_t>(m) + 1;
            for (uint32_t v : {a, b, b + 1, a, b + 1, a + 1}) s.indices.push_back(v);
        }
    return s;
}

Scan withoutTriangles(Scan s) {
    s.indices.clear();
    return s;
}

/// The index uses the triangles of the scan, which therefore has to live as long as the index.
SAIndex *indexOf(Scan &&) = delete;
SAIndex *indexOf(const Scan &s) { return sa_index_create(s.xyz.data(), s.count(), 12, s.triangles(), s.indices.size(), 0); }

void testMeasurements() {
    // Everything here has an exact answer. The ground: 100 x 100 mm at z = 0, facing up, 1 mm between vertices.
    const Scan ground = patch(100, 100, [](double u, double v) { return V3{100 * u - 50, 100 * v - 50, 0}; });

    const std::vector<float> points = {0.3f, 0.4f, 2, 0.3f, 0.4f, -3, 53, 0, 4, 0, 0, 30};
    float d[4];
    sa_distances(points.data(), 4, 12, kIdentity.data(), ground.xyz.data(), ground.count(), 12, kIdentity.data(), ground.triangles(),
                 ground.indices.size(), 1, 10, 0, nullptr, nullptr, d);
    check("signed distance to a mesh", std::max({std::fabs(d[0] - 2.0), std::fabs(d[1] + 3.0), std::fabs(d[2] - 5.0)}), 1e-5);
    require("... no smaller than the search limit where that is exceeded", d[3] >= 10);
    sa_distances(points.data(), 4, 12, kIdentity.data(), ground.xyz.data(), ground.count(), 12, kIdentity.data(), nullptr, 0, 1, 0, 0,
                 nullptr, nullptr, d);
    check("distance to a cloud: to the closest point", std::max(std::fabs(d[0] - std::sqrt(4.25)), std::fabs(d[1] - std::sqrt(9.25))), 1e-5);

    // Wall thickness of a plate, 4 mm.
    struct Vertex { float x, y, z; int8_t normal[4]; };
    std::vector<Vertex> plate;
    std::vector<uint32_t> faces;
    for (int side = 0; side < 2; ++side) {
        const uint32_t first = static_cast<uint32_t>(plate.size());
        for (size_t i = 0; i < ground.count(); ++i) {
            const V3 p = ground.point(i);
            plate.push_back({float(p.x), float(p.y), side ? -4.0f : 0.0f, {0, 0, int8_t(side ? -127 : 127), 0}});
        }
        for (size_t t = 0; t < ground.indices.size(); t += 3)
            for (int k = 0; k < 3; ++k) faces.push_back(first + ground.indices[t + (side ? 2 - k : k)]);
    }
    plate[500].x = std::numeric_limits<float>::quiet_NaN();
    SAIndex *plateIndex = sa_index_create(plate.data(), plate.size(), sizeof(Vertex), faces.data(), faces.size(), 0);
    std::vector<float> thickness(plate.size());
    sa_thickness(plateIndex, plate.data(), plate.size(), sizeof(Vertex), 12, 20, 0, thickness.data());
    double worst = 0;
    bool complete = true;
    for (size_t i = 0; i < plate.size(); ++i) {
        if (i == 500 || std::fabs(plate[i].x) > 49.5 || std::fabs(plate[i].y) > 49.5) continue; // on the rim, rays may just miss
        const bool besideHole = std::fabs(plate[i].x + 46) < 1.5 && std::fabs(plate[i].y - 46) < 1.5;
        if (std::isfinite(thickness[i])) worst = std::max(worst, std::fabs(thickness[i] - 4.0));
        else complete = complete && besideHole;
    }
    check("wall thickness of a 4 mm plate", worst, 1e-5);
    require("... found everywhere but at the invalid vertex", complete && std::isnan(thickness[500]));
    sa_index_free(plateIndex);

    // A flat part on a flat reference can slide in two directions and turn about one axis; a body with bosses cannot.
    const Scan data = cloudScan(kFront, 60, 20000, 71), part = patch(37, 41, [](double u, double v) { return V3{60 * u - 30, 50 * v - 25, 0.01}; });
    for (bool cloud : {false, true}) {
        const std::string kind = cloud ? "cloud" : "mesh";
        const Scan body = cloud ? cloudScan(kFront, 65, 60000, 72) : meshScan(kFront, 65, 0.6, 72);
        const Scan floor = cloud ? withoutTriangles(ground) : ground;
        SAIndex *flat = indexOf(floor), *shaped = indexOf(body);
        SAStabilityResult r;
        sa_stability(part.xyz.data(), part.count(), 12, kIdentity.data(), &flat, kIdentity.data(), 1, 1, 0, 0, &r);
        check("flat part on a flat " + kind + ": three directions are free", r.eigenvalues[2], 1e-4, "");
        require("... and the other three are not", r.eigenvalues[3] > 0.3);
        sa_stability(data.xyz.data(), data.count(), 12, kIdentity.data(), &shaped, kIdentity.data(), 1, 1, 0, 0, &r);
        require("a body with bosses is held in every direction by a " + kind, r.eigenvalues[0] > 0.02);
        sa_index_free(flat);
        sa_index_free(shaped);
    }

    // Seams: a wall whose wavy lower edge belongs on the ground, lifted and tilted; and a plate that lies on the ground
    // and has to come out level with it.
    const Scan wall = patch(160, 60, [](double u, double v) { return V3{80 * u - 40, 10 * std::sin(80 * u / 15), 30 * v}; });
    const Scan lid = patch(90, 60, [](double u, double v) { return V3{60 * u - 30.2, 40 * v - 20.3, 0}; });
    Random rng(73);
    Scan groundCloud;
    for (int i = 0; i < 20000; ++i) { const double x = 100 * rng.uniform() - 50, y = 100 * rng.uniform() - 50; groundCloud.add(V3{x, y, 0} + jitter(rng, 0.03)); }
    const M4 lifted = motion({1, 0.5, 0}, 1.2, {0, 0, 0.7});
    struct Seam { const char *name; Scan part; const Scan &reference; bool level; double limit; };
    const Seam seams[] = {{"edge of a wall set down on a mesh", wall, ground, false, 0.01},
                          {"edge of a wall set down on a cloud", wall, groundCloud, false, 0.05},
                          {"edge of a wall with invalid vertices, on a mesh", damaged(wall, 211), ground, false, 0.1},
                          {"plate made level with a mesh", lid, ground, true, 0.01},
                          {"plate made level with a cloud", lid, groundCloud, true, 0.05}};
    for (const Seam &k : seams) {
        SASeam *seam = sa_seam_create(k.part.xyz.data(), k.part.count(), 12, k.part.indices.data(), k.part.indices.size(), 0);
        SAIndex *reference = indexOf(k.reference);
        SAMateParams params{};
        params.match_tilt = k.level;
        SAMateResult r{};
        if (seam) sa_mate(seam, lifted.data(), &reference, kIdentity.data(), 1, &params, nullptr, nullptr, nullptr, &r);
        const M4 pose = fromArray(r.matrix) * lifted;
        worst = 0;
        const Scan &whole = k.level ? lid : wall;
        for (size_t i = 0; i < whole.count(); ++i)
            if (whole.point(i).z == 0) worst = std::max(worst, std::fabs((pose * whole.point(i)).z));
        check(k.name, worst, k.limit);
        require("... which settles three degrees of freedom", r.status == SA_OK && r.constrained_dof == 3);
        sa_seam_free(seam);
        sa_index_free(reference);
    }

    // The points of a seam, meant for drawing it, follow the open edges all the way around.
    SASeam *outline = sa_seam_create(wall.xyz.data(), wall.count(), 12, wall.indices.data(), wall.indices.size(), 0.5);
    const uint32_t seamPoints = sa_seam_point_count(outline);
    worst = 0;
    for (uint32_t i = 0; i < seamPoints; ++i) {
        const float *p = sa_seam_points(outline) + 3 * static_cast<size_t>(i);
        worst = std::max(worst, std::min(std::fabs(std::fabs(double(p[0])) - 40), std::min(std::fabs(double(p[2])), std::fabs(double(p[2]) - 30))));
    }
    check("points of a seam lie on the open edges", seamPoints ? worst : INFINITY, 1e-4);
    double around = 2 * 30;
    for (int i = 0; i < 160; ++i) around += 2 * std::hypot(0.5, 10 * (std::sin((i + 1) / 30.0) - std::sin(i / 30.0)));
    check("... and their spacing adds up to the length of the edges", std::fabs(seamPoints * sa_seam_spacing(outline) / around - 1) * 100, 5, "%");
    sa_seam_free(outline);
}

} // namespace

int main(int argc, char **argv) {
    const std::pair<const char *, void (*)()> groups[] = {
        {"pairs", testPairs}, {"clouds", testClouds}, {"coarse", testCoarse}, {"global", testGlobal},
        {"invalid", testInvalidPoints}, {"measurements", testMeasurements}};
    for (const auto &group : groups) {
        bool wanted = argc < 2;
        for (int i = 1; i < argc; ++i) wanted = wanted || std::string(argv[i]) == group.first;
        if (!wanted) continue;
        const auto start = std::chrono::steady_clock::now();
        std::printf("%s\n", group.first);
        group.second();
        std::printf("  %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
