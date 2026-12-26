// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Local plane fits: what stands in for the faces of a point cloud, which has none.
#pragma once

#include "kdtree.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace scanalign {

/// Eigendecomposition of a real symmetric matrix (cyclic Jacobi rotations). a is overwritten; eigenvalues go to w,
/// the corresponding unit eigenvectors are the columns of v.
template <int N> void symmetricEigen(double a[N][N], double w[N], double v[N][N]) {
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) v[i][j] = i == j ? 1 : 0;
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0, diag = 0;
        for (int i = 0; i < N; ++i) {
            diag += a[i][i] * a[i][i];
            for (int j = i + 1; j < N; ++j) off += a[i][j] * a[i][j];
        }
        if (!(off > 1e-28 * (diag + off))) break;
        for (int p = 0; p < N - 1; ++p)
            for (int q = p + 1; q < N; ++q) {
                if (a[p][q] == 0) continue;
                const double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), sn = t * c;
                for (int k = 0; k < N; ++k) {
                    const double akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - sn * akq;
                    a[k][q] = sn * akp + c * akq;
                }
                for (int k = 0; k < N; ++k) {
                    const double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - sn * aqk;
                    a[q][k] = sn * apk + c * aqk;
                }
                for (int k = 0; k < N; ++k) {
                    const double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - sn * vkq;
                    v[k][q] = sn * vkp + c * vkq;
                }
            }
    }
    for (int i = 0; i < N; ++i) w[i] = a[i][i];
}

/// Solves A x = b for a symmetric positive definite A (Cholesky; only the lower triangle of A is read). Returns false if
/// A is not positive definite.
template <int N> bool solveSymmetric(const double A[N][N], const double b[N], double x[N]) {
    double L[N][N] = {};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j <= i; ++j) {
            double sum = A[i][j];
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(sum > 1e-12 * A[i][i])) return false;
                L[i][i] = std::sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    double y[N];
    for (int i = 0; i < N; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
        y[i] = sum / L[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < N; ++k) sum -= L[k][i] * x[k];
        x[i] = sum / L[i][i];
    }
    return true;
}

/// The surface around one point of a cloud, taken as a plane.
struct LocalPlane {
    double normal[3] = {0, 0, 0}; // unit; which of its two sides it points to is arbitrary
    double offset = 0;            // height of the surface above the point, along normal
    double reach = 0;             // how far from the point, within the plane, there is surface
    double thickness = 0;         // scatter of the neighbours across the plane, relative to that along it
};

/// Neighbours a plane is fitted to: on a clean cloud, and on a noisy one.
constexpr size_t kNeighbours = 16, kNeighboursInNoise = 48;

/// Fits the surface around `at` from the points nearest to it. neighbours: kNeighbours or kNeighboursInNoise, see
/// neighboursForNoise. Returns false where there is no surface to fit: all points on one line or on one spot.
inline bool fitLocalPlane(const KDTree3<float> &tree, const float *points, const float at[3], size_t neighbours,
                          LocalPlane &plane) {
    constexpr size_t kMost = 144;
    uint32_t ids[kMost];
    float squares[kMost];
    const bool noisy = neighbours > kNeighbours;
    for (size_t k = neighbours;; k = std::min(3 * k, kMost)) {
        const size_t found = tree.knnSearch(at, k, ids, squares);
        if (found < 6) return false;
        double mean[3] = {0, 0, 0}, a[3][3] = {}, w[3], v[3][3];
        for (size_t j = 0; j < found; ++j)
            for (int r = 0; r < 3; ++r) mean[r] += (double(points[size_t(ids[j]) * 3 + r]) - at[r]) / double(found);
        for (size_t j = 0; j < found; ++j) {
            double e[3];
            for (int r = 0; r < 3; ++r) e[r] = double(points[size_t(ids[j]) * 3 + r]) - at[r] - mean[r];
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) a[r][c] += e[r] * e[c] / double(found);
        }
        symmetricEigen<3>(a, w, v);
        int low = 0, middle = 1, high = 2;
        if (w[low] > w[middle]) std::swap(low, middle);
        if (w[middle] > w[high]) std::swap(middle, high);
        if (w[low] > w[middle]) std::swap(low, middle);
        if (!(w[middle] > 0.02 * w[high])) {
            // All on one line (narrower than 1:7). Scanners that sample densely along lines a long way apart need more
            // neighbours before those spread out in two directions.
            if (found < k || k >= kMost) return false;
            continue;
        }
        double n[3], x[3], y[3];
        for (int r = 0; r < 3; ++r) { n[r] = v[r][low]; x[r] = v[r][middle]; y[r] = v[r][high]; }
        plane.offset = 0; // on a clean cloud the point itself is on the surface: next to edges a better guess than any fit
        plane.thickness = std::sqrt(std::max(0.0, w[low]) / w[middle]);
        // Clean: points in a regular grid just cover the surface between them. Noisy: the closest point is often not the
        // one right below, so allow for more; the distance is scaled down to that of the 16th neighbour.
        const double size = std::sqrt(double(squares[found - 1]));
        plane.reach = noisy ? 0.5 * size * std::sqrt(double(kNeighbours) / double(neighbours)) : 0.35 * size;
        if (noisy) {
            // The plane that touches the surface at the point itself: fit a paraboloid h(x, y) to the neighbours' heights.
            // This averages the noise out without cutting the tops off curved surfaces, which the mean plane would do.
            double normal[6][6] = {}, right[6] = {}, solution[6];
            for (size_t j = 0; j < found; ++j) {
                const float *p = points + size_t(ids[j]) * 3;
                double s = 0, t = 0, h = 0;
                for (int r = 0; r < 3; ++r) {
                    const double e = (double(p[r]) - at[r]) / size;
                    s += e * x[r]; t += e * y[r]; h += e * n[r];
                }
                const double row[6] = {1, s, t, s * s, s * t, t * t};
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c <= r; ++c) normal[r][c] += row[r] * row[c];
                    right[r] += row[r] * h;
                }
            }
            if (solveSymmetric<6>(normal, right, solution)) {
                double length = 0;
                for (int r = 0; r < 3; ++r) {
                    n[r] -= solution[1] * x[r] + solution[2] * y[r];
                    length += n[r] * n[r];
                }
                length = std::sqrt(length);
                for (double &c : n) c /= length;
                plane.offset = solution[0] * size / length;
            }
        }
        for (int r = 0; r < 3; ++r) plane.normal[r] = n[r];
        return plane.reach > 0;
    }
}

/// How many neighbours it takes to see the surface: more if the noise is not small compared to the spacing of the points
/// (above about a fifth of it). Judged from a few hundred points all over the cloud.
inline size_t neighboursForNoise(const KDTree3<float> &tree, const float *points, size_t count) {
    auto medianThickness = [&](size_t neighbours) {
        const size_t probes = std::min<size_t>(count, 256);
        std::vector<double> values;
        for (size_t i = 0; i < probes; ++i) {
            LocalPlane plane;
            if (fitLocalPlane(tree, points, points + i * (count / probes) * 3, neighbours, plane)) values.push_back(plane.thickness);
        }
        if (values.empty()) return 0.0;
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return values[values.size() / 2];
    };
    const double few = medianThickness(kNeighbours);
    if (few < 0.2 || count < 4 * kNeighboursInNoise) return kNeighbours;
    // Noise shrinks compared to a growing neighbourhood. What does not shrink is the shape of the object - unless the
    // neighbourhood is a mere ball so far (about 0.75), smaller than the noise.
    return few > 0.6 || medianThickness(kNeighboursInNoise) < 0.9 * few ? kNeighboursInNoise : kNeighbours;
}

} // namespace scanalign
