// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Example: align moving.stl onto reference.stl with no initial guess.
//   1. sa_coarse_align  - feature-based global registration (FPFH + RANSAC)
//   2. sa_icp           - robust point-to-plane ICP, starting from the coarse pose
// Prints the 4x4 transform (row-major for reading) that maps moving onto reference.
//
// Usage: scanicp_align <moving.stl> <reference.stl>   (binary STL)

#include "scanalign.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <cstring>
#include <unordered_map>
#include <vector>

struct Mesh {
    std::vector<float> xyz;        // 3 floats per vertex
    std::vector<uint32_t> indices; // 3 per triangle
};

static bool loadBinarySTL(const char *path, Mesh &mesh) {
    std::ifstream in(path, std::ios::binary);
    char header[80];
    uint32_t count = 0;
    if (!in.read(header, 80) || !in.read(reinterpret_cast<char *>(&count), 4)) return false;
    // STL stores every triangle with its own three corners. Merge identical corners so that vertices are shared:
    // vertex normals (used by the coarse alignment) then average the surrounding faces instead of being per-face.
    struct Key {
        float p[3];
        bool operator==(const Key &o) const { return std::memcmp(p, o.p, sizeof p) == 0; }
    };
    struct Hash {
        size_t operator()(const Key &k) const {
            uint32_t u[3];
            std::memcpy(u, k.p, sizeof u);
            return (size_t(u[0]) * 73856093u) ^ (size_t(u[1]) * 19349663u) ^ (size_t(u[2]) * 83492791u);
        }
    };
    std::unordered_map<Key, uint32_t, Hash> welded;
    welded.reserve(size_t(count) * 2);
    mesh.indices.resize(size_t(count) * 3);
    for (uint32_t t = 0; t < count; ++t) {
        float record[12];
        uint16_t attribute;
        if (!in.read(reinterpret_cast<char *>(record), 48) || !in.read(reinterpret_cast<char *>(&attribute), 2)) return false;
        for (int k = 0; k < 3; ++k) {
            Key key{{record[3 + 3 * k], record[4 + 3 * k], record[5 + 3 * k]}};
            auto [it, inserted] = welded.try_emplace(key, uint32_t(mesh.xyz.size() / 3));
            if (inserted) mesh.xyz.insert(mesh.xyz.end(), key.p, key.p + 3);
            mesh.indices[size_t(t) * 3 + k] = it->second;
        }
    }
    return count > 0;
}

// Points and area-weighted normals in double precision for sa_coarse_align (at most `limit` points, evenly strided).
static void samplePoints(const Mesh &m, size_t limit, std::vector<double> &points, std::vector<double> &normals) {
    const size_t n = m.xyz.size() / 3;
    std::vector<double> accum(n * 3, 0.0);
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        const float *a = &m.xyz[3 * m.indices[t]], *b = &m.xyz[3 * m.indices[t + 1]], *c = &m.xyz[3 * m.indices[t + 2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double w[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j) accum[3 * m.indices[t + k] + j] += w[j];
    }
    const size_t count = std::min(n, limit);
    const double step = double(n) / double(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t s = std::min(size_t(double(i) * step), n - 1);
        const double length = std::sqrt(accum[3 * s] * accum[3 * s] + accum[3 * s + 1] * accum[3 * s + 1] + accum[3 * s + 2] * accum[3 * s + 2]);
        for (int k = 0; k < 3; ++k) {
            points.push_back(m.xyz[3 * s + k]);
            normals.push_back(length > 0 ? accum[3 * s + k] / length : 0.0);
        }
    }
}

// c = a * b for column-major 4x4 matrices.
static void multiply(const double a[16], const double b[16], double c[16]) {
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + row] * b[col * 4 + k];
            c[col * 4 + row] = s;
        }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <moving.stl> <reference.stl>\n", argv[0]);
        return 2;
    }
    Mesh moving, reference;
    if (!loadBinarySTL(argv[1], moving) || !loadBinarySTL(argv[2], reference)) {
        std::fprintf(stderr, "could not read the STL files\n");
        return 1;
    }

    // 1. Coarse alignment: no initial guess needed.
    std::vector<double> mp, mn, rp, rn;
    samplePoints(moving, 300000, mp, mn);
    samplePoints(reference, 300000, rp, rn);
    SACoarseResult coarse{};
    if (sa_coarse_align(mp.data(), mn.data(), mp.size() / 3, rp.data(), rn.data(), rp.size() / 3,
                        0 /* all cores */, 0 /* fixed seed: repeatable */, nullptr, nullptr, &coarse) != SA_OK) {
        std::fprintf(stderr, "coarse alignment failed\n");
        return 1;
    }
    std::printf("coarse: fit %.2f, overlap %.2f (voxel %.3f)\n", coarse.fit, coarse.overlap, coarse.voxel);
    if (coarse.fit < 0.2) std::printf("warning: low fit - the two surfaces may not overlap\n");

    // 2. Robust point-to-plane ICP, starting from the coarse pose (passed as the moving mesh's transform).
    const double identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    SAICPParams params = sa_icp_default_params(); // method 1 = robust point-to-plane
    SAResult fine{};
    const SAStatus status = sa_icp(moving.xyz.data(), moving.xyz.size() / 3, 12, coarse.matrix,
                                   moving.indices.data(), moving.indices.size(),
                                   reference.xyz.data(), reference.xyz.size() / 3, 12, identity,
                                   reference.indices.data(), reference.indices.size(),
                                   &params, nullptr, nullptr, nullptr, &fine);
    if (status != SA_OK && status != SA_NOTHING_TO_DO) {
        std::fprintf(stderr, "ICP failed (status %d)\n", int(status));
        return 1;
    }
    std::printf("ICP: RMS %.4f over %u points\n", fine.rms, fine.point_count);

    // The full transform is ICP's correction applied after the coarse pose.
    double total[16];
    multiply(fine.matrix, coarse.matrix, total);
    for (int row = 0; row < 4; ++row)
        std::printf("%12.6f %12.6f %12.6f %12.6f\n", total[row], total[4 + row], total[8 + row], total[12 + row]);
    return 0;
}
