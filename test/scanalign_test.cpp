// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Command-line regression test: applies a known rotation and translation to a binary STL, then aligns it back with
// ICP; the error should be close to zero.
// Usage: scanicp_test <file.stl> [reference.stl]
#include "scanalign.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

struct Mesh {
    std::vector<float> vertices; // xyz
    std::vector<uint32_t> indices;
};

static bool loadSTL(const char *path, Mesh &mesh) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char header[80];
    uint32_t count = 0;
    in.read(header, 80);
    in.read(reinterpret_cast<char *>(&count), 4);
    mesh.vertices.resize(static_cast<size_t>(count) * 9);
    mesh.indices.resize(static_cast<size_t>(count) * 3);
    std::vector<char> record(50);
    for (uint32_t t = 0; t < count; ++t) {
        in.read(record.data(), 50);
        if (!in) return false;
        std::memcpy(&mesh.vertices[static_cast<size_t>(t) * 9], record.data() + 12, 36);
        for (int k = 0; k < 3; ++k) mesh.indices[static_cast<size_t>(t) * 3 + k] = t * 3 + k;
    }
    return true;
}

static void multiply(const double a[16], const double b[16], double out[16]) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            double v = 0;
            for (int k = 0; k < 4; ++k) v += a[k * 4 + r] * b[c * 4 + k];
            out[c * 4 + r] = v;
        }
}

static int32_t progress(void *, float) { return 0; }

int main(int argc, char **argv) {
    if (argc < 2) { std::printf("usage: scanicp_test <file.stl> [reference.stl]\n"); return 2; }
    Mesh data, reference;
    if (!loadSTL(argv[1], data)) { std::printf("failed to read: %s\n", argv[1]); return 2; }
    if (argc > 2) { if (!loadSTL(argv[2], reference)) { std::printf("failed to read: %s\n", argv[2]); return 2; } }
    else reference = data;

    // Common frame: origin at the center of the reference's bounding box.
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < reference.vertices.size(); i += 3)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::fmin(lo[k], reference.vertices[i + k]);
            hi[k] = std::fmax(hi[k], reference.vertices[i + k]);
        }
    double toCommon[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    double size = 0;
    for (int k = 0; k < 3; ++k) { toCommon[12 + k] = -(lo[k] + hi[k]) / 2; size = std::fmax(size, hi[k] - lo[k]); }

    // Known perturbation: rotate 4 degrees about the (1,2,3) axis, translate by 1.5% of the object size.
    const double angle = 4.0 * 3.14159265358979323846 / 180, n = std::sqrt(14.0);
    const double ax = 1 / n, ay = 2 / n, az = 3 / n, c = std::cos(angle), s = std::sin(angle), t = 1 - c;
    const double shift = size * 0.015;
    double known[16] = {t * ax * ax + c,      t * ax * ay + s * az, t * ax * az - s * ay, 0,
                        t * ax * ay - s * az, t * ay * ay + c,      t * ay * az + s * ax, 0,
                        t * ax * az + s * ay, t * ay * az - s * ax, t * az * az + c,      0,
                        shift,                -shift * 0.6,         shift * 0.4,          1};
    double dataToCommon[16];
    multiply(known, toCommon, dataToCommon); // move into the common frame first, then apply the perturbation

    SAICPParams params = sa_icp_default_params();
    params.max_iterations = 100;
    SAResult result;
    const auto start = std::chrono::steady_clock::now();
    const bool sameFile = argc <= 2;
    SAStatus status = sa_icp(data.vertices.data(), data.vertices.size() / 3, 12, sameFile ? dataToCommon : toCommon,
                             data.indices.data(), data.indices.size(),
                             reference.vertices.data(), reference.vertices.size() / 3, 12, toCommon,
                             reference.indices.data(), reference.indices.size(), &params, progress, [](void *, uint32_t i, double rms) { std::fprintf(stderr, "iter %u rms %.6f\n", i, rms); }, nullptr, &result);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("status %d, RMS %.6f, used %u points, took %.2f s\n", status, result.rms, result.point_count, seconds);
    for (int r = 0; r < 4; ++r)
        std::printf("  %12.6f %12.6f %12.6f %12.6f\n", result.matrix[r], result.matrix[4 + r], result.matrix[8 + r], result.matrix[12 + r]);
    if (!sameFile) return status == SA_OK || status == SA_NOTHING_TO_DO ? 0 : 1;

    // result x perturbation should be the identity. The residual error is measured relative to the object size.
    double residual[16];
    multiply(result.matrix, known, residual);
    double rotationError = 0, translationError = 0;
    for (int col = 0; col < 3; ++col)
        for (int row = 0; row < 3; ++row) rotationError = std::fmax(rotationError, std::fabs(residual[col * 4 + row] - (row == col ? 1 : 0)));
    for (int k = 0; k < 3; ++k) translationError = std::fmax(translationError, std::fabs(residual[12 + k]));
    const double worst = rotationError * size / 2 + translationError;
    std::printf("object size %.1f, perturbation shift %.2f; after alignment: rotation residual %.2e, translation residual %.4f, worst point error ~%.4f\n",
                size, shift, rotationError, translationError, worst);
    const bool ok = status == SA_OK && worst < size * 1e-4;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
