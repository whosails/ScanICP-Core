// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Ground-truth check for sa_global_align.
//
// A case folder holds the pieces of one model as binary little-endian PLY files (float x/y/z vertices, triangles as
// "uchar count + 3 x int32"), each moved by a known pose, and a truth.json:
//   { "case": "...", "reference": "<file>", "thresholdDeg": 0.05, "thresholdMM": 0.1,
//     "pieces": [ { "file": "<file>", "fileToLucy": [16 numbers, row-major] }, ... ] }
// fileToLucy maps each file's coordinates back to the original model. The reference piece stays fixed; every other
// piece starts where its file puts it, and after the alignment the error of each piece is
//   E = G^-1 * A * T^-1   with   G = A_ref * T_ref^-1,
// reported as its rotation angle and the largest displacement of the piece's bounding-box corners.
//
// Usage: scanicp_global_check <case folder> [rounds]

#include "scanalign.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using M4 = std::array<double, 16>; // column-major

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

M4 inverseRigid(const M4 &m) {
    M4 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[j * 4 + i] = m[i * 4 + j];
    for (int i = 0; i < 3; ++i) r[12 + i] = -(r[i] * m[12] + r[4 + i] * m[13] + r[8 + i] * m[14]);
    r[15] = 1;
    return r;
}

void transformPoint(const M4 &m, const double p[3], double out[3]) {
    for (int r = 0; r < 3; ++r) out[r] = m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r];
}

struct Piece {
    std::string file;
    M4 truth{}; // file -> original model
    std::vector<float> xyz;
    std::vector<uint32_t> indices;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
};

bool loadPLY(const std::string &path, Piece &piece) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string line;
    size_t vertices = 0, faces = 0;
    while (std::getline(in, line)) {
        if (line.rfind("format", 0) == 0 && line.find("binary_little_endian") == std::string::npos) return false;
        if (line.rfind("element vertex", 0) == 0) vertices = std::strtoull(line.c_str() + 15, nullptr, 10);
        if (line.rfind("element face", 0) == 0) faces = std::strtoull(line.c_str() + 13, nullptr, 10);
        if (line == "end_header") break;
    }
    piece.xyz.resize(vertices * 3);
    if (!in.read(reinterpret_cast<char *>(piece.xyz.data()), std::streamsize(vertices * 12))) return false;
    std::vector<unsigned char> buffer(faces * 13);
    if (!in.read(reinterpret_cast<char *>(buffer.data()), std::streamsize(buffer.size()))) return false;
    piece.indices.resize(faces * 3);
    for (size_t t = 0; t < faces; ++t) {
        if (buffer[t * 13] != 3) return false;
        std::memcpy(&piece.indices[t * 3], &buffer[t * 13 + 1], 12);
    }
    for (size_t i = 0; i < vertices; ++i)
        for (int k = 0; k < 3; ++k) {
            piece.lo[k] = std::min(piece.lo[k], double(piece.xyz[i * 3 + k]));
            piece.hi[k] = std::max(piece.hi[k], double(piece.xyz[i * 3 + k]));
        }
    return true;
}

std::string stringField(const std::string &json, const std::string &key, size_t from = 0) {
    size_t at = json.find("\"" + key + "\"", from);
    if (at == std::string::npos) return "";
    at = json.find('"', json.find(':', at) + 1);
    return json.substr(at + 1, json.find('"', at + 1) - at - 1);
}

double numberField(const std::string &json, const std::string &key, double fallback) {
    const size_t at = json.find("\"" + key + "\"");
    return at == std::string::npos ? fallback : std::strtod(json.c_str() + json.find(':', at) + 1, nullptr);
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <case folder> [rounds]\n", argv[0]);
        return 2;
    }
    const std::string folder = argv[1];
    std::ifstream truthFile(folder + "/truth.json");
    std::stringstream ss;
    ss << truthFile.rdbuf();
    const std::string json = ss.str();
    if (json.empty()) {
        std::fprintf(stderr, "cannot read %s/truth.json\n", folder.c_str());
        return 1;
    }
    const std::string name = stringField(json, "case"), reference = stringField(json, "reference");
    const double limitDeg = numberField(json, "thresholdDeg", 0.05), limitMM = numberField(json, "thresholdMM", 0.1);

    std::vector<Piece> pieces;
    for (size_t at = json.find("\"file\""); at != std::string::npos; at = json.find("\"file\"", at + 1)) {
        Piece piece;
        piece.file = stringField(json, "file", at);
        size_t m = json.find('[', json.find("\"fileToLucy\"", at));
        const char *c = json.c_str() + m + 1;
        double rowMajor[16];
        for (double &v : rowMajor) {
            char *end;
            v = std::strtod(c, &end);
            c = end + 1;
        }
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) piece.truth[k * 4 + r] = rowMajor[r * 4 + k];
        if (!loadPLY(folder + "/" + piece.file, piece)) {
            std::fprintf(stderr, "cannot read %s\n", piece.file.c_str());
            return 1;
        }
        pieces.push_back(std::move(piece));
    }

    // Common frame: centred on the data, so that single-precision indexes stay accurate.
    double centre[3] = {0, 0, 0};
    for (const Piece &p : pieces)
        for (int k = 0; k < 3; ++k) centre[k] += (p.lo[k] + p.hi[k]) * 0.5 / double(pieces.size());
    std::vector<SAGlobalObject> objects(pieces.size());
    size_t faces = 0, refIndex = 0;
    for (size_t k = 0; k < pieces.size(); ++k) {
        SAGlobalObject &o = objects[k];
        o.vertices = pieces[k].xyz.data();
        o.vertex_count = pieces[k].xyz.size() / 3;
        o.stride = 12;
        o.indices = pieces[k].indices.data();
        o.index_count = pieces[k].indices.size();
        const double start[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -centre[0], -centre[1], -centre[2], 1};
        std::memcpy(o.to_common, start, sizeof start);
        o.fixed = pieces[k].file == reference;
        if (o.fixed) refIndex = k;
        faces += pieces[k].indices.size() / 3;
    }

    SAGlobalParams params = sa_global_default_params();
    if (argc > 2) params.max_rounds = uint32_t(std::atoi(argv[2]));
    std::vector<double> poses(16 * pieces.size());
    std::vector<int32_t> states(pieces.size());
    std::vector<double> rms(pieces.size());
    SAGlobalResult result{};
    const auto began = std::chrono::steady_clock::now();
    const SAStatus status = sa_global_align(objects.data(), objects.size(), &params, nullptr, nullptr, poses.data(),
                                            states.data(), rms.data(), &result);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (status != SA_OK) {
        std::printf("%s: sa_global_align failed (status %d)\n", name.c_str(), int(status));
        return 1;
    }

    auto pose = [&](size_t k) {
        M4 m;
        std::copy(poses.begin() + long(16 * k), poses.begin() + long(16 * k + 16), m.begin());
        return m;
    };
    const M4 g = multiply(pose(refIndex), inverseRigid(pieces[refIndex].truth));
    const M4 gInverse = inverseRigid(g);
    int passed = 0, checked = 0;
    double worstDeg = 0, worstMM = 0;
    std::vector<std::string> failures;
    for (size_t k = 0; k < pieces.size(); ++k) {
        if (k == refIndex) continue;
        ++checked;
        const M4 e = multiply(multiply(gInverse, pose(k)), inverseRigid(pieces[k].truth));
        const double degrees = std::acos(std::max(-1.0, std::min(1.0, (e[0] + e[5] + e[10] - 1) / 2))) * 180 / 3.14159265358979323846;
        double mm = 0;
        for (int i = 0; i < 8; ++i) {
            const double corner[3] = {i & 1 ? pieces[k].hi[0] : pieces[k].lo[0], i & 2 ? pieces[k].hi[1] : pieces[k].lo[1],
                                      i & 4 ? pieces[k].hi[2] : pieces[k].lo[2]};
            double q[3], moved[3];
            transformPoint(pieces[k].truth, corner, q);
            transformPoint(e, q, moved);
            mm = std::max(mm, std::sqrt((moved[0] - q[0]) * (moved[0] - q[0]) + (moved[1] - q[1]) * (moved[1] - q[1]) +
                                        (moved[2] - q[2]) * (moved[2] - q[2])));
        }
        const bool ok = degrees <= limitDeg && mm <= limitMM;
        passed += ok;
        worstDeg = std::max(worstDeg, degrees);
        worstMM = std::max(worstMM, mm);
        if (!ok) {
            char line[256];
            std::snprintf(line, sizeof line, "  FAIL %s: %.4f deg, %.3f mm (state %d)", pieces[k].file.c_str(), degrees, mm,
                          int(states[k]));
            failures.push_back(line);
        }
    }
    std::printf("%s: %d/%d within %.2f deg / %.2f mm, worst %.4f deg / %.3f mm; %zu objects, %zu triangles; "
                "%u rounds, %u pairs used, %u dropped, median pair RMS %.4f; %.1f s\n",
                name.c_str(), passed, checked, limitDeg, limitMM, worstDeg, worstMM, pieces.size(), faces, result.rounds,
                result.pairs_used, result.pairs_dropped, result.median_rms, seconds);
    for (const auto &f : failures) std::printf("%s\n", f.c_str());
    return passed == checked ? 0 : 1;
}
