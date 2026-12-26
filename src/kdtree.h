// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// 3D k-d tree: nearest-neighbor and k-nearest-neighbor queries. ScanAlign's own implementation, using only the C++
// standard library.
//
// Build: each node is split at the median along the longest axis of its bounding box, until a node holds no more than
// leafSize points. After building, the points are stored a second time in leaf order, so each leaf's points are
// contiguous in memory and can be scanned without jumping around.
// Query: descend first into the side containing the query point; while backtracking, prune using "the minimum squared
// distance from the query point to the other side". This lower bound is accumulated per dimension (dists[3]), so it
// gets tighter further down the tree.
// Once built, the tree is read-only and can be queried from multiple threads concurrently.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace scanalign {

template <class Scalar> class KDTree3 {
public:
    /// get(i, d): coordinate d of point i (d = 0, 1, 2). Called only while building.
    /// With threads > 1, the top levels of the tree are built on multiple threads.
    template <class Get> KDTree3(size_t count, Get get, unsigned leafSize, unsigned threads = 1) {
        leaf_ = std::max(1u, leafSize);
        if (count == 0) return;
        std::vector<Scalar> source(count * 3);
        for (size_t i = 0; i < count; ++i)
            for (size_t d = 0; d < 3; ++d) source[i * 3 + d] = static_cast<Scalar>(get(i, d));
        ids_.resize(count);
        for (size_t i = 0; i < count; ++i) ids_[i] = static_cast<uint32_t>(i);
        // With median splits, a node that gets split has at least leaf_ + 1 points, so every leaf has at least
        // leaf_ / 2 points.
        nodes_.resize(4 * (count / leaf_ + 1) + 16);
        nodeCount_.store(1);
        int depth = 0;
        while ((1u << depth) < threads) ++depth;
        for (int d = 0; d < 3; ++d) {
            lo_[d] = std::numeric_limits<Scalar>::max();
            hi_[d] = std::numeric_limits<Scalar>::lowest();
        }
        for (size_t i = 0; i < count; ++i)
            for (int d = 0; d < 3; ++d) {
                lo_[d] = std::min(lo_[d], source[i * 3 + d]);
                hi_[d] = std::max(hi_[d], source[i * 3 + d]);
            }
        build(source.data(), 0, 0, static_cast<uint32_t>(count), lo_, hi_, depth);
        nodes_.resize(nodeCount_.load());
        points_.resize(count * 3);
        for (size_t i = 0; i < count; ++i)
            for (size_t d = 0; d < 3; ++d) points_[i * 3 + d] = source[size_t(ids_[i]) * 3 + d];
    }

    size_t size() const { return ids_.size(); }

    /// Finds the k points nearest to query and writes them, nearest first, to indices (original indices) and
    /// squareDistances. Returns the number found (less than k if there are fewer than k points).
    size_t knnSearch(const Scalar *query, size_t k, uint32_t *indices, Scalar *squareDistances) const {
        if (ids_.empty() || k == 0) return 0;
        Result r{indices, squareDistances, k, 0};
        Scalar dists[3];
        Scalar lower = 0;
        for (int d = 0; d < 3; ++d) {
            const Scalar e = query[d] < lo_[d] ? lo_[d] - query[d] : (query[d] > hi_[d] ? query[d] - hi_[d] : Scalar(0));
            dists[d] = e * e;
            lower += dists[d];
        }
        search(0, query, lower, dists, r);
        return r.found;
    }

    /// The nearest point closer than a given distance: returns false if there is none. Much cheaper than knnSearch for
    /// query points far away from all points.
    bool nearestWithin(const Scalar *query, Scalar squareLimit, uint32_t &index, Scalar &squareDistance) const {
        if (ids_.empty()) return false;
        uint32_t nearest = 0;
        Scalar best = squareLimit;
        Result r{&nearest, &best, 1, 1};
        Scalar dists[3];
        Scalar lower = 0;
        for (int d = 0; d < 3; ++d) {
            const Scalar e = query[d] < lo_[d] ? lo_[d] - query[d] : (query[d] > hi_[d] ? query[d] - hi_[d] : Scalar(0));
            dists[d] = e * e;
            lower += dists[d];
        }
        if (lower < squareLimit) search(0, query, lower, dists, r);
        if (!(best < squareLimit)) return false;
        index = nearest;
        squareDistance = best;
        return true;
    }

private:
    struct Node {
        // Internal node: left / right are child node indices, dim is the split dimension,
        // low is the maximum of the left points along that dimension, high is the minimum of the right points.
        // Leaf: dim = -1, left / right are the start and end positions of its points (half-open).
        uint32_t left = 0, right = 0;
        int32_t dim = -1;
        Scalar low = 0, high = 0;
    };

    struct Result {
        uint32_t *indices;
        Scalar *distances;
        size_t capacity, found;
        Scalar worst() const { return found < capacity ? std::numeric_limits<Scalar>::max() : distances[capacity - 1]; }
        void add(uint32_t index, Scalar distance) {
            size_t i = found < capacity ? found++ : capacity - 1;
            while (i > 0 && distances[i - 1] > distance) {
                distances[i] = distances[i - 1];
                indices[i] = indices[i - 1];
                --i;
            }
            distances[i] = distance;
            indices[i] = index;
        }
    };

    void build(const Scalar *source, uint32_t node, uint32_t begin, uint32_t end, const Scalar *lo, const Scalar *hi, int parallelDepth) {
        Node &n = nodes_[node];
        if (end - begin <= leaf_) {
            n.dim = -1;
            n.left = begin;
            n.right = end;
            return;
        }
        int dim = 0;
        for (int d = 1; d < 3; ++d)
            if (hi[d] - lo[d] > hi[dim] - lo[dim]) dim = d;
        const uint32_t mid = begin + (end - begin) / 2;
        std::nth_element(ids_.begin() + begin, ids_.begin() + mid, ids_.begin() + end, [&](uint32_t a, uint32_t b) {
            return source[size_t(a) * 3 + dim] < source[size_t(b) * 3 + dim];
        });
        Scalar leftLo[3], leftHi[3], rightLo[3], rightHi[3];
        bounds(source, begin, mid, leftLo, leftHi);
        bounds(source, mid, end, rightLo, rightHi);
        const uint32_t first = nodeCount_.fetch_add(2);
        n.dim = dim;
        n.left = first;
        n.right = first + 1;
        n.low = leftHi[dim];
        n.high = rightLo[dim];
        if (parallelDepth > 0 && end - begin > 20000) {
            std::thread other([&] { build(source, first, begin, mid, leftLo, leftHi, parallelDepth - 1); });
            build(source, first + 1, mid, end, rightLo, rightHi, parallelDepth - 1);
            other.join();
        } else {
            build(source, first, begin, mid, leftLo, leftHi, 0);
            build(source, first + 1, mid, end, rightLo, rightHi, 0);
        }
    }

    void bounds(const Scalar *source, uint32_t begin, uint32_t end, Scalar *lo, Scalar *hi) const {
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::numeric_limits<Scalar>::max();
            hi[d] = std::numeric_limits<Scalar>::lowest();
        }
        for (uint32_t i = begin; i < end; ++i) {
            const Scalar *p = source + size_t(ids_[i]) * 3;
            for (int d = 0; d < 3; ++d) {
                if (p[d] < lo[d]) lo[d] = p[d];
                if (p[d] > hi[d]) hi[d] = p[d];
            }
        }
    }

    void search(uint32_t node, const Scalar *q, Scalar lower, Scalar *dists, Result &r) const {
        const Node &n = nodes_[node];
        if (n.dim < 0) {
            Scalar worst = r.worst();
            for (uint32_t i = n.left; i < n.right; ++i) {
                const Scalar *p = points_.data() + size_t(i) * 3;
                const Scalar dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
                const Scalar d = dx * dx + dy * dy + dz * dz;
                if (d < worst) {
                    r.add(ids_[i], d);
                    worst = r.worst();
                }
            }
            return;
        }
        const Scalar value = q[n.dim];
        const Scalar toLow = value - n.low, toHigh = value - n.high;
        uint32_t nearChild, farChild;
        Scalar cut;
        if (toLow + toHigh < 0) {
            nearChild = n.left;
            farChild = n.right;
            cut = toHigh * toHigh;
        } else {
            nearChild = n.right;
            farChild = n.left;
            cut = toLow * toLow;
        }
        search(nearChild, q, lower, dists, r);
        const Scalar saved = dists[n.dim];
        const Scalar farLower = lower + cut - saved;
        if (farLower < r.worst()) {
            dists[n.dim] = cut;
            search(farChild, q, farLower, dists, r);
            dists[n.dim] = saved;
        }
    }

    unsigned leaf_ = 16;
    std::vector<Node> nodes_;
    std::atomic<uint32_t> nodeCount_{0};
    std::vector<uint32_t> ids_;
    std::vector<Scalar> points_;
    Scalar lo_[3] = {0, 0, 0}, hi_[3] = {0, 0, 0};
};

} // namespace scanalign
