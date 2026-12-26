// Copyright (c) 2026 whosails
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Shared by all parts of the library.
#pragma once

#include <cmath>

namespace scanalign {

constexpr double kPi = 3.14159265358979323846; // M_PI is not standard C++

/// Is this a valid point? Scanners often mark missing measurements with NaN or infinite coordinates. Such points are
/// left out everywhere: a single one would spoil every sum it enters and leave sorting undefined.
template <class Scalar> bool isFinite(const Scalar p[3]) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

} // namespace scanalign
