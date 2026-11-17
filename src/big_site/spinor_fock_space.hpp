/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version. See <https://www.gnu.org/licenses/>.
 */

#pragma once

#include "../core/state_info.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace block2 {

// Internal 0/1/2-electron basis; |ab> = C_a C_b |0>, a < b.
struct SpinorFockSpace {
    const uint32_t n_spinors;

    explicit SpinorFockSpace(uint32_t n_spinors) : n_spinors(n_spinors) {
        if (n_spinors == 0 || n_spinors > 4096)
            throw std::invalid_argument(
                "SpinorFockSpace requires 1..4096 spinors (SiteIndex capacity)");
        if (n_pairs() > std::numeric_limits<ubond_t>::max() ||
            n_spinors > std::numeric_limits<ubond_t>::max())
            throw std::overflow_error(
                "SpinorFockSpace sector exceeds ubond_t; use LARGE_BOND");
        if (dimension() > uint64_t(std::numeric_limits<total_bond_t>::max()))
            throw std::overflow_error("SpinorFockSpace total basis overflow");
    }

    uint64_t n_pairs() const {
        return uint64_t(n_spinors) * (n_spinors - 1) / 2;
    }
    uint64_t dimension() const { return 1 + n_spinors + n_pairs(); }
    uint64_t sector_dimension(int n) const {
        if (n < 0 || n > 2)
            throw std::invalid_argument("SpinorFockSpace sector must be 0/1/2");
        return n == 0 ? 1 : n == 1 ? n_spinors : n_pairs();
    }
    static uint64_t pair_index(uint32_t a, uint32_t b) {
        if (a >= b)
            throw std::invalid_argument("SpinorFockSpace expects a < b");
        return uint64_t(b) * (b - 1) / 2 + a;
    }
    std::array<uint32_t, 2> pair(uint64_t index) const {
        if (index >= n_pairs())
            throw std::out_of_range("SpinorFockSpace pair index");
        uint32_t b = uint32_t((1 + std::sqrt(1.0 + 8.0 * index)) / 2);
        while (uint64_t(b) * (b - 1) / 2 > index)
            --b;
        while (uint64_t(b + 1) * b / 2 <= index)
            ++b;
        return {{uint32_t(index - uint64_t(b) * (b - 1) / 2), b}};
    }

    // Apply a complete primitive word before projecting its final state.
    int apply_word(int n, uint64_t index, const uint32_t *sites,
                   const bool *creation, int length, int &new_n,
                   uint64_t &new_index) const {
        if (length < 0 || length > 4 || index >= sector_dimension(n))
            throw std::invalid_argument("Invalid SpinorFockSpace word/state");
        for (int k = 0; k < length; ++k)
            if (sites[k] >= n_spinors)
                throw std::out_of_range("SpinorFockSpace word site");
        std::array<uint32_t, 6> occupied;
        if (n == 1)
            occupied[0] = uint32_t(index);
        else if (n == 2) {
            const auto ab = pair(index);
            occupied[0] = ab[0], occupied[1] = ab[1];
        }
        int sign = 1;
        for (int k = length - 1; k >= 0; --k) {
            int pos = int(std::lower_bound(occupied.begin(), occupied.begin() + n,
                                           sites[k]) - occupied.begin());
            const bool present = pos < n && occupied[pos] == sites[k];
            if (present == creation[k])
                return 0;
            if (pos & 1)
                sign = -sign;
            if (creation[k]) {
                std::move_backward(occupied.begin() + pos, occupied.begin() + n,
                                   occupied.begin() + n + 1);
                occupied[pos] = sites[k];
                ++n;
            } else {
                std::move(occupied.begin() + pos + 1, occupied.begin() + n,
                          occupied.begin() + pos);
                --n;
            }
        }
        if (n > 2)
            return 0;
        new_n = n;
        new_index = n == 0 ? 0 : n == 1 ? occupied[0]
                      : pair_index(occupied[0], occupied[1]);
        return sign;
    }
};

} // namespace block2
