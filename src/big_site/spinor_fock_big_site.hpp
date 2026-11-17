/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version. See <https://www.gnu.org/licenses/>.
 *
 * Native storage follows csf_big_site.hpp; spinor matrix elements use
 * unantisymmetrized complex chemists' integrals and a colex pair basis.
 */

#pragma once

#include "../core/symmetry.hpp"
#include "big_site.hpp"
#include "spinor_fock_space.hpp"
#include "../core/csr_sparse_matrix.hpp"
#include "../core/integral.hpp"
#include <map>
#include <sstream>
#include <tuple>

namespace block2 {

template <typename FL> struct SpinorFockBigSite : BigSite<SGF, FL> {
    typedef typename GMatrix<FL>::FP FP;
    typedef OpElement<SGF, FL> Operator;
    typedef std::unordered_map<std::shared_ptr<OpExpr<SGF>>,
                               std::shared_ptr<SparseMatrix<SGF, FL>>> OpMap;

    SpinorFockBigSite(int n_orbs_total, int n_orbs_block, bool is_right,
                     const std::shared_ptr<FCIDUMP<FL>> &fcidump,
                     const std::vector<SGF::pg_t> &orb_sym,
                     int max_electrons = 2,
                     uint64_t max_operator_bytes = uint64_t(1) << 30)
        : BigSite<SGF, FL>(n_orbs_block), space_(n_orbs_block),
          fcidump_(fcidump), offset_(n_orbs_total - n_orbs_block),
          max_operator_bytes_(max_operator_bytes), storage_{{0, 0, 0, 0, 0, 0}} {
        if (!is_right || max_electrons != 2)
            throw std::invalid_argument(
                "SpinorFockBigSite supports a right 0/1/2-electron block only");
        if (n_orbs_total <= 0 || n_orbs_total > 4096 || offset_ < 0 ||
            !fcidump || fcidump->n_sites() != n_orbs_total || fcidump->uhf)
            throw std::invalid_argument(
                "SpinorFockBigSite integral/layout or SiteIndex capacity mismatch");
        if (orb_sym.size() != size_t(n_orbs_total) ||
            std::any_of(orb_sym.begin(), orb_sym.end(),
                        [](SGF::pg_t q) { return q != 0; }))
            throw std::invalid_argument("SpinorFockBigSite requires full C1 labels");
        if (max_operator_bytes == 0)
            throw std::invalid_argument("SpinorFockBigSite needs an operator budget");
        initialize_basis_and_op_infos();
    }

    std::vector<uint64_t> sector_dimensions() const {
        return {1, space_.n_spinors, space_.n_pairs()};
    }
    // Allocated matrix bytes: total, H, R/RD, P/PD, Q, normal operators.
    std::vector<uint64_t> operator_storage() const {
        prune_deallocated_operators();
        return std::vector<uint64_t>(storage_.begin(), storage_.end());
    }

    // Six live matrix counts followed by six numerical nonzero counts.
    std::vector<uint64_t> operator_statistics() const {
        prune_deallocated_operators();
        std::vector<uint64_t> statistics(12, 0);
        for (const auto &p : cache_) {
            const size_t f = family(std::static_pointer_cast<Operator>(p.first)->name);
            ++statistics[0], ++statistics[f];
            statistics[6] += std::get<2>(p.second);
            statistics[6 + f] += std::get<2>(p.second);
        }
        return statistics;
    }

    void get_site_ops(uint16_t m, OpMap &requested) const override {
        if (m != offset_)
            throw std::invalid_argument("SpinorFockBigSite requires a right-only layout");
        // Validate the whole batch before constructing or caching any matrix.
        for (const auto &p : requested) {
            auto op = std::dynamic_pointer_cast<Operator>(p.first);
            if (!op)
                throw std::invalid_argument("SpinorFockBigSite expects OpElement");
            validate_operator(*op);
        }
        prune_deallocated_operators();
        for (auto &p : requested) {
            const auto op = std::static_pointer_cast<Operator>(p.first);
            auto old = cache_.find(p.first);
            if (old != cache_.end()) {
                p.second = std::get<0>(old->second);
                continue;
            }
            uint64_t bytes = 0, nnz = 0;
            p.second = build_operator(*op, bytes, nnz);
            cache_[p.first] = std::make_tuple(p.second, bytes, nnz);
            storage_[0] += bytes;
            storage_[family(op->name)] += bytes;
        }
    }

  private:
    SpinorFockSpace space_;
    std::shared_ptr<FCIDUMP<FL>> fcidump_;
    const int offset_;
    const uint64_t max_operator_bytes_;
    mutable std::array<uint64_t, 6> storage_;
    mutable std::unordered_map<
        std::shared_ptr<OpExpr<SGF>>,
        std::tuple<std::shared_ptr<SparseMatrix<SGF, FL>>, uint64_t, uint64_t>> cache_;

    void prune_deallocated_operators() const {
        for (auto p = cache_.begin(); p != cache_.end();) {
            auto csr = std::static_pointer_cast<CSRSparseMatrix<SGF, FL>>(
                std::get<0>(p->second));
            if (csr->csr_data.size() != size_t(csr->info->n)) {
                const size_t f = family(std::static_pointer_cast<Operator>(p->first)->name);
                storage_[0] -= std::get<1>(p->second);
                storage_[f] -= std::get<1>(p->second);
                p = cache_.erase(p);
            } else
                ++p;
        }
    }

    void initialize_basis_and_op_infos() {
        this->basis = std::make_shared<StateInfo<SGF>>();
        this->basis->allocate(space_.n_pairs() == 0 ? 2 : 3);
        for (int n = 0; n < this->basis->n; ++n) {
            this->basis->quanta[n] = SGF(n, 0);
            this->basis->n_states[n] = ubond_t(space_.sector_dimension(n));
        }
        this->basis->n_states_total = total_bond_t(space_.dimension());
        auto alloc = std::make_shared<VectorAllocator<uint32_t>>();
        std::map<SGF, std::shared_ptr<SparseMatrixInfo<SGF>>> infos;
        for (int dn = -2; dn <= 2; ++dn) {
            auto info = std::make_shared<SparseMatrixInfo<SGF>>(alloc);
            SGF q(dn, 0);
            info->initialize(*this->basis, *this->basis, q, q.is_fermion());
            infos[q] = info;
        }
        this->op_infos.assign(infos.begin(), infos.end());
    }

    static size_t family(OpNames name) {
        switch (name) {
        case OpNames::H: return 1;
        case OpNames::R: case OpNames::RD: return 2;
        case OpNames::P: case OpNames::PD: return 3;
        case OpNames::Q: return 4;
        default: return 5;
        }
    }
    void validate_operator(const Operator &op) const {
        if (!std::isfinite(std::abs(op.factor)))
            throw std::invalid_argument("SpinorFockBigSite nonfinite expression factor");
        int size = 0, dn = 0;
        bool local = true;
        switch (op.name) {
        case OpNames::I: case OpNames::H: break;
        case OpNames::C: size = 1; dn = 1; break;
        case OpNames::D: size = 1; dn = -1; break;
        case OpNames::R: size = 1; dn = -1; local = false; break;
        case OpNames::RD: size = 1; dn = 1; local = false; break;
        case OpNames::A: size = 2; dn = 2; break;
        case OpNames::AD: size = 2; dn = -2; break;
        case OpNames::P: size = 2; dn = -2; local = false; break;
        case OpNames::PD: size = 2; dn = 2; local = false; break;
        case OpNames::Q: size = 2; local = false; break;
        case OpNames::B: case OpNames::BD: size = 2; break;
        case OpNames::N: size = 1; break;
        case OpNames::NN: size = 2; break;
        default: {
            std::ostringstream msg;
            msg << "SpinorFockBigSite unsupported operator " << op.name << ' '
                << op.site_index << " delta=" << op.q_label;
            throw std::invalid_argument(msg.str());
        }
        }
        if (op.site_index.size() != size || op.site_index.spin_size() != 0 ||
            op.q_label != SGF(dn, 0))
            throw std::invalid_argument(
                "SpinorFockBigSite operator indices/quantum label mismatch");
        for (int i = 0; i < size; ++i)
            if (op.site_index[i] >= fcidump_->n_sites() ||
                (local && op.site_index[i] < offset_))
                throw std::out_of_range("SpinorFockBigSite operator orbital");
    }

    FL h(uint32_t a, uint32_t b) const {
        return fcidump_->t(uint16_t(offset_ + a), uint16_t(offset_ + b));
    }
    FL h2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) const {
        const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
        const uint16_t cc = uint16_t(offset_ + c), dd = uint16_t(offset_ + d);
        FL value = fcidump_->v(aa, cc, bb, dd) - fcidump_->v(aa, dd, bb, cc);
        if (b == d) value += h(a, c);
        if (b == c) value -= h(a, d);
        if (a == d) value -= h(b, c);
        if (a == c) value += h(b, d);
        return value;
    }
    FL r_element(uint16_t i, uint32_t x, uint32_t a, uint32_t b) const {
        const uint16_t xx = uint16_t(offset_ + x);
        const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
        FL value = fcidump_->v(i, aa, xx, bb) - fcidump_->v(i, bb, xx, aa);
        if (x == b) value += FP(0.5) * fcidump_->t(i, aa);
        if (x == a) value -= FP(0.5) * fcidump_->t(i, bb);
        return value;
    }
    FL p_element(uint16_t i, uint16_t j, uint32_t a, uint32_t b) const {
        const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
        return fcidump_->v(i, aa, j, bb) - fcidump_->v(i, bb, j, aa);
    }

    template <typename Q, typename Emit>
    void one_body_row(int n, uint64_t row, const Q &q, const Emit &emit) const {
        if (n == 1) {
            for (uint32_t c = 0; c < space_.n_spinors; ++c)
                emit(c, q(uint32_t(row), c));
        } else if (n == 2) {
            const auto ab = space_.pair(row);
            const uint32_t a = ab[0], b = ab[1];
            emit(row, FL(q(a, a) + q(b, b)));
            for (uint32_t x = 0; x < space_.n_spinors; ++x) {
                if (x == a || x == b) continue;
                emit(SpinorFockSpace::pair_index(std::min(x, b), std::max(x, b)),
                     x < b ? FL(q(a, x)) : -FL(q(a, x)));
                emit(SpinorFockSpace::pair_index(std::min(a, x), std::max(a, x)),
                     a < x ? FL(q(b, x)) : -FL(q(b, x)));
            }
        }
    }

    template <typename Emit>
    void row_elements(const Operator &op, int bra_n, int ket_n, uint64_t row,
                      const Emit &emit) const {
        const uint16_t i = op.site_index.size() ? op.site_index[0] : 0;
        const uint16_t j = op.site_index.size() > 1 ? op.site_index[1] : 0;
        if (op.name == OpNames::I) {
            emit(row, FL(1));
        } else if (op.name == OpNames::H) {
            if (bra_n == 1)
                for (uint32_t c = 0; c < space_.n_spinors; ++c)
                    emit(c, h(uint32_t(row), c));
            else if (bra_n == 2) {
                const auto ab = space_.pair(row);
                for (uint32_t d = 1; d < space_.n_spinors; ++d)
                    for (uint32_t c = 0; c < d; ++c)
                        emit(SpinorFockSpace::pair_index(c, d),
                             h2(ab[0], ab[1], c, d));
            }
        } else if (op.name == OpNames::R) {
            if (bra_n == 0)
                for (uint32_t a = 0; a < space_.n_spinors; ++a)
                    emit(a, FP(0.5) * fcidump_->t(i, uint16_t(offset_ + a)));
            else
                for (uint32_t b = 1; b < space_.n_spinors; ++b)
                    for (uint32_t a = 0; a < b; ++a)
                        emit(SpinorFockSpace::pair_index(a, b),
                             r_element(i, uint32_t(row), a, b));
        } else if (op.name == OpNames::RD) {
            if (bra_n == 1)
                emit(0, FP(0.5) * fcidump_->t(uint16_t(offset_ + row), i));
            else {
                const auto ab = space_.pair(row);
                for (uint32_t x = 0; x < space_.n_spinors; ++x)
                    emit(x, xconj<FL>(r_element(i, x, ab[0], ab[1])));
            }
        } else if (op.name == OpNames::P) {
            for (uint32_t b = 1; b < space_.n_spinors; ++b)
                for (uint32_t a = 0; a < b; ++a)
                    emit(SpinorFockSpace::pair_index(a, b), p_element(i, j, a, b));
        } else if (op.name == OpNames::PD) {
            const auto ab = space_.pair(row);
            emit(0, xconj<FL>(p_element(i, j, ab[0], ab[1])));
        } else if (op.name == OpNames::Q) {
            one_body_row(bra_n, row, [&](uint32_t a, uint32_t b) {
                const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
                return fcidump_->v(i, j, aa, bb) - fcidump_->v(i, bb, aa, j);
            }, emit);
        } else {
            uint32_t sites[4];
            bool creation[4];
            int length = 0;
            const uint32_t a = uint32_t(i - offset_), b = uint32_t(j - offset_);
            // Apply the adjoint word to the bra to obtain its unique ket.
            switch (op.name) {
            case OpNames::C: sites[0] = a; creation[0] = false; length = 1; break;
            case OpNames::D: sites[0] = a; creation[0] = true; length = 1; break;
            case OpNames::A:
                sites[0] = b; sites[1] = a;
                creation[0] = creation[1] = false; length = 2; break;
            case OpNames::AD:
                sites[0] = a; sites[1] = b;
                creation[0] = creation[1] = true; length = 2; break;
            case OpNames::B: case OpNames::N:
                sites[0] = op.name == OpNames::N ? a : b; sites[1] = a;
                creation[0] = true; creation[1] = false; length = 2; break;
            case OpNames::BD:
                sites[0] = b; sites[1] = a;
                creation[0] = false; creation[1] = true; length = 2; break;
            case OpNames::NN:
                sites[0] = b; sites[1] = b; sites[2] = a; sites[3] = a;
                creation[0] = creation[2] = true;
                creation[1] = creation[3] = false; length = 4; break;
            default: throw std::logic_error("Unvalidated spinor operator");
            }
            int new_n = -1;
            uint64_t col = 0;
            const int sign = space_.apply_word(bra_n, row, sites, creation,
                                                length, new_n, col);
            if (sign && new_n == ket_n)
                emit(col, FL(sign));
        }
    }

    std::shared_ptr<SparseMatrix<SGF, FL>>
    build_operator(const Operator &op, uint64_t &bytes, uint64_t &nonzeros) const {
        auto mat = std::make_shared<CSRSparseMatrix<SGF, FL>>();
        mat->initialize(this->find_site_op_info(op.q_label));
        for (int b = 0; b < mat->info->n; ++b) {
            auto &block = *mat->csr_data[b];
            const uint64_t extent = uint64_t(block.m) * block.n;
            if (extent > uint64_t(std::numeric_limits<MKL_INT>::max()))
                throw std::overflow_error(
                    "SpinorFockBigSite matrix extent exceeds MKL_INT capacity");
            if (uint64_t(block.m + 1) * sizeof(MKL_INT) >
                max_operator_bytes_ - storage_[0] - bytes)
                throw std::runtime_error("SpinorFockBigSite operator budget exceeded");
            const SGF ket = mat->info->quanta[b].get_ket();
            const SGF bra = mat->info->quanta[b].get_bra(op.q_label);
            std::vector<MKL_INT> counts(block.m, 0);
            uint64_t nnz = 0;
            for (MKL_INT row = 0; row < block.m; ++row)
                row_elements(op, bra.n(), ket.n(), uint64_t(row),
                    [&](uint64_t col, FL value) {
                        if (!std::isfinite(std::abs(value)))
                            throw std::runtime_error(
                                "SpinorFockBigSite nonfinite matrix element");
                        if (std::abs(value) > TINY) ++counts[row];
                    });
            for (auto count : counts) nnz += uint64_t(count);
            nonzeros += nnz;
            const uint64_t dense_bytes = extent * sizeof(FL);
            const uint64_t sparse_bytes = nnz * (sizeof(FL) + sizeof(MKL_INT)) +
                                          uint64_t(block.m + 1) * sizeof(MKL_INT);
            block.nnz = static_cast<MKL_INT>(dense_bytes <= sparse_bytes ? extent : nnz);
            const uint64_t needed = uint64_t(block.memory_size()) * sizeof(FL);
            if (needed > max_operator_bytes_ - storage_[0] - bytes)
                throw std::runtime_error("SpinorFockBigSite operator budget exceeded");
            bytes += needed;
            block.allocate();
            if (block.nnz == extent)
                std::fill(block.data, block.data + extent, FL(0));
            else {
                block.rows[0] = 0;
                for (MKL_INT row = 0; row < block.m; ++row)
                    block.rows[row + 1] = block.rows[row] + counts[row];
            }
            std::vector<std::pair<MKL_INT, FL>> entries;
            for (MKL_INT row = 0; row < block.m; ++row) {
                entries.clear();
                row_elements(op, bra.n(), ket.n(), uint64_t(row),
                    [&](uint64_t col, FL value) {
                        if (std::abs(value) > TINY)
                            entries.emplace_back(static_cast<MKL_INT>(col), value);
                    });
                if (block.nnz == extent) {
                    for (const auto &entry : entries)
                        block.data[uint64_t(row) * block.n + entry.first] = entry.second;
                } else {
                    std::sort(entries.begin(), entries.end(),
                        [](const std::pair<MKL_INT, FL> &a,
                           const std::pair<MKL_INT, FL> &b) { return a.first < b.first; });
                    MKL_INT pos = block.rows[row];
                    for (const auto &entry : entries) {
                        block.cols[pos] = entry.first;
                        block.data[pos++] = entry.second;
                    }
                }
            }
        }
        return mat;
    }
};

} // namespace block2
