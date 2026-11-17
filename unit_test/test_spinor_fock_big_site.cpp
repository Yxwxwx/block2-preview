/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include <gtest/gtest.h>

#if defined(_USE_BIG_SITE) && defined(_USE_SG) && defined(_USE_COMPLEX)

#include "big_site/spinor_fock_big_site.hpp"
#include "core/csr_matrix_functions.hpp"
#include <random>

using namespace block2;

namespace {

typedef std::complex<double> Complex;
typedef SpinorFockBigSite<Complex> SpinorSite;

int population(uint64_t bits) {
    int n = 0;
    for (; bits; bits &= bits - 1) ++n;
    return n;
}

// Independent full-Fock words, including intermediate states with >2 electrons.
int apply_word(uint64_t ket, const std::vector<std::pair<bool, int>> &word,
               uint64_t &bra) {
    int sign = 1;
    for (auto op = word.rbegin(); op != word.rend(); ++op) {
        uint64_t bit = uint64_t(1) << op->second;
        if (bool(ket & bit) == op->first) return 0;
        if (population(ket & (bit - 1)) & 1) sign = -sign;
        ket ^= bit;
    }
    bra = ket;
    return sign;
}

std::vector<uint64_t> sd_basis(int v) {
    std::vector<uint64_t> basis;
    for (int n = 0; n <= 2; ++n)
        for (uint64_t bits = 0; bits < (uint64_t(1) << v); ++bits)
            if (population(bits) == n) basis.push_back(bits);
    return basis;
}

std::shared_ptr<FCIDUMP<Complex>> make_integrals(int k, unsigned seed = 17) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<double> sample(-0.5, 0.5);
    std::vector<Complex> h(k * k), factors(3 * k * k), g(k * k * k * k, 0);
    for (int p = 0; p < k; ++p)
        for (int q = 0; q <= p; ++q) {
            h[p * k + q] = Complex(sample(random), p == q ? 0 : sample(random));
            h[q * k + p] = std::conj(h[p * k + q]);
            for (int l = 0; l < 3; ++l) {
                size_t base = l * k * k;
                factors[base + p * k + q] =
                    Complex(sample(random), p == q ? 0 : sample(random));
                factors[base + q * k + p] = std::conj(factors[base + p * k + q]);
            }
        }
    for (int p = 0; p < k; ++p)
        for (int q = 0; q < k; ++q)
            for (int r = 0; r < k; ++r)
                for (int s = 0; s < k; ++s)
                    for (int l = 0; l < 3; ++l)
                        g[((p * k + q) * k + r) * k + s] +=
                            factors[l * k * k + p * k + q] *
                            factors[l * k * k + r * k + s];
    auto ints = std::make_shared<FCIDUMP<Complex>>();
    ints->initialize_su2(k, 2, 0, 1, 3.75, h.data(), h.size(), g.data(), g.size());
    ints->set_orb_sym(std::vector<uint8_t>(k, 0));
    return ints;
}

std::vector<Complex> oracle(const FCIDUMP<Complex> &ints, int v, OpNames name,
                            const std::vector<uint16_t> &indices) {
    const int offset = ints.n_sites() - v;
    const auto basis = sd_basis(v);
    const size_t dim = basis.size();
    std::vector<Complex> result(dim * dim, 0);
    const int i = indices.empty() ? 0 : indices[0];
    const int j = indices.size() < 2 ? 0 : indices[1];
    for (size_t col = 0; col < dim; ++col) {
        auto add = [&](Complex factor, const std::vector<std::pair<bool, int>> &word) {
            uint64_t bra = 0;
            int sign = apply_word(basis[col], word, bra);
            if (!sign) return;
            auto pos = std::find(basis.begin(), basis.end(), bra);
            if (pos != basis.end())
                result[size_t(pos - basis.begin()) * dim + col] += double(sign) * factor;
        };
        switch (name) {
        case OpNames::I: add(1, {}); break;
        case OpNames::C: add(1, {{true, i - offset}}); break;
        case OpNames::D: add(1, {{false, i - offset}}); break;
        case OpNames::A: add(1, {{true, i - offset}, {true, j - offset}}); break;
        case OpNames::AD: add(1, {{false, j - offset}, {false, i - offset}}); break;
        case OpNames::B: add(1, {{true, i - offset}, {false, j - offset}}); break;
        case OpNames::BD: add(1, {{false, i - offset}, {true, j - offset}}); break;
        case OpNames::N: add(1, {{true, i - offset}, {false, i - offset}}); break;
        case OpNames::NN:
            add(1, {{true, i - offset}, {false, i - offset},
                    {true, j - offset}, {false, j - offset}}); break;
        case OpNames::H:
            for (int a = 0; a < v; ++a)
                for (int b = 0; b < v; ++b) {
                    add(ints.t(offset + a, offset + b), {{true, a}, {false, b}});
                    for (int c = 0; c < v; ++c)
                        for (int d = 0; d < v; ++d)
                            add(0.5 * ints.v(offset + a, offset + b, offset + c, offset + d),
                                {{true, a}, {true, c}, {false, d}, {false, b}});
                }
            break;
        case OpNames::R: case OpNames::RD:
            for (int a = 0; a < v; ++a) {
                if (name == OpNames::R)
                    add(0.5 * ints.t(i, offset + a), {{false, a}});
                else
                    add(0.5 * ints.t(offset + a, i), {{true, a}});
                for (int b = 0; b < v; ++b)
                    for (int c = 0; c < v; ++c)
                        if (name == OpNames::R)
                            add(ints.v(i, offset + a, offset + b, offset + c),
                                {{true, b}, {false, c}, {false, a}});
                        else
                            add(ints.v(offset + a, i, offset + b, offset + c),
                                {{true, a}, {true, b}, {false, c}});
            }
            break;
        case OpNames::P: case OpNames::PD: case OpNames::Q:
            for (int a = 0; a < v; ++a)
                for (int b = 0; b < v; ++b)
                    if (name == OpNames::P)
                        add(ints.v(i, offset + a, j, offset + b), {{false, b}, {false, a}});
                    else if (name == OpNames::PD)
                        add(ints.v(offset + a, i, offset + b, j), {{true, a}, {true, b}});
                    else
                        add(ints.v(i, j, offset + a, offset + b) -
                            ints.v(i, offset + b, offset + a, j), {{true, a}, {false, b}});
            break;
        default: throw std::logic_error("unsupported test oracle");
        }
    }
    return result;
}

std::vector<Complex> dense(const SpinorSite &site,
                          const std::shared_ptr<SparseMatrix<SGF, Complex>> &mat) {
    auto dims = site.sector_dimensions();
    size_t dim = dims[0] + dims[1] + dims[2];
    std::vector<Complex> result(dim * dim, 0);
    auto csr = std::dynamic_pointer_cast<CSRSparseMatrix<SGF, Complex>>(mat);
    if (!csr) throw std::logic_error("Expected a native CSR matrix");
    for (int b = 0; b < mat->info->n; ++b) {
        int ket_n = mat->info->quanta[b].get_ket().n();
        int bra_n = mat->info->quanta[b].get_bra(mat->info->delta_quantum).n();
        size_t row_base = bra_n == 0 ? 0 : bra_n == 1 ? 1 : 1 + dims[1];
        size_t col_base = ket_n == 0 ? 0 : ket_n == 1 ? 1 : 1 + dims[1];
        const auto &block = *csr->csr_data[b];
        for (MKL_INT row = 0; row < block.m; ++row)
            if (block.nnz == block.size()) {
                for (MKL_INT col = 0; col < block.n; ++col)
                    result[(row_base + row) * dim + col_base + col] =
                        mat->factor * block.data[size_t(row) * block.n + col];
            } else {
                for (MKL_INT p = block.rows[row]; p < block.rows[row + 1]; ++p) {
                    EXPECT_GE(block.cols[p], 0);
                    EXPECT_LT(block.cols[p], block.n);
                    if (p > block.rows[row]) EXPECT_LT(block.cols[p - 1], block.cols[p]);
                    result[(row_base + row) * dim + col_base + block.cols[p]] =
                        mat->factor * block.data[p];
                }
            }
    }
    return result;
}

int delta(OpNames name) {
    if (name == OpNames::C || name == OpNames::RD) return 1;
    if (name == OpNames::D || name == OpNames::R) return -1;
    if (name == OpNames::A || name == OpNames::PD) return 2;
    if (name == OpNames::AD || name == OpNames::P) return -2;
    return 0;
}

} // namespace

TEST(SpinorFockSpace, ColexCapacityAndMoreThan64Spinors) {
    SpinorFockSpace space(130);
    EXPECT_EQ(space.dimension(), 1U + 130U + 130U * 129U / 2U);
    uint64_t index = 0;
    for (uint32_t b = 1; b < space.n_spinors; ++b)
        for (uint32_t a = 0; a < b; ++a, ++index) {
            EXPECT_EQ(SpinorFockSpace::pair_index(a, b), index);
            EXPECT_EQ(space.pair(index), (std::array<uint32_t, 2>{{a, b}}));
        }
    uint32_t sites[] = {129, 129};
    bool creation[] = {true, false};
    int n = -1;
    uint64_t out = 0, input = SpinorFockSpace::pair_index(65, 129);
    EXPECT_EQ(space.apply_word(2, input, sites, creation, 2, n, out), 1);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(out, input);
    EXPECT_THROW(SpinorFockSpace(0), std::invalid_argument);
    EXPECT_THROW(SpinorFockSpace(4097), std::invalid_argument);
    if (sizeof(ubond_t) == 2)
        EXPECT_THROW(SpinorFockSpace(363), std::overflow_error);
    else
        EXPECT_EQ(SpinorFockSpace(363).n_pairs(), 65703U);
    std::cout << "ubond_t bits=" << sizeof(ubond_t) * 8
              << "; MKL_INT bits=" << sizeof(MKL_INT) * 8 << std::endl;
}

TEST(SpinorFockSpace, ProjectCompoundWordOnlyAtItsFinalState) {
    SpinorFockSpace space(3);
    uint32_t sites[] = {2, 2};
    bool word[] = {false, true};
    int n = -1;
    uint64_t index = 0;
    // D2 C2 |01> visits the excluded three-electron sector and returns |01>.
    EXPECT_EQ(space.apply_word(2, 0, sites, word, 2, n, index), 1);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(index, 0U);
    EXPECT_EQ(space.apply_word(2, 0, sites + 1, word + 1, 1, n, index), 0);
}

TEST(SpinorFockSpace, FullTwoSpinorFockSpaceSatisfiesCAR) {
    SpinorFockSpace space(2);
    const int electrons[] = {0, 1, 1, 2};
    const uint64_t indices[] = {0, 0, 1, 0};
    double matrices[2][2][4][4] = {};
    for (uint32_t i = 0; i < 2; ++i)
        for (int kind = 0; kind < 2; ++kind)
            for (int col = 0; col < 4; ++col) {
                bool creation = kind == 1;
                int n = -1;
                uint64_t out = 0;
                int sign = space.apply_word(electrons[col], indices[col],
                                             &i, &creation, 1, n, out);
                if (sign) {
                    int row = n == 0 ? 0 : n == 1 ? 1 + int(out) : 3;
                    matrices[i][kind][row][col] = sign;
                }
            }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int row = 0; row < 4; ++row)
                for (int col = 0; col < 4; ++col) {
                    double value = 0;
                    for (int k = 0; k < 4; ++k)
                        value += matrices[i][0][row][k] * matrices[j][1][k][col] +
                                 matrices[j][1][row][k] * matrices[i][0][k][col];
                    EXPECT_EQ(value, i == j && row == col ? 1 : 0);
                }
}

TEST(SpinorFockBigSite, NativeOperatorsMatchIndependentComplexWordsAbs1eMinus12) {
    double maximum_error = 0;
    uint64_t matrices = 0;
    for (int v : {1, 2, 3, 4})
        for (int prefix : {0, 3})
            for (unsigned seed : {17U, 31U}) {
                auto ints = make_integrals(prefix + v, seed);
                SpinorSite site(prefix + v, v, true, ints,
                                std::vector<uint8_t>(prefix + v, 0));
                auto compare = [&](OpNames name, const std::vector<uint16_t> &indices) {
                    auto op = std::make_shared<SpinorSite::Operator>(
                        name, SiteIndex(indices, {}), SGF(delta(name), 0));
                    auto mat = site.get_site_op(prefix, op);
                    const auto actual = dense(site, mat);
                    const auto expected = oracle(*ints, v, name, indices);
                    ASSERT_EQ(actual.size(), expected.size());
                    double error = 0;
                    for (size_t k = 0; k < actual.size(); ++k)
                        error = std::max(error, std::abs(actual[k] - expected[k]));
                    EXPECT_LE(error, 1e-12) << "V=" << v << " prefix=" << prefix
                        << " op=" << int(name) << ' ' << op->site_index;
                    maximum_error = std::max(maximum_error, error);
                    ++matrices;
                    EXPECT_EQ(mat.get(), site.get_site_op(prefix, op).get());
                };
                compare(OpNames::I, {});
                compare(OpNames::H, {});
                for (int a = 0; a < v; ++a) {
                    for (OpNames name : {OpNames::C, OpNames::D, OpNames::N})
                        compare(name, {uint16_t(prefix + a)});
                    for (int b = 0; b < v; ++b)
                        for (OpNames name : {OpNames::A, OpNames::AD, OpNames::B,
                                             OpNames::BD, OpNames::NN})
                            compare(name, {uint16_t(prefix + a), uint16_t(prefix + b)});
                }
                for (int i = 0; i < prefix + v; ++i) {
                    compare(OpNames::R, {uint16_t(i)});
                    compare(OpNames::RD, {uint16_t(i)});
                    for (int j = 0; j < prefix + v; ++j)
                        for (OpNames name : {OpNames::P, OpNames::PD, OpNames::Q})
                            compare(name, {uint16_t(i), uint16_t(j)});
                }
                EXPECT_GT(site.operator_storage()[1], 0U);
                // The BigSite does not own deallocation of Hamiltonian metadata.
                for (auto &p : site.op_infos) p.second->deallocate();
                site.basis->deallocate();
            }
    std::cout << "Native operator comparisons=" << matrices
              << "; max absolute error=" << maximum_error << std::endl;
}

TEST(SpinorFockBigSite, RejectInvalidRequestsAndRespectAllocationBudget) {
    auto ints = make_integrals(6);
    std::vector<uint8_t> sym(6, 0);
    EXPECT_THROW(SpinorSite(6, 4, false, ints, sym), std::invalid_argument);
    EXPECT_THROW(SpinorSite(6, 4, true, ints, sym, 1), std::invalid_argument);
    EXPECT_THROW(SpinorSite(5, 4, true, ints, sym), std::invalid_argument);
    sym[0] = 1;
    EXPECT_THROW(SpinorSite(6, 4, true, ints, sym), std::invalid_argument);
    sym[0] = 0;
    SpinorSite site(6, 4, true, ints, sym, 2, 1);
    auto op = std::make_shared<SpinorSite::Operator>(OpNames::H, SiteIndex(), SGF(0, 0));
    EXPECT_THROW(site.get_site_op(2, op), std::runtime_error);
    EXPECT_EQ(site.operator_storage()[0], 0U);
    op->name = OpNames::TEMP;
    EXPECT_THROW(site.get_site_op(2, op), std::invalid_argument);
    op->name = OpNames::C;
    op->site_index = SiteIndex(uint16_t(2));
    EXPECT_THROW(site.get_site_op(2, op), std::invalid_argument);
    op->q_label = SGF(1, 0);
    op->site_index = SiteIndex(uint16_t(1));
    EXPECT_THROW(site.get_site_op(2, op), std::out_of_range);
    for (auto &p : site.op_infos) p.second->deallocate();
    site.basis->deallocate();
}

TEST(SpinorFockBigSite, ExpressionFactorAndNativeMpoUnload) {
    auto ints = make_integrals(5);
    SpinorSite site(5, 3, true, ints, std::vector<uint8_t>(5, 0));
    auto op = std::make_shared<SpinorSite::Operator>(
        OpNames::Q, SiteIndex(uint16_t(0), uint16_t(1)), SGF(0, 0), Complex(0.3, -0.7));
    auto mat = site.get_site_op(2, op);
    auto reference = oracle(*ints, 3, OpNames::Q, {0, 1});
    auto actual = dense(site, mat);
    for (size_t k = 0; k < actual.size(); ++k)
        EXPECT_LE(std::abs(op->factor * actual[k] - op->factor * reference[k]), 1e-12);
    auto bytes = site.operator_storage();
    mat->deallocate();
    auto reloaded = site.get_site_op(2, op);
    EXPECT_NE(mat.get(), reloaded.get());
    EXPECT_EQ(bytes, site.operator_storage());
    actual = dense(site, reloaded);
    for (size_t k = 0; k < actual.size(); ++k)
        EXPECT_LE(std::abs(actual[k] - reference[k]), 1e-12);
    reloaded->deallocate();
    for (auto &p : site.op_infos) p.second->deallocate();
    site.basis->deallocate();
}

TEST(SpinorFockBigSite, RejectNonfiniteIntegralsWithoutCachingSuccess) {
    auto ints = make_integrals(5);
    ints->ts[0](2, 2) = std::numeric_limits<double>::quiet_NaN();
    SpinorSite site(5, 3, true, ints, std::vector<uint8_t>(5, 0));
    auto op = std::make_shared<SpinorSite::Operator>(OpNames::H, SiteIndex(), SGF(0, 0));
    EXPECT_THROW(site.get_site_op(2, op), std::runtime_error);
    EXPECT_EQ(site.operator_storage()[0], 0U);
    op->factor = std::numeric_limits<double>::infinity();
    EXPECT_THROW(site.get_site_op(2, op), std::invalid_argument);
    for (auto &p : site.op_infos) p.second->deallocate();
    site.basis->deallocate();
}

TEST(SpinorFockBigSite, LiveStatisticsAndFreedCacheBudget) {
    auto ints = make_integrals(6);
    SpinorSite probe(6, 4, true, ints, std::vector<uint8_t>(6, 0));
    auto identity = std::make_shared<SpinorSite::Operator>(OpNames::I, SiteIndex(), SGF(0, 0));
    auto mat = probe.get_site_op(2, identity);
    auto stats = probe.operator_statistics();
    EXPECT_EQ(stats[0], 1U);
    EXPECT_EQ(stats[5], 1U);
    EXPECT_EQ(stats[6], 11U);
    const uint64_t budget = probe.operator_storage()[0];
    mat->deallocate();
    EXPECT_EQ(probe.operator_storage()[0], 0U);
    EXPECT_EQ(probe.operator_statistics()[0], 0U);
    for (auto &p : probe.op_infos) p.second->deallocate();
    probe.basis->deallocate();

    SpinorSite site(6, 4, true, ints, std::vector<uint8_t>(6, 0), 2, budget);
    mat = site.get_site_op(2, identity);
    mat->deallocate();
    auto number = std::make_shared<SpinorSite::Operator>(OpNames::N, SiteIndex(uint16_t(2)), SGF(0, 0));
    // A different key must reclaim the unloaded identity's budget first.
    mat = site.get_site_op(2, number);
    stats = site.operator_statistics();
    EXPECT_EQ(stats[0], 1U);
    EXPECT_EQ(stats[6], 4U);
    EXPECT_LE(site.operator_storage()[0], budget);
    mat->deallocate();
    for (auto &p : site.op_infos) p.second->deallocate();
    site.basis->deallocate();
}

TEST(SpinorFockBigSite, MoreThan64SpinorsUseNativeSparseOperators) {
    struct AnalyticIntegrals : FCIDUMP<Complex> {
        AnalyticIntegrals() { params["norb"] = "72"; }
        Complex t(uint16_t i, uint16_t j) const override {
            return Complex(1.0 / (1 + std::abs(int(i) - int(j))),
                           double(int(i) - int(j)) / 100.0);
        }
        Complex v(uint16_t i, uint16_t j, uint16_t k, uint16_t l) const override {
            return t(i, j) * t(k, l);
        }
    };
    auto ints = std::make_shared<AnalyticIntegrals>();
    SpinorSite site(72, 70, true, ints, std::vector<uint8_t>(72, 0), 2, 16 << 20);
    auto op = std::make_shared<SpinorSite::Operator>(
        OpNames::Q, SiteIndex(uint16_t(0), uint16_t(1)), SGF(0, 0));
    auto mat = std::dynamic_pointer_cast<CSRSparseMatrix<SGF, Complex>>(
        site.get_site_op(2, op));
    const auto &block = (*mat)[SGF(2, 0)];
    EXPECT_LT(block.nnz, block.size());
    MKL_INT row = static_cast<MKL_INT>(SpinorFockSpace::pair_index(0, 69));
    MKL_INT col = static_cast<MKL_INT>(SpinorFockSpace::pair_index(65, 69));
    Complex value = 0;
    for (MKL_INT p = block.rows[row]; p < block.rows[row + 1]; ++p)
        if (block.cols[p] == col) value = block.data[p];
    EXPECT_LE(std::abs(value - (ints->v(0, 1, 2, 67) - ints->v(0, 67, 2, 1))), 1e-12);
    EXPECT_LT(site.operator_storage()[0], 16U << 20);
    mat->deallocate();
    for (auto &p : site.op_infos) p.second->deallocate();
    site.basis->deallocate();
}

TEST(SpinorFockBigSite, NativeComplexSparseMultiplyMatchesWordOracleAbs1eMinus12) {
    const int v = 6, prefix = 2, columns = 3;
    auto ints = make_integrals(prefix + v);
    SpinorSite site(prefix + v, v, true, ints, std::vector<uint8_t>(prefix + v, 0));
    auto op = std::make_shared<SpinorSite::Operator>(
        OpNames::Q, SiteIndex(uint16_t(0), uint16_t(1)), SGF(0, 0));
    auto mat = std::dynamic_pointer_cast<CSRSparseMatrix<SGF, Complex>>(
        site.get_site_op(prefix, op));
    const auto &block = (*mat)[SGF(2, 0)];
    ASSERT_LT(block.nnz, block.size());
    std::vector<Complex> b(block.n * columns), actual(block.m * columns, 0);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = Complex(double(i % 7) / 13, double(i % 11) / 17);
    GCSRMatrixFunctions<Complex>::multiply(
        block, 0, GMatrix<Complex>(b.data(), block.n, columns), 0,
        GMatrix<Complex>(actual.data(), block.m, columns), 1.0, 0.0);
    const auto full = oracle(*ints, v, OpNames::Q, {0, 1});
    const size_t dim = sd_basis(v).size(), base = 1 + v;
    for (MKL_INT row = 0; row < block.m; ++row)
        for (int col = 0; col < columns; ++col) {
            Complex expected = 0;
            for (MKL_INT k = 0; k < block.n; ++k)
                expected += full[(base + row) * dim + base + k] * b[k * columns + col];
            EXPECT_LE(std::abs(actual[row * columns + col] - expected), 1e-12);
        }
    mat->deallocate();
    for (auto &p : site.op_infos) p.second->deallocate();
    site.basis->deallocate();
}

#endif
