/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include <gtest/gtest.h>

#if defined(_USE_SG) && defined(_USE_COMPLEX)
#include "dmrg/renormalized_residue.hpp"
#include "core/symmetry.hpp"
#include <random>

using namespace block2;

namespace {
typedef std::complex<double> C;

class RRSpace : public ::testing::Test {
  protected:
    RRRankOptions<double> options;
    void SetUp() override {
        threading_() = std::make_shared<Threading>(ThreadingTypes::Global, 1);
        const char *temporary = getenv("TMPDIR");
        ASSERT_NE(temporary, nullptr);
        frame_<double>() = std::make_shared<DataFrame<double>>(
            1 << 20, 1 << 24, std::string(temporary) + "/rr-space-frame");
    }
    void TearDown() override {
        EXPECT_EQ(ialloc_()->used, 0U);
        EXPECT_EQ(dalloc_<double>()->used, 0U);
        frame_<double>() = nullptr;
    }
    GTensor<C> empty(MKL_INT rows) {
        return GTensor<C>(std::vector<MKL_INT>{rows, 0});
    }
    void check_isometry(const GMatrix<C> &basis) {
        GTensor<C> gram(std::vector<MKL_INT>{basis.n, basis.n});
        if (basis.n)
            GMatrixFunctions<C>::multiply(basis, 3, basis, 0, gram.ref(),
                                           C(1), C(0));
        for (MKL_INT i = 0; i < basis.n; i++)
            for (MKL_INT j = 0; j < basis.n; j++)
                EXPECT_NEAR(std::abs(gram.ref()(i, j) - C(i == j)), 0, 1E-12);
    }
};

TEST_F(RRSpace, UnionRetainsIndependentColumnsInsteadOfTheirScalarSum) {
    GTensor<C> columns(std::vector<MKL_INT>{3, 2});
    columns.ref()(0, 0) = C(0, 1);
    columns.ref()(1, 1) = C(1, 0);
    const auto before = *columns.data;
    auto factor = rr_detail::factor_columns(columns.ref(), options, empty(3).ref());
    ASSERT_EQ(factor.basis->shape[1], 2);
    check_isometry(factor.basis->ref());
    for (double loss : factor.column_losses) EXPECT_LT(loss, 1E-12);
    EXPECT_EQ(*columns.data, before);
}

TEST_F(RRSpace, DirectSVDResolvesNearDependentComplexDirection) {
    GTensor<C> columns(std::vector<MKL_INT>{3, 2});
    columns.ref()(0, 0) = columns.ref()(0, 1) = C(1, 0);
    columns.ref()(1, 1) = C(0, 1E-10);
    auto factor = rr_detail::factor_columns(columns.ref(), options, empty(3).ref());
    ASSERT_EQ(factor.basis->shape[1], 2);
    check_isometry(factor.basis->ref());
    EXPECT_NEAR(factor.singular_values[1], 1E-10 / std::sqrt(2.0), 1E-24);
    for (double loss : factor.column_losses) EXPECT_LT(loss, 1E-14);
}

TEST_F(RRSpace, NearDependentComplementRemainsOrthogonalToProtectedSpace) {
    std::mt19937 generator(1234);
    std::normal_distribution<double> random;
    GTensor<C> raw(std::vector<MKL_INT>{56, 18});
    for (auto &value : *raw.data) value = C(random(generator), random(generator));
    std::vector<double> singular;
    auto orthogonal = rr_detail::column_range(raw.ref(), 1E-12, 1E-12, -1, singular);
    GTensor<C> reference(std::vector<MKL_INT>{56, 6});
    GTensor<C> columns(std::vector<MKL_INT>{56, 12});
    for (int i = 0; i < 56; ++i) {
        for (int j = 0; j < 6; ++j)
            reference.ref()(i, j) = orthogonal->ref()(i, j);
        for (int j = 0; j < 12; ++j) {
            columns.ref()(i, j) = orthogonal->ref()(i, j % 6);
            for (int k = 0; k < 12; ++k)
                columns.ref()(i, j) += (k < 6 ? 1.0 : 1E-9) *
                    std::polar(1.0 / std::sqrt(12.0), 2 * std::acos(-1.0) * k * j / 12) *
                    orthogonal->ref()(i, 6 + k);
        }
    }
    auto factor = rr_detail::factor_columns(columns.ref(), options, reference.ref());
    ASSERT_EQ(factor.basis->shape[1], 18);
    check_isometry(factor.basis->ref());
    for (double loss : factor.protected_losses) EXPECT_LT(loss, 1E-12);
    for (double loss : factor.column_losses) EXPECT_LT(loss, 1E-12);
}

TEST_F(RRSpace, ProtectActualDirectionsUnderAggressiveComplementTruncation) {
    GTensor<C> columns(std::vector<MKL_INT>{4, 2});
    columns.ref()(0, 0) = 100;
    columns.ref()(1, 1) = 1;
    GTensor<C> protected_columns(std::vector<MKL_INT>{4, 1});
    protected_columns.ref()(2, 0) = C(0, 1);
    options.rr_truncation = 10;
    auto factor = rr_detail::factor_columns(columns.ref(), options,
                                             protected_columns.ref(), 2);
    ASSERT_EQ(factor.protected_rank, 1);
    ASSERT_EQ(factor.basis->shape[1], 2);
    check_isometry(factor.basis->ref());
    EXPECT_LT(factor.protected_losses[0], 1E-12);
    EXPECT_LT(factor.column_losses[0], 1E-12);
    EXPECT_NEAR(factor.column_losses[1], 1.0, 1E-12);
    EXPECT_THROW(rr_detail::factor_columns(columns.ref(), options,
                                           protected_columns.ref(), 0),
                 std::invalid_argument);
}

TEST_F(RRSpace, DuplicateComplexGaugesAndWideRawBondsAreReducedByDirectSVD) {
    GTensor<C> columns(std::vector<MKL_INT>{2, 7});
    for (MKL_INT j = 0; j < 7; j++) {
        const C phase = std::polar(1.0, 0.21 * j);
        columns.ref()(0, j) = phase;
        columns.ref()(1, j) = C(0, 2) * phase;
    }
    auto factor = rr_detail::factor_columns(columns.ref(), options, empty(2).ref());
    ASSERT_EQ(factor.basis->shape[1], 1);
    check_isometry(factor.basis->ref());
    for (double loss : factor.column_losses) EXPECT_LT(loss, 1E-12);
}

TEST_F(RRSpace, RootUnitaryMixingPreservesSixRootSpan) {
    GTensor<C> columns(std::vector<MKL_INT>{8, 6});
    GTensor<C> unitary(std::vector<MKL_INT>{6, 6});
    GTensor<C> mixed(std::vector<MKL_INT>{8, 6});
    std::mt19937 generator(20261117);
    std::uniform_real_distribution<double> value(-1, 1);
    for (auto &x : *columns.data) x = C(value(generator), value(generator));
    for (MKL_INT i = 0; i < 6; i++)
        for (MKL_INT j = 0; j < 6; j++)
            unitary.ref()(i, j) = std::polar(1 / std::sqrt(6.0),
                                            2 * std::acos(-1.0) * i * j / 6);
    GMatrixFunctions<C>::multiply(columns.ref(), 0, unitary.ref(), 0,
                                   mixed.ref(), C(1), C(0));
    auto a = rr_detail::factor_columns(columns.ref(), options, empty(8).ref());
    auto b = rr_detail::factor_columns(mixed.ref(), options, empty(8).ref());
    ASSERT_EQ(a.basis->shape[1], 6);
    ASSERT_EQ(b.basis->shape[1], 6);
    auto maps = rr_detail::project_columns(a.basis->ref(), b.basis->ref());
    for (double loss : rr_detail::column_losses(a.basis->ref(), b.basis->ref(), maps->ref()))
        EXPECT_LT(loss, 1E-12);
    check_isometry(a.basis->ref());
}

TEST_F(RRSpace, EmptySingletonZeroSupportAndRankZeroCap) {
    auto a = rr_detail::factor_columns(empty(3).ref(), options, empty(3).ref());
    EXPECT_EQ(a.basis->shape[1], 0);
    GTensor<C> zero(std::vector<MKL_INT>{1, 1});
    auto b = rr_detail::factor_columns(zero.ref(), options, empty(1).ref());
    EXPECT_EQ(b.basis->shape[1], 0);
    zero.ref()(0, 0) = C(0, 2);
    auto c = rr_detail::factor_columns(zero.ref(), options, empty(1).ref());
    EXPECT_EQ(c.basis->shape[1], 1);
    auto d = rr_detail::factor_columns(zero.ref(), options, empty(1).ref(), 0);
    EXPECT_EQ(d.basis->shape[1], 0);
    EXPECT_NEAR(d.column_losses[0], 2, 1E-14);
}

TEST_F(RRSpace, RejectNonfiniteInputInvalidThresholdAndProtectedLoss) {
    GTensor<C> columns(std::vector<MKL_INT>{2, 1});
    columns.ref()(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(rr_detail::factor_columns(columns.ref(), options, empty(2).ref()),
                 std::invalid_argument);
    columns.ref()(0, 0) = 1;
    options.dependency_abs = -1;
    EXPECT_THROW(rr_detail::factor_columns(columns.ref(), options, empty(2).ref()),
                 std::invalid_argument);
    options.dependency_abs = 2;
    EXPECT_THROW(rr_detail::factor_columns(empty(2).ref(), options, columns.ref()),
                 std::runtime_error);
}

TEST_F(RRSpace, OpenPrefixOverlapMatchesExplicitPhysicalColumns) {
    typedef SparseTensor<int, C> Tensor;
    std::vector<std::shared_ptr<Tensor>> a(2), b(2);
    std::mt19937 generator(71);
    std::uniform_real_distribution<double> value(-1, 1);
    for (auto *chain : {&a, &b}) {
        for (int i = 0; i < 2; ++i) {
            (*chain)[i] = std::make_shared<Tensor>();
            (*chain)[i]->data.resize(1);
            auto block = std::make_shared<GTensor<C>>(
                std::vector<MKL_INT>{i == 0 ? 1 : 3, 2, i == 0 ? 3 : 2});
            for (auto &x : *block->data) x = C(value(generator), value(generator));
            (*chain)[i]->data[0].push_back({{0, 0}, block});
        }
    }
    const auto unchanged = *a[0]->data[0][0].second->data;
    auto actual = rr_detail::prefix_overlap(a, b, 0);
    ASSERT_EQ(actual.size(), 1);
    auto result = actual.at({0, 0});
    ASSERT_EQ(result->shape, (std::vector<MKL_INT>{2, 2}));
    for (int r = 0; r < 2; ++r)
        for (int s = 0; s < 2; ++s) {
            C expected = 0;
            for (int p = 0; p < 2; ++p)
                for (int q = 0; q < 2; ++q) {
                    C x = 0, y = 0;
                    for (int k = 0; k < 3; ++k) {
                        x += (*a[0]->data[0][0].second->data)[p * 3 + k] *
                             (*a[1]->data[0][0].second->data)[(k * 2 + q) * 2 + r];
                        y += (*b[0]->data[0][0].second->data)[p * 3 + k] *
                             (*b[1]->data[0][0].second->data)[(k * 2 + q) * 2 + s];
                    }
                    expected += std::conj(x) * y;
                }
            EXPECT_NEAR(std::abs(result->ref()(r, s) - expected), 0, 1E-12);
        }
    EXPECT_EQ(*a[0]->data[0][0].second->data, unchanged);
    auto joined = rr_detail::direct_sum_prefixes<int, C>({a, b}, 0);
    EXPECT_EQ(joined.column_offsets[0].at(0), 0);
    EXPECT_EQ(joined.column_offsets[1].at(0), 2);
    EXPECT_EQ(joined.tensors[0]->data[0][0].second->shape[2], 6);
    EXPECT_EQ(joined.tensors[1]->data[0][0].second->shape[2], 4);
    auto joint_gram = rr_detail::prefix_overlap(joined.tensors, joined.tensors, 0);
    auto canonical = rr_detail::canonicalize_prefix(joined.tensors, options);
    auto orthogonal = rr_detail::prefix_overlap(canonical.tensors, canonical.tensors, 0);
    auto global_maps = rr_detail::prefix_overlap(canonical.tensors, joined.tensors, 0);
    ASSERT_EQ(canonical.tensors[0]->data[0][0].second->shape[2], 2);
    ASSERT_EQ(canonical.coordinates.at(0)->shape[0], 4);
    for (int r = 0; r < 4; ++r)
        for (int s = 0; s < 4; ++s) {
            EXPECT_NEAR(std::abs(orthogonal.at({0, 0})->ref()(r, s) - C(r == s)), 0, 1E-12);
            EXPECT_NEAR(std::abs(global_maps.at({0, 0})->ref()(r, s)
                - canonical.coordinates.at(0)->ref()(r, s)), 0, 1E-11);
            C reconstructed = 0;
            for (int k = 0; k < 4; ++k)
                reconstructed += std::conj(canonical.coordinates.at(0)->ref()(k, r)) *
                                 canonical.coordinates.at(0)->ref()(k, s);
            EXPECT_NEAR(std::abs(reconstructed - joint_gram.at({0, 0})->ref()(r, s)), 0, 1E-10);
        }
    for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 2; ++n) {
            auto expected = rr_detail::prefix_overlap(m ? b : a, n ? b : a, 0);
            for (int r = 0; r < 2; ++r)
                for (int s = 0; s < 2; ++s)
                    EXPECT_NEAR(std::abs(joint_gram.at({0, 0})->ref()(2 * m + r, 2 * n + s)
                        - expected.at({0, 0})->ref()(r, s)), 0, 1E-11);
        }
    joined.tensors[0]->data[0][0].second->data->at(0) = 71;
    EXPECT_EQ(*a[0]->data[0][0].second->data, unchanged);
    b[1]->data[0][0].second = std::make_shared<GTensor<C>>(
        std::vector<MKL_INT>{4, 2, 2});
    EXPECT_THROW(rr_detail::prefix_overlap(a, b, 0), std::invalid_argument);
}

TEST_F(RRSpace, PrefixOverlapKeepsQuantumSectorsSeparate) {
    typedef SparseTensor<int, C> Tensor;
    auto a = std::make_shared<Tensor>();
    a->data.resize(2);
    for (int p = 0; p < 2; ++p) {
        auto block = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{1, 1, 1});
        block->data->at(0) = C(1, p);
        a->data[p].push_back({{0, p}, block});
    }
    std::vector<std::shared_ptr<Tensor>> chain{a};
    auto result = rr_detail::prefix_overlap(chain, chain, 0);
    ASSERT_EQ(result.size(), 2);
    EXPECT_NEAR(std::abs(result.at({0, 0})->ref()(0, 0) - C(1)), 0, 1E-14);
    EXPECT_NEAR(std::abs(result.at({1, 1})->ref()(0, 0) - C(2)), 0, 1E-14);
    EXPECT_EQ(result.count({0, 1}), 0);
    auto joined = rr_detail::direct_sum_prefixes<int, C>({chain, chain}, 0);
    auto gram = rr_detail::prefix_overlap(joined.tensors, joined.tensors, 0);
    ASSERT_EQ(gram.size(), 2);
    for (int p = 0; p < 2; ++p)
        for (int r = 0; r < 2; ++r)
            for (int s = 0; s < 2; ++s)
                EXPECT_NEAR(std::abs(gram.at({p, p})->ref()(r, s) - C(p + 1)), 0, 1E-14);
    auto canonical = rr_detail::canonicalize_prefix(joined.tensors, options);
    auto normalized = rr_detail::prefix_overlap(canonical.tensors, canonical.tensors, 0);
    for (int p = 0; p < 2; ++p) {
        ASSERT_EQ(canonical.coordinates.at(p)->shape, (std::vector<MKL_INT>{1, 2}));
        EXPECT_NEAR(std::abs(normalized.at({p, p})->ref()(0, 0) - C(1)), 0, 1E-14);
    }
    EXPECT_THROW((rr_detail::direct_sum_prefixes<int, C>({}, 0)), std::invalid_argument);
    EXPECT_THROW((rr_detail::direct_sum_prefixes<int, C>({chain}, 1)), std::invalid_argument);
    a->data[0][0].second->data->at(0) = C(std::numeric_limits<double>::quiet_NaN());
    EXPECT_THROW(rr_detail::prefix_overlap(chain, chain, 0), std::invalid_argument);
    a->data[0][0].second->data->at(0) = C(1);
    a->data[0][0].second->shape[0] = 2;
    EXPECT_THROW(rr_detail::prefix_overlap(chain, chain, 0), std::invalid_argument);
}

TEST_F(RRSpace, ThreeSiteUnionPropagatesEverySVDAndPreservesColumns) {
    typedef SparseTensor<int, C> Tensor;
    typedef std::vector<std::shared_ptr<Tensor>> Chain;
    std::vector<Chain> sources(2, Chain(3));
    std::mt19937 generator(193);
    std::uniform_real_distribution<double> value(-1, 1);
    const MKL_INT bonds[] = {1, 3, 4, 2};
    for (auto &chain : sources)
        for (int i = 0; i < 3; ++i) {
            chain[i] = std::make_shared<Tensor>();
            chain[i]->data.resize(1);
            auto block = std::make_shared<GTensor<C>>(
                std::vector<MKL_INT>{bonds[i], 2, bonds[i + 1]});
            for (auto &x : *block->data) x = C(value(generator), value(generator));
            chain[i]->data[0].push_back({{0, 0}, block});
        }
    auto sum = rr_detail::direct_sum_prefixes(sources, 0);
    auto canonical = rr_detail::canonicalize_prefix(sum.tensors, options);
    ASSERT_EQ(canonical.coordinates.at(0)->shape, (std::vector<MKL_INT>{4, 4}));
    // Full physical expansion is a small test oracle only.
    auto amplitude = [](const Chain &chain, int p, int q, int r, int column) {
        const auto &a = chain[0]->data[0][0].second;
        const auto &b = chain[1]->data[0][0].second;
        const auto &c = chain[2]->data[0][0].second;
        C result = 0;
        for (MKL_INT i = 0; i < a->shape[2]; ++i)
            for (MKL_INT j = 0; j < b->shape[2]; ++j)
                result += a->data->at(p * a->shape[2] + i) *
                    b->data->at((i * 2 + q) * b->shape[2] + j) *
                    c->data->at((j * 2 + r) * c->shape[2] + column);
        return result;
    };
    for (int m = 0; m < 2; ++m)
        for (int col = 0; col < 2; ++col)
            for (int p = 0; p < 2; ++p)
                for (int q = 0; q < 2; ++q)
                    for (int r = 0; r < 2; ++r) {
                        C actual = 0;
                        for (int k = 0; k < 4; ++k)
                            actual += amplitude(canonical.tensors, p, q, r, k) *
                                canonical.coordinates.at(0)->ref()(k, 2 * m + col);
                        EXPECT_NEAR(std::abs(actual - amplitude(sources[m], p, q, r, col)), 0, 1E-12);
                    }
    auto gram = rr_detail::prefix_overlap(canonical.tensors, canonical.tensors, 0);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            EXPECT_NEAR(std::abs(gram.at({0, 0})->ref()(i, j) - C(i == j)), 0, 1E-12);
    for (const auto &source : sources) {
        const auto source_losses = rr_detail::prefix_projection_losses(canonical.tensors, source, 0);
        for (double loss : source_losses.at(0))
            EXPECT_LT(loss, 1E-12);
    }
    auto selection = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{4, 2});
    selection->ref()(0, 0) = selection->ref()(1, 1) = C(1);
    auto truncated = rr_detail::transform_prefix_columns<int, C>(canonical.tensors, {{0, selection}});
    auto maps = rr_detail::prefix_overlap(truncated, sources[0], 0);
    auto losses = rr_detail::prefix_projection_losses(truncated, sources[0], 0);
    for (int col = 0; col < 2; ++col) {
        double expected = 0;
        for (int p = 0; p < 2; ++p)
            for (int q = 0; q < 2; ++q)
                for (int r = 0; r < 2; ++r) {
                    C difference = -amplitude(sources[0], p, q, r, col);
                    for (int k = 0; k < 2; ++k)
                        difference += amplitude(truncated, p, q, r, k) * maps.at({0, 0})->ref()(k, col);
                    expected = std::hypot(expected, std::abs(difference));
                }
        EXPECT_NEAR(losses.at(0)[col], expected, 1E-12);
    }
}
TEST_F(RRSpace, MergeProtectsActualReferenceAndMeasuresGlobalTruncation) {
    typedef SparseTensor<int, C> Tensor;
    typedef std::vector<std::shared_ptr<Tensor>> Chain;
    Chain candidate(2), reference(2);
    for (auto *chain : {&candidate, &reference})
        for (int i = 0; i < 2; ++i) {
            (*chain)[i] = std::make_shared<Tensor>();
            (*chain)[i]->data.resize(1);
            auto block = std::make_shared<GTensor<C>>(
                std::vector<MKL_INT>{1, 2, chain == &candidate && i == 1 ? 2 : 1});
            (*chain)[i]->data[0].push_back({{0, 0}, block});
        }
    candidate[0]->data[0][0].second->data->at(0) = 1;
    candidate[1]->data[0][0].second->data->at(0) = 100;
    candidate[1]->data[0][0].second->data->at(3) = 1;
    reference[0]->data[0][0].second->data->at(1) = 1;
    reference[1]->data[0][0].second->data->at(1) = C(0, 1);
    options.rr_truncation = 10;
    auto merged = rr_detail::merge_prefixes<int, C>({candidate}, reference, 0, options, {{0, 2}});
    EXPECT_EQ(merged.protected_ranks.at(0), 1);
    ASSERT_EQ(merged.source_losses.size(), 2);
    EXPECT_LT(merged.source_losses.back().at(0)[0], 1E-12);
    EXPECT_LT(merged.source_losses[0].at(0)[0], 1E-12);
    EXPECT_NEAR(merged.source_losses[0].at(0)[1], 1, 1E-12);
    auto gram = rr_detail::prefix_overlap(merged.tensors, merged.tensors, 0);
    ASSERT_EQ(gram.at({0, 0})->shape, (std::vector<MKL_INT>{2, 2}));
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            EXPECT_NEAR(std::abs(gram.at({0, 0})->ref()(i, j) - C(i == j)), 0, 1E-12);
    EXPECT_THROW((rr_detail::merge_prefixes<int, C>({candidate}, reference, 0, options, {{0, 0}})),
                 std::invalid_argument);
    options.dependency_abs = 2;
    EXPECT_THROW((rr_detail::merge_prefixes<int, C>({candidate}, reference, 0, options)),
                 std::runtime_error);
}

TEST_F(RRSpace, NativeSGFSixRootUnionRetainsParticleSectors) {
    typedef SparseTensor<SGF, C> Tensor;
    typedef std::vector<std::shared_ptr<Tensor>> Chain;
    std::vector<Chain> sources;
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
            Chain chain(4);
            int n = 0;
            for (int i = 0; i < 4; ++i) {
                int occupation = i == a || i == b;
                chain[i] = std::make_shared<Tensor>();
                chain[i]->data.resize(2);
                auto block = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{1, 1, 1});
                block->data->at(0) = i == 3 ? std::polar(1.0, 0.3 * sources.size()) : C(1);
                chain[i]->data[occupation].push_back({{SGF(n, 0), SGF(n + occupation, 0)}, block});
                n += occupation;
            }
            sources.push_back(chain);
        }
    auto merged = rr_detail::merge_prefixes(sources, sources.back(), SGF(0, 0), options);
    const SGF q(2, 0);
    EXPECT_EQ(merged.protected_ranks.at(q), 1);
    ASSERT_EQ(merged.source_coordinates.size(), 7);
    auto gram = rr_detail::prefix_overlap(merged.tensors, merged.tensors, SGF(0, 0));
    ASSERT_EQ(gram.at({q, q})->shape, (std::vector<MKL_INT>{6, 6}));
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            EXPECT_NEAR(std::abs(gram.at({q, q})->ref()(i, j) - C(i == j)), 0, 1E-12);
    for (const auto &loss : merged.source_losses) EXPECT_LT(loss.at(q)[0], 1E-12);
    auto truncated = rr_detail::merge_prefixes(sources, sources.back(), SGF(0, 0), options,
                                              std::map<SGF, MKL_INT>{{q, 2}});
    EXPECT_LT(truncated.source_losses.back().at(q)[0], 1E-12);
    double total_loss_squared = 0;
    for (int i = 0; i < 6; ++i)
        total_loss_squared += std::pow(truncated.source_losses[i].at(q)[0], 2);
    EXPECT_NEAR(total_loss_squared, 4, 1E-12);
    auto local = std::make_shared<StateInfo<SGF>>();
    local->allocate(2);
    local->quanta[0] = SGF(0, 0); local->quanta[1] = SGF(1, 0);
    local->n_states[0] = local->n_states[1] = 1;
    local->n_states_total = 2;
    RRSpaceIdentity identity;
    identity.orbital_basis_id = "test-orbitals";
    identity.parent_integral_id = "test-H";
    identity.projector_id = "test-SD";
    identity.native_build_id = "test-build";
    identity.internal_spinor_ids = {0, 1, 2, 3};
    identity.n_elec = 2;
    RenormalizedResidueSpace<SGF, C> space(merged.tensors,
        std::vector<std::shared_ptr<StateInfo<SGF>>>(4, local), SGF(0, 0), SGF(2, 0), identity);
    EXPECT_EQ(space.bond_basis.back()->n_states_total, 6);
    for (size_t i = 0; i < merged.source_coordinates.size(); ++i) {
        RRSourceRecord<SGF, C> record;
        record.source_id = i == 6 ? "reference-fixture" : "model-fixture";
        record.root_index = i == 6 ? 0 : int(i);
        record.column_basis_id = "test-schmidt-" + std::to_string(i);
        record.protected_source = i == 6;
        record.maps = merged.source_coordinates[i];
        record.projection_losses = merged.source_losses[i];
        record.endpoint_quanta = {SGF(2, 0).combine(q, -SGF(0, 0))};
        auto coefficient = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{1, 1});
        coefficient->ref()(0, 0) = 1;
        record.endpoint_coefficients = {coefficient};
        space.add_source(record);
        coefficient->ref()(0, 0) = 91;
        EXPECT_EQ(space.sources.back().endpoint_coefficients[0]->ref()(0, 0), C(1));
    }
    EXPECT_THROW(space.add_source(space.sources[0]), std::invalid_argument);
    ASSERT_EQ(space.sources.size(), 7);
    auto seed_space = space;
    for (size_t r = 0; r < seed_space.sources.size(); ++r)
        seed_space.sources[r].protected_source = r < 6;
    auto external = std::make_shared<StateInfo<SGF>>();
    external->allocate(3);
    for (int p = 0; p < 3; ++p) {
        external->quanta[p] = SGF(p, 0);
        external->n_states[p] = p == 0 ? 1 : 3;
        external->n_states_total += external->n_states[p];
    }
    auto seed = seed_space.make_mps(external, std::vector<double>(6, 1.0 / 6), "RR-SEED");
    EXPECT_EQ(seed->canonical_form, "LLLLT");
    EXPECT_EQ(seed->center, 4);
    EXPECT_EQ(seed->dot, 1);
    EXPECT_EQ(seed->nroots, 6);
    EXPECT_EQ(seed->info->left_dims[4]->n_states_total, 6);
    for (int i = 0; i < 4; ++i) {
        auto packed = UnfusedMPS<SGF, C>::backward_left_fused(i, seed->info, space.tensors[i], false);
        ASSERT_EQ(packed->total_memory, seed->tensors[i]->total_memory);
        EXPECT_EQ(std::memcmp(packed->data, seed->tensors[i]->data,
                             packed->total_memory * sizeof(C)), 0);
    }
    seed->info->save_mutable();
    seed->save_mutable();
    seed->save_data();
    seed->deallocate();
    seed->load_mutable();
    EXPECT_EQ(seed->canonical_form, "LLLLT");
    for (int r = 0; r < 6; ++r) {
        auto endpoint = (*seed->wfns[r])[0];
        int block = endpoint->info->find_state(space.sources[r].endpoint_quanta[0]);
        ASSERT_GE(block, 0);
        auto values = (*endpoint)[block];
        auto expected = space.sources[r].maps.at(q)->ref();
        ASSERT_EQ(values.m, expected.m);
        for (MKL_INT k = 0; k < values.m; ++k)
            EXPECT_NEAR(std::abs(values(k, 0) - expected(k, 0)), 0, 1E-12);
    }
    EXPECT_THROW(seed_space.make_mps(external, {1.0}, "BAD"), std::invalid_argument);
    seed->deallocate();
    seed->info->deallocate_mutable();
    seed->info->deallocate();
    external->deallocate();
    auto model_space = std::make_shared<RenormalizedResidueSpace<SGF, C>>(space);
    auto reference_space = std::make_shared<RenormalizedResidueSpace<SGF, C>>(
        sources.back(), space.physical_basis, SGF(0, 0), SGF(2, 0), identity);
    RRSourceRecord<SGF, C> reference_record;
    reference_record.source_id = "protected-root";
    reference_record.column_basis_id = "protected-schmidt";
    auto one = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{1, 1});
    one->ref()(0, 0) = 1;
    reference_record.maps[q] = one;
    reference_record.projection_losses[q] = {0};
    reference_record.endpoint_quanta = {SGF(2, 0).combine(q, -SGF(0, 0))};
    reference_record.endpoint_coefficients = {one};
    reference_space->add_source(reference_record);
    auto merged_space = RenormalizedResidueSpace<SGF, C>::merge({model_space}, reference_space,
        {"model-space", "reference-space"}, options, {{q, 2}});
    ASSERT_EQ(merged_space->sources.size(), 8);
    EXPECT_EQ(merged_space->bond_basis.back()->n_states_total, 2);
    EXPECT_TRUE(merged_space->sources.back().protected_source);
    EXPECT_EQ(merged_space->sources[0].column_basis_id, "model-space");
    EXPECT_EQ(merged_space->sources[0].maps.at(q)->shape[1], 6);
    EXPECT_EQ(merged_space->sources[0].endpoint_coefficients[0]->shape[0], 6);
    EXPECT_LT(merged_space->state_error_bound(merged_space->sources.back()), 1E-12);
    for (size_t i = 0; i < 6; ++i) {
        auto loss = rr_detail::prefix_projection_losses(merged_space->tensors, sources[i], SGF(0, 0));
        EXPECT_LE(loss.at(q)[0], merged_space->state_error_bound(merged_space->sources[i]) + 1E-12);
    }
    std::ostringstream merged_stream(std::ios::binary | std::ios::out);
    merged_space->save_data(merged_stream);
    std::istringstream merged_input(merged_stream.str(), std::ios::binary | std::ios::in);
    auto merged_reload = RenormalizedResidueSpace<SGF, C>::load_data(
        merged_input, identity, merged_stream.str().size());
    EXPECT_EQ(merged_reload->sources[0].maps.at(q).get(), merged_reload->sources[1].maps.at(q).get());
    EXPECT_EQ(merged_reload->sources.back().column_basis_id, "reference-space");
    reference_space->sources[0].prior_state_error_bound = 1E-5;
    EXPECT_THROW((RenormalizedResidueSpace<SGF, C>::merge({model_space}, reference_space,
        {"model-space", "reference-space"}, options)), std::runtime_error);
    space.require_compatible(space);
    std::ostringstream checkpoint(std::ios::binary | std::ios::out);
    space.save_data(checkpoint);
    const std::string payload = checkpoint.str();
    std::istringstream input(payload, std::ios::binary | std::ios::in);
    auto loaded = RenormalizedResidueSpace<SGF, C>::load_data(input, identity, payload.size());
    space.require_compatible(*loaded);
    ASSERT_EQ(loaded->sources.size(), space.sources.size());
    for (size_t i = 0; i < space.sources.size(); ++i) {
        EXPECT_EQ(loaded->sources[i].source_id, space.sources[i].source_id);
        EXPECT_EQ(loaded->sources[i].root_index, space.sources[i].root_index);
        EXPECT_EQ(loaded->sources[i].protected_source, space.sources[i].protected_source);
        EXPECT_EQ(*loaded->sources[i].maps.at(q)->data, *space.sources[i].maps.at(q)->data);
        EXPECT_EQ(loaded->sources[i].projection_losses, space.sources[i].projection_losses);
        EXPECT_EQ(*loaded->sources[i].endpoint_coefficients[0]->data,
                  *space.sources[i].endpoint_coefficients[0]->data);
    }
    auto roundtrip = rr_detail::prefix_overlap(space.tensors, loaded->tensors, SGF(0, 0));
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            EXPECT_NEAR(std::abs(roundtrip.at({q, q})->ref()(i, j) - C(i == j)), 0, 1E-12);
    auto reject = [&](const std::string &data, const RRSpaceIdentity &expected, uint64_t budget) {
        std::istringstream invalid(data, std::ios::binary | std::ios::in);
        EXPECT_THROW((RenormalizedResidueSpace<SGF, C>::load_data(invalid, expected, budget)),
                     std::invalid_argument);
    };
    auto wrong_identity = identity;
    wrong_identity.orbital_basis_id = "different-orbitals";
    reject(payload, wrong_identity, payload.size());
    wrong_identity = identity;
    wrong_identity.n_elec = 3;
    reject(payload, wrong_identity, payload.size());
    reject(payload, identity, payload.size() - 1);
    reject(payload.substr(0, payload.size() - 1), identity, payload.size());
    reject(payload + "x", identity, payload.size() + 1);
    std::string wrong_abi = payload;
    wrong_abi[12] ^= 1;
    reject(wrong_abi, identity, payload.size());
    const auto saved = *space.tensors[0]->data[0][0].second->data;
    merged.tensors[0]->data[0][0].second->data->at(0) = C(9);
    EXPECT_EQ(*space.tensors[0]->data[0][0].second->data, saved);
    local->deallocate();
    EXPECT_NO_THROW(space.validate());
    EXPECT_NO_THROW(loaded->validate());
    space.identity.internal_spinor_ids[1] = 0;
    EXPECT_THROW(space.validate(), std::invalid_argument);
    space.identity.internal_spinor_ids[1] = 1;
    space.physical_basis[0]->n_states[0] = 2;
    EXPECT_THROW(space.validate(), std::invalid_argument);
}
TEST_F(RRSpace, NativeEndpointSchmidtSupportUsesPhysicalBraAndKeepsComplexFactor) {
    typedef SparseTensor<SGF, C> Tensor;
    auto site = std::make_shared<Tensor>();
    site->data.resize(3);
    const MKL_INT dims[] = {1, 3, 2};
    for (int q = 0; q < 3; ++q) {
        auto block = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{1, dims[q], dims[q]});
        for (MKL_INT i = 0; i < dims[q]; ++i) block->data->at(i * dims[q] + i) = 1;
        site->data[q].push_back({{SGF(0, 0), SGF(q, 0)}, block});
    }
    auto info = std::make_shared<SparseMatrixInfo<SGF>>(
        std::make_shared<VectorAllocator<uint32_t>>());
    info->delta_quantum = SGF(3, 0);
    info->is_fermion = false;
    info->is_wavefunction = true;
    info->allocate(2);
    for (int i = 0; i < 2; ++i) {
        info->quanta[i] = SGF(3, 0).combine(SGF(i + 1, 0), -SGF(2 - i, 0));
        info->n_states_bra[i] = dims[i + 1];
        info->n_states_ket[i] = i + 2;
    }
    info->sort_blocks();
    auto endpoint = std::make_shared<SparseMatrix<SGF, C>>(
        std::make_shared<VectorAllocator<double>>());
    endpoint->allocate(info);
    endpoint->factor = C(0.3, 0.4);
    for (int i = 0; i < 2; ++i) {
        int q = info->quanta[i].get_bra(info->delta_quantum).n();
        (*endpoint)[i](0, 0) = q == 1 ? C(0, 2) : C(3);
        if (q == 1) (*endpoint)[i](1, 1) = C(1E-11);
    }
    const std::vector<C> before(endpoint->data, endpoint->data + endpoint->total_memory);
    options.extraction_abs = 1E-10;
    auto support = rr_detail::extract_endpoint_support<SGF, C>({site}, endpoint, SGF(0, 0), options);
    EXPECT_EQ(support.tensors[0]->data[0][0].second->shape[2], 0);
    EXPECT_EQ(support.tensors[0]->data[1][0].second->shape[2], 1);
    EXPECT_EQ(support.tensors[0]->data[2][0].second->shape[2], 1);
    EXPECT_NEAR(support.discarded_norms.at(SGF(1, 0)), 5E-12, 1E-25);
    for (int i = 0; i < 2; ++i) {
        const int q = info->quanta[i].get_bra(info->delta_quantum).n();
        const auto &left = support.tensors[0]->data[q][0].second;
        const auto &right = support.endpoint_coefficients[i];
        double error = 0;
        for (MKL_INT r = 0; r < dims[q]; ++r)
            for (MKL_INT c = 0; c < right->shape[1]; ++c) {
                C reconstructed = 0;
                for (MKL_INT k = 0; k < right->shape[0]; ++k)
                    reconstructed += left->data->at(r * right->shape[0] + k) * right->ref()(k, c);
                error = std::hypot(error, std::abs(reconstructed - endpoint->factor * (*endpoint)[i](r, c)));
            }
        EXPECT_NEAR(error, support.discarded_norms.at(SGF(q, 0)), 1E-14);
    }
    EXPECT_EQ(std::vector<C>(endpoint->data, endpoint->data + endpoint->total_memory), before);
    endpoint->deallocate();
    info->deallocate();
}
TEST_F(RRSpace, NativeCheckpointExtractionPreservesSingleAndMultiRootSources) {
    auto local = std::make_shared<StateInfo<SGF>>();
    local->allocate(2);
    local->quanta[0] = SGF(0, 0); local->quanta[1] = SGF(1, 0);
    local->n_states[0] = local->n_states[1] = 1;
    local->n_states_total = 2;
    const std::vector<std::shared_ptr<StateInfo<SGF>>> basis(4, local);
    auto bytes = [](const std::string &path) {
        std::ifstream stream(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    };
    for (int multi = 0; multi < 2; ++multi)
        for (int representation = 1; representation <= 4; ++representation) {
            const int dot = representation == 2 ? 2 : 1;
            const int center = representation == 4 ? 3 : 0;
            const std::string tag = "RR_SOURCE_" + std::to_string(multi) + "_" + std::to_string(representation);
            std::shared_ptr<MPSInfo<SGF>> info;
            std::shared_ptr<MPS<SGF, C>> source;
            if (multi) {
                info = std::make_shared<MultiMPSInfo<SGF>>(4, SGF(0, 0),
                    std::vector<SGF>{SGF(2, 0)}, basis);
                source = std::make_shared<MultiMPS<SGF, C>>(4, center, dot, 6);
            } else {
                info = std::make_shared<MPSInfo<SGF>>(4, SGF(0, 0), SGF(2, 0), basis);
                source = std::make_shared<MPS<SGF, C>>(4, center, dot);
            }
            info->tag = tag;
            info->set_bond_dimension(16);
            source->initialize(info);
            Random::rand_seed(371);
            source->random_canonicalize();
            source->save_mutable(); source->save_data(); info->save_mutable();
            source->deallocate(); info->deallocate_mutable();
            if (representation == 4) {
                info->load_mutable();
                source->flip_fused_form(center, std::make_shared<CG<SGF>>());
                source->save_data();
                info->deallocate_mutable();
            }
            std::vector<std::shared_ptr<SparseTensor<SGF, C>>> original_state;
            if (dot == 1) {
                UnfusedMPS<SGF, C> original(source);
                original_state = original.tensors;
                if (multi) original_state[center] = original.wfns[5][0];
            }
            if (representation >= 3) {
                // Completed two-site sweeps save a separated boundary center.
                source->dot = 2;
                source->canonical_form[center] = multi ? 'M' : 'C';
                if (representation == 4) source->center = 2;
                source->save_data();
            }
            std::map<std::string, std::string> before;
            for (int i = -1; i < 4; ++i)
                if (Parsing::file_exists(source->get_filename(i)))
                    before[source->get_filename(i)] = bytes(source->get_filename(i));
            for (int i = 0; i <= 4; ++i)
                for (bool left : {false, true})
                    before[info->get_filename(left, i)] = bytes(info->get_filename(left, i));
            if (multi) {
                auto mmps = std::dynamic_pointer_cast<MultiMPS<SGF, C>>(source);
                for (int r = 0; r < 6; ++r)
                    before[mmps->get_wfn_filename(r)] = bytes(mmps->get_wfn_filename(r));
            }
            auto support = rr_detail::extract_mps_support(source, multi ? 5 : 0, tag + "_WORK", options);
            RRSpaceIdentity identity;
            identity.orbital_basis_id = "checkpoint-test-orbitals";
            identity.parent_integral_id = "checkpoint-test-H";
            identity.projector_id = "checkpoint-test-SD";
            identity.native_build_id = "checkpoint-test-build";
            identity.internal_spinor_ids = {0, 1, 2};
            identity.n_elec = 2;
            auto space = RenormalizedResidueSpace<SGF, C>::extract(source, identity, tag,
                                                                   tag + "_ALL", options);
            ASSERT_EQ(space->sources.size(), multi ? 6U : 1U);
            if (multi) {
                auto mmps = std::dynamic_pointer_cast<MultiMPS<SGF, C>>(source);
                std::vector<std::shared_ptr<MPS<SGF, C>>> ss;
                for (int r = 0; r < 6; ++r)
                    ss.push_back(mmps->extract(r, tag + "_SPLIT_" + std::to_string(r))->make_single(
                        tag + "_SINGLE_" + std::to_string(r)));
                auto from_ss = RenormalizedResidueSpace<SGF, C>::extract_many(
                    ss, identity, tag + "_SS", tag + "_SS_WORK", options);
                space->require_compatible(*from_ss);
                ASSERT_EQ(from_ss->sources.size(), 6);
                auto losses = rr_detail::prefix_projection_losses(from_ss->tensors, space->tensors, SGF(0, 0));
                for (const auto &sector : losses)
                    for (double loss : sector.second) EXPECT_LT(loss, 1E-12);
                ss.back()->info->target = SGF(3, 0);
                EXPECT_THROW((RenormalizedResidueSpace<SGF, C>::extract_many(
                    ss, identity, tag + "_SS_BAD", tag + "_SS_BAD_WORK", options)), std::invalid_argument);
            }
            for (size_t r = 0; r < space->sources.size(); ++r) {
                EXPECT_EQ(space->sources[r].root_index, int(r));
                EXPECT_EQ(space->sources[r].endpoint_quanta.size(), 2);
                EXPECT_EQ(space->sources[r].schmidt_singular_values.size(), 2);
                for (const auto &sector : space->sources[r].projection_losses)
                    for (double loss : sector.second) EXPECT_LT(loss, 1E-12);
            }
            std::ostringstream saved(std::ios::binary | std::ios::out);
            space->save_data(saved);
            std::istringstream reload(saved.str(), std::ios::binary | std::ios::in);
            auto restored_space = RenormalizedResidueSpace<SGF, C>::load_data(reload, identity, saved.str().size());
            ASSERT_EQ(restored_space->sources.size(), space->sources.size());
            for (size_t r = 0; r < space->sources.size(); ++r) {
                EXPECT_EQ(restored_space->sources[r].schmidt_singular_values,
                          space->sources[r].schmidt_singular_values);
                EXPECT_EQ(restored_space->sources[r].extraction_discarded_norms,
                          space->sources[r].extraction_discarded_norms);
            }
            ASSERT_EQ(support.tensors.size(), 3);
            EXPECT_EQ(source->center, representation == 4 ? 2 : 0);
            EXPECT_EQ(source->dot, representation >= 3 ? 2 : dot);
            EXPECT_EQ(info->bond_dim, 16);
            EXPECT_EQ(support.endpoint_coefficients.size(), 2);
            if (dot == 1) {
                auto restored = support.tensors;
                auto terminal = std::make_shared<SparseTensor<SGF, C>>();
                terminal->data.resize(2);
                for (size_t i = 0; i < support.endpoint_quanta.size(); ++i) {
                    const SGF q = support.endpoint_quanta[i].get_bra(SGF(2, 0));
                    // Same wavefunction ket convention as forward_right_fused.
                    const int occupation = (-support.endpoint_quanta[i].get_ket()).n();
                    auto block = std::make_shared<GTensor<C>>(
                        std::vector<MKL_INT>{support.endpoint_coefficients[i]->shape[0], 1, 1});
                    *block->data = *support.endpoint_coefficients[i]->data;
                    terminal->data[occupation].push_back({{q, SGF(2, 0)}, block});
                }
                restored.push_back(terminal);
                // Compare full physical columns without assuming either state has unit norm.
                auto sum = rr_detail::direct_sum_prefixes<SGF, C>({original_state, restored}, SGF(0, 0));
                auto difference = std::make_shared<GTensor<C>>(std::vector<MKL_INT>{2, 1});
                difference->ref()(0, 0) = 1; difference->ref()(1, 0) = -1;
                RRRankOptions<double> exact;
                exact.dependency_abs = exact.dependency_rel = 0;
                auto residual = rr_detail::canonicalize_prefix(
                    rr_detail::transform_prefix_columns<SGF, C>(sum.tensors, {{SGF(2, 0), difference}}), exact);
                double norm = 0;
                for (const C &value : *residual.coordinates.at(SGF(2, 0))->data)
                    norm = std::hypot(norm, std::abs(value));
                EXPECT_LT(norm, 1E-12);
            }
            for (const auto &entry : support.discarded_norms) EXPECT_LT(entry.second, 1E-12);
            for (const auto &entry : before) EXPECT_EQ(bytes(entry.first), entry.second) << entry.first;
            EXPECT_THROW(rr_detail::extract_mps_support(source, 0, tag + "_WORK", options),
                         std::invalid_argument);
        }
    local->deallocate();
}
} // namespace
#endif
