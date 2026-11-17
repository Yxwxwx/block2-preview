/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <gtest/gtest.h>
#if defined(_USE_SG) && defined(_USE_COMPLEX)
#include "dmrg/rr_mrci.hpp"

using namespace block2;
namespace {
typedef std::complex<double> C;

TEST(RRMRCI, StreamedDiagnosticsUseRayleighAndTrueResidual) {
    threading_() = std::make_shared<Threading>(ThreadingTypes::Global, 1);
    RRMRCIOptions<double> options;
    options.memory_limit_bytes = 1 << 20;
    options.validate(6);
    std::vector<C> data(36);
    std::vector<GMatrix<C>> roots;
    for (int i = 0; i < 6; ++i) {
        data[i * 6 + i] = std::polar(1.0, 0.2 * i);
        roots.push_back(GMatrix<C>(data.data() + i * 6, 6, 1));
    }
    int calls = 0;
    auto diagonal = [&calls](const GMatrix<C> &a, const GMatrix<C> &b) {
        ++calls;
        for (int j = 0; j < 6; ++j) b(j, 0) = (j - 3.25) * a(j, 0);
    };
    auto result = rr_diagnostics<C>(roots, diagonal, options);
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(calls, 6);
    EXPECT_EQ(result.diagnostic_matvecs, 6);
    EXPECT_LT(result.gram_error, 1E-14);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(result.energies[i], i - 3.25, 1E-14);
        EXPECT_LT(result.residual_norms[i], 1E-14);
    }
    data[0] = data[1] = 1 / std::sqrt(2.0);
    result = rr_diagnostics<C>(roots, diagonal, options);
    EXPECT_FALSE(result.converged);
    EXPECT_NEAR(result.energies[0], -2.75, 1E-14);
    EXPECT_NEAR(result.residual_norms[0], 0.5, 1E-14);
    EXPECT_GT(result.gram_error, 0.7);
    // A constant shift changes Rayleigh values, not residuals.
    auto shifted = [&diagonal](const GMatrix<C> &a, const GMatrix<C> &b) {
        diagonal(a, b);
        GMatrixFunctions<C>::iadd(b, a, C(100));
    };
    auto shift_result = rr_diagnostics<C>(roots, shifted, options);
    EXPECT_NEAR(shift_result.energies[0] - result.energies[0], 100, 1E-13);
    EXPECT_NEAR(shift_result.residual_norms[0], result.residual_norms[0], 1E-13);
    auto nonhermitian = [](const GMatrix<C> &a, const GMatrix<C> &b) {
        GMatrixFunctions<C>::iadd(b, a, C(0, 1));
    };
    auto bad = rr_diagnostics<C>(roots, nonhermitian, options);
    EXPECT_FALSE(bad.converged);
    EXPECT_GT(bad.hermiticity_error, 1.9);
}

TEST(RRMRCI, RejectInvalidIterationAndToleranceBudgets) {
    RRMRCIOptions<double> options;
    EXPECT_THROW(options.validate(6), std::invalid_argument);
    options.memory_limit_bytes = 1 << 20;
    EXPECT_NO_THROW(options.validate(6));
    options.max_iter = 0;
    EXPECT_THROW(options.validate(6), std::invalid_argument);
    options.max_iter = std::numeric_limits<int>::max();
    EXPECT_THROW(options.validate(6), std::invalid_argument);
    options.max_iter = 1;
    options.residual_tol = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(options.validate(6), std::invalid_argument);
}
} // namespace
#endif
