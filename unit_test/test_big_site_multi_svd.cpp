/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include <gtest/gtest.h>

#if defined(_USE_BIG_SITE) && defined(_USE_SG) && defined(_USE_COMPLEX)

#include "dmrg/moving_environment.hpp"
#include <random>

using namespace block2;

namespace {
typedef complex<double> Complex;
typedef SparseMatrixGroup<SGF, Complex> Group;
typedef SparseMatrix<SGF, Complex> Matrix;
typedef MovingEnvironment<SGF, Complex, Complex> Environment;

struct AllocationProbe : StackAllocator<double> {
    size_t largest = 0;
    AllocationProbe(double *data, size_t size)
        : StackAllocator<double>(data, size) {}
    double *allocate(size_t n) override {
        largest = max(largest, n);
        return StackAllocator<double>::allocate(n);
    }
};

class BigSiteMultiSVD : public ::testing::Test {
  protected:
    shared_ptr<AllocationProbe> probe;
    void SetUp() override {
        const char *temporary = getenv("TMPDIR");
        ASSERT_NE(temporary, nullptr);
        frame_<double>() = make_shared<DataFrame<double>>(
            1 << 20, 1 << 26, string(temporary) + "/multi-svd-frame");
        auto stack = frame_<double>()->dallocs[0];
        probe = make_shared<AllocationProbe>(stack->data, stack->size);
        frame_<double>()->dallocs[0] = probe;
        frame_<double>()->activate(0);
        threading_() = make_shared<Threading>(ThreadingTypes::Global, 1);
    }
    void TearDown() override {
        EXPECT_EQ(ialloc_()->used, 0U);
        EXPECT_EQ(dalloc_<double>()->used, 0U);
        frame_<double>() = nullptr;
        probe = nullptr;
    }
    shared_ptr<SparseMatrixInfo<SGF>> make_info(int m = 3, int n = 7,
                                             int blocks = 2) {
        auto info = make_shared<SparseMatrixInfo<SGF>>();
        info->delta_quantum = SGF(3, 0);
        info->is_fermion = false;
        info->is_wavefunction = true;
        info->allocate(blocks);
        for (int i = 0; i < blocks; i++) {
            info->quanta[i] = SGF(3, 0).combine(SGF(i, 0), -SGF(3 - i, 0));
            info->n_states_bra[i] = m + i;
            info->n_states_ket[i] = n - 2 * i;
        }
        info->sort_blocks();
        return info;
    }
    vector<shared_ptr<Group>> make_roots(
        const shared_ptr<SparseMatrixInfo<SGF>> &info, bool degenerate = false) {
        mt19937 rng(1847);
        uniform_real_distribution<double> sample(-1, 1);
        vector<shared_ptr<Group>> roots(6);
        for (int r = 0; r < 6; r++) {
            roots[r] = make_shared<Group>();
            roots[r]->allocate({info});
            if (degenerate)
                roots[r]->data[r] = polar(1.0, r * 0.3);
            else {
                for (size_t i = 0; i < roots[r]->total_memory; i++)
                    roots[r]->data[i] = Complex(sample(rng), sample(rng));
                roots[r]->normalize();
            }
        }
        return roots;
    }
    vector<vector<Complex>> reconstruct(
        const vector<shared_ptr<Group>> &roots,
        const vector<shared_ptr<Group>> &centers,
        const shared_ptr<Matrix> &rotation, bool trace_right) {
        vector<vector<Complex>> result(roots.size());
        for (size_t r = 0; r < roots.size(); r++) {
            result[r].resize(roots[r]->total_memory);
            auto old = (*roots[r])[0], center = (*centers[r])[0];
            for (int b = 0; b < old->info->n; b++) {
                auto block = (*old)[b];
                int c = center->info->find_state(old->info->quanta[b]);
                auto out = GMatrix<Complex>(
                    result[r].data() + old->info->block_shifts[b], block.m, block.n);
                if (c == -1) continue;
                SGF q = trace_right
                            ? old->info->quanta[b].get_bra(old->info->delta_quantum)
                            : -old->info->quanta[b].get_ket();
                auto rot = (*rotation)[q];
                if (trace_right)
                    GMatrixFunctions<Complex>::multiply(rot, false, (*center)[c],
                                                        false, out, 1.0, 0.0);
                else
                    GMatrixFunctions<Complex>::multiply((*center)[c], false, rot,
                                                        false, out, 1.0, 0.0);
            }
        }
        return result;
    }
    void release(vector<shared_ptr<Group>> &centers,
                 const shared_ptr<Matrix> &rotation, bool trace_right) {
        if (!trace_right) {
            rotation->deallocate();
            rotation->info->deallocate();
        }
        for (int r = int(centers.size()) - 1; r >= 0; r--)
            centers[r]->deallocate();
        centers[0]->deallocate_infos();
        if (trace_right) {
            rotation->deallocate();
            rotation->info->deallocate();
        }
    }
    void compare(bool trace_right, int kept, const vector<double> &weights,
                 bool with_noise = false, bool degenerate = false) {
        SCOPED_TRACE(::testing::Message() << "trace_right=" << trace_right
                     << " kept=" << kept << " noise=" << with_noise);
        auto info = make_info();
        auto roots = make_roots(info, degenerate);
        shared_ptr<Group> noise;
        if (with_noise) {
            noise = make_shared<Group>();
            noise->allocate({info, info});
            for (size_t i = noise->offsets[1]; i < noise->total_memory; i++)
                noise->data[i] = Complex(sin(double(i)), cos(double(i * 3)));
            Environment::scale_perturbative_noise(
                0.05, NoiseTypes::ReducedPerturbative, noise);
        }
        auto dm = Environment::density_matrix_with_multi_target(
            SGF(0, 0), roots, weights, trace_right, 0.0, NoiseTypes::None);
        if (noise)
            OperatorFunctions<SGF, Complex>::trans_product(
                (*noise)[1], dm, trace_right, 0.0, NoiseTypes::None);
        for (int b = 0; b < info->n; b++) {
            auto a = (*(*roots[0])[0])[b];
            SGF q = trace_right ? info->quanta[b].get_bra(info->delta_quantum)
                               : -info->quanta[b].get_ket();
            auto rho = (*dm)[q];
            for (int i = 0; i < rho.m; i++)
                for (int j = 0; j < rho.n; j++) {
                    Complex expected = 0;
                    for (size_t r = 0; r < roots.size() + bool(noise); r++) {
                        auto x = r < roots.size() ? (*(*roots[r])[0])[b]
                                                 : (*(*noise)[1])[b];
                        double w = r < roots.size() ? weights[r] : 1.0;
                        for (int t = 0; t < (trace_right ? a.n : a.m); t++)
                            expected += w * (trace_right
                                ? x(i, t) * conj(x(j, t))
                                : conj(x(t, i)) * x(t, j));
                    }
                    EXPECT_LE(abs(rho(i, j) - expected), 1e-12);
                }
        }
        vector<shared_ptr<Group>> centers;
        shared_ptr<Matrix> rotation;
        vector<double> spectra;
        const auto trunc = TruncationTypes::KeepOne;
        vector<pair<int, int>> selected;
        double dm_error = Environment::truncate_density_matrix(
            dm, selected, kept, 0.0, false, spectra, trunc);
        vector<vector<Complex>> expected(roots.size());
        for (size_t r = 0; r < roots.size(); r++) {
            expected[r].resize(roots[r]->total_memory, 0);
            for (int b = 0; b < info->n; b++) {
                auto a = (*(*roots[r])[0])[b];
                SGF q = trace_right ? info->quanta[b].get_bra(info->delta_quantum)
                                   : -info->quanta[b].get_ket();
                int d = dm->info->find_state(q);
                auto vectors = (*dm)[d]; // Native eigs returns eigenvectors as rows.
                for (const auto &entry : selected) {
                    if (entry.first != d) continue;
                    int v = entry.second;
                    for (int i = 0; i < a.m; i++)
                        for (int j = 0; j < a.n; j++)
                            for (int t = 0; t < (trace_right ? a.m : a.n); t++)
                                expected[r][info->block_shifts[b] + i * a.n + j] +=
                                    trace_right
                                        ? vectors(v, i) * conj(vectors(v, t)) * a(t, j)
                                        : a(i, t) * vectors(v, t) * conj(vectors(v, j));
                }
            }
        }
        dm->deallocate();
        dm->info->deallocate();
        double svd_error = Environment::multi_split_wavefunction_svd(
            SGF(0, 0), roots, weights, kept, trace_right, false, centers,
            rotation, 0.0, true, spectra, trunc, noise);
        auto actual = reconstruct(roots, centers, rotation, trace_right);
        EXPECT_NEAR(svd_error, dm_error, 1e-12);
        double weighted_loss = 0;
        vector<double> physical_losses(roots.size(), 0);
        for (size_t r = 0; r < roots.size(); r++)
            for (size_t i = 0; i < actual[r].size(); i++) {
                const double loss = norm(actual[r][i] - roots[r]->data[i]);
                physical_losses[r] += loss;
                weighted_loss += weights[r] * loss;
                if (!degenerate || kept == -1)
                    EXPECT_LE(abs(actual[r][i] - expected[r][i]), 1e-12);
                if (kept == -1)
                    EXPECT_LE(abs(actual[r][i] - roots[r]->data[i]), 1e-12);
            }
        if (!with_noise)
            EXPECT_NEAR(weighted_loss, svd_error, 1e-12);
        for (size_t r = 0; r < roots.size(); r++)
            for (size_t s = 0; s < roots.size(); s++) {
                Complex original = 0, projected = 0, lost_overlap = 0;
                for (size_t i = 0; i < actual[r].size(); i++) {
                    original += conj(roots[r]->data[i]) * roots[s]->data[i];
                    projected += conj(actual[r][i]) * actual[s][i];
                    lost_overlap += conj(roots[r]->data[i] - actual[r][i]) *
                                    (roots[s]->data[i] - actual[s][i]);
                }
                EXPECT_LE(abs(original - projected - lost_overlap), 1e-12);
                EXPECT_LE(abs(original - projected),
                          sqrt(physical_losses[r] * physical_losses[s]) + 1e-12);
                if (kept == -1)
                    EXPECT_LE(abs(original - projected), 1e-12);
            }
        release(centers, rotation, trace_right);
        if (noise) noise->deallocate();
        for (int r = int(roots.size()) - 1; r >= 0; r--)
            roots[r]->deallocate();
        info->deallocate();
    }
};

TEST_F(BigSiteMultiSVD, ComplexWeightedDensityAndFullGram) {
    for (bool trace_right : {false, true})
        for (int kept : {-1, 3})
            for (const auto &weights : {vector<double>(6, 1.0 / 6),
                                       vector<double>{0.1, 0.2, 0.3, 0.4, 0, 1e-30}})
                compare(trace_right, kept, weights);
}

TEST_F(BigSiteMultiSVD, ReducedPerturbativeDirectionsMatchDensity) {
    for (bool trace_right : {false, true})
        for (int kept : {-1, 3})
            compare(trace_right, kept, {0.05, 0.1, 0.15, 0.2, 0.2, 0.3}, true);
}

TEST_F(BigSiteMultiSVD, DegenerateSharedSpacePreservesUnweightedRoots) {
    for (bool trace_right : {false, true})
        compare(trace_right, -1, vector<double>(6, 1.0 / 6), false, true);
}

TEST_F(BigSiteMultiSVD, WideEndpointDoesNotAllocateSquareDensity) {
    const int external_dimension = 2048;
    auto info = make_info(2, external_dimension, 1);
    auto roots = make_roots(info);
    vector<shared_ptr<Group>> centers;
    shared_ptr<Matrix> rotation;
    vector<double> spectra;
    probe->largest = 0;
    Environment::multi_split_wavefunction_svd(
        SGF(0, 0), roots, vector<double>(6, 1.0 / 6), 8, false, false,
        centers, rotation, 0.0, false, spectra);
    EXPECT_LT(probe->largest, size_t(external_dimension) * external_dimension);
    EXPECT_LE(probe->largest, size_t(2 * 6 * 2 * external_dimension));
    release(centers, rotation, false);
    for (int r = int(roots.size()) - 1; r >= 0; r--) roots[r]->deallocate();
    info->deallocate();
}

TEST_F(BigSiteMultiSVD, NormalizeEachUnweightedRootAfterTruncation) {
    for (bool trace_right : {false, true}) {
        auto info = make_info();
        auto roots = make_roots(info);
        vector<shared_ptr<Group>> centers;
        shared_ptr<Matrix> rotation;
        vector<double> spectra;
        Environment::multi_split_wavefunction_svd(
            SGF(0, 0), roots, {0.1, 0.2, 0.3, 0.4, 0, 1e-30}, 3,
            trace_right, true, centers, rotation, 0.0, false, spectra,
            TruncationTypes::KeepOne);
        for (const auto &root : centers)
            EXPECT_NEAR(root->norm(), 1.0, 1e-12);
        release(centers, rotation, trace_right);
        for (int r = int(roots.size()) - 1; r >= 0; r--) roots[r]->deallocate();
        info->deallocate();
    }
}

TEST_F(BigSiteMultiSVD, EconomySVDPreservesAllSixRootsAndFullGramAbs1eMinus12) {
    for (bool trace_right : {false, true}) {
        auto info = make_info(trace_right ? 97 : 3, trace_right ? 3 : 97, 1);
        auto roots = make_roots(info);
        vector<shared_ptr<Group>> centers;
        shared_ptr<Matrix> rotation;
        vector<double> spectra;
        Environment::multi_split_wavefunction_svd(
            SGF(0, 0), roots, {0.05, 0.1, 0.2, 0.25, 0.4 - 1e-8, 1e-8},
            -1, trace_right, false, centers, rotation, 0.0, false, spectra);
        auto actual = reconstruct(roots, centers, rotation, trace_right);
        for (size_t r = 0; r < roots.size(); r++) {
            for (size_t i = 0; i < actual[r].size(); i++)
                EXPECT_LE(abs(actual[r][i] - roots[r]->data[i]), 1e-12);
            for (size_t s = 0; s < roots.size(); s++) {
                Complex original = 0, projected = 0;
                for (size_t i = 0; i < actual[r].size(); i++) {
                    original += conj(roots[r]->data[i]) * roots[s]->data[i];
                    projected += conj(actual[r][i]) * actual[s][i];
                }
                EXPECT_LE(abs(original - projected), 1e-12);
            }
        }
        release(centers, rotation, trace_right);
        for (int r = int(roots.size()) - 1; r >= 0; r--)
            roots[r]->deallocate();
        info->deallocate();
    }
}

TEST_F(BigSiteMultiSVD, NativeMultiDensityMatchesSingleSharedRotationAbs1eMinus12) {
    for (bool trace_right : {false, true}) {
        auto info = make_info();
        auto roots = make_roots(info);
        const vector<double> weights = {0.1, 0.2, 0.1, 0.25, 0.2, 0.15};
        vector<double> spectra;
        auto dm = Environment::density_matrix_with_multi_target(
            SGF(0, 0), roots, weights, trace_right, 0.0, NoiseTypes::None);
        shared_ptr<Matrix> left, right;
        double single_error = Environment::split_density_matrix(
            dm, (*roots[0])[0], 3, trace_right, false, left, right, 0.0,
            false, spectra, TruncationTypes::KeepOne);
        auto center = trace_right ? right : left;
        auto borrowed = make_shared<Group>();
        borrowed->allocate({center->info}, center->data);
        auto expected = reconstruct({roots[0]}, {borrowed},
                                     trace_right ? left : right, trace_right);
        right->deallocate();
        left->deallocate();
        right->info->deallocate();
        left->info->deallocate();
        dm->deallocate();
        dm->info->deallocate();
        dm = Environment::density_matrix_with_multi_target(
            SGF(0, 0), roots, weights, trace_right, 0.0, NoiseTypes::None);
        vector<shared_ptr<Group>> centers;
        shared_ptr<Matrix> rotation;
        double multi_error = Environment::multi_split_density_matrix(
            dm, roots, 3, trace_right, false, centers, rotation, 0.0,
            false, spectra, TruncationTypes::KeepOne);
        auto actual = reconstruct(roots, centers, rotation, trace_right);
        EXPECT_NEAR(single_error, multi_error, 1e-12);
        double max_error = 0;
        for (size_t i = 0; i < actual[0].size(); i++)
            max_error = max(max_error, abs(actual[0][i] - expected[0][i]));
        cout << "native multi versus single density projection: trace_right="
             << trace_right << " max_abs_error=" << max_error << endl;
        EXPECT_LE(max_error, 1e-12);
        release(centers, rotation, trace_right);
        dm->deallocate();
        dm->info->deallocate();
        for (int r = int(roots.size()) - 1; r >= 0; r--)
            roots[r]->deallocate();
        info->deallocate();
    }
}

TEST_F(BigSiteMultiSVD, InvalidWeightsFailBeforeAllocation) {
    auto info = make_info();
    auto roots = make_roots(info);
    vector<shared_ptr<Group>> centers;
    shared_ptr<Matrix> rotation;
    vector<double> spectra;
    for (const auto &weights : {vector<double>{1}, vector<double>(6, 0),
                               vector<double>{1, 1, 1, 1, 1, -1},
                               vector<double>(6, numeric_limits<double>::infinity())})
        EXPECT_THROW(Environment::multi_split_wavefunction_svd(
            SGF(0, 0), roots, weights, 3, false, false, centers, rotation,
            0.0, false, spectra), invalid_argument);
    for (int r = int(roots.size()) - 1; r >= 0; r--) roots[r]->deallocate();
    info->deallocate();
}
} // namespace

#endif
