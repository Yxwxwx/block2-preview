/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include <gtest/gtest.h>

#if defined(_USE_BIG_SITE) && defined(_USE_SG) && defined(_USE_COMPLEX)

#include "big_site/spinor_fock_big_site.hpp"
#include "big_site/qc_hamiltonian_big_site.hpp"
#include "big_site/sweep_algorithm_big_site.hpp"
#include "dmrg/qc_mpo.hpp"
#include "dmrg/mpo_simplification.hpp"
#include "dmrg/qc_rule.hpp"

// Debugger-only call counters use these test-owned scopes, never production hooks.
bool block2_test_noise_oracle_active = false;
bool block2_test_noise_only_active = false;
bool block2_test_bigsite_endpoint_active = false;

using namespace block2;

namespace {
template <typename FL> FL test_value(double real, double imag) { return FL(real); }
template <> complex<double> test_value(double real, double imag) {
    return complex<double>(real, imag);
}

template <typename FL>
shared_ptr<HamiltonianQC<SGF, FL>> make_hamiltonian(
    const shared_ptr<FCIDUMP<FL>> &ints, bool bigsite) {
    EXPECT_FALSE(bigsite);
    return make_shared<HamiltonianQC<SGF, FL>>(
        SGF(0, 0), 6, vector<uint8_t>(6, 0), ints);
}
template <>
shared_ptr<HamiltonianQC<SGF, complex<double>>> make_hamiltonian(
    const shared_ptr<FCIDUMP<complex<double>>> &ints, bool bigsite) {
    if (!bigsite)
        return make_shared<HamiltonianQC<SGF, complex<double>>>(
            SGF(0, 0), 6, vector<uint8_t>(6, 0), ints);
    auto right = make_shared<SpinorFockBigSite<complex<double>>>(
        6, 3, true, ints, vector<uint8_t>(6, 0));
    return make_shared<HamiltonianQCBigSite<SGF, complex<double>>>(
        SGF(0, 0), 6, vector<uint8_t>(6, 0), ints, nullptr, right);
}

template <typename FL> struct NoiseOnlyProbe : DMRGBigSite<SGF, FL, FL> {
    typedef DMRG<SGF, FL, FL> Solver;
    typedef DMRGBigSite<SGF, FL, FL> Base;
    typedef SparseMatrixGroup<SGF, FL> Group;
    typedef tuple<vector<typename Solver::FPLS>, int, size_t, double> Result;
    typedef vector<vector<pair<SGF, double>>> Quanta;
    typedef vector<vector<FL>> Data;
    Data before, expected_noise;
    vector<FL> expected_factors;
    vector<vector<SGF>> expected_quanta;
    vector<double> original_weights;
    bool forward = false, fuse_left = false;
    int site = 0, dot = 0, checked = 0;
    using Base::Base;

    static Data data(const vector<shared_ptr<Group>> &groups) {
        Data result;
        for (auto &group : groups)
            result.emplace_back(group->data, group->data + group->total_memory);
        return result;
    }
    struct Callback : CallbackKernel {
        NoiseOnlyProbe *probe;
        explicit Callback(NoiseOnlyProbe *probe) : probe(probe) {}
        void compute(const string &name, int) const override {
            if (!block2_test_noise_only_active) return;
            auto eff = probe->current_multi_eff_ham;
            if (name == "DMRG::sweep::iter.eff_ham") {
                probe->before = data(eff->ket);
            } else if (name == "DMRG::sweep::iter.eff_ham.end") {
                EXPECT_EQ(probe->before, data(eff->ket));
                auto mps = dynamic_pointer_cast<MultiMPS<SGF, FL>>(probe->me->ket);
                EXPECT_EQ(probe->original_weights, mps->weights);
                block2_test_noise_oracle_active = true;
                auto noise = eff->perturbative_noise(
                    probe->forward, probe->site, probe->site + probe->dot - 1,
                    probe->dot == 2 ? FuseTypes::FuseLR
                        : (probe->fuse_left ? FuseTypes::FuseL : FuseTypes::FuseR),
                    mps->info, mps->weights, probe->noise_type, probe->me->para_rule);
                block2_test_noise_oracle_active = false;
                probe->expected_noise = data({noise});
                probe->expected_factors.clear();
                probe->expected_quanta.clear();
                for (int i = 0; i < noise->n; i++) {
                    auto matrix = (*noise)[i];
                    probe->expected_factors.push_back(matrix->factor);
                    probe->expected_quanta.emplace_back(
                        matrix->info->quanta, matrix->info->quanta + matrix->info->n);
                }
                noise->deallocate();
                noise->deallocate_infos();
            }
        }
    };
    void begin(bool direction, bool fuse, int i, int ndot) {
        block2_test_noise_only_active = this->davidson_soft_max_iter == 0;
        if (!block2_test_noise_only_active) return;
        forward = direction; fuse_left = fuse; site = i; dot = ndot;
        original_weights = dynamic_pointer_cast<MultiMPS<SGF, FL>>(this->me->ket)->weights;
    }
    void check(const Result &result, const shared_ptr<Group> &noise,
               const Quanta &quanta) {
        if (!block2_test_noise_only_active) return;
        ASSERT_NE(noise, nullptr);
        EXPECT_EQ(expected_noise, data({noise}));
        EXPECT_EQ(expected_factors.size(), size_t(noise->n));
        for (int i = 0; i < noise->n; i++) {
            auto matrix = (*noise)[i];
            EXPECT_EQ(expected_factors[i], matrix->factor);
            EXPECT_EQ(expected_quanta[i], vector<SGF>(
                matrix->info->quanta, matrix->info->quanta + matrix->info->n));
        }
        auto mps = dynamic_pointer_cast<MultiMPS<SGF, FL>>(this->me->ket);
        EXPECT_EQ(before, data(mps->wfns)); // After native noise, before decomposition.
        EXPECT_EQ(original_weights, mps->weights);
        EXPECT_EQ(get<1>(result), 0);
        EXPECT_EQ(get<2>(result), 0U);
        EXPECT_EQ(get<3>(result), 0.0);
        EXPECT_EQ(get<0>(result).size(), size_t(mps->nroots));
        EXPECT_EQ(quanta.size(), size_t(mps->nroots));
        for (double energy : get<0>(result)) EXPECT_TRUE(isinf(energy) && energy > 0);
        for (auto &q : quanta) EXPECT_TRUE(q.empty());
        EXPECT_GT(GMatrixFunctions<FL>::norm(
            GMatrix<FL>(noise->data, noise->total_memory, 1)), 0.0);
        checked++;
        block2_test_noise_only_active = false;
    }
    Result multi_one_dot_eigs_and_perturb(bool direction, bool fuse, int i,
            double threshold, double noise, shared_ptr<Group> &pket,
            Quanta &quanta) override {
        begin(direction, fuse, i, 1);
        auto result = Solver::multi_one_dot_eigs_and_perturb(
            direction, fuse, i, threshold, noise, pket, quanta);
        check(result, pket, quanta);
        return result;
    }
    Result multi_two_dot_eigs_and_perturb(bool direction, int i,
            double threshold, double noise, shared_ptr<Group> &pket,
            Quanta &quanta) override {
        begin(direction, true, i, 2);
        auto result = Solver::multi_two_dot_eigs_and_perturb(
            direction, i, threshold, noise, pket, quanta);
        check(result, pket, quanta);
        return result;
    }
    typename Solver::Iteration blocking(int i, bool direction, ubond_t m,
                                       double noise, double threshold) override {
        block2_test_bigsite_endpoint_active = this->last_site_svd && !direction &&
            (i == this->me->n_sites - (this->last_site_1site ? 2 : 1));
        auto result = Base::blocking(i, direction, m, noise, threshold);
        block2_test_bigsite_endpoint_active = false;
        return result;
    }
};

template <typename FL> class NativeMultiNoiseOnly : public ::testing::Test {
  protected:
    void SetUp() override {
        const char *temporary = getenv("TMPDIR");
        ASSERT_NE(temporary, nullptr);
        frame_<double>() = make_shared<DataFrame<double>>(
            1 << 20, 1 << 27, string(temporary) + "/noise-only-native");
        frame_<double>()->use_main_stack = false;
        threading_() = make_shared<Threading>(ThreadingTypes::Global, 1);
    }
    void TearDown() override {
        callback_() = make_shared<CallbackKernel>();
        EXPECT_FALSE(block2_test_noise_oracle_active);
        EXPECT_FALSE(block2_test_noise_only_active);
        EXPECT_FALSE(block2_test_bigsite_endpoint_active);
        frame_<double>()->activate(0);
        EXPECT_EQ(ialloc_()->used, 0U);
        EXPECT_EQ(dalloc_<double>()->used, 0U);
        frame_<double>() = nullptr;
    }
    void run(int dot, int nroots, bool bigsite) {
        const int k = 6;
        vector<FL> h(k * k), g(k * k * k * k);
        for (int p = 0; p < k; p++)
            for (int q = 0; q < k; q++) {
                h[p * k + q] = test_value<FL>(
                    -0.1 / (1 + abs(p - q)) - (p == q ? p : 0),
                    0.03 * (p - q) / (1 + abs(p - q)));
                for (int r = 0; r < k; r++)
                    for (int s = 0; s < k; s++)
                        g[((p * k + q) * k + r) * k + s] =
                            0.02 * test_value<FL>(1.0, 0.1 * (p - q)) *
                            test_value<FL>(1.0, 0.1 * (r - s)) /
                            FL((1 + abs(p - q)) * (1 + abs(r - s)));
            }
        auto ints = make_shared<FCIDUMP<FL>>();
        ints->initialize_su2(k, 3, 0, 1, 0.17, h.data(), h.size(), g.data(), g.size());
        ints->set_orb_sym(vector<uint8_t>(k, 0));
        auto hamil = make_hamiltonian(ints, bigsite);
        const int nsites = hamil->n_sites;
        shared_ptr<MPO<SGF, FL>> mpo = make_shared<MPOQC<SGF, FL>>(hamil, QCTypes::NC);
        mpo = make_shared<SimplifiedMPO<SGF, FL>>(mpo,
            make_shared<NoTransposeRule<SGF, FL>>(make_shared<RuleQC<SGF, FL>>()),
            true, true, OpNamesSet({OpNames::R, OpNames::RD}));
        auto info = make_shared<MultiMPSInfo<SGF>>(nsites, SGF(0, 0),
            vector<SGF>{SGF(3, 0)}, hamil->basis);
        info->tag = "NOISE";
        info->set_bond_dimension(64);
        auto ket = make_shared<MultiMPS<SGF, FL>>(nsites, 0, dot, nroots);
        ket->initialize(info);
        Random::rand_seed(84);
        ket->random_canonicalize();
        for (int r = 0; r < nroots; r++) {
            ket->wfns[r]->normalize();
            ket->weights[r] = 2.0 * (r + 1) / (nroots * (nroots + 1));
        }
        ket->save_mutable(); info->save_mutable();
        auto me = make_shared<MovingEnvironment<SGF, FL, FL>>(mpo, ket, ket, "NOISE");
        me->init_environments(false);
        me->prepare();
        auto solver = make_shared<NoiseOnlyProbe<FL>>(me, vector<ubond_t>{64}, vector<double>{1e-5});
        solver->noise_type = NoiseTypes::ReducedPerturbative;
        solver->cutoff = 0;
        solver->iprint = 0;
        solver->davidson_soft_max_iter = 0;
        callback_() = make_shared<typename NoiseOnlyProbe<FL>::Callback>(solver.get());
        if (bigsite) {
            solver->last_site_1site = dot == 2;
            solver->last_site_svd = true;
            solver->exclude_skipped_energy = true;
            solver->decomp_last_site = false;
            solver->trunc_type = solver->trunc_type | TruncationTypes::KeepOne;
            solver->davidson_soft_max_iter = -1;
            solver->davidson_conv_thrds = {1e-20, 1e-20};
            const auto saved_roots = NoiseOnlyProbe<FL>::data(ket->wfns);
            const int saved_center = ket->center;
            solver->sweep_start_site = nsites - dot;
            EXPECT_THROW(solver->blocking(nsites - dot, false, 64, 1e-5, 1e-20),
                         runtime_error);
            solver->sweep_start_site = 0;
            solver->sweep_end_site = nsites - 1;
            EXPECT_THROW(solver->blocking(0, true, 64, 1e-5, 1e-20), runtime_error);
            solver->sweep_end_site = nsites;
            solver->davidson_soft_max_iter = 0;
            EXPECT_THROW(solver->blocking(0, true, 64, 0, 1e-20), runtime_error);
            EXPECT_EQ(saved_roots, NoiseOnlyProbe<FL>::data(ket->wfns));
            EXPECT_EQ(ket->center, saved_center);
            EXPECT_EQ(ket->dot, dot);
            solver->davidson_soft_max_iter = -1;
            solver->solve(2, true, 0);
            for (auto &sweep : solver->energies)
                for (double energy : sweep) EXPECT_TRUE(isfinite(energy));
        } else {
            auto skipped = solver->blocking(0, true, 64, 1e-5, 1e-20);
            for (int i = 1; i <= 2; i++) {
                solver->davidson_soft_max_iter = i == 1 ? -1 : 1000;
                auto genuine = solver->blocking(i, true, 64, 0, 1e-20);
                EXPECT_GT(genuine.ndav, 0);
            }
        }
        EXPECT_EQ(solver->checked, 1);
        callback_() = make_shared<CallbackKernel>();
        ket->load_mutable(); ket->deallocate();
        info->deallocate_mutable(); info->deallocate();
        me->remove_partition_files();
        mpo->deallocate(); hamil->deallocate(); ints->deallocate();
    }
};
typedef ::testing::Types<double, complex<double>> NoiseScalars;
TYPED_TEST_CASE(NativeMultiNoiseOnly, NoiseScalars);
TYPED_TEST(NativeMultiNoiseOnly, CleanRootsNativeNoiseOracleBothHelpers) {
    for (int dot : {1, 2})
        for (int roots : {1, 2, 6}) this->run(dot, roots, false);
}
class NativeComplexNoiseEndpoint : public NativeMultiNoiseOnly<complex<double>> {};
TEST_F(NativeComplexNoiseEndpoint, NoiseOracleAndRootsBeforeSharedSVD) {
    this->run(2, 6, true);
}
} // namespace

#endif
