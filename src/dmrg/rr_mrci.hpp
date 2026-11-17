/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */
#pragma once

#include "moving_environment.hpp"
#include <limits>
#include <stdexcept>

namespace block2 {

template <typename FP> struct RRMRCIOptions {
    FP residual_tol = FP(1E-9), gram_tol = FP(1E-10), hermiticity_tol = FP(1E-10);
    int max_iter = 300, davidson_min_space = 12, davidson_max_space = 36, iprint = 0;
    size_t memory_limit_bytes = 0;

    void validate(int nroots) const {
        for (FP x : {residual_tol, gram_tol, hermiticity_tol})
            if (!std::isfinite(x) || x <= FP(0))
                throw std::invalid_argument("RR solver tolerances must be finite and positive");
        if (residual_tol * residual_tol == FP(0) || nroots < 1 || max_iter < 1 ||
            max_iter == std::numeric_limits<int>::max() || davidson_min_space < nroots ||
            davidson_max_space <= davidson_min_space ||
            davidson_max_space < nroots + nroots / 2 || !memory_limit_bytes)
            throw std::invalid_argument("Invalid RR iteration, Davidson space or memory budget");
    }
};

template <typename FL> struct RRMRCIResult {
    typedef typename GMatrix<FL>::FP FP;
    std::vector<FP> energies, residual_norms, norms;
    std::vector<FL> gram, projected_hamiltonian;
    FP gram_error = 0, hermiticity_error = 0;
    bool converged = false;
    int iterations = 0, diagnostic_matvecs = 0;
    size_t dimension = 0, workspace_estimate_bytes = 0, solver_flops = 0;
    double environment_seconds = 0, solver_seconds = 0, diagnostic_seconds = 0;
};

// Stream one H|root> at a time; never form the full endpoint Hamiltonian.
template <typename FL, typename Matvec>
RRMRCIResult<FL> rr_diagnostics(const std::vector<GMatrix<FL>> &roots,
                              const Matvec &matvec, const RRMRCIOptions<typename GMatrix<FL>::FP> &opt) {
    typedef typename GMatrix<FL>::FP FP;
    RRMRCIResult<FL> result;
    if (roots.empty() || roots[0].size() == 0)
        throw std::invalid_argument("RR diagnostics require nonempty roots");
    const size_t nr = roots.size(), dim = roots[0].size();
    for (const auto &root : roots)
        if (root.size() != dim)
            throw std::invalid_argument("RR root dimensions differ");
    result.dimension = dim;
    result.gram.resize(nr * nr);
    result.projected_hamiltonian.resize(nr * nr);
    std::vector<FL> work(dim);
    GMatrix<FL> sigma(work.data(), roots[0].m, roots[0].n);
    result.converged = true;
    for (size_t i = 0; i < nr; ++i) {
        for (size_t j = 0; j < nr; ++j) {
            FL value = GMatrixFunctions<FL>::complex_dot(roots[j], roots[i]);
            if (!std::isfinite(std::abs(value)))
                throw std::runtime_error("Nonfinite RR root overlap");
            result.gram[j * nr + i] = value;
            result.gram_error = std::max(result.gram_error, std::abs(value - FL(i == j)));
        }
        const FP normsq = xreal<FL>(result.gram[i * nr + i]);
        if (normsq <= FP(0)) throw std::runtime_error("Zero RR root norm");
        result.norms.push_back(std::sqrt(normsq));
        std::fill(work.begin(), work.end(), FL(0));
        matvec(roots[i], sigma);
        ++result.diagnostic_matvecs;
        for (size_t j = 0; j < nr; ++j)
            result.projected_hamiltonian[j * nr + i] =
                GMatrixFunctions<FL>::complex_dot(roots[j], sigma);
        const FP energy = xreal<FL>(result.projected_hamiltonian[i * nr + i]) / normsq;
        GMatrixFunctions<FL>::iadd(sigma, roots[i], FL(-energy));
        const FP residual = GMatrixFunctions<FL>::norm(sigma) / std::sqrt(normsq);
        if (!std::isfinite(energy) || !std::isfinite(residual))
            throw std::runtime_error("Nonfinite RR energy or residual");
        result.energies.push_back(energy);
        result.residual_norms.push_back(residual);
        result.converged = result.converged && residual <= opt.residual_tol;
    }
    for (size_t i = 0; i < nr; ++i)
        for (size_t j = 0; j < nr; ++j) {
            FP error = std::abs(result.projected_hamiltonian[i * nr + j] -
                               xconj<FL>(result.projected_hamiltonian[j * nr + i]));
            if (!std::isfinite(error)) throw std::runtime_error("Nonfinite RR projected Hamiltonian");
            result.hermiticity_error = std::max(result.hermiticity_error, error);
        }
    result.converged = result.converged && result.gram_error <= opt.gram_tol &&
                       result.hermiticity_error <= opt.hermiticity_tol;
    return result;
}

template <typename S, typename FL>
RRMRCIResult<FL> solve_rr_mrci(const std::shared_ptr<MPO<S, FL>> &mpo,
                             const std::shared_ptr<MultiMPS<S, FL>> &ket,
                             const RRMRCIOptions<typename GMatrix<FL>::FP> &opt,
                             const std::string &environment_tag) {
    static_assert(std::is_same<S, SGF>::value && std::is_same<FL, std::complex<double>>::value,
                  "Initial RR solver supports native SGF complex128 only");
    typedef typename GMatrix<FL>::FP FP;
    typedef EffectiveHamiltonian<S, FL, MultiMPS<S, FL>> Effective;
    if (!mpo || !ket || !ket->info || ket->dot != 1 || ket->center != ket->n_sites - 1 ||
        ket->n_sites < 2 || mpo->n_sites != ket->n_sites || environment_tag.empty() ||
        ket->canonical_form != std::string(ket->n_sites - 1, 'L') + "T")
        throw std::invalid_argument("RR solve requires a fixed left prefix and right-fused endpoint");
    opt.validate(ket->nroots);
    if (!std::isfinite(std::abs(mpo->const_e)) || std::abs(std::imag(mpo->const_e)) > opt.hermiticity_tol)
        throw std::invalid_argument("RR Hamiltonian constant must be finite and real");
    std::shared_ptr<MovingEnvironment<S, FL, FL>> me;
    std::shared_ptr<Effective> heff;
    bool loaded = false, prepared = false;
    Timer timer;
    try {
        ket->load_wavefunction(ket->center);
        loaded = true;
        const size_t dim = ket->wfns[0]->total_memory;
        const size_t max_space = static_cast<size_t>(opt.davidson_max_space);
        // Cover basis/sigma, roots, diagonal and diagnostic workspace before allocating H_eff.
        const size_t vectors = 2 * max_space + static_cast<size_t>(ket->nroots) + 4;
        if (!dim || dim < static_cast<size_t>(ket->nroots) ||
            dim > static_cast<size_t>(std::numeric_limits<MKL_INT>::max()) / max_space ||
            dim > opt.memory_limit_bytes / sizeof(FL) / vectors)
            throw std::runtime_error("RR endpoint workspace exceeds memory or BLAS index limit");
        const size_t estimate = dim * sizeof(FL) * vectors;
        timer.get_time();
        me = std::make_shared<MovingEnvironment<S, FL, FL>>(mpo, ket, ket, environment_tag);
        me->init_environments(opt.iprint >= 2);
        heff = me->multi_eff_ham(FuseTypes::FuseR, true, true);
        const double environment_seconds = timer.get_time();
        const auto raw = heff->eigs(nullptr, opt.iprint >= 2, opt.residual_tol * opt.residual_tol,
            FP(0), opt.max_iter + 1, opt.max_iter, opt.davidson_min_space, opt.davidson_max_space,
            DavidsonTypes::Normal, -static_cast<FP>(std::real(mpo->const_e)), me->para_rule);
        std::vector<GMatrix<FL>> roots;
        for (const auto &root : ket->wfns)
            roots.push_back(GMatrix<FL>(root->data, static_cast<MKL_INT>(dim), 1));
        timer.get_time();
        heff->precompute();
        prepared = true;
        auto matvec = [&heff](const GMatrix<FL> &a, const GMatrix<FL> &b) {
            if (heff->tf->opf->seq->mode == SeqTypes::Auto ||
                (heff->tf->opf->seq->mode & SeqTypes::Tasked))
                heff->tf->operator()(a, b, FL(1));
            else (*heff)(a, b, 0, FL(1));
        };
        auto result = rr_diagnostics<FL>(roots, matvec, opt);
        heff->post_precompute();
        prepared = false;
        result.diagnostic_seconds = timer.get_time();
        result.environment_seconds = environment_seconds;
        result.iterations = std::get<1>(raw);
        result.solver_flops = std::get<2>(raw);
        result.solver_seconds = std::get<3>(raw);
        result.workspace_estimate_bytes = estimate;
        for (auto &energy : result.energies)
            energy = static_cast<FP>(energy + std::real(mpo->const_e));
        heff->deallocate();
        heff = nullptr;
        if (result.converged) {
            ket->save_wavefunction(ket->center);
            ket->save_data();
        }
        ket->unload_wavefunction(ket->center);
        loaded = false;
        me->remove_partition_files();
        return result;
    } catch (...) {
        if (prepared) heff->post_precompute();
        if (heff) heff->deallocate();
        if (loaded) ket->unload_wavefunction(ket->center);
        if (me) me->remove_partition_files();
        throw;
    }
}

} // namespace block2
