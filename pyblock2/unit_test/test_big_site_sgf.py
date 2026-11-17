# block2: Efficient MPO implementation of quantum chemistry DMRG
# Copyright (C) 2026 block2 contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Small independent fermion-word oracles for the native spinor BigSite."""

from collections import Counter
import json
import re
import subprocess
import sys
import textwrap

import block2
import numpy as np
import pytest

from pyblock2.algebra.core import MPS, SubTensor, Tensor
from pyblock2.algebra.io import MPSTools
from pyblock2.driver.core import DMRGDriver, SymmetryTypes


pytestmark = pytest.mark.skipif(
    not hasattr(getattr(getattr(block2, "cpx", None), "sgf", None), "SpinorFockBigSite"),
    reason="requires the native SGFCPX spinor BigSite build",
)


@pytest.mark.parametrize("dot", [1, 2], ids=["one-site", "two-site-endpoint"])
def test_sa_endpoint_avoids_P_squared_density_allocation_with_negative_control(tmp_path, dot):
    script = textwrap.dedent("""
        import json, os, resource, sys
        from pathlib import Path
        import numpy as np
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        directory, dot, use_svd = Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3]))
        driver = DMRGDriver(scratch=str(directory), symm_type=SymmetryTypes.SGFCPX,
                            stack_mem=64 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing")
        b, bs, brs = driver.bw.b, driver.bw.bs, driver.bw.brs
        basis = brs.VectorStateInfo()
        external = 128
        pairs = external * (external - 1) // 2
        for dimensions in ((1, 1), (1, 1), (1, external, pairs)):
            state = brs.StateInfo()
            state.allocate(len(dimensions))
            for n, count in enumerate(dimensions):
                state.quanta[n], state.n_states[n] = b.SGF(n, 0), count
            state.n_states_total = sum(dimensions)
            basis.append(state)
        info = brs.MultiMPSInfo(3, b.SGF(0, 0), driver.bw.VectorSX([b.SGF(2, 0)]), basis)
        info.tag = "ALLOCATION-PROBE"
        info.set_bond_dimension_full_fci()
        info.set_bond_dimension(32)
        ket = bs.MultiMPS(3, 0, 1, 6)
        b.Random.rand_seed(1234)
        ket.initialize(info)
        ket.random_canonicalize()
        for wfn in ket.wfns:
            wfn.normalize()
        ket.save_mutable()
        info.save_mutable()
        ket.save_data()
        ket.deallocate()
        info.deallocate_mutable()
        driver.adjust_mps(ket, dot=dot)
        mpo = bs.IdentityMPO(basis, basis, b.SGF(0, 0), bs.OperatorFunctions(brs.CG()), "ALLOCATION-ID")
        assert mpo.sparse_form[-1] == 'S'
        me = bs.MovingEnvironment(mpo, ket, ket, "ALLOCATION-PROBE")
        me.init_environments(False)
        solver = bs.DMRGBigSite(me, b.VectorUBond([32]), b.VectorDouble([0.0]))
        solver.last_site_1site = dot == 2
        solver.last_site_svd = use_svd
        solver.decomp_last_site = False
        solver.exclude_skipped_energy = True
        solver.trunc_type = b.TruncationTypes.KeepOne
        solver.cutoff = 0.0
        solver.davidson_conv_thrds = b.VectorDouble([1e-20])
        solver.iprint = 2
        # Bound heap allocations too: a vector-allocated P^2 density must not evade the stack probe.
        virtual_bytes = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')
        _, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
        limit = virtual_bytes + (128 << 20)
        resource.setrlimit(resource.RLIMIT_AS, (min(limit, hard_limit) if hard_limit > 0 else limit, hard_limit))
        print("DENSITY_PROBE_EXPECTED_BYTES", 16 * pairs * pairs, flush=True)
        solver.solve(2, True, 0.0)
        energies = np.asarray(solver.energies)
        assert energies.shape == (2, 6) and np.isfinite(energies).all()
        np.testing.assert_allclose(energies, 1, atol=1e-12, rtol=0)
        peak = sum(driver.frame.peak_used_memory)
        assert peak < 64 << 20
        (directory / 'result.json').write_text(json.dumps(dict(peak_stack_bytes=peak,
             hypothetical_density_bytes=16 * pairs * pairs, extra_address_space_limit_bytes=128 << 20,
             peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
             energies=energies.tolist())))
        me.remove_partition_files()
        solver, me = None, None
        ket.load_mutable()
        ket.deallocate()
        info.deallocate_mutable()
        info.deallocate()
        mpo.deallocate()
        for state in basis:
            state.deallocate()
        driver.finalize()
    """)
    positive = subprocess.run([sys.executable, "-c", script, str(tmp_path / "svd"), str(dot), "1"],
                              text=True, capture_output=True)
    (tmp_path / "svd.log").write_text(positive.stdout + positive.stderr)
    assert positive.returncode == 0, positive.stdout + positive.stderr
    result = json.loads((tmp_path / "svd/result.json").read_text())
    assert result["hypothetical_density_bytes"] > 8 * (64 << 20)
    negative = subprocess.run([sys.executable, "-c", script, str(tmp_path / "density"), str(dot), "0"],
                              text=True, capture_output=True)
    output = negative.stdout + negative.stderr
    (tmp_path / "density.log").write_text(output)
    assert negative.returncode != 0
    attempts = re.findall(r"exceeding allowed memory .*trying to allocate (\d+)", output)
    assert attempts and max(map(int, attempts)) * 8 >= result["hypothetical_density_bytes"], output


def _integrals(k):
    rng = np.random.default_rng(451)
    h = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
    h = np.ascontiguousarray((h + h.conj().T) * 0.13)
    factors = rng.normal(size=(3, k, k)) + 1j * rng.normal(size=(3, k, k))
    factors = (factors + factors.conj().transpose(0, 2, 1)) * 0.09
    g = np.ascontiguousarray(np.einsum("lpq,lrs->pqrs", factors, factors))
    return h, g


def _projected_hamiltonian(h, g, econst, determinants):
    positions = {det: i for i, det in enumerate(determinants)}
    result = np.eye(len(determinants), dtype=complex) * econst
    for col, det in enumerate(determinants):
        def add(value, word):
            state, sign = det, 1
            for create, orbital in reversed(word):
                bit = 1 << orbital
                if bool(state & bit) == create:
                    return
                if (state & (bit - 1)).bit_count() & 1:
                    sign = -sign
                state ^= bit
            if state in positions:
                result[positions[state], col] += sign * value

        for p in range(len(h)):
            for q in range(len(h)):
                add(h[p, q], [(True, p), (False, q)])
                for r in range(len(h)):
                    for s in range(len(h)):
                        add(0.5 * g[p, q, r, s],
                            [(True, p), (True, r), (False, s), (False, q)])
    return result


def _product_mps(det, prefix, external, tag):
    """Use the existing algebra conversion, including the full local basis."""
    q = block2.SGF
    tensors, bases = [], []
    charge = 0
    for site in range(prefix):
        occupation = (det >> site) & 1
        shape = (1, 1) if site == 0 else (1, 1, 1)
        labels = ((q(occupation, 0), q(charge + occupation, 0)) if site == 0
                  else (q(charge, 0), q(occupation, 0), q(charge + occupation, 0)))
        tensors.append(Tensor([SubTensor(labels, np.ones(shape, dtype=complex))]))
        bases.append(Counter({q(0, 0): 1, q(1, 0): 1}))
        charge += occupation
    occupied = [i for i in range(external) if (det >> (prefix + i)) & 1]
    count = len(occupied)
    dims = [1, external, external * (external - 1) // 2]
    local_index = (0 if count == 0 else occupied[0] if count == 1
                   else occupied[1] * (occupied[1] - 1) // 2 + occupied[0])
    tensor = np.zeros((1, dims[count]), dtype=complex)
    tensor[0, local_index] = 1
    tensors.append(Tensor([SubTensor((q(charge, 0), q(count, 0)), tensor)]))
    bases.append(Counter({q(n, 0): dim for n, dim in enumerate(dims) if dim}))
    return MPSTools.to_block2(MPS(tensors), bases, center=0, tag=tag)


@pytest.mark.parametrize("simplified", [False, True], ids=["raw-nc", "simplified-nc"])
def test_native_big_site_qc_mpo_matches_php_abs_1e_minus_11(tmp_path, simplified):
    prefix, external, nelec, econst = 3, 3, 3, 0.17
    k = prefix + external
    h, g = _integrals(k)
    determinants = [d for d in range(1 << k)
                    if d.bit_count() == nelec and (d >> prefix).bit_count() <= 2]
    expected = _projected_hamiltonian(h, g, econst, determinants)
    np.testing.assert_allclose(expected, expected.conj().T, atol=1e-13, rtol=0)
    driver = DMRGDriver(
        scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
        stack_mem=128 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing",
    )
    b, bs = driver.bw.b, driver.bw.bs
    fd, hamil, mpo, kets = None, None, None, []
    try:
        fd = b.cpx.FCIDUMP()
        fd.initialize_su2(k, nelec, 0, 1, econst, h.ravel(), g.ravel())
        labels = b.VectorUInt8([0] * k)
        right = bs.SpinorFockBigSite(k, external, True, fd, labels)
        assert list(right.sector_dimensions()) == [1, external, 3]
        rule = bs.NoTransposeRule(bs.RuleQC())
        big = bs.SimplifiedBigSite(right, rule) if simplified else right
        hamil = bs.HamiltonianQCBigSite(b.SGF(0, 0), k, labels, fd, None, big)
        assert hamil.n_sites == prefix + 1
        mpo = bs.MPOQC(hamil, b.QCTypes.NC, "PHP")
        if simplified:
            mpo = bs.SimplifiedMPO(mpo, rule, True, True,
                                   b.OpNamesSet((b.OpNames.R, b.OpNames.RD)))
        kets = [_product_mps(d, prefix, external, f"DET-{i}")
                for i, d in enumerate(determinants)]
        actual = np.array([[driver.expectation(bra, mpo, ket) for ket in kets]
                           for bra in kets])
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
        rng = np.random.default_rng(18)
        vector = rng.normal(size=len(kets)) + 1j * rng.normal(size=len(kets))
        vector /= np.linalg.norm(vector)
        np.testing.assert_allclose(actual @ vector, expected @ vector,
                                   atol=1e-11, rtol=0)
        print("native PHP max absolute error:", np.max(np.abs(actual - expected)))
    finally:
        for ket in kets:
            ket.load_mutable()
            ket.deallocate()
            ket.info.deallocate_mutable()
            ket.info.deallocate()
        kets.clear()
        if mpo is not None:
            mpo.deallocate()
        if hamil is not None:
            hamil.deallocate()
        if fd is not None:
            fd.deallocate()
        driver.finalize()


def _solve_native_endpoint(tmp_path, shift, dot, nroots=6, multi=True,
                           exclude_skipped=True, noise=1e-5):
    """Exercise native endpoints before the optional high-level dispatch exists."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    prefix, external, nelec = 3, 3, 3
    k, sites = prefix + external, prefix + 1
    h, g = _integrals(k)
    determinants = [d for d in range(1 << k)
                    if d.bit_count() == nelec and (d >> prefix).bit_count() <= 2]
    expected = _projected_hamiltonian(h, g, shift, determinants)
    exact = np.linalg.eigvalsh(expected)[:nroots]
    driver = DMRGDriver(
        scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing",
    )
    b, bs, brs = driver.bw.b, driver.bw.bs, driver.bw.brs
    fd, hamil, mpo, identity, me, solver, ket = (None,) * 7
    single_roots, products = [], []
    try:
        fd = b.cpx.FCIDUMP()
        fd.initialize_su2(k, nelec, 0, 1, shift, h.ravel(), g.ravel())
        labels = b.VectorUInt8([0] * k)
        right = bs.SpinorFockBigSite(k, external, True, fd, labels)
        rule = bs.NoTransposeRule(bs.RuleQC())
        hamil = bs.HamiltonianQCBigSite(b.SGF(0, 0), k, labels, fd, None,
                                       bs.SimplifiedBigSite(right, rule))
        mpo = bs.SimplifiedMPO(bs.MPOQC(hamil, b.QCTypes.NC, "ENDPOINT"),
                               rule, True, True,
                               b.OpNamesSet((b.OpNames.R, b.OpNames.RD)))
        if multi:
            info = brs.MultiMPSInfo(sites, b.SGF(0, 0),
                                    driver.bw.VectorSX([b.SGF(nelec, 0)]), hamil.basis)
            ket = bs.MultiMPS(sites, 0, dot, nroots)
        else:
            assert nroots == 1
            info = brs.MPSInfo(sites, b.SGF(0, 0), b.SGF(nelec, 0), hamil.basis)
            ket = bs.MPS(sites, 0, dot)
        info.tag = "SA" if multi else "SS"
        info.set_bond_dimension_full_fci()
        info.set_bond_dimension(64)
        b.Random.rand_seed(84)
        ket.initialize(info)
        ket.random_canonicalize()
        if multi:
            for wfn in ket.wfns:
                wfn.normalize()
        else:
            ket.tensors[ket.center].normalize()
        ket.save_mutable()
        info.save_mutable()
        ket.save_data()
        ket.deallocate()
        info.deallocate_mutable()
        me = bs.MovingEnvironment(mpo, ket, ket, "ENDPOINT")
        me.delayed_contraction = b.OpNamesSet.normal_ops()
        me.cached_contraction = True
        me.init_environments(False)
        solver = bs.DMRGBigSite(me, b.VectorUBond([64]),
                               b.VectorDouble([noise, noise * 0.01, 0.0]))
        solver.last_site_1site = dot == 2
        solver.last_site_svd = True
        solver.decomp_last_site = False
        solver.exclude_skipped_energy = exclude_skipped
        solver.noise_type = b.NoiseTypes.ReducedPerturbativeCollected
        solver.trunc_type = b.TruncationTypes.KeepOne
        solver.cutoff = 1e-24
        solver.davidson_conv_thrds = b.VectorDouble([1e-22] * 8)
        solver.iprint = 2
        solver.solve(8, True, 0.0)
        energies = np.asarray(solver.energies, dtype=float)
        assert energies.shape == (8, nroots)
        assert np.isfinite(energies).all(), "each sweep needs genuine optimization"
        np.testing.assert_allclose(energies[-1], exact, atol=1e-10, rtol=0)
        skipped = np.asarray(solver.sweep_energies, dtype=float)[0]
        if exclude_skipped:
            assert np.isposinf(skipped).all()
            quanta = list(solver.sweep_quanta[0])
            assert len(quanta) == nroots and all(len(q) == 0 for q in quanta)
        else:
            np.testing.assert_array_equal(skipped, np.zeros(nroots))
        assert me.dot == dot and ket.dot == dot
        me.remove_partition_files()
        solver, me = None, None
        identity = bs.IdentityMPO(hamil)
        products = [_product_mps(d, prefix, external, f"PROBE-{i}")
                    for i, d in enumerate(determinants)]
        if multi:
            single_roots = [driver.split_mps(ket, r, f"ROOT-{r}")
                            for r in range(nroots)]
        roots = single_roots if multi else [ket]
        roots = [driver.adjust_mps(root, dot=1)[0] for root in roots]
        coefficients = np.array([
            [driver.expectation(product, identity, root) for root in roots]
            for product in products
        ])
        native_gram = np.array([[driver.expectation(bra, identity, root)
                                 for root in roots] for bra in roots])
        native_h = np.array([[driver.expectation(bra, mpo, root)
                              for root in roots] for bra in roots])
        np.savez(tmp_path / "endpoint-state.npz", coefficients=coefficients,
                 expected=expected, exact=exact, energies=energies,
                 native_gram=native_gram, native_h=native_h)
        np.testing.assert_allclose(coefficients.conj().T @ coefficients,
                                   np.eye(nroots), atol=1e-10, rtol=0)
        np.testing.assert_allclose(native_gram, coefficients.conj().T @ coefficients,
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(native_h, coefficients.conj().T @ expected @ coefficients,
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(expected @ coefficients,
                                   coefficients * exact[None, :], atol=1e-10, rtol=0)
        return energies[-1], coefficients
    finally:
        if me is not None:
            me.remove_partition_files()
        solver, me = None, None
        for mps in single_roots + products + ([ket] if ket is not None else []):
            mps.load_mutable()
            mps.deallocate()
            mps.info.deallocate_mutable()
            mps.info.deallocate()
        if identity is not None:
            identity.deallocate()
        if mpo is not None:
            mpo.deallocate()
        if hamil is not None:
            hamil.deallocate()
        if fd is not None:
            fd.deallocate()
        driver.finalize()


@pytest.mark.parametrize("dot", [1, 2])
def test_native_sa6_endpoints_shift_spectra_and_wavefunctions(tmp_path, dot):
    runs = [_solve_native_endpoint(tmp_path / f"shift-{shift}", shift, dot)
            for shift in (0, 10, -10)]
    energy, coefficients = runs[0]
    for shift, (shifted, states) in zip((10, -10), runs[1:]):
        np.testing.assert_allclose(shifted - shift, energy, atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.abs(coefficients.conj().T @ states),
                                   np.eye(6), atol=1e-8, rtol=0)


@pytest.mark.parametrize("multi", [False, True], ids=["single-mps", "multi-mps-one-root"])
def test_native_one_root_endpoint_type_dispatch_and_zero_noise(tmp_path, multi):
    _solve_native_endpoint(tmp_path, 10, 2, nroots=1, multi=multi, noise=0)


def test_native_single_root_retains_old_skip_energy_by_default(tmp_path):
    _solve_native_endpoint(tmp_path, -10, 2, nroots=1, multi=False,
                           exclude_skipped=False, noise=0)
