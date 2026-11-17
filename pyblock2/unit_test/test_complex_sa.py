# block2: Efficient MPO implementation of quantum chemistry DMRG
# Copyright (C) 2026 block2 contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Physical saved-state checks for ordinary complex state-averaged DMRG."""

import block2
import numpy as np
import pytest

from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
from pyblock2.unit_test.test_big_site_sgf import (
    _integrals, _product_mps, _projected_hamiltonian,
)

pytestmark = pytest.mark.skipif(
    not hasattr(getattr(getattr(block2, "cpx", None), "sgf", None), "DMRG"),
    reason="requires ordinary SGFCPX DMRG",
)


@pytest.mark.parametrize("dot", [1, 2])
def test_ordinary_complex_sa6_saved_states_match_ed_abs_1e_minus_10(tmp_path, dot):
    k, nelec, nroots = 6, 3, 6
    h, g = _integrals(k)
    determinants = [d for d in range(1 << k) if d.bit_count() == nelec]
    expected = _projected_hamiltonian(h, g, 0.17, determinants)
    exact = np.linalg.eigvalsh(expected)[:nroots]
    driver = DMRGDriver(
        scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing",
    )
    mpo, identity, ket = None, None, None
    roots, probes = [], []
    try:
        driver.initialize_system(n_sites=k, n_elec=nelec, spin=0)
        mpo = driver.get_qc_mpo(
            h, g, ecore=0.17, integral_cutoff=0.0,
            algo_type=(MPOAlgorithmTypes.Conventional | MPOAlgorithmTypes.NC
                       | MPOAlgorithmTypes.NoTranspose), iprint=0,
        )
        driver.bw.b.Random.rand_seed(84)
        ket = driver.get_random_mps("SA", bond_dim=64, nroots=nroots, dot=dot)
        assert ket.n_sites == k
        energy = driver.dmrg(
            mpo, ket, n_sweeps=8, tol=0.0, bond_dims=[64] * 8,
            noises=[1e-5, 1e-7] + [0.0] * 6, thrds=[1e-22] * 8,
            real_density_matrix=False, cutoff=1e-24,
        )
        np.testing.assert_allclose(energy, exact, atol=1e-10, rtol=0)
        roots = [driver.split_mps(ket, r, f"ROOT-{r}") for r in range(nroots)]
        roots = [driver.adjust_mps(root, dot=1)[0] for root in roots]
        identity = driver.get_identity_mpo()
        # Six ordinary two-state sites; the helper's last site has one spinor.
        probes = [_product_mps(d, k - 1, 1, f"PROBE-{i}")
                  for i, d in enumerate(determinants)]
        coefficients = np.array([[driver.expectation(probe, identity, root)
                                   for root in roots] for probe in probes])
        gram = np.array([[driver.expectation(bra, identity, root)
                          for root in roots] for bra in roots])
        physical_h = np.array([[driver.expectation(bra, mpo, root)
                                for root in roots] for bra in roots])
        np.savez(tmp_path / "ordinary-sa-state.npz", expected=expected, exact=exact,
                 coefficients=coefficients, gram=gram, physical_h=physical_h,
                 sweep_energies=np.asarray(driver._dmrg.energies, dtype=float))
        np.testing.assert_allclose(gram, np.eye(nroots), atol=1e-10, rtol=0)
        np.testing.assert_allclose(gram, coefficients.conj().T @ coefficients,
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(physical_h, np.diag(exact), atol=1e-10, rtol=0)
        np.testing.assert_allclose(expected @ coefficients,
                                   coefficients * exact[None, :], atol=1e-10, rtol=0)
    finally:
        for mps in roots + probes + ([ket] if ket is not None else []):
            mps.load_mutable()
            mps.deallocate()
            mps.info.deallocate_mutable()
            mps.info.deallocate()
        if identity is not None:
            identity.deallocate()
        if mpo is not None:
            mpo.deallocate()
        driver.finalize()
