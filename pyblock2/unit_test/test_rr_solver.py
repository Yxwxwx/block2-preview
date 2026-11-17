# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed native RR endpoint against an independent small determinant Hamiltonian."""
import hashlib
import itertools
import json

import numpy as np
import pytest

from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.unit_test.test_big_site_sgf import _integrals, _product_mps, _projected_hamiltonian


def _check_native_rr_sigma(driver, mpo, ket, determinants, physical_h, constant):
    """Tiny oracle only: expand W, then compare the actual endpoint matvec."""
    from pyblock2.algebra.io import MPSTools

    prefix = MPSTools.from_block2(ket).tensors[:-1]
    ket.load_wavefunction(ket.center)
    environment = effective = None
    try:
        endpoint = ket.wfns[0][0]
        dimension = ket.wfns[0].total_memory
        transform = np.zeros((len(determinants), dimension), dtype=complex)
        sectors, offset = {}, 0
        for block in range(endpoint.info.n):
            q = endpoint.info.quanta[block].get_bra(endpoint.info.delta_quantum).n
            shape = np.array(endpoint[block]).shape
            sectors[q] = (offset, shape)
            offset += shape[0] * shape[1]
        assert offset == dimension
        for row, det in enumerate(determinants):
            vector, charge = np.ones(1, dtype=complex), 0
            for site, tensor in enumerate(prefix):
                occupation = (det >> site) & 1
                matches = [block for block in tensor.blocks
                           if block.q_labels[-2].n == occupation
                           and (site == 0 or block.q_labels[0].n == charge)]
                assert len(matches) == 1
                block = matches[0].reduced
                vector = vector @ block.reshape(vector.size, -1)
                charge += occupation
            occupied = [i for i in range(driver.n_orbitals - len(prefix))
                        if (det >> (len(prefix) + i)) & 1]
            local = (0 if not occupied else occupied[0] if len(occupied) == 1
                     else occupied[1] * (occupied[1] - 1) // 2 + occupied[0])
            start, (left, right) = sectors[charge]
            assert vector.size == left
            transform[row, start + np.arange(left) * right + local] = vector
        np.testing.assert_allclose(transform.conj().T @ transform, np.eye(dimension),
                                   atol=1E-12, rtol=0)
        expected = transform.conj().T @ physical_h @ transform
        environment = driver.bw.bs.MovingEnvironment(mpo, ket, ket, "RR-SIGMA-ORACLE")
        environment.init_environments(False)
        effective = environment.multi_eff_ham(driver.bw.b.FuseTypes.FuseR, True, True)
        np.testing.assert_allclose(np.asarray(effective.diag.data) + constant,
                                   np.diag(expected), atol=1E-11, rtol=0)
        actual = np.zeros((dimension, dimension), dtype=complex)
        for column in range(dimension):
            vector = np.zeros((dimension, 1), dtype=complex)
            vector[column, 0] = 1
            sigma = np.zeros_like(vector)
            effective(driver.bw.b.ComplexMatrix(vector), driver.bw.b.ComplexMatrix(sigma))
            actual[:, column] = sigma[:, 0]
        actual += constant * np.eye(dimension)
        np.testing.assert_allclose(actual, expected, atol=1E-11, rtol=0)
        rng = np.random.default_rng(82)
        probe = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        assert np.linalg.norm((actual - expected) @ probe) / np.linalg.norm(expected @ probe) < 1E-10
        return np.linalg.eigvalsh(expected)
    finally:
        if effective is not None:
            effective.deallocate()
        ket.unload_wavefunction(ket.center)
        if environment is not None:
            environment.remove_partition_files()


@pytest.mark.parametrize("nroots,constant,seq", [(1, -20.0, "Nothing"),
    (2, 20.0, "Nothing"), (6, 0.17, "Nothing")])
def test_rr_fixed_endpoint_matches_full_ci(tmp_path, nroots, constant, seq):
    driver = DMRGDriver(scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
                        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type=seq)
    driver.initialize_system(6, n_elec=2,
        big_site=dict(side="right", n_inactive=0, n_active=4, n_external=2, mrci_order=2))
    h, g = _integrals(6)
    mpo = driver.get_qc_mpo(h, g, ecore=constant, integral_cutoff=0, iprint=0)
    model = driver.get_random_mps("TRAIN", bond_dim=16, nroots=6, dot=2)
    determinants = [sum(1 << i for i in occ) for occ in itertools.combinations(range(6), 2)]
    exact = np.linalg.eigvalsh(_projected_hamiltonian(h, g, constant, determinants))[:nroots]
    manifest = dict(schema="block2-spinor-rr-basis-v1", symmetry="SGF", dtype="complex128",
        n_elec=2, n_roots=6, weights=list(model.weights),
        orbital_basis_id=hashlib.sha256(np.eye(6, dtype=complex).tobytes()).hexdigest(),
        parent_integral_id=driver._big_site_integrals["sha256"],
        model_integral_id=driver._big_site_integrals["sha256"],
        internal_spinor_ids=[0, 1, 2, 3], buffer_spinor_ids=[4, 5],
        n_inactive_spinors=0, n_active_spinors=4,
        sd_limits=dict(inactive_holes=2, external_particles=2),
        ecore_convention="full-correlation-space-constant-added-once",
        integral_convention_id="complex-chemist-full-v1", source_mps_tags=[model.info.tag],
        source_root_energies=None, source_root_residuals=None, model_bond_schedule=[])
    references, final, restarted, reduced = [], None, None, None
    try:
        trained = driver.extract_rr_basis(model, manifest=manifest)
        for r, occ in enumerate(itertools.combinations(range(4), 2)):
            if r == nroots:
                break
            references.append(_product_mps(sum(1 << i for i in occ), 4, 2, "REF-%d" % r))
        ref_manifest = dict(manifest, n_roots=nroots, weights=[1 / nroots] * nroots,
                            source_mps_tags=[state.info.tag for state in references])
        reference = driver.extract_rr_basis(references, manifest=ref_manifest, tag="REF-SPACE")
        merged = driver.merge_rr_bases([trained], protected_basis=reference)
        assert dict(merged.sector_ranks) == {0: 1, 1: 4, 2: 6}
        saved_budget = driver.stack_mem
        try:
            driver.stack_mem = 1
            with pytest.raises(RuntimeError, match="workspace requires"):
                driver.get_rr_mps(merged, nroots=nroots, tag="RR-OVER-BUDGET")
            assert not list((tmp_path / "scratch").glob("*RR-OVER-BUDGET*"))
        finally:
            driver.stack_mem = saved_budget
        final = driver.get_rr_mps(merged, nroots=nroots)
        _check_native_rr_sigma(driver, mpo, final, determinants,
                               _projected_hamiltonian(h, g, constant, determinants), constant)
        with pytest.raises(ValueError, match="fixed RR"):
            driver.dmrg(mpo, final, n_sweeps=1, bond_dims=[16], iprint=0)
        with pytest.raises(RuntimeError, match="workspace"):
            driver.rr_mrci(mpo, final, memory_limit_bytes=1, iprint=0)
        with pytest.raises(RuntimeError, match="residual/Gram"):
            driver.rr_mrci(mpo, final, residual_tol=1E-14, max_iter=1, iprint=0)
        failed = driver.get_rr_results()
        assert not failed["converged"] and failed["prefix_unchanged"]
        assert np.isfinite(failed["energies"]).all()
        assert max(failed["residual_norms"]) > 1E-14
        energies = driver.rr_mrci(mpo, final, residual_tol=1E-10, iprint=0)
        np.testing.assert_allclose(energies, exact, atol=1E-9, rtol=0)
        result = driver.get_rr_results()
        assert result["converged"] and result["prefix_unchanged"]
        assert result["residual_scope"] == "projected_rr"
        assert result["full_sd_residual"] == "not_measured"
        assert result["dimension"] == 15
        assert result["endpoint_preflight"]["dimension"] == result["dimension"]
        assert result["endpoint_preflight"]["workspace_estimate_bytes"] == result["workspace_estimate_bytes"]
        assert result["native_storage_estimate"]["estimated_bytes"] > result["workspace_estimate_bytes"]
        with pytest.raises(RuntimeError, match="estimated native storage"):
            driver.rr_mrci(mpo, final, memory_limit_bytes=result["workspace_estimate_bytes"], iprint=0)
        assert max(result["residual_norms"]) < 1E-10
        assert result["gram_error"] < 1E-10
        assert result["diagnostic_matvecs"] == nroots
        json.dumps(result, allow_nan=False)
        result["energies"][0] = 0
        assert driver.get_rr_results()["energies"][0] != 0
        with pytest.raises(ValueError, match="matching rr_basis"):
            driver.load_mps(final.info.tag, nroots=nroots)
        driver.save_rr_basis(merged, tmp_path / "rr-basis")
        loaded_basis = driver.load_rr_basis(tmp_path / "rr-basis")
        restarted = driver.load_mps(final.info.tag, nroots=nroots, rr_basis=loaded_basis)
        assert restarted.canonical_form == "LLLLT"
        with pytest.raises(ValueError, match="fixed RR"):
            driver.dmrg(mpo, restarted, n_sweeps=1, bond_dims=[16], iprint=0)
        again = driver.rr_mrci(mpo, restarted, residual_tol=1E-10, iprint=0)
        np.testing.assert_allclose(again, exact, atol=1E-9, rtol=0)
        capped = driver.merge_rr_bases([trained], protected_basis=reference,
                                        rank_caps={1: 2}, tag="RR-CAPPED")
        reduced = driver.get_rr_mps(capped, nroots=nroots, tag="RR-REDUCED")
        projected = _check_native_rr_sigma(driver, mpo, reduced, determinants,
                                           _projected_hamiltonian(h, g, constant, determinants), constant)
        reduced_energies = driver.rr_mrci(mpo, reduced, residual_tol=1E-10, iprint=0)
        np.testing.assert_allclose(reduced_energies, projected[:nroots], atol=1E-9, rtol=0)
        assert np.all(reduced_energies >= exact - 1E-10)
        assert driver.get_rr_results()["dimension"] == 11
        # Detect same-size corruption before the native tensor deserializer runs.
        from pathlib import Path
        for root in range(nroots):
            endpoint_path = Path(final.get_wfn_filename(root, driver.scratch))
            endpoint_original = endpoint_path.read_bytes()
            try:
                damaged = bytearray(endpoint_original); damaged[-1] ^= 1
                endpoint_path.write_bytes(damaged)
                with pytest.raises(ValueError, match="corrupt"):
                    driver.load_mps(final.info.tag, nroots=nroots, rr_basis=loaded_basis)
            finally:
                endpoint_path.write_bytes(endpoint_original)
        path = Path(final.get_filename(0))
        original = path.read_bytes()
        try:
            damaged = bytearray(original); damaged[-1] ^= 1; path.write_bytes(damaged)
            with pytest.raises(ValueError, match="corrupt"):
                driver.load_mps(final.info.tag, nroots=nroots, rr_basis=loaded_basis)
            with pytest.raises(ValueError, match="frozen prefix changed"):
                driver.rr_mrci(mpo, restarted, iprint=0)
        finally:
            path.write_bytes(original)
    finally:
        for state in [model] + references + [s for s in (final, restarted, reduced) if s is not None]:
            state.load_mutable(); state.deallocate()
            state.info.deallocate_mutable(); state.info.deallocate()
        mpo.deallocate()
        driver._big_site_hamil.deallocate()
        driver._big_site_fcidump.deallocate()
        driver.finalize()


def test_rr_big_site_retains_existing_sequence_restriction(tmp_path):
    driver = DMRGDriver(scratch=str(tmp_path), symm_type=SymmetryTypes.SGFCPX,
                        stack_mem=64 << 20, n_threads=1, seq_type="Tasked")
    try:
        with pytest.raises(ValueError, match='seq_type="Nothing"'):
            driver.initialize_system(6, n_elec=2, big_site=dict(
                side="right", n_inactive=0, n_active=4, n_external=2, mrci_order=2))
    finally:
        driver.finalize()
