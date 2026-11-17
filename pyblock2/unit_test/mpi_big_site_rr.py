"""Native MPI BigSite/RR regression; run under mpirun with a fresh shared scratch directory.

Example: OMP_NUM_THREADS=4 mpirun -np 4 python -m \
pyblock2.unit_test.mpi_big_site_rr /nvme/$USER/fresh-rr-test
"""

import itertools
import json
import pathlib
import sys
import os
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.unit_test.test_rr_solver import _check_native_rr_sigma
from pyblock2.unit_test.test_big_site_sgf import (
    _integrals,
    _product_mps,
    _projected_hamiltonian,
)


def main():
    root = pathlib.Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    driver = DMRGDriver(
        scratch=str(root / "scratch"),
        symm_type=SymmetryTypes.SGFCPX,
        mpi=True,
        stack_mem=256 << 20,
        n_threads=int(os.environ.get("OMP_NUM_THREADS", "1")),
        n_mkl_threads=1,
        seq_type="Nothing",
    )
    assert driver.mpi.size >= 2, "Launch this regression with at least two MPI ranks"
    driver.bw.b.Random.rand_seed(1234)
    mpo = ket = rrket = restarted = None
    references = []
    try:
        driver.initialize_system(
            6,
            n_elec=2,
            big_site=dict(
                side="right", n_inactive=0, n_active=4, n_external=2, mrci_order=2
            ),
        )
        h, g = _integrals(6)
        mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
        dets = [sum(1 << i for i in occ) for occ in itertools.combinations(range(6), 2)]
        exact = np.linalg.eigvalsh(_projected_hamiltonian(h, g, 0.17, dets))[:6]
        if sys.argv[2:] == ["--restart"]:
            merged = driver.load_rr_basis(root / "merged")
            restarted = driver.load_mps("MPI-RR6", nroots=6, rr_basis=merged)
            energies = driver.rr_mrci(mpo, restarted, residual_tol=1e-10, iprint=0)
            np.testing.assert_allclose(energies, exact, atol=1e-9, rtol=0)
            result = driver.get_rr_results()
            previous = json.loads(
                (root / ("result-rank%d.json" % driver.mpi.rank)).read_text()
            )
            assert result["prefix_sha256"] == previous["prefix_sha256"]
            (root / ("restart-rank%d.json" % driver.mpi.rank)).write_text(
                json.dumps(result, indent=2)
            )
            return
        ket = driver.get_random_mps("MPI-SA6", bond_dim=32, nroots=6, dot=2)
        energies = driver.dmrg(
            mpo,
            ket,
            n_sweeps=8,
            bond_dims=[32],
            noises=[1e-5] * 2 + [0],
            thrds=[1e-16],
            tol=0,
            iprint=0,
        )
        np.testing.assert_allclose(energies, exact, atol=1e-9, rtol=0)
        import hashlib

        manifest = dict(
            schema="block2-spinor-rr-basis-v1",
            symmetry="SGF",
            dtype="complex128",
            n_elec=2,
            n_roots=6,
            weights=list(ket.weights),
            orbital_basis_id=hashlib.sha256(
                np.eye(6, dtype=complex).tobytes()
            ).hexdigest(),
            parent_integral_id=driver._big_site_integrals["sha256"],
            model_integral_id=driver._big_site_integrals["sha256"],
            internal_spinor_ids=[0, 1, 2, 3],
            buffer_spinor_ids=[4, 5],
            n_inactive_spinors=0,
            n_active_spinors=4,
            sd_limits=dict(inactive_holes=2, external_particles=2),
            ecore_convention="full-correlation-space-constant-added-once",
            integral_convention_id="complex-chemist-full-v1",
            source_mps_tags=[ket.info.tag],
            source_root_energies=list(energies),
            source_root_residuals=None,
            model_bond_schedule=[32],
        )
        files = sorted((root / "scratch").glob("*MPI-SA6*"))
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        space = driver.extract_rr_basis(ket, manifest=manifest)
        assert space.n_sources == 6
        assert max(r["state_error_bound"] for r in space.source_summary) < 1e-10
        driver.save_rr_basis(space, root / "extracted")
        restored = driver.load_rr_basis(root / "extracted")
        assert dict(restored.sector_ranks) == dict(space.sector_ranks)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        assert before == after
        for index, occupied in enumerate(itertools.combinations(range(4), 2)):
            tag = "MPI-CAS-%d" % index
            state = driver._big_site_root_action(
                lambda: _product_mps(sum(1 << i for i in occupied), 4, 2, tag)
            )
            if driver.mpi.rank != 0:
                info = driver.bw.brs.MPSInfo(0)
                info.load_data(str(root / "scratch" / (tag + "-mps_info.bin")))
                state = driver.bw.bs.MPS(info)
                state.load_data()
            references.append(state)
        ref_manifest = dict(manifest, source_mps_tags=[x.info.tag for x in references])
        reference = driver.extract_rr_basis(
            references, manifest=ref_manifest, tag="MPI-CAS-SPACE"
        )
        merged = driver.merge_rr_bases([restored], protected_basis=reference)
        driver.save_rr_basis(merged, root / "merged")
        rrket = driver.get_rr_mps(merged, nroots=6, tag="MPI-RR6")
        _check_native_rr_sigma(
            driver, mpo, rrket, dets, _projected_hamiltonian(h, g, 0.17, dets), 0.17
        )
        try:
            driver.rr_mrci(
                mpo,
                rrket,
                memory_limit_bytes=1 if driver.mpi.rank == 1 else 256 << 20,
                iprint=0,
            )
        except RuntimeError as error:
            assert "rank 1" in str(error) and "workspace" in str(error)
        else:
            raise AssertionError("rank-local budget error did not propagate")
        rrenergies = driver.rr_mrci(mpo, rrket, residual_tol=1e-10, iprint=0)
        np.testing.assert_allclose(rrenergies, exact, atol=1e-9, rtol=0)
        result = driver.get_rr_results()
        assert result["gram_error"] < 1e-10 and max(result["residual_norms"]) < 1e-10
        restarted = driver.load_mps("MPI-RR6", nroots=6, rr_basis=merged)
        again = driver.rr_mrci(mpo, restarted, residual_tol=1e-10, iprint=0)
        np.testing.assert_allclose(again, exact, atol=1e-9, rtol=0)
        assert driver.get_rr_results()["prefix_sha256"] == result["prefix_sha256"]
        try:
            driver.save_rr_basis(restored, root / "extracted")
        except RuntimeError as error:
            assert "FileExistsError" in str(error)
        else:
            raise AssertionError("root write error did not propagate")
        (root / ("result-rank%d.json" % driver.mpi.rank)).write_text(
            json.dumps(
                dict(
                    energies=list(energies),
                    rr_energies=rrenergies.tolist(),
                    restart_energies=again.tolist(),
                    exact=exact.tolist(),
                    size=driver.mpi.size,
                    rank=driver.mpi.rank,
                    gram_error=result["gram_error"],
                    prefix_sha256=result["prefix_sha256"],
                    residual_norms=result["residual_norms"],
                )
            )
        )
    finally:
        for state in [ket, rrket, restarted] + references:
            if state is not None:
                state.load_mutable()
                state.deallocate()
                state.info.deallocate_mutable()
                state.info.deallocate()
        if mpo is not None:
            mpo.deallocate()
        if driver._big_site_hamil is not None:
            driver._big_site_hamil.deallocate()
        if driver._big_site_fcidump is not None:
            driver._big_site_fcidump.deallocate()
        driver.finalize()


if __name__ == "__main__":
    main()
