# block2: Efficient MPO implementation of quantum chemistry DMRG
# Copyright (C) 2026 block2 contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Direct native updates exercise both noise-only MultiMPS helpers."""

import numpy as np
import pytest

from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
from pyblock2.unit_test.test_big_site_sgf import _integrals


@pytest.mark.parametrize("symmetry,mixed", [(SymmetryTypes.SGF, False),
                                         (SymmetryTypes.SGFCPX, False),
                                         (SymmetryTypes.SGF, True)])
@pytest.mark.parametrize("dot", [1, 2])
@pytest.mark.parametrize("nroots", [1, 2, 6])
def test_native_noise_only_update_and_next_optimization(tmp_path, symmetry, mixed, dot, nroots):
    driver = DMRGDriver(scratch=str(tmp_path / "scratch"), symm_type=symmetry,
                        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1,
                        seq_type="Nothing")
    mpo = ket = me = cpx_me = cpx_mpo = cpx_hamil = cpx_ints = None
    try:
        driver.initialize_system(6, n_elec=3)
        h, g = _integrals(6)
        if symmetry == SymmetryTypes.SGF:
            h, g = h.real.copy(), g.real.copy()
        mpo = driver.get_qc_mpo(
            h, g, integral_cutoff=0, iprint=0,
            algo_type=(MPOAlgorithmTypes.Conventional | MPOAlgorithmTypes.NC
                       | MPOAlgorithmTypes.NoTranspose))
        bw = driver.bw
        if mixed:
            rng = np.random.default_rng(720)
            raw = rng.normal(size=(6, 6))
            correction = 0.03j * (raw - raw.T)
            cpx_ints = bw.bc.FCIDUMP()
            cpx_ints.initialize_su2(6, 3, 0, 1, 0.0, correction.ravel(),
                                    np.zeros(6**4, dtype=complex))
            labels = bw.b.VectorUInt8([0] * 6)
            cpx_ints.orb_sym = labels
            cpx_hamil = bw.bcs.HamiltonianQC(driver.vacuum, 6, labels, cpx_ints)
            cpx_mpo = bw.bcs.SimplifiedMPO(
                bw.bcs.MPOQC(cpx_hamil, bw.b.QCTypes.NC, "MIXED-CPX"),
                bw.bcs.NoTransposeRule(bw.bcs.RuleQC()), True, True,
                bw.b.OpNamesSet((bw.b.OpNames.R, bw.b.OpNames.RD)))
        # Keep MultiWfn semantics even with one root.
        info = bw.brs.MultiMPSInfo(6, driver.vacuum,
                                   bw.VectorSX([driver.target]), driver._get_mps_basis())
        info.tag = "DIRECT-MULTI"
        info.set_bond_dimension(64)
        components = 2 if mixed else 1
        ket = bw.bs.MultiMPS(6, 0, dot, components * nroots)
        ket.initialize(info)
        bw.b.Random.rand_seed(84)
        ket.random_canonicalize()
        for root in ket.wfns:
            root.normalize()
        weights = np.repeat(np.arange(1, nroots + 1, dtype=float), components)
        weights /= weights.sum()
        ket.weights = bw.VectorFP(weights)
        ket.save_mutable()
        info.save_mutable()
        me = bw.bs.MovingEnvironment(mpo, ket, ket, "DIRECT")
        me.init_environments(False)
        me.prepare(0, 6)
        if mixed:
            cpx_me = bw.bcs.MovingEnvironmentX(cpx_mpo, ket, ket, "MIXED")
            cpx_me.init_environments(False)
            cpx_me.prepare(0, 6)
        solver = bw.bs.DMRG(me, bw.b.VectorUBond([64]), bw.VectorFP([1e-5]))
        solver.cpx_me = cpx_me
        driver._dmrg = solver
        solver.iprint = 0
        solver.cutoff = 0
        solver.noise_type = bw.b.NoiseTypes.ReducedPerturbative
        solver.davidson_type = bw.b.DavidsonTypes.Normal
        solver.davidson_soft_max_iter = 0
        snapshots = []

        def callback(stage, verbosity):
            if solver.davidson_soft_max_iter != 0:
                return
            if stage in ("DMRG::sweep::iter.eff_ham", "DMRG::sweep::iter.eff_ham.end"):
                eff = solver.current_multi_eff_ham
                snapshots.append((tuple(root.data.tobytes() for root in eff.ket),
                                  tuple(ket.weights)))

        driver.set_callback(callback)
        skipped = solver.blocking(0, True, 64, 1e-5, 1e-20)
        assert len(snapshots) == 2 and snapshots[0] == snapshots[1]
        assert skipped.ndav == skipped.nflop == 0 and skipped.tdav == 0
        assert len(skipped.energies) == nroots
        assert np.isposinf(np.asarray(skipped.energies)).all()
        assert "PG=" not in repr(skipped)
        if nroots > 1:
            assert repr(skipped).count(".. E[") == nroots
        assert solver.sweep_max_pket_size > 0
        for site, soft_limit in ((1, -1), (2, 1000)):
            solver.davidson_soft_max_iter = soft_limit
            genuine = solver.blocking(site, True, 64, 0, 1e-20)
            assert genuine.ndav > 0
            assert len(genuine.energies) == nroots
            assert np.isfinite(np.asarray(genuine.energies)).all()
        np.testing.assert_array_equal(ket.weights, weights)
    finally:
        driver.set_callback(lambda *_: None)
        driver._dmrg = None
        if me is not None:
            me.remove_partition_files()
        if cpx_me is not None:
            cpx_me.remove_partition_files()
        if ket is not None:
            ket.load_mutable()
            ket.deallocate()
            ket.info.deallocate_mutable()
            ket.info.deallocate()
        if mpo is not None:
            mpo.deallocate()
        if cpx_mpo is not None:
            cpx_mpo.deallocate()
            cpx_hamil.deallocate()
            cpx_ints.deallocate()
        driver.finalize()
