# block2: Efficient MPO implementation of quantum chemistry DMRG
# Copyright (C) 2026 block2 contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Exercise the original public DMRGDriver with its opt-in BigSite layout."""

import block2
import json
import numpy as np
from pathlib import Path
import pytest
import subprocess
import sys
import textwrap

from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
from pyblock2.unit_test.test_big_site_sgf import (
    _integrals, _product_mps, _projected_hamiltonian,
)

pytestmark = pytest.mark.skipif(
    not hasattr(getattr(getattr(block2, "cpx", None), "sgf", None), "SpinorFockBigSite"),
    reason="requires native SGFCPX spinor BigSite",
)

SPEC = dict(side="right", n_inactive=1, n_active=2, n_external=3, mrci_order=2)


@pytest.fixture
def driver(tmp_path):
    drv = DMRGDriver(
        scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing",
    )
    yield drv
    drv.finalize()


@pytest.fixture
def system(driver):
    driver.initialize_system(6, n_elec=3, big_site=SPEC)
    h, g = _integrals(6)
    h.flags.writeable = g.flags.writeable = False
    mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
    identity = driver.get_identity_mpo()
    states = []
    yield driver, mpo, identity, states, h, g
    driver._dmrg = None
    for mps in states:
        mps.load_mutable()
        mps.deallocate()
        mps.info.deallocate_mutable()
        mps.info.deallocate()
    identity.deallocate()
    mpo.deallocate()
    driver._big_site_hamil.deallocate()
    driver._big_site_fcidump.deallocate()


def _solve(driver, mpo, ket, **options):
    schedule = dict(n_sweeps=8, tol=0.0, bond_dims=[64] * 8,
                    noises=[1e-5, 1e-7] + [0.0] * 6,
                    thrds=[1e-22] * 8, cutoff=1e-24, real_density_matrix=False)
    schedule.update(options)
    return driver.dmrg(mpo, ket, **schedule)


def _check_physical_roots(system, roots, tmp_path):
    driver, mpo, identity, states, h, g = system
    dets = [d for d in range(64) if d.bit_count() == 3 and (d >> 3).bit_count() <= 2]
    expected = _projected_hamiltonian(h, g, 0.17, dets)
    exact = np.linalg.eigvalsh(expected)[:6]
    for mps in roots:
        driver.adjust_mps(mps, dot=1)
    probes = [_product_mps(d, 3, 3, f"PROBE-{i}") for i, d in enumerate(dets)]
    states.extend(probes)
    coefficients = np.asarray([[driver.expectation(p, identity, r) for r in roots] for p in probes])
    gram = np.asarray([[driver.expectation(b, identity, r) for r in roots] for b in roots])
    physical_h = np.asarray([[driver.expectation(b, mpo, r) for r in roots] for b in roots])
    np.savez(tmp_path / "physical-states.npz", coefficients=coefficients,
             gram=gram, physical_h=physical_h, expected=expected, exact=exact)
    np.testing.assert_allclose(gram, np.eye(6), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gram, coefficients.conj().T @ coefficients, atol=1e-10, rtol=0)
    np.testing.assert_allclose(physical_h, np.diag(exact), atol=1e-10, rtol=0)
    np.testing.assert_allclose(expected @ coefficients, coefficients * exact[None, :], atol=1e-10, rtol=0)


def test_pending_layout_requires_integrals_before_basis_mps_identity(driver):
    driver.initialize_system(6, n_elec=3, big_site=SPEC)
    assert driver.n_orbitals == 6 and driver.n_sites == 4
    assert driver.ghamil is None
    assert driver.site_map == ((0,), (1,), (2,), (3, 4, 5))
    assert driver.get_big_site_info()["state"] == "pending"
    for operation in (lambda: driver.basis, driver.get_identity_mpo,
                      lambda: driver.get_random_mps("PENDING"),
                      lambda: driver.load_mps("PENDING", nroots=6)):
        with pytest.raises(RuntimeError, match="pending"):
            operation()


@pytest.mark.parametrize("changes", [dict(side="left"), dict(n_inactive=3),
    dict(n_external=2), dict(mrci_order=3), dict(max_operator_bytes=0)])
def test_reject_invalid_partition_before_native_allocation(driver, changes):
    with pytest.raises(ValueError):
        driver.initialize_system(6, n_elec=3, big_site=dict(SPEC, **changes))
    assert driver._big_site_hamil is None


def test_full_complex_integral_validation_preserves_readonly_master(driver):
    driver.initialize_system(6, n_elec=3, big_site=SPEC)
    h, g = _integrals(6)
    with pytest.raises(ValueError, match="full complex128"):
        driver.get_qc_mpo(h, g.reshape(36, 36), iprint=0)
    broken = g.copy()
    broken[0, 1, 2, 3] += 0.1j
    with pytest.raises(ValueError, match="chemist"):
        driver.get_qc_mpo(h, broken, iprint=0)
    with pytest.raises(NotImplementedError, match="reordering"):
        driver.get_qc_mpo(h, g, reorder=np.arange(6), iprint=0)
    with pytest.raises(ValueError, match="conventional NC"):
        driver.get_qc_mpo(h, g, algo_type=MPOAlgorithmTypes.ConventionalCN, iprint=0)
    assert driver.get_big_site_info()["state"] == "pending"


def test_integral_cutoff_uses_owned_working_copy_and_physical_k(driver):
    driver.initialize_system(6, n_elec=3, big_site=SPEC)
    h, g = _integrals(6)
    h[0, 1] = h[1, 0] = 2e-16
    g *= 1e-16
    before = (h.tobytes(), g.tobytes())
    h.flags.writeable = g.flags.writeable = False
    mpo = driver.get_qc_mpo(h, g, integral_cutoff=1e-12, iprint=0)
    try:
        assert (h.tobytes(), g.tobytes()) == before
        info = driver.get_big_site_info()["integrals"]
        assert info["working_copy_bytes"] == info["native_bytes"] == h.nbytes + g.nbytes
        fd = driver._big_site_fcidump
        assert fd.n_sites == 6
        assert fd.t(0, 1) == 0 and fd.t(0, 2) == h[0, 2]
        assert all(fd.v(*index) == 0 for index in np.ndindex(g.shape))
    finally:
        mpo.deallocate()
        driver._big_site_hamil.deallocate()
        driver._big_site_fcidump.deallocate()


@pytest.mark.parametrize("dot,switch", [(1, None), (2, None), (2, 3), (2, 4)])
def test_public_sa6_and_one_site_switch_physical_states_abs_1e_minus_10(system, tmp_path, dot, switch):
    driver, mpo, identity, states, h, g = system
    assert driver.ghamil is None
    assert len(driver.basis) == 4 and sum(driver.basis[-1].values()) == 7
    assert len(driver.orb_sym) == 6
    assert driver.get_big_site_info()["state"] == "ready"
    driver.bw.b.Random.rand_seed(84)
    ket = driver.get_random_mps("SA", bond_dim=64, nroots=6, dot=dot)
    states.append(ket)
    energies = _solve(driver, mpo, ket, twosite_to_onesite=switch)
    assert len(energies) == 6
    assert isinstance(driver._dmrg, driver.bw.bs.DMRGBigSite)
    assert driver._dmrg.exclude_skipped_energy
    assert np.isfinite(np.asarray(driver._dmrg.energies)).all()
    if switch is not None:
        assert ket.dot == driver._dmrg.me.dot == 1
        assert ket.center == driver._dmrg.me.center
        assert not driver._dmrg.last_site_1site
    roots = [driver.split_mps(ket, i, f"SS-{i}") for i in range(6)]
    states.extend(roots)
    _check_physical_roots(system, roots, tmp_path)
    with pytest.raises(RuntimeError, match="once"):
        driver.get_qc_mpo(h, g, iprint=0)


@pytest.mark.parametrize("dot", [1, 2])
@pytest.mark.parametrize("nroots", [2, 6])
@pytest.mark.parametrize("noise", [0.0, 1e-5])
@pytest.mark.parametrize("unequal_weights", [False, True])
def test_noise_only_endpoint_preserves_fused_roots(system, dot, nroots, noise,
                                                  unequal_weights):
    driver, mpo, identity, states, h, g = system
    driver.bw.b.Random.rand_seed(84)
    ket = driver.get_random_mps("NOISE-ONLY", bond_dim=64, nroots=nroots, dot=dot)
    states.append(ket)
    weights = np.arange(1, nroots + 1, dtype=float) if unequal_weights else np.ones(nroots)
    weights /= weights.sum()
    ket.weights = driver.bw.VectorFP(weights)
    snapshots = []

    def snapshot(eff):
        return (
            tuple(root.data.tobytes() for root in eff.ket),
            tuple(tuple((str(info.delta_quantum), tuple(map(str, info.quanta)),
                         tuple(info.n_states_bra), tuple(info.n_states_ket))
                        for info in root.infos) for root in eff.ket),
            tuple(ket.weights),
        )

    def callback(stage, verbosity):
        solver = driver._dmrg
        if solver.davidson_soft_max_iter != 0:
            return
        if stage == "DMRG::sweep::iter.eff_ham":
            snapshots.append(snapshot(solver.current_multi_eff_ham))
        elif stage == "DMRG::sweep::iter.eff_ham.end":
            assert snapshots[-1] == snapshot(solver.current_multi_eff_ham)

    driver.set_callback(callback)
    try:
        _solve(driver, mpo, ket, n_sweeps=2, bond_dims=[64]*2,
               noises=[noise]*2, thrds=[1e-22]*2, cutoff=0,
               noise_type="ReducedPerturbativeCollected", dav_type="Normal")
    finally:
        driver.set_callback(lambda *_: None)
    assert len(snapshots) == (1 if noise else 0)
    solver = driver._dmrg
    assert (solver.sweep_max_pket_size > 0) == bool(noise)
    assert np.isfinite(np.asarray(solver.energies)).all()
    assert solver.davidson_soft_max_iter != 0
    skipped = [i for i, energies in enumerate(solver.sweep_energies)
               if np.isinf(np.asarray(energies)).all()]
    assert skipped == [0]
    assert len(solver.sweep_quanta[0]) == nroots
    assert all(len(q) == 0 for q in solver.sweep_quanta[0])
    np.testing.assert_array_equal(ket.weights, weights)


@pytest.mark.parametrize("dot", [1, 2])
@pytest.mark.parametrize("nroots", [1, 6])
def test_big_site_rejects_sweeps_without_genuine_optimization(system, dot, nroots):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("ALL-SKIPPED", bond_dim=64, nroots=nroots, dot=dot)
    states.append(ket)

    def callback(stage, verbosity):
        if stage == "DMRG::sweep.start":
            driver._dmrg.davidson_soft_max_iter = 0

    driver.set_callback(callback)
    try:
        with pytest.raises(RuntimeError, match="requires genuine optimizations"):
            _solve(driver, mpo, ket, n_sweeps=2, bond_dims=[64]*2,
                   noises=[0.0]*2, thrds=[1e-22]*2, dav_type="Normal")
    finally:
        driver.set_callback(lambda *_: None)


@pytest.mark.parametrize("dot", [1, 2])
@pytest.mark.parametrize("nroots", [1, 6])
def test_big_site_rejects_partial_all_skipped_sweep(system, dot, nroots):
    driver, mpo, identity, states, h, g = system
    driver.clean_scratch = False
    ket = driver.get_random_mps("PARTIAL-SKIP", bond_dim=64, nroots=nroots, dot=dot)
    states.append(ket)
    _solve(driver, mpo, ket, n_sweeps=1, bond_dims=[64], noises=[0.0],
           thrds=[1e-22], dav_type="Normal", iprint=0)
    solver = driver._dmrg
    assert solver.me.center == solver.me.n_sites-dot
    solver.sweep_start_site = solver.me.n_sites-dot
    solver.sweep_end_site = solver.me.n_sites
    with pytest.raises(RuntimeError, match="requires complete sweeps"):
        solver.solve(1, False, 1e-8)


@pytest.mark.parametrize("from_sa,switch", [(False, None), (True, None), (False, 3), (True, 4)],
                         ids=["direct-ss", "sa-to-ss", "direct-ss-switch", "sa-to-ss-switch"])
def test_public_six_projected_ss_roots_abs_1e_minus_10(system, tmp_path, from_sa, switch):
    driver, mpo, identity, states, h, g = system
    driver.bw.b.Random.rand_seed(84)
    if from_sa:
        ket = driver.get_random_mps("SA", bond_dim=64, nroots=6, dot=2)
        states.append(ket)
        _solve(driver, mpo, ket)
        roots = [driver.split_mps(ket, i, f"SS-{i}") for i in range(6)]
    else:
        roots = [driver.get_random_mps(f"SS-{i}", bond_dim=64, nroots=1, dot=2) for i in range(6)]
    states.extend(roots)
    histories = []
    for i, root in enumerate(roots):
        _solve(driver, mpo, root, proj_mpss=roots[:i] or None,
               proj_weights=[20.0] * i or None, twosite_to_onesite=switch)
        histories.append(np.asarray(driver._dmrg.energies).copy())
    np.savez(tmp_path / "ss-histories.npz", histories=histories)
    _check_physical_roots(system, roots, tmp_path)


def test_unvalidated_solver_modes_and_hints_fail_before_sweep(system):
    driver, mpo, identity, states, h, g = system
    with pytest.raises(ValueError, match="CASCI"):
        driver.get_random_mps("BAD", casci_nvirt=3)
    with pytest.raises(RuntimeError, match="replace"):
        driver.initialize_system(6, n_elec=3)
    ket = driver.get_random_mps("SA", bond_dim=64, nroots=6)
    states.append(ket)
    for options in (dict(real_density_matrix=True), dict(decomp_type="SVD"),
                    dict(metric_mpo=identity), dict(context_ket=ket)):
        with pytest.raises(NotImplementedError):
            _solve(driver, mpo, ket, **options)
    with pytest.raises(ValueError, match="forward"):
        _solve(driver, mpo, ket, forward=False)
    driver.frame.restart_dir_optimal_mps = "unsupported"
    with pytest.raises(NotImplementedError, match="end-of-sweep"):
        _solve(driver, mpo, ket)
    driver.frame.restart_dir_optimal_mps = ""


def test_existing_unfused_multi_fields_and_checkpoint_inventory(system):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("SA", bond_dim=64, nroots=6, dot=1)
    states.append(ket)
    unfused = driver.bw.bs.UnfusedMPS(ket)
    assert unfused.is_multi and unfused.nroots == 6
    assert len(unfused.wfns) == 6 and all(len(x) == 1 for x in unfused.wfns)
    np.testing.assert_allclose(unfused.weights, np.full(6, 1 / 6), atol=1e-15, rtol=0)
    for name in ("is_multi", "nroots", "weights", "wfns"):
        setattr(unfused, name, getattr(unfused, name))
    manifest = driver._read_big_site_manifest("SA", 6)
    assert len([name for name in manifest["files"] if ".MMPS-WFN." in name]) == 6
    assert manifest["identity"]["bond_bits"] == 32
    assert manifest["dot"] == 1
    with pytest.raises(FileExistsError):
        driver.get_random_mps("SA", nroots=6)


@pytest.mark.parametrize("dot", [1, 2])
def test_lossless_multi_center_transport_preserves_nonunit_root_gram_and_H_abs_1e_minus_12(system, dot):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("SCALED-SA", bond_dim=64, nroots=6, dot=1)
    states.append(ket)
    ket.load_wavefunction(ket.center)
    ket.wfns[0].iscale(0.37 + 0.11j)
    ket.wfns[1].iscale(0.61 - 0.20j)
    ket.save_wavefunction(ket.center)
    ket.unload_wavefunction(ket.center)
    driver.adjust_mps(ket, dot=dot)
    weights = list(ket.weights)
    def matrices(prefix):
        roots = [driver.split_mps(ket, i, "%s-%s" % (prefix, i)) for i in range(6)]
        states.extend(roots)
        gram = np.asarray([[driver.expectation(b, identity, r) for r in roots] for b in roots])
        physical_h = np.asarray([[driver.expectation(b, mpo, r) for r in roots] for b in roots])
        return gram, physical_h
    before_gram, before_h = matrices("BEFORE")
    np.testing.assert_allclose(np.diag(before_gram)[:2], [0.37**2 + 0.11**2, 0.61**2 + 0.20**2], atol=1e-12, rtol=0)
    driver.align_mps_center(ket, ket.n_sites - ket.dot)
    driver.align_mps_center(ket, 0)
    after_gram, after_h = matrices("AFTER")
    np.testing.assert_allclose(after_gram, before_gram, atol=1e-12, rtol=0)
    np.testing.assert_allclose(after_h, before_h, atol=1e-12, rtol=0)
    assert list(ket.weights) == weights
    assert ket.dot == dot
    driver.adjust_mps(ket, dot=1)
    ket.load_wavefunction(ket.center)
    ket.wfns[0].clear()
    ket.save_wavefunction(ket.center)
    ket.unload_wavefunction(ket.center)
    with pytest.raises(ValueError, match="finite nonzero roots"):
        driver.align_mps_center(ket, ket.n_sites - 1)


@pytest.mark.parametrize("dot", [1, 2])
@pytest.mark.parametrize("nroots,bond_dim", [(2, 4), (6, 12)])
def test_lossless_multi_center_transport_grows_shared_rank_abs_1e_minus_12(driver, dot, nroots, bond_dim):
    driver.initialize_system(8, n_elec=3, big_site=dict(
        side="right", n_inactive=1, n_active=4, n_external=3, mrci_order=2))
    h, g = _integrals(8)
    mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
    identity, states = driver.get_identity_mpo(), []
    try:
        driver.bw.b.Random.rand_seed(934)
        ket = driver.get_random_mps("LOW-RANK", bond_dim=bond_dim, nroots=nroots, dot=dot)
        states.append(ket)
        ket.load_mutable()
        ket.wfns[0].iscale(0.37 + 0.11j)
        weights = np.arange(1, nroots + 1) / sum(range(1, nroots + 1))
        ket.weights = driver.bw.VectorFP(weights)
        ket.save_mutable()
        ket.save_data()
        driver._write_big_site_manifest(ket)

        def matrices(prefix):
            roots = [driver.split_mps(ket, i, prefix + str(i)) for i in range(nroots)]
            states.extend(roots)
            for root in roots:
                driver.adjust_mps(root, dot=1)
                driver.align_mps_center(root, 0)
            return tuple(np.asarray([[driver.expectation(bra, op, root) for root in roots]
                                     for bra in roots]) for op in (identity, mpo))

        before = matrices("BEFORE-")
        assert np.min(np.linalg.eigvalsh(before[0])) > 1e-8
        ket.info.load_mutable()
        initial_rank = ket.info.get_max_bond_dimension()
        driver.align_mps_center(ket, ket.n_sites - ket.dot)
        ket.info.load_mutable()
        assert ket.info.get_max_bond_dimension() > initial_rank
        driver.align_mps_center(ket, 0)
        for actual, expected in zip(matrices("AFTER-"), before):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(ket.weights, weights)
        assert ket.dot == dot
    finally:
        driver._dmrg = None
        for state in states:
            state.load_mutable()
            state.deallocate()
            state.info.deallocate_mutable()
            state.info.deallocate()
        identity.deallocate()
        mpo.deallocate()
        driver._big_site_hamil.deallocate()
        driver._big_site_fcidump.deallocate()


def test_two_inactive_holes_and_two_external_particles_are_retained_abs_1e_minus_10(driver, tmp_path):
    driver.initialize_system(7, n_elec=4,
                             big_site=dict(SPEC, n_inactive=2))
    h, g = _integrals(7)
    mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
    identity = driver.get_identity_mpo()
    states = []
    try:
        driver.bw.b.Random.rand_seed(84)
        ket = driver.get_random_mps("SA", bond_dim=64, nroots=6)
        states.append(ket)
        _solve(driver, mpo, ket)
        roots = [driver.split_mps(ket, i, f"SS-{i}") for i in range(6)]
        states.extend(roots)
        for root in roots:
            driver.adjust_mps(root, dot=1)
        dets = [d for d in range(128) if d.bit_count() == 4 and (d >> 4).bit_count() <= 2]
        double_hole_particle = [i for i, d in enumerate(dets) if d & 3 == 0 and (d >> 4).bit_count() == 2]
        assert len(dets) == 31 and len(double_hole_particle) == 3
        expected = _projected_hamiltonian(h, g, 0.17, dets)
        exact = np.linalg.eigvalsh(expected)[:6]
        probes = [_product_mps(d, 4, 3, f"PROBE-{i}") for i, d in enumerate(dets)]
        states.extend(probes)
        coefficients = np.asarray([[driver.expectation(p, identity, r) for r in roots] for p in probes])
        np.testing.assert_allclose(expected @ coefficients, coefficients * exact[None, :], atol=1e-10, rtol=0)
        np.testing.assert_allclose(coefficients.conj().T @ coefficients, np.eye(6), atol=1e-10, rtol=0)
        weights = np.sum(abs(coefficients[double_hole_particle]) ** 2, axis=0)
        assert np.all(weights > 1e-8), "legal joint (h,p)=(2,2) sectors must be reachable"
        np.savez(tmp_path / "two-hole-two-particle.npz", coefficients=coefficients,
                 joint_22_weights=weights, expected=expected, exact=exact)
    finally:
        driver._dmrg = None
        for state in states:
            state.load_mutable()
            state.deallocate()
            state.info.deallocate_mutable()
            state.info.deallocate()
        identity.deallocate()
        mpo.deallocate()
        driver._big_site_hamil.deallocate()
        driver._big_site_fcidump.deallocate()


@pytest.mark.parametrize("field,value", [("integral_sha256", "wrong"), ("n_sites", 6),
                                          ("bond_bits", 16), ("block2_sha256", "wrong")])
def test_incompatible_checkpoint_rejected_before_native_load(system, field, value):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("SA", bond_dim=64, nroots=6, dot=1)
    states.append(ket)
    path = Path(driver.scratch) / "SA-big_site.json"
    manifest = json.loads(path.read_text())
    manifest["identity"][field] = value
    path.write_text(json.dumps(manifest))
    # An unsafe native read of this header would fail independently.
    info = Path(driver.scratch) / "SA-mps_info.bin"
    previous = info.read_bytes()
    try:
        info.write_bytes(b"invalid native header")
        with pytest.raises(ValueError, match="incompatible"):
            driver.load_mps("SA", nroots=6)
    finally:
        info.write_bytes(previous)


def test_truncated_root_file_rejected_before_native_load(system):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("SA", bond_dim=64, nroots=6, dot=1)
    states.append(ket)
    path = Path(ket.get_wfn_filename(0, ""))
    previous = path.read_bytes()
    try:
        path.write_bytes(previous[:16])
        with pytest.raises(ValueError, match="truncated"):
            driver.load_mps("SA", nroots=6)
    finally:
        path.write_bytes(previous)


@pytest.mark.parametrize("nroots", [1, 6])
def test_checkpoint_metadata_follow_public_dot_and_center_changes(system, nroots):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("STATE", bond_dim=64, nroots=nroots, dot=2)
    states.append(ket)
    driver.adjust_mps(ket, dot=1)
    driver.align_mps_center(ket, ket.n_sites - 1)
    manifest = driver._read_big_site_manifest("STATE", nroots)
    assert manifest["dot"] == 1 and manifest["center"] == ket.n_sites - 1
    driver.align_mps_center(ket, 0)
    driver.adjust_mps(ket, dot=2)
    manifest = driver._read_big_site_manifest("STATE", nroots)
    assert manifest["dot"] == 2 and manifest["center"] == 0


def test_existing_checkpoint_archive_is_not_overwritten(system, tmp_path):
    driver, mpo, identity, states, h, g = system
    ket = driver.get_random_mps("STATE", bond_dim=64, nroots=6)
    states.append(ket)
    archive = tmp_path / "existing-archive"
    archive.mkdir()
    previous = archive / "STATE-mps_info.bin"
    previous.write_bytes(b"existing user checkpoint")
    driver.restart_dir = str(archive)
    with pytest.raises(FileExistsError, match="overwrite"):
        _solve(driver, mpo, ket)
    assert previous.read_bytes() == b"existing user checkpoint"
    driver.restart_dir = ""


@pytest.mark.parametrize("nroots", [1, 6])
@pytest.mark.parametrize("switch,n_sweeps,archive", [(3, 8, False), (None, 7, False), (3, 8, True)])
def test_saved_state_restart_in_another_process_abs_1e_minus_10(tmp_path, nroots, switch, n_sweeps, archive):
    program = textwrap.dedent('''
        from pathlib import Path
        import sys
        import numpy as np
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes
        from pyblock2.unit_test.test_big_site_driver import SPEC, _solve
        from pyblock2.unit_test.test_big_site_sgf import _integrals
        directory, phase, nroots = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
        switch, n_sweeps = int(sys.argv[4]) or None, int(sys.argv[5])
        archive = bool(int(sys.argv[6]))
        scratch = directory / ("archive" if phase == "read" and archive else "scratch")
        driver = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SGFCPX,
                            stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing")
        states = []
        try:
            driver.initialize_system(6, n_elec=3, big_site=SPEC)
            h, g = _integrals(6)
            mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
            identity = driver.get_identity_mpo()
            if phase == "write":
                if archive:
                    driver.restart_dir = str(directory / "archive")
                    driver.restart_dir_per_sweep = str(directory / "sweep")
                driver.bw.b.Random.rand_seed(84)
                ket = driver.get_random_mps("STATE", bond_dim=64, nroots=nroots)
                _solve(driver, mpo, ket, twosite_to_onesite=switch, n_sweeps=n_sweeps)
                if archive:
                    import json
                    for i in range(n_sweeps):
                        snapshot = json.loads((directory / ("sweep.%d" % i) / "STATE-big_site.json").read_text())
                        assert snapshot["dot"] == (2 if i < switch else 1)
                        assert snapshot["complete"] is True and snapshot["nroots"] == nroots
            else:
                ket = driver.load_mps("STATE", nroots=nroots)
                assert ket.dot == (1 if switch else 2)
            states.append(ket)
            if nroots == 6:
                roots = [driver.split_mps(ket, i, phase + "-ROOT-%d" % i) for i in range(6)]
                states.extend(roots)
            else:
                roots = [ket]
            gram = np.asarray([[driver.expectation(b, identity, r) for r in roots] for b in roots])
            physical_h = np.asarray([[driver.expectation(b, mpo, r) for r in roots] for b in roots])
            if phase == "read":
                old = np.load(directory / "physical-before.npz")
                np.testing.assert_allclose(gram, old["gram"], atol=1e-10, rtol=0)
                np.testing.assert_allclose(physical_h, old["physical_h"], atol=1e-10, rtol=0)
                if nroots == 6 and ket.center != 0:
                    transported = driver.copy_mps(ket, "CENTER-CHECK")
                    states.append(transported)
                    weights = list(transported.weights)
                    driver.align_mps_center(transported, 0)
                    assert list(transported.weights) == weights
                    moved = [driver.split_mps(transported, i, "MOVED-%d" % i) for i in range(6)]
                    states.extend(moved)
                    overlaps = np.asarray([[driver.expectation(b, identity, r) for r in moved] for b in roots])
                    moved_h = np.asarray([[driver.expectation(b, mpo, r) for r in moved] for b in moved])
                    np.testing.assert_allclose(abs(overlaps), np.eye(6), atol=1e-10, rtol=0)
                    np.testing.assert_allclose(moved_h, physical_h, atol=1e-10, rtol=0)
                    np.savez(directory / "center-transport.npz", overlaps=overlaps,
                             before_h=physical_h, after_h=moved_h, weights=weights)
                _solve(driver, mpo, ket, noises=[0.0] * 8)
                assert driver._dmrg.me.dot == (1 if switch else 2)
            else:
                np.savez(directory / "physical-before.npz", gram=gram, physical_h=physical_h)
        finally:
            driver._dmrg = None
            for state in states:
                state.load_mutable()
                state.deallocate()
                state.info.deallocate_mutable()
                state.info.deallocate()
            identity.deallocate()
            mpo.deallocate()
            driver._big_site_hamil.deallocate()
            driver._big_site_fcidump.deallocate()
            driver.finalize()
    ''')
    for phase in ("write", "read"):
        result = subprocess.run([sys.executable, "-c", program, str(tmp_path), phase,
                                 str(nroots), str(switch or 0), str(n_sweeps), str(int(archive))],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        (tmp_path / (phase + ".log")).write_text(result.stdout)
        assert result.returncode == 0, result.stdout
