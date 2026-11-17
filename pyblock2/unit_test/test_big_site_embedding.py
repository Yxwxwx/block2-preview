# block2: Efficient MPO implementation of quantum chemistry DMRG
# Copyright (C) 2026 block2 contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Native CAS transport uses one frame per process and no determinant expansion."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import block2
import numpy as np
import pytest

from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
from pyblock2.unit_test.test_big_site_driver import _solve
from pyblock2.unit_test.test_big_site_sgf import _integrals, _product_mps, _projected_hamiltonian

pytestmark = pytest.mark.skipif(
    not hasattr(getattr(getattr(block2, "cpx", None), "sgf", None), "SpinorFockBigSite"),
    reason="requires native SGFCPX spinor BigSite",
)

SPEC = dict(side="right", n_inactive=2, n_active=4, n_external=3, mrci_order=2)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close_states(states):
    for mps in states:
        mps.load_mutable()
        mps.deallocate()
        mps.info.deallocate_mutable()
        mps.info.deallocate()


def _ordinary_cas_root(driver, bundle, root, tag, bond_dim, n_inactive, n_active):
    """Test-only matching initial guess, using the original native transport."""
    driver._check_big_site_new_tag(tag)
    if not 0 <= root < bundle["nroots"]:
        raise ValueError("CAS root index is out of range")
    source = selected = None
    try:
        source = driver._read_cas_mps_bundle(
            bundle, n_inactive=n_inactive, n_active=n_active)
        selected = (driver._split_native_mps(source, root, source.info.tag + "_ROOT")
                    if isinstance(source, driver.bw.bs.MultiMPS) else source)
        driver.adjust_mps(selected, dot=1)
        driver.align_mps_center(selected, 0)
        driver.adjust_mps(selected, dot=1)
        result = driver._embed_cas_unfused(
            selected, tag, bond_dim, n_inactive=n_inactive)
        driver.align_mps_center(result, 0)
        driver.adjust_mps(result, dot=2)
        result.save_data()
        result.info.save_data(str(Path(driver.scratch) / (tag + "-mps_info.bin")))
        return result
    finally:
        _close_states(([selected] if selected is not None and selected is not source else [])
                      + ([source] if source is not None else []))


def _make_cas_bundle(directory):
    """Test-only exporter; the chemistry input supplies the formal F bundle."""
    directory = Path(directory)
    persistent = directory / "checkpoint"
    persistent.mkdir()
    h, g = _integrals(9)
    active, core = list(range(2, 6)), list(range(2))
    hcas = h[np.ix_(active, active)].copy()
    for p in range(4):
        for q in range(4):
            hcas[p, q] += sum(g[active[p], active[q], i, i] - g[active[p], i, i, active[q]] for i in core)
    gcas = np.ascontiguousarray(g[np.ix_(active, active, active, active)])
    ecas = 0.17 + sum(h[i, i] for i in core)
    ecas += 0.5 * sum(g[i, i, j, j] - g[i, j, j, i] for i in core for j in core)
    assert abs(ecas.imag) < 1e-13
    ecas = float(ecas.real)
    dets = [d for d in range(512) if d.bit_count() == 4 and (d >> 6).bit_count() <= 2]
    active_dets = [d for d in range(16) if d.bit_count() == 2]
    cas_rows = [dets.index(3 | (d << 2)) for d in active_dets]
    full_h = _projected_hamiltonian(h, g, 0.17, dets)
    active_h = _projected_hamiltonian(hcas, gcas, ecas, active_dets)
    np.testing.assert_allclose(active_h, full_h[np.ix_(cas_rows, cas_rows)], atol=1e-12, rtol=0)
    driver = DMRGDriver(scratch=str(directory / "source-scratch"),
                        symm_type=SymmetryTypes.SGFCPX, stack_mem=256 << 20,
                        n_threads=1, n_mkl_threads=1, seq_type="Nothing")
    states = []
    try:
        driver.initialize_system(4, n_elec=2)
        mpo = driver.get_qc_mpo(hcas, gcas, ecore=ecas, integral_cutoff=0,
                                algo_type=MPOAlgorithmTypes.NoTransConventionalNC, iprint=0)
        identity = driver.get_identity_mpo()
        driver.bw.b.Random.rand_seed(47)
        ket = driver.get_random_mps("REFERENCE", bond_dim=64, nroots=6, dot=2)
        states.append(ket)
        ket.weights = driver.bw.VectorFP([0.05, 0.10, 0.15, 0.20, 0.20, 0.30])
        _solve(driver, mpo, ket)
        roots = [driver.split_mps(ket, i, f"REFERENCE-ROOT-{i}") for i in range(6)]
        states.extend(roots)
        for root in roots:
            driver.adjust_mps(root, dot=1)
        probes = [_product_mps(d, 3, 1, f"CAS-PROBE-{i}") for i, d in enumerate(active_dets)]
        states.extend(probes)
        coefficients = np.asarray([[driver.expectation(p, identity, r) for r in roots] for p in probes])
        gram = np.asarray([[driver.expectation(b, identity, r) for r in roots] for b in roots])
        physical_h = np.asarray([[driver.expectation(b, mpo, r) for r in roots] for b in roots])
        np.testing.assert_allclose(gram, np.eye(6), atol=1e-10, rtol=0)
        np.testing.assert_allclose(physical_h, np.diag(np.linalg.eigvalsh(active_h)), atol=1e-10, rtol=0)
        np.testing.assert_allclose(physical_h, coefficients.conj().T @ active_h @ coefficients, atol=1e-10, rtol=0)
        np.savez(directory / "problem.npz", h=h, g=g, full_h=full_h,
                 dets=dets, cas_rows=cas_rows, source_coefficients=coefficients,
                 source_gram=gram, source_h=physical_h, hcas=hcas, gcas=gcas, ecas=ecas)
        info_path = Path(driver.scratch) / "REFERENCE-mps_info.bin"
        ket.save_data()
        ket.info.save_data(str(info_path))
        files = [("info", -1, info_path), ("mps", -1, Path(ket.get_filename(-1)))]
        tensor_sites = [i for i, tensor in enumerate(ket.tensors) if tensor is not None]
        files.extend(("tensor", i, Path(ket.get_filename(i))) for i in tensor_sites)
        files.extend((side, i, Path(ket.info.get_filename(side == "left", i)))
                     for side in ("left", "right") for i in range(5))
        files.extend(("wfn", i, Path(ket.get_wfn_filename(i, ""))) for i in range(6))
        records = []
        for role, index, source in files:
            target = persistent / source.name
            with source.open("rb") as src, target.open("xb") as dst:
                dst.write(src.read())
            target.chmod(0o444)
            records.append(dict(role=role, index=index, name=source.name,
                                bytes=target.stat().st_size, sha256=_sha256(target)))
        bundle = dict(kind="block2-native-cas-v1", format=driver._native_mps_format(),
                      directory=str(persistent.resolve()), tag=ket.info.tag,
                      n_sites=4, n_elec=2, nroots=6, is_multi=True,
                      weights=list(ket.weights), orbital_order=list(range(4)),
                      tensor_sites=tensor_sites, dot=ket.dot, center=ket.center,
                      canonical_form=ket.canonical_form, files=records)
        (directory / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    finally:
        driver._dmrg = None
        _close_states(states)
        identity.deallocate()
        mpo.deallocate()
        driver.finalize()


@pytest.fixture(scope="module")
def cas_reference(tmp_path_factory):
    directory = tmp_path_factory.mktemp("native-cas-reference")
    program = "from pyblock2.unit_test.test_big_site_embedding import _make_cas_bundle; import sys; _make_cas_bundle(sys.argv[1])"
    result = subprocess.run([sys.executable, "-c", program, str(directory)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    (directory / "source.log").write_text(result.stdout)
    assert result.returncode == 0, result.stdout
    return directory


@pytest.fixture
def embedded_system(cas_reference, tmp_path):
    data = np.load(cas_reference / "problem.npz")
    bundle = json.loads((cas_reference / "bundle.json").read_text())
    driver = DMRGDriver(scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
                        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing")
    states = []
    try:
        driver.initialize_system(9, n_elec=4, big_site=SPEC)
        h, g = data["h"], data["g"]
        h.flags.writeable = g.flags.writeable = False
        mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
        identity = driver.get_identity_mpo()
        yield driver, mpo, identity, states, data, bundle
    finally:
        driver._dmrg = None
        _close_states(states)
        identity.deallocate()
        mpo.deallocate()
        driver._big_site_hamil.deallocate()
        driver._big_site_fcidump.deallocate()
        driver.finalize()
        data.close()


def _physical_coefficients(system, roots):
    driver, mpo, identity, states, data, bundle = system
    for root in roots:
        driver.adjust_mps(root, dot=1)
    probes = [_product_mps(int(d), 6, 3, f"FULL-PROBE-{i}") for i, d in enumerate(data["dets"])]
    states.extend(probes)
    coefficients = np.asarray([[driver.expectation(p, identity, r) for r in roots] for p in probes])
    gram = np.asarray([[driver.expectation(b, identity, r) for r in roots] for b in roots])
    physical_h = np.asarray([[driver.expectation(b, mpo, r) for r in roots] for b in roots])
    return coefficients, gram, physical_h


@pytest.mark.parametrize("whole_sa,dot", [(True, 1), (True, 2), (False, 2)],
                         ids=["whole-sa-one-site", "whole-sa-two-site", "per-root-ss"])
def test_lossless_cas_embedding_full_gram_h_and_frozen_sectors_abs_1e_minus_10(embedded_system, tmp_path, whole_sa, dot):
    driver, mpo, identity, states, data, bundle = embedded_system
    mtimes = {x["name"]: (Path(bundle["directory"]) / x["name"]).stat().st_mtime_ns for x in bundle["files"]}
    if whole_sa:
        ket = driver.embed_cas_mps(bundle, tag="EMBED-SA", bond_dim=64, dot=dot)
        states.append(ket)
        assert isinstance(ket, driver.bw.bs.MultiMPS) and ket.nroots == 6
        assert list(ket.weights) == bundle["weights"]
        assert ket.dot == dot and ket.center == 0 and ket.n_sites == 7
        assert {q.n for q in ket.info.right_dims_fci[6].quanta} == {0, 1, 2}
        roots = [driver.split_mps(ket, i, f"EMBED-ROOT-{i}") for i in range(6)]
    else:
        roots = [driver.embed_cas_mps(bundle, root=i, tag=f"EMBED-SS-{i}", bond_dim=64, dot=dot) for i in range(6)]
        assert all(not isinstance(r, driver.bw.bs.MultiMPS) for r in roots)
    states.extend(roots)
    coefficients, gram, physical_h = _physical_coefficients(embedded_system, roots)
    cas_rows = data["cas_rows"]
    mask = np.ones(len(coefficients), dtype=bool)
    mask[cas_rows] = False
    np.testing.assert_allclose(gram, data["source_gram"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(physical_h, data["source_h"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(coefficients[cas_rows], data["source_coefficients"], atol=1e-10, rtol=0)
    assert np.max(np.sum(abs(coefficients[mask]) ** 2, axis=0)) < 1e-12
    for record in bundle["files"]:
        source = Path(bundle["directory"]) / record["name"]
        assert _sha256(source) == record["sha256"] and source.stat().st_mtime_ns == mtimes[record["name"]]
    np.savez(tmp_path / "embedding-state.npz", coefficients=coefficients, gram=gram,
             physical_h=physical_h, source_h=data["source_h"])


def test_embedding_rejects_incompatible_or_incomplete_native_input(embedded_system):
    driver, mpo, identity, states, data, bundle = embedded_system
    for field, value in (("bond_bits", 16), ("block2_sha256", "wrong"), ("scalar", "float64")):
        bad = dict(bundle, format=dict(bundle["format"], **{field: value}))
        with pytest.raises(ValueError, match="incompatible"):
            driver.embed_cas_mps(bad, tag="BAD-FORMAT")
    bad = dict(bundle, files=bundle["files"][:-1])
    with pytest.raises(ValueError, match="inventory"):
        driver.embed_cas_mps(bad, tag="BAD-INVENTORY")
    bad = dict(bundle, files=[dict(x, sha256="wrong") if i == 0 else x for i, x in enumerate(bundle["files"])])
    with pytest.raises(ValueError, match="fingerprint"):
        driver.embed_cas_mps(bad, tag="BAD-HASH")
    with pytest.raises(ValueError, match="root index"):
        driver.embed_cas_mps(bundle, root=6, tag="BAD-ROOT")
    with pytest.raises(ValueError, match="actual rank"):
        driver.embed_cas_mps(bundle, tag="TOO-SMALL", bond_dim=1)


def test_two_site_native_noise_enriches_pure_cas_all_six_roots_abs_1e_minus_10(embedded_system, tmp_path):
    driver, mpo, identity, states, data, bundle = embedded_system
    ket = driver.embed_cas_mps(bundle, tag="MRCI-SA", bond_dim=64, dot=2)
    states.append(ket)
    result = _solve(driver, mpo, ket)
    exact = np.linalg.eigvalsh(data["full_h"])[:6]
    np.testing.assert_allclose(result, exact, atol=1e-10, rtol=0)
    roots = [driver.split_mps(ket, i, f"MRCI-ROOT-{i}") for i in range(6)]
    states.extend(roots)
    coefficients, gram, physical_h = _physical_coefficients(embedded_system, roots)
    np.testing.assert_allclose(gram, np.eye(6), atol=1e-10, rtol=0)
    np.testing.assert_allclose(data["full_h"] @ coefficients, coefficients * exact[None, :], atol=1e-10, rtol=0)
    dets = data["dets"]
    joint = {}
    for holes in range(3):
        for particles in range(3):
            mask = np.asarray([2 - (int(d) & 3).bit_count() == holes and (int(d) >> 6).bit_count() == particles for d in dets])
            joint[f"h{holes}p{particles}"] = np.sum(abs(coefficients[mask]) ** 2, axis=0)
    assert np.all(joint["h0p0"] < 1 - 1e-8)
    assert np.all(joint["h2p2"] > 1e-8)
    np.savez(tmp_path / "enriched-states.npz", coefficients=coefficients, gram=gram,
             physical_h=physical_h, exact=exact, **joint)


def test_ordinary_cas_initial_guess_matches_spinor_big_site_and_retains_cisd(cas_reference, tmp_path):
    data = np.load(cas_reference / "problem.npz")
    bundle = json.loads((cas_reference / "bundle.json").read_text())
    driver = DMRGDriver(scratch=str(tmp_path / "ordinary"), symm_type=SymmetryTypes.SGFCPX,
                        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing")
    states, mpo, identity = [], None, None
    try:
        driver.initialize_system(9, n_elec=4)
        for ni, na in [(-1, 4), (3, 4), (2, 0), (2, 7), (2, 1)]:
            with pytest.raises(ValueError, match="partition"):
                driver._read_cas_mps_bundle(bundle, n_inactive=ni, n_active=na)
        mpo = driver.get_qc_mpo(data["h"], data["g"], ecore=0.17, integral_cutoff=0,
                               algo_type=MPOAlgorithmTypes.NoTransConventionalNC, iprint=0)
        identity = driver.get_identity_mpo()
        roots = []
        for i in range(6):
            roots.append(_ordinary_cas_root(driver, bundle, i, f"MATCHED-{i}", 64, 2, 4))
            states.append(roots[-1])
        for root in roots:
            assert isinstance(root.info, driver.bw.brs.MRCIMPSInfo)
            assert (root.info.n_inactive, root.info.n_external, root.info.ci_order) == (2, 3, 2)
            dim = root.info.right_dims_fci[6]
            assert all(dim.quanta[i].n <= 2 or dim.n_states[i] == 0 for i in range(dim.n))
            driver.adjust_mps(root, dot=1)
        determinants = [d for d in range(512) if d.bit_count() == 4]
        probes = [_product_mps(d, 8, 1, f"ORDINARY-PROBE-{i}") for i, d in enumerate(determinants)]
        states.extend(probes)
        coefficients = np.asarray([[driver.expectation(probe, identity, root) for root in roots] for probe in probes])
        expected = np.zeros_like(coefficients)
        active_dets = [d for d in range(16) if d.bit_count() == 2]
        expected[[determinants.index(3 | (d << 2)) for d in active_dets]] = data["source_coefficients"]
        np.testing.assert_allclose(coefficients, expected, atol=1e-10, rtol=0)
        gram = np.asarray([[driver.expectation(bra, identity, ket) for ket in roots] for bra in roots])
        physical_h = np.asarray([[driver.expectation(bra, mpo, ket) for ket in roots] for bra in roots])
        np.testing.assert_allclose(gram, data["source_gram"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(physical_h, data["source_h"], atol=1e-10, rtol=0)
        exact = np.linalg.eigvalsh(data["full_h"])
        shift = float(np.ptp(exact)) + 1
        for i, root in enumerate(roots):
            driver.align_mps_center(root, 0)
            driver.adjust_mps(root, dot=2)
            for projector in roots[:i]:
                driver.adjust_mps(projector, dot=2)
            _solve(driver, mpo, root, dav_type="Normal", proj_mpss=roots[:i] or None,
                   proj_weights=[shift] * i or None)
        for root in roots:
            driver.adjust_mps(root, dot=1)
        coefficients = np.asarray([[driver.expectation(probe, identity, root) for root in roots] for probe in probes])
        legal = [determinants.index(int(d)) for d in data["dets"]]
        forbidden = [i for i in range(len(determinants)) if i not in legal]
        np.savez(tmp_path / "matched-cas-result.npz", coefficients=coefficients, initial_coefficients=expected,
                 legal=legal, full_h=data["full_h"], exact=exact,
                 final_h=np.asarray([[driver.expectation(bra, mpo, ket) for ket in roots] for bra in roots]),
                 final_gram=np.asarray([[driver.expectation(bra, identity, ket) for ket in roots] for bra in roots]))
        assert np.max(np.sum(abs(coefficients[forbidden])**2, axis=0)) < 1e-12
        np.testing.assert_allclose(data["full_h"] @ coefficients[legal],
                                   coefficients[legal] * exact[:6], atol=1e-10, rtol=0)
        np.testing.assert_allclose(coefficients.conj().T @ coefficients, np.eye(6), atol=1e-10, rtol=0)
        for entry in bundle["files"]:
            assert _sha256(Path(bundle["directory"]) / entry["name"]) == entry["sha256"]
    finally:
        driver._dmrg = None
        _close_states(states)
        if identity is not None:
            identity.deallocate()
        if mpo is not None:
            hamil = mpo.hamil
            mpo.deallocate()
            if hamil != driver.ghamil:
                hamil.deallocate()
        driver.finalize()
        data.close()
