# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native RR extraction/restart through the existing DMRGDriver."""
import copy
import hashlib
import json

import numpy as np
import pytest

from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.unit_test.test_big_site_sgf import _integrals, _product_mps


@pytest.fixture
def model(tmp_path):
    driver = DMRGDriver(scratch=str(tmp_path / "scratch"), symm_type=SymmetryTypes.SGFCPX,
                        stack_mem=256 << 20, n_threads=1, n_mkl_threads=1, seq_type="Nothing")
    assert hasattr(driver.bw.bs, "RenormalizedResidueSpace"), "test requires the rebuilt original RR extension"
    driver.initialize_system(5, n_elec=2,
        big_site=dict(side="right", n_inactive=0, n_active=3, n_external=2, mrci_order=2))
    h, g = _integrals(5)
    mpo = driver.get_qc_mpo(h, g, ecore=0.17, integral_cutoff=0, iprint=0)
    ket = driver.get_random_mps("RR-INPUT", bond_dim=16, nroots=6, dot=2)
    manifest = dict(schema="block2-spinor-rr-basis-v1", symmetry="SGF", dtype="complex128",
        n_elec=2, n_roots=6, weights=list(ket.weights),
        orbital_basis_id=hashlib.sha256(np.eye(5, dtype=complex).tobytes()).hexdigest(),
        parent_integral_id=driver._big_site_integrals["sha256"],
        model_integral_id=driver._big_site_integrals["sha256"],
        internal_spinor_ids=[0, 1, 2], buffer_spinor_ids=[3, 4],
        n_inactive_spinors=0, n_active_spinors=3,
        sd_limits=dict(inactive_holes=2, external_particles=2),
        ecore_convention="full-correlation-space-constant-added-once",
        integral_convention_id="complex-chemist-full-v1", source_mps_tags=[ket.info.tag],
        source_root_energies=None, source_root_residuals=None, model_bond_schedule=[])
    yield driver, ket, manifest
    ket.load_mutable(); ket.deallocate()
    ket.info.deallocate_mutable(); ket.info.deallocate()
    mpo.deallocate()
    driver._big_site_hamil.deallocate()
    driver._big_site_fcidump.deallocate()
    driver.finalize()


def test_rr_extract_save_load_and_content_guard(model, tmp_path):
    driver, ket, manifest = model
    source_header = open(ket.get_filename(-1), "rb").read()
    rr = driver.extract_rr_basis(ket, tag="RR-SPACE", manifest=manifest)
    rr.validate()
    assert rr.n_internal_sites == 3
    assert len(rr.source_records) == 6
    assert open(ket.get_filename(-1), "rb").read() == source_header
    for record in rr.source_records:
        for values in record["projection_losses"].values():
            assert max(values, default=0) < 1E-10
    destination = tmp_path / "saved"
    driver.save_rr_basis(rr, destination)
    assert json.loads((destination / "manifest.json").read_text())["complete"]
    loaded = driver.load_rr_basis(destination)
    rr.require_compatible(loaded)
    reused = json.loads((destination / "manifest.json").read_text())
    reused.update(basis_id="stale", native_bytes=1, space_kind="union", parents=["old"])
    fresh = driver.extract_rr_basis(ket, tag="RR-FRESH", manifest=reused)
    assert "basis_id" not in driver._rr_manifests[fresh]
    assert "parents" not in driver._rr_manifests[fresh]
    assert driver._rr_content_id(fresh) != "stale"
    assert dict(rr.sector_ranks) == dict(loaded.sector_ranks)
    for a, b in zip(rr.source_records, loaded.source_records):
        assert a["source_id"] == b["source_id"]
        for q in a["maps"]:
            np.testing.assert_array_equal(a["maps"][q], b["maps"][q])
    with pytest.raises(FileExistsError):
        driver.save_rr_basis(rr, destination)
    with pytest.raises(ValueError, match="budget"):
        driver.load_rr_basis(destination, max_native_bytes=1)
    path = destination / "basis.bin"
    damaged = bytearray(path.read_bytes()); damaged[-1] ^= 1; path.write_bytes(damaged)
    with pytest.raises(ValueError, match="fingerprint"):
        driver.load_rr_basis(destination)


@pytest.mark.parametrize("key,value", [
    ("orbital_basis_id", "not-a-hash"), ("internal_spinor_ids", [0, 0, 2]),
    ("buffer_spinor_ids", [2, 4]), ("weights", [0.0] * 6),
    ("dtype", "float64"), ("n_elec", True),
    ("sd_limits", {"inactive_holes": 1, "external_particles": 2}),
    ("integral_convention_id", "real-eri-8fold"),
])
def test_rr_manifest_rejects_incompatible_input(model, key, value):
    driver, ket, manifest = model
    manifest = copy.deepcopy(manifest); manifest[key] = value
    with pytest.raises(ValueError):
        driver.extract_rr_basis(ket, manifest=manifest)


def test_rr_rejects_incomplete_bundle(model, tmp_path):
    driver, _, _ = model
    incomplete = tmp_path / "incomplete"; incomplete.mkdir()
    (incomplete / "basis.bin").write_bytes(b"partial")
    with pytest.raises(FileNotFoundError):
        driver.load_rr_basis(incomplete)


def test_rr_six_single_root_inputs(model, tmp_path):
    driver, _, manifest = model
    states = [driver.get_random_mps("SS-%d" % r, bond_dim=16, nroots=1, dot=1) for r in range(6)]
    try:
        manifest = copy.deepcopy(manifest)
        manifest["source_mps_tags"] = [state.info.tag for state in states]
        rr = driver.extract_rr_basis(states, tag="SS-SPACE", manifest=manifest)
        assert rr.n_sources == 6
        driver.save_rr_basis(rr, tmp_path / "ss")
        loaded = driver.load_rr_basis(tmp_path / "ss")
        assert loaded.n_sources == 6
        rr.require_compatible(loaded)
    finally:
        for state in states:
            state.load_mutable(); state.deallocate()
            state.info.deallocate_mutable(); state.info.deallocate()


def test_rr_merge_protects_reference_and_restarts(model, tmp_path):
    driver, ket, manifest = model
    candidate = driver.extract_rr_basis(ket, tag="MODEL", manifest=manifest)
    reference_mps = _product_mps(3, 3, 2, "CAS-PROTECT")
    try:
        reference_manifest = copy.deepcopy(manifest)
        reference_manifest.update(n_roots=1, weights=[1.0], source_mps_tags=[reference_mps.info.tag])
        reference = driver.extract_rr_basis(reference_mps, tag="REFERENCE", manifest=reference_manifest)
        merged = driver.merge_rr_bases([candidate, candidate], protected_basis=reference,
                                       rank_caps={2: 1})
        assert merged.n_sources == 7
        assert dict(merged.sector_ranks)[2] == 1
        protected = [entry for entry in merged.source_summary if entry["protected_source"]]
        assert len(protected) == 1
        assert protected[0]["state_error_bound"] < 1E-10
        driver.save_rr_basis(merged, tmp_path / "merged")
        loaded = driver.load_rr_basis(tmp_path / "merged")
        merged.require_compatible(loaded)
        assert loaded.n_sources == 7
        assert list(loaded.source_summary) == list(merged.source_summary)
        final = driver.get_rr_mps(loaded, nroots=1, tag="RR-FINAL")
        assert final.center == 3 and final.dot == 1
        assert final.canonical_form == "LLLT"
        assert final.nroots == 1
        assert list(final.weights) == [1.0]
        assert driver._rr_mps_spaces[final] is loaded
        with pytest.raises(FileExistsError):
            driver.get_rr_mps(loaded, nroots=1, tag="RR-FINAL")
        with pytest.raises(ValueError, match="nroots"):
            driver.get_rr_mps(loaded, nroots=6, tag="WRONG-ROOTS")
        final.load_mutable(); final.deallocate()
        final.info.deallocate_mutable(); final.info.deallocate()
        with pytest.raises(ValueError, match="protected rank"):
            driver.merge_rr_bases([candidate], protected_basis=reference, rank_caps={2: 0})
        with pytest.raises(ValueError, match="external vacuum"):
            driver.merge_rr_bases([candidate], protected_basis=candidate)
    finally:
        reference_mps.load_mutable(); reference_mps.deallocate()
        reference_mps.info.deallocate_mutable(); reference_mps.info.deallocate()
