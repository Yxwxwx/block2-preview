Complex spinor BigSite MRCISD
=============================

The original :py:class:`pyblock2.driver.core.DMRGDriver` supports an opt-in,
rightmost external BigSite with genuinely complex SGF wavefunctions. It uses
the existing quantum-chemistry MPO and native DMRG algorithms. The current
implementation supports native OpenMP/MPI, C1 symmetry, and at most two
correlated inactive spinors. Leftmost spinor BigSites, +Q and AQCC remain
outside this interface's validated scope. The RR interface is described below.

The native small-model tests cover six-root SA, SA followed by projected SS,
direct projected SS, and checkpoint transport. Six-root SA, direct SS, and
SA-to-SS have also passed numerical and fresh-process restart checks on F
with four external spinors. All three routes agree with the six-root
ordinary-chain MRCISD control within ``6.42e-11 Eh`` in that window. Larger
windows and full-external F six-root chemical acceptance remain in progress; a
successful solver return alone does not establish that acceptance.

Build requirements
------------------

Rebuild the original ``block2`` extension with ``USE_BIG_SITE``, ``USE_SG``
and ``USE_COMPLEX`` enabled. Both explicit instantiation and
``EXP_TMPL=NONE`` are supported. No additional library or Python driver is
required. An older extension without ``block2.cpx.sgf.SpinorFockBigSite``
raises a capability error. Keep ``block2`` and ``pyblock2`` from the same
source checkout.

``LARGE_BOND`` selects 32-bit bond counts; it does not select 64-bit bond
counts. MKL ILP64 is a separate build choice for BLAS/LAPACK integers. Basis
and matrix dimensions are checked against their native capacities. In an
MKL ILP64 build, native CSR row/column indices are also 64-bit; operator
budgets use their actual sizes rather than a 32-bit-index estimate.

Layout and Hamiltonian
----------------------

All orbital counts mean individual spinors. Supply full, complex128,
unantisymmetrized chemists' integrals in the original ordering:

.. math::

   H = E_0 + \sum_{pq} h_{pq} C_p D_q
       + \frac12\sum_{pqrs}(pq|rs) C_p C_r D_s D_q.

The layout is ``inactive | active | external``. For example, the F reference
has nine electrons, two inactive spinors and sixteen active spinors::

    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    # h.shape == (K, K), g.shape == (K, K, K, K), both complex128.
    K = h.shape[0]
    driver = DMRGDriver(
        scratch=scratch, symm_type=SymmetryTypes.SGFCPX,
        n_threads=n_threads, n_mkl_threads=1,
        stack_mem=stack_bytes, seq_type="Nothing",
    )
    driver.initialize_system(
        n_sites=K, n_elec=9, orb_sym=[0] * K,
        big_site=dict(
            side="right", n_inactive=2, n_active=16,
            n_external=K - 18, mrci_order=2,
            max_operator_bytes=operator_budget_bytes,
        ),
    )
    mpo = driver.get_qc_mpo(h, g, ecore=econst, integral_cutoff=0)
    layout = driver.get_big_site_info()

Here ``driver.n_orbitals == K`` and ``driver.n_sites == 19``. The latter
counts MPS sites. ``orb_sym`` still has length K. Initialization prepares
the layout; ``get_qc_mpo`` builds the integral-dependent basis and marks the
system ready. Accessing ``basis``, MPS creation or restart before that point
raises an error. Replacing a ready Hamiltonian or layout is rejected.

The external local dimension is ``1 + Nv + Nv*(Nv-1)//2``. Its two-electron
sector uses colex ordering ``pair(a,b) = b*(b-1)//2 + a``, with ``a < b``.
The two inactive ordinary sites remain correlated. The model permits both
``0 <= holes <= 2`` and ``0 <= external_electrons <= 2``, including ``(2,2)``.
It does not impose a bound on their sum. The active electron number can
change during optimization. Compound operators are projected only after
their complete fermion word has acted.

The default native operator-cache cap is 1 GiB. Choose an explicit cap from
the process budget for large external spaces. ``get_big_site_info()``
reports live operator counts, numerical nonzeros and allocated bytes by
H, R/RD, P/PD, Q and ordinary-operator families. Stack size is not total
process memory. Full ERIs, native integral storage, operators and other
workspace also consume memory. The master input buffers are preserved;
any cutoff or required working conversion is recorded in this report.

Six-root workflows
------------------

Ordinary calls without ``big_site`` retain their existing behavior. In
BigSite mode, the ordinary solver entry point accepts native SA::

    ket = driver.get_random_mps("SA", bond_dim=initial_M, nroots=6)
    ket.weights = driver.bw.VectorFP([1.0 / 6.0] * 6)
    energies = driver.dmrg(
        mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims,
        noises=noises, thrds=thrds, tol=0,
        real_density_matrix=False, dav_type="Normal", dav_max_iter=4000,
    )
    history = tuple(x.copy() for x in driver.get_dmrg_results())

SA returns a list and SS returns a scalar, as in ordinary mode. Copy the
history after every call: a later solve replaces it. ``thrds`` specifies
the squared local Davidson residual threshold. It is not a global
projected-residual bound.

The F validation uses ``dav_type="Normal"`` (Olsen preconditioning).
Its warmup follows the native ``block2main`` BigSite schedule. The reduced
six-root SA test passed with ``thrds=1e-12`` in its final zero-noise sweeps.
The same threshold did not meet the projected SS orthogonality criterion;
six-root SS continuations with ``thrds=1e-16`` have passed the reduced F
numerical and restart checks. Choose the final tolerance using physical
energies and the full Gram matrix, as well as larger-M continuation.
These local squared residual thresholds do not establish
global convergence. An endpoint with a zero soft
iteration budget skips the eigensolver while retaining native noise and
shared SVD. Its energies are explicitly unevaluated and excluded from
sweep energy selection.

Use the original split and projection operations for SA to SS::

    roots = [driver.split_mps(ket, i, "SS-" + str(i)) for i in range(6)]
    for i, root in enumerate(roots):
        driver.dmrg(
            mpo, root, n_sweeps=len(bond_dims), bond_dims=bond_dims,
            noises=noises, thrds=thrds, tol=0,
            real_density_matrix=False, dav_type="Normal", dav_max_iter=4000,
            proj_mpss=roots[:i] or None,
            proj_weights=[projection_shift] * i or None,
        )

Direct SS uses six independent single-root initial guesses and the same
projection calls. Keep previously refined roots alive as projectors. All
roots share the same physical MPO and operator cache. Recompute physical
energies with ``expectation`` and an identity norm; the projected solver's
return may include a penalty contribution.

BigSite sweeps start at the left endpoint. The driver configures the
one-site endpoint and shared weighted SVD internally. Keep the default
``decomp_type``: ordinary SA two-site updates use density matrices. Do not
request a chain-wide SVD or real density matrix. Two-site sweeps with
native perturbative noise can enrich a CAS-only guess. Merely increasing
M does not prove that all allowed sectors became accessible.

CAS transport and restart
-------------------------

``embed_cas_mps(checkpoint, root=None, tag="CAS", bond_dim=500, dot=2)``
accepts a generic ``block2-native-cas-v1`` dictionary. ``root=None`` retains
the whole native MultiMPS, shared tensors and weights; an integer selects
one root using the existing native split. The source stays read-only and
is staged under private tags in owned scratch. A bond dimension below the
source's actual rank is rejected.

The bundle records the exact extension SHA-256, SGFCPX/complex128 format,
byte order, bond width, source target and basis, orbital order, roots,
weights, center/dot, and a role-indexed inventory with sizes and SHA-256
for native info, mutable dimensions, tensors and MultiMPS wavefunctions.
Unverifiable or incompatible native data are rejected before loading.
The socutils chemical input exports this dictionary as ``bundle.json``::

    import json
    with open(bundle_path) as stream:
        bundle = json.load(stream)
    ket = driver.embed_cas_mps(bundle, tag="MRCISD-SA", bond_dim=M, dot=2)
    root = driver.embed_cas_mps(bundle, root=0, tag="MRCISD-SS-0", bond_dim=M)

BigSite checkpoints add a ``TAG-big_site.json`` sidecar without changing
the native binary format. Restore from a complete copy in new scratch
after reconstructing the identical layout and physical Hamiltonian::

    ket = driver.load_mps("MRCISD-SA", nroots=6)

Layout, basis, integrals, build format, weights and native state metadata
must agree. Native end-of-sweep and per-sweep archives are supported;
``restart_dir_optimal_mps`` and its per-sweep variant are rejected. A
solver restart means loading an MPS, not merely reusing integral files.
Only one driver may own the global Block2 frame in a process. Release
native states, MPOs and Hamiltonians before finalizing that frame.

Chemical validation
--------------------

The socutils ``examples/f_x2c_bigsite_mrcisd.py`` input provides separate
``reference``, ``export``, ``mrci`` and ``check`` processes, plus a reduced
ordinary-chain ``control``. The historical F validation uses the full-ERI, equally weighted SA6,
second-order X2CAMF DMRG-SCF example. The current RR development benchmark
uses ordinary X2CAMF-HF and exact-CI X2C-CASSCF orbitals for Ga, as described
below. Active-space
reference integrals cannot be reused as the nine-electron full-space
Hamiltonian. Export uses the archived AO core Hamiltonian and converged
MOs, then validates refreezing against the original active integrals.

The ordinary ``control`` accepts ``--restart`` with a complete six-root
ordinary checkpoint. It verifies the native build, Hamiltonian and file
hashes, preserves ``MRCIMPSInfo``, and reproduces the initial physical H/Gram.
The source supplies initial guesses; the continuation records its provenance
and must pass its own sweep, residual and requested refinement checks.

The ``sa-ss`` stage can load a completed ``sa`` checkpoint with ``--restart``.
It verifies the saved six-root physical H/Gram, records the pre-SS states
and weights, and performs native projected SS refinement. The ``check``
stage accepts ``--solver-log`` to audit each root's local residual and
iteration budget alongside the saved physical sweep and any larger-M data.
It also measures the complex overlap with the six embedded CAS reference
states. SA-to-SS refinement saves its pre-/post-refinement overlap. Both
reports include six-state and lower-four/upper-two overlap singular values;
individual root phases and rotations within a degenerate subspace are not
fixed artificially.

Acceptance requires all six physical energies, norms, the full Gram
matrix, joint hole/external-particle weights, complete noiseless sweep
cycles and fresh-process checkpoint recovery. Set ``refine_bond_dim`` to
``null`` in the chemistry schedule to omit larger-M continuation for a
development correctness run. An integer requests the original larger-M
calculation and its convergence checks. Omitted M convergence is reported
as ``not_evaluated``; it does not establish production energy accuracy.
Fixed-M sweep stability compares each direction with the same direction in
the next complete forward/backward cycle, allowing a stable directional
truncation offset.
Reduced F windows compare all three BigSite routes with six sequential
ordinary ``MRCIMPSInfo`` solves. Different finite-M SA/SS truncations need
not agree at equal M. Unmeasured global residuals and performance
components must be reported as ``not_measured``.

A separate scalar F/6-31g ground-state regression reuses identical saved
spatial orbitals. Real SZ/FockBigSite and SU2/CSFBigSite energies agree with
zero-imaginary SGFCPX spinor BigSite energies within ``3e-14 Eh`` on the final
build. This checks the scalar limit with one root; the relativistic F
six-root acceptance uses the full-ERI reference specified above.

Native renormalized-residue calculation
--------------------------------------

The opt-in RR path uses the existing ``DMRGDriver`` and the original
``block2.cpx.sgf`` extension with native complex128 SGF/C1 and OpenMP/MPI.
Set ``mpi=True`` when constructing the driver under ``mpirun``. QC operators
use the native ``ParallelRuleQC`` and ``ParallelMPO``; the RR endpoint solver
uses the environment's communicator. Basis extraction and checkpoint
publication run on the root rank, with failures communicated to all ranks.

The tested MPI layout is multiple ranks on one node, sharing that node's
local ``/nvme`` scratch directory. Allocate stack memory per rank so their
sum stays within the job's memory budget. Cross-node use with independent
node-local scratch directories has not been validated: native checkpoint
files must be visible to all participating ranks. All ranks must call the
same driver operations with matching physical inputs and tags.

The standalone regression ``pyblock2/unit_test/mpi_big_site_rr.py`` accepts
a fresh shared scratch directory. It checks noisy six-root BigSite sweeps,
read-only RR extraction, full-buffer RR energies against determinant CI,
checkpoint reload, and propagation of root-write and rank-local budget
errors. For example, within a 16-core Slurm allocation::

    OMP_NUM_THREADS=4 mpirun -np 4 --bind-to core --map-by slot:PE=4 \
        python -m pyblock2.unit_test.mpi_big_site_rr /nvme/$USER/fresh-rr-test

Repeat the command with ``--restart`` appended to validate the checkpoint in
fresh MPI processes. Both 2 ranks x 8 threads and 4 ranks x 4 threads passed
this regression. A 2-rank Ga six-state calculation also passed full-external
BigSite, two-buffer RR, full-buffer RR-limit and reload checks: maximum
errors against independent determinant CI were ``8e-12`` (saved-state
Hamiltonian expectations), ``3.4e-10`` and
``2.3e-13 Eh``, respectively. These are correctness checks, not MPI scaling
measurements.

Train each reduced external-buffer model with ordinary BigSite DMRG,
using the same orbitals, internal-site ordering and parent Hamiltonian.
``extract_rr_basis(ket, manifest=...)`` extracts every root, without
modifying its source checkpoint. It also accepts a list of single-root
states. The manifest identifies the orbital basis, parent and model
integrals, internal and buffer spinor IDs, electron/root counts, weights,
SD restrictions, integral convention and native source tags. The socutils
``examples/ga_x2c_rr_mrcisd.py`` input constructs this chemical metadata.
Do not substitute a buffer Hamiltonian fingerprint for the parent one.

Save each model with ``save_rr_basis(space, directory)``. Independent
model processes use distinct scratch directories and Block2 frames.
After initializing a new driver with the complete external space and
building its full QC MPO, combine the native spaces::

    models = [driver.load_rr_basis(path) for path in model_directories]
    reference = driver.load_rr_basis(reference_directory)
    rr = driver.merge_rr_bases(models, protected_basis=reference)
    driver.save_rr_basis(rr, union_directory)
    ket = driver.get_rr_mps(rr, nroots=6, tag="RR-FINAL")
    energies = driver.rr_mrci(mpo, ket, residual_tol=1e-9)
    diagnostics = driver.get_rr_results()

The protected space contains orthonormal CAS reference roots embedded
with an external vacuum. All inputs must share the same parent identity
and native build. The union uses native quantum-block overlaps and direct
SVD, retaining actual protected directions. ``rank_caps`` maps internal
particle numbers to retained ranks; it cannot remove protected directions.
``truncation_tol`` acts only on the complementary space. Source records
report physical-state error bounds including earlier extraction losses.

The final MPS has a fixed left-canonical prefix and a right-fused ``T``
MultiMPS endpoint. Native Normal Davidson optimizes all endpoint roots;
there is no final DMRG sweep or bond-dimension schedule. The full parent
MPO supplies the projected Hamiltonian, including cross-buffer terms.
Ordinary ``dmrg`` rejects registered RR MPSs. Treat their prefix as immutable.

``residual_norms`` are explicitly labeled ``residual_scope="projected_rr"``.
They measure convergence inside the retained RR space, not the error of
the RR approximation to full MRCISD. ``full_sd_residual="not_measured"``
records the missing full restricted-space residual. Rayleigh energies,
root norms, Gram and projected-Hermiticity checks determine solver success;
a failed solve raises while retaining diagnostics in ``get_rr_results``.
Endpoint capacity is checked from RR sector metadata before creating or
loading roots, including native sparse-offset and BLAS index limits. An
insufficient root budget is rejected before writing an MPS checkpoint.
``endpoint_preflight`` covers endpoint roots and Davidson arrays.
``native_storage_estimate`` additionally accounts for the serialized native
RR payload, frozen prefix, native FCIDUMP integrals, live BigSite operators, dense internal left
environments and untruncated intermediates, and per-thread work arrays.
The requested memory limit is checked against their sum before solving.
Dense internal estimates can overestimate actual quantum-block storage;
they do not densify the sparse external BigSite. Caller-owned input arrays,
Python/runtime objects,
allocator overhead and BLAS runtime caches are explicitly excluded, so
this estimate is not a hard bound on process RSS. Chemistry jobs also
retain their process-memory monitor and Slurm allocation limit.

Restart requires the identical full Hamiltonian, the matching saved RR
basis and all native MPS files in the new local scratch directory::

    rr = driver.load_rr_basis(union_directory)
    ket = driver.load_mps("RR-FINAL", nroots=6, rr_basis=rr)
    energies = driver.rr_mrci(mpo, ket, residual_tol=1e-9)

RR checkpoint manifests checksum every native file, including each root,
and are published last. Incomplete or corrupt checkpoints are rejected;
this does not retain an automatic backup of an overwritten endpoint.
Early development endpoints lacking ``integrity_version=1`` must be
regenerated from their saved RR basis. The native basis format and ordinary
BigSite checkpoint behavior are unchanged by this integrity requirement.

The Ga-B example provides ``reference``, ``export``, ``independent-ci``,
``cas-mps``, ``mrci`` and ``rr`` stages. It uses six equally weighted
exact-CI X2C-CASSCF roots, CAS(3e, 8 spinors), 28 frozen spinors and 50
external spinors with at most two external electrons. Virtual
canonicalization diagonalizes the complete virtual Fock block; it neither
projects angular sectors nor imposes spherical averaging or degeneracy.
The selected BSE basis is ``x2c-TZVPall-2c``; exact equivalence to the
literature label ``X2C-TZPAll-2c`` is not established. The strict numerical
reference is independent determinant CI for the identical exported
Hamiltonian and 11256-dimensional restricted space.

The primary Ga acceptance uses two independently trained buffers of 18 and
32 external spinors, retaining all six source roots from each model and
all six protected reference roots. A single 18-spinor buffer is a control.
Both final RR-CI calculations retain all 50 external spinors. The RR result
records the training orbital IDs, final external sector dimensions and
per-source physical-state reconstruction error bounds; the untruncated
Ga acceptance requires every bound to be at most ``1e-10``.

Approximation accuracy and speed depend on the chosen buffers. Measure
model training, extraction/union, full-MPO preparation, final solve and
validation separately, and include training in end-to-end comparisons.
A faster final endpoint solve alone does not establish an overall speedup.

Ga validation and approximation limits
-------------------------------------

For the same Ga X2CAMF Hamiltonian, independent determinant CI gives a
lower doublet at approximately ``-1940.55810136193 Eh`` and an upper
quartet at ``-1940.55471366570 Eh``. The splitting is approximately
``0.003387696235 Eh``. The two-buffer RR maximum energy error is
``3.38e-10 Eh``; its maximum Gram error is ``1.56e-14`` and all projected
residual norms are below ``6.13e-10 Eh``. No degeneracy averaging is applied.

The singular values of the overlap between each trained six-state model
and the common embedded CAS six-state reference lie in
``[0.9828416, 0.9829107]`` for the first buffer and
``[0.9975600, 0.9976205]`` for the second. This verifies the reference-related
subspaces without assigning individual states by their index inside a
near-degenerate multiplet.

With the training MPSs and Hamiltonian fixed, varying only the retained
three-electron internal rank gives the following independent-CI errors.
The one- and two-electron ranks remain 8 and 28, respectively; all six CAS
reference directions remain protected.

.. list-table:: Final RR rank convergence
   :header-rows: 1

   * - Three-electron rank
     - Maximum energy error (Eh)
     - Upper quartet spread (Eh)
   * - 6
     - 1.60e-4
     - 4.09e-12
   * - 8
     - 1.60e-4
     - 1.60e-4
   * - 12
     - 1.55e-9
     - 4.32e-12
   * - 18
     - 3.38e-10
     - 1.07e-11

The energies are variational and nonincreasing as these nested ranks grow.
Rank 8 cuts through an approximately degenerate correlation subspace and
splits the quartet. A small RR rank does not guarantee symmetry-balanced
accuracy even when the CAS reference itself is protected.

A same-node timing comparison used one warmup and three fresh-process
repeats with the same recorded 28-sweep, M=64-to-128 training schedule.
Median end-to-end times were 9.866 s for direct UC-MRCISD, 7.194 s for
single-buffer RR including training, and 12.123 s for sequential two-buffer
RR including both training calculations. The corresponding speed ratios
are 1.37 and 0.814. Thus the single-buffer control accelerates this small
case, while the more accurate two-buffer calculation costs more. These
are fixed-schedule measurements, not a claim of optimal UC performance,
universal RR acceleration, or MPI scaling. Model/MPO setup, environment,
solve/diagnostic timings and peak RSS are retained in the chemistry JSON
records. Davidson restart counts and a separate per-matvec timing are not
exposed by this wrapper.

A separate two-rank Ga profiling run retained the same correctness checks.
The fixed two-buffer endpoint had dimension 11218 and took 1.509 s in the
native solver. Its Normal-Davidson subspace log contains 117 iterations;
following the native expansion/deflation semantics gives 111 solver
matvecs and four restarts. These counts are inferred from the log, not
new counters added to the solver. Six additional diagnostic matvecs check
the returned roots. Twenty repeated native sigma calls, after one warmup,
took 0.1926 s including MPI reductions, Python call overhead and clearing
the output array (about 9.63 ms per call).

For the complete profiling process, which also builds the MPO, checks
restart, runs UC training and verifies the full-buffer limit, the sum of
the two separately measured rank RSS peaks was 1.78 GB and total process
CPU time was 0.0504 core-hours. The sum of separate peaks is an upper
bound, not a simultaneous job peak. Native checkpoint files occupied
18.15 MB in the shared scratch directory. Per-process ``/proc/self/io``
records distinguish syscall bytes from storage writes and cancelled
writes. Slurm resource-accounting fields were empty on this cluster and
were not interpreted as zero CPU or zero memory use.
