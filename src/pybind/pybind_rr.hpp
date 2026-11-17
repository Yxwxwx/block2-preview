/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */
#pragma once

#include "pybind_dmrg.hpp"
#include "../dmrg/renormalized_residue.hpp"
#include "../dmrg/rr_mrci.hpp"

template <typename FL> void bind_rr(py::module &m) {
    typedef RenormalizedResidueSpace<SGF, FL> Space;
    typedef RRRankOptions<double> Options;
    typedef RRMRCIOptions<double> SolverOptions;
    py::class_<SolverOptions>(m, "RRMRCIOptions")
        .def(py::init<>())
        .def_readwrite("residual_tol", &SolverOptions::residual_tol)
        .def_readwrite("gram_tol", &SolverOptions::gram_tol)
        .def_readwrite("hermiticity_tol", &SolverOptions::hermiticity_tol)
        .def_readwrite("max_iter", &SolverOptions::max_iter)
        .def_readwrite("davidson_min_space", &SolverOptions::davidson_min_space)
        .def_readwrite("davidson_max_space", &SolverOptions::davidson_max_space)
        .def_readwrite("memory_limit_bytes", &SolverOptions::memory_limit_bytes)
        .def_readwrite("iprint", &SolverOptions::iprint)
        .def("validate", &SolverOptions::validate);
    m.def("solve_rr_mrci", [](const shared_ptr<MPO<SGF, FL>> &mpo,
                             const shared_ptr<MultiMPS<SGF, FL>> &ket,
                             const SolverOptions &options, const string &tag) {
        // Native environment/Davidson signal callbacks require the Python GIL.
        auto result = solve_rr_mrci(mpo, ket, options, tag);
        py::dict out;
        auto reals = [](const vector<double> &values) {
            py::list list;
            for (auto value : values) list.append(value);
            return list;
        };
        auto complex_parts = [](const vector<FL> &values) {
            py::list list;
            for (auto value : values) list.append(py::make_tuple(value.real(), value.imag()));
            return list;
        };
        out["energies"] = reals(result.energies);
        out["residual_norms"] = reals(result.residual_norms);
        out["norms"] = reals(result.norms);
        out["gram_real_imag"] = complex_parts(result.gram);
        out["projected_hamiltonian_without_constant_real_imag"] = complex_parts(result.projected_hamiltonian);
        out["gram_error"] = result.gram_error;
        out["hermiticity_error"] = result.hermiticity_error;
        out["converged"] = result.converged;
        out["iterations"] = result.iterations;
        out["diagnostic_matvecs"] = result.diagnostic_matvecs;
        out["dimension"] = result.dimension;
        out["workspace_estimate_bytes"] = result.workspace_estimate_bytes;
        out["solver_flops"] = result.solver_flops;
        out["environment_seconds"] = result.environment_seconds;
        out["solver_seconds"] = result.solver_seconds;
        out["diagnostic_seconds"] = result.diagnostic_seconds;
        return out;
    });
    py::class_<Options>(m, "RRRankOptions")
        .def(py::init<>())
        .def_readwrite("dependency_abs", &Options::dependency_abs)
        .def_readwrite("dependency_rel", &Options::dependency_rel)
        .def_readwrite("extraction_abs", &Options::extraction_abs)
        .def_readwrite("extraction_rel", &Options::extraction_rel)
        .def_readwrite("rr_truncation", &Options::rr_truncation)
        .def_readwrite("protected_loss_tol", &Options::protected_loss_tol)
        .def("validate", &Options::validate);
    py::class_<RRSpaceIdentity>(m, "RRSpaceIdentity")
        .def(py::init<>())
        .def_readwrite("orbital_basis_id", &RRSpaceIdentity::orbital_basis_id)
        .def_readwrite("parent_integral_id", &RRSpaceIdentity::parent_integral_id)
        .def_readwrite("projector_id", &RRSpaceIdentity::projector_id)
        .def_readwrite("native_build_id", &RRSpaceIdentity::native_build_id)
        .def_readwrite("n_elec", &RRSpaceIdentity::n_elec)
        .def_readwrite("internal_spinor_ids", &RRSpaceIdentity::internal_spinor_ids);
    py::class_<Space, shared_ptr<Space>>(m, "RenormalizedResidueSpace")
        .def_static("extract", &Space::extract, py::arg("mps"), py::arg("identity"),
                    py::arg("source_id"), py::arg("work_tag"), py::arg("options"),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("extract_many", [](py::iterable states, const RRSpaceIdentity &identity,
                                      const string &source_id, const string &tag, const Options &options) {
            vector<shared_ptr<MPS<SGF, FL>>> inputs;
            for (auto state : states) inputs.push_back(py::cast<shared_ptr<MPS<SGF, FL>>>(state));
            py::gil_scoped_release release;
            return Space::extract_many(inputs, identity, source_id, tag, options);
        })
        .def_static("merge", [](py::iterable models, const shared_ptr<Space> &reference,
                               py::iterable identities, const Options &options, py::dict caps) {
            vector<shared_ptr<Space>> inputs;
            vector<string> ids;
            map<SGF, MKL_INT> ranks;
            for (auto model : models) inputs.push_back(py::cast<shared_ptr<Space>>(model));
            for (auto id : identities) ids.push_back(py::cast<string>(id));
            for (auto item : caps) ranks[SGF(py::cast<int>(item.first), 0)] = py::cast<MKL_INT>(item.second);
            py::gil_scoped_release release;
            return Space::merge(inputs, reference, ids, options, ranks);
        })
        .def("validate", &Space::validate, py::arg("isometry_tol") = 1E-10,
             py::call_guard<py::gil_scoped_release>())
        .def("make_mps", [](const Space &space, const shared_ptr<StateInfo<SGF>> &external,
                            py::iterable weights, const string &tag) {
            vector<double> values;
            for (auto weight : weights) values.push_back(py::cast<double>(weight));
            py::gil_scoped_release release;
            return space.make_mps(external, values, tag);
        })
        .def("require_compatible", &Space::require_compatible,
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("identity", [](const Space &space) { return space.identity; })
        .def_property_readonly("n_internal_sites", [](const Space &space) { return space.tensors.size(); })
        .def_property_readonly("n_sources", [](const Space &space) { return space.sources.size(); })
        .def_property_readonly("source_summary", [](const Space &space) {
            py::list result;
            for (const auto &source : space.sources) {
                py::dict record;
                record["source_id"] = source.source_id;
                record["root_index"] = source.root_index;
                record["protected_source"] = source.protected_source;
                record["column_basis_id"] = source.column_basis_id;
                record["prior_state_error_bound"] = source.prior_state_error_bound;
                record["state_error_bound"] = space.state_error_bound(source);
                result.append(record);
            }
            return result;
        })
        .def_property_readonly("sector_ranks", [](const Space &space) {
            py::dict result;
            const auto &info = space.bond_basis.back();
            for (int i = 0; i < info->n; ++i) result[py::int_(info->quanta[i].n())] = info->n_states[i];
            return result;
        })
        .def_property_readonly("source_records", [](const Space &space) {
            py::list result;
            auto matrix_copy = [](const shared_ptr<GTensor<FL>> &matrix) {
                py::array_t<FL> array({py::ssize_t(matrix->shape[0]), py::ssize_t(matrix->shape[1])});
                std::copy(matrix->data->begin(), matrix->data->end(), array.mutable_data());
                return array;
            };
            for (const auto &source : space.sources) {
                py::dict record, maps, losses, singular, discarded;
                record["source_id"] = source.source_id;
                record["root_index"] = source.root_index;
                record["protected_source"] = source.protected_source;
                record["column_basis_id"] = source.column_basis_id;
                record["prior_state_error_bound"] = source.prior_state_error_bound;
                record["state_error_bound"] = space.state_error_bound(source);
                for (const auto &entry : source.maps) maps[py::int_(entry.first.n())] = matrix_copy(entry.second);
                for (const auto &entry : source.projection_losses) {
                    py::list values;
                    for (double value : entry.second) values.append(value);
                    losses[py::int_(entry.first.n())] = values;
                }
                for (const auto &entry : source.schmidt_singular_values) {
                    py::list values;
                    for (double value : entry.second) values.append(value);
                    singular[py::int_(entry.first.n())] = values;
                }
                for (const auto &entry : source.extraction_discarded_norms)
                    discarded[py::int_(entry.first.n())] = entry.second;
                py::list endpoints;
                for (size_t i = 0; i < source.endpoint_quanta.size(); ++i) {
                    py::dict endpoint;
                    endpoint["internal_n"] = source.endpoint_quanta[i].get_bra(space.target).n();
                    endpoint["external_n"] = (-source.endpoint_quanta[i].get_ket()).n();
                    endpoint["coefficients"] = matrix_copy(source.endpoint_coefficients[i]);
                    endpoints.append(endpoint);
                }
                record["maps"] = maps; record["projection_losses"] = losses;
                record["schmidt_singular_values"] = singular;
                record["extraction_discarded_norms"] = discarded;
                record["endpoints"] = endpoints;
                result.append(record);
            }
            return result;
        })
        .def("save_data", [](const Space &space, const string &path) {
            if (Parsing::file_exists(path) || Parsing::link_exists(path))
                throw std::invalid_argument("RR checkpoint destination already exists");
            ofstream stream(path, ios::binary);
            if (!stream) throw std::runtime_error("Cannot open RR checkpoint output");
            space.save_data(stream);
            stream.close();
            if (!stream) throw std::runtime_error("Cannot close RR checkpoint output");
        }, py::call_guard<py::gil_scoped_release>())
        .def_static("load_data", [](const string &path, const RRSpaceIdentity &identity, uint64_t max_bytes) {
            ifstream stream(path, ios::binary);
            if (!stream) throw std::runtime_error("Cannot open RR checkpoint input");
            return Space::load_data(stream, identity, max_bytes);
        }, py::call_guard<py::gil_scoped_release>());
}

#ifdef _EXPLICIT_TEMPLATE
extern template void bind_rr<complex<double>>(py::module &m);
#endif
