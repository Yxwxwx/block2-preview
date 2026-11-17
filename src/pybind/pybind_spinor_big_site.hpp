/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#pragma once

#include "pybind_big_site.hpp"

template <typename FL> void bind_spinor_big_site(py::module &m) {
    typedef SpinorFockBigSite<FL> BF;
    typedef DMRGBigSite<SGF, FL, FL> BD;
    bind_fl_big_site<SGF, FL>(m);
    bind_fl_hamiltonian_big_site<SGF, FL>(m);
    py::bind_vector<vector<vector<shared_ptr<SparseTensor<SGF, FL>>>>>(
        m, "VectorVectorSparseTensor");
    py::class_<BF, shared_ptr<BF>, BigSite<SGF, FL>>(m, "SpinorFockBigSite")
        .def(py::init<int, int, bool, const shared_ptr<FCIDUMP<FL>> &,
                      const vector<SGF::pg_t> &, int, uint64_t>(),
             py::arg("n_orbs_total"), py::arg("n_orbs_block"),
             py::arg("is_right"), py::arg("fcidump"), py::arg("orb_sym"),
             py::arg("max_electrons") = 2,
             py::arg("max_operator_bytes") = uint64_t(1) << 30)
        .def("sector_dimensions", &BF::sector_dimensions)
        .def("operator_storage", &BF::operator_storage)
        .def("operator_statistics", &BF::operator_statistics);
    py::class_<BD, shared_ptr<BD>, DMRG<SGF, FL, FL>>(m, "DMRGBigSite")
        .def(py::init<const shared_ptr<MovingEnvironment<SGF, FL, FL>> &,
                      const vector<ubond_t> &, const vector<typename BD::FPS> &>())
        .def_readwrite("last_site_svd", &BD::last_site_svd)
        .def_readwrite("last_site_1site", &BD::last_site_1site)
        .def_readwrite("exclude_skipped_energy", &BD::exclude_skipped_energy)
        .def("blocking", &BD::blocking);
}

#ifdef _EXPLICIT_TEMPLATE
extern template void bind_spinor_big_site<complex<double>>(py::module &m);
#endif
