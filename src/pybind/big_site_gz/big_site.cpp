/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "../pybind_spinor_big_site.hpp"

template void bind_spinor_big_site<complex<double>>(py::module &m);
